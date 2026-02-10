#!/bin/bash
set -euo pipefail
set -x

# ============== 基础配置（按你原脚本） ==============
export PYTHONUNBUFFERED=1
export ENABLE_PROFILER=0


RAY_ADDR="192.158.0.17:6379"
BASE_CONFIG="examples/config_video_diffusion.yaml"

BASE_EXPERIMENT_NAME="wan2_1_t2v_1.3b_grpo"

# 输出目录：用于保存每次 sweep 的参数清单，便于复现
SWEEP_ROOT="./sweeps"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${SWEEP_ROOT}/wan_video_grpo_sweep_cli_${TS}"
mkdir -p "${OUT_DIR}"
RUN_LOG="${OUT_DIR}/runs.tsv"

echo -e "run_tag\texperiment_name\tdisaggregate\tpipelined_micro_batch\tdisco\tnum_steps\tnum_frames\theight\twidth\ttrain_batch_size" > "${RUN_LOG}"

# ============== Sweep 维度 ==============
NUM_STEPS_LIST=(30 40)

# 两组 (num_frames, height, width)
VIDEO_CASES=(
  "53 352 352"
  
)

# 4种主要方法配置：
# 1) disaggregate=true,  pipelined_micro_batch=true,  disco=false
# 2) disaggregate=true,  pipelined_micro_batch=false, disco=true
# 3) disaggregate=true,  pipelined_micro_batch=false, disco=false
# 4) disaggregate=false, pipelined_micro_batch=false, disco=false
METHOD_CASES=(
  "true false true"
  
)
BATCH_SIZE=(16 32)

# ============== 提交函数 ==============
submit_one() {
  local disaggregate="$1"
  local pipelined="$2"
  local disco="$3"
  local num_steps="$4"
  local num_frames="$5"
  local height="$6"
  local width="$7"
  local batch_size="$8"

  

  local method_tag="disagg_${disaggregate}_pipe_${pipelined}_disco_${disco}"
  local video_tag="frames_${num_frames}_${height}x${width}"
  local step_tag="steps_${num_steps}_bs_${batch_size}"
  local run_tag="${method_tag}__${video_tag}__${step_tag}"
  local exp_name="${BASE_EXPERIMENT_NAME}__${run_tag}"

  echo -e "${run_tag}\t${exp_name}\t${disaggregate}\t${pipelined}\t${disco}\t${num_steps}\t${num_frames}\t${height}\t${width}\t${batch_size}" >> "${RUN_LOG}"

  local STATUS_LOG="${OUT_DIR}/job_status.tsv"
  local FAIL_LOG="${OUT_DIR}/failed_runs.tsv"
  if [[ ! -f "${STATUS_LOG}" ]]; then
    echo -e "ts\trun_tag\texperiment_name\tjob_id\tfinal_status" > "${STATUS_LOG}"
  fi
  if [[ ! -f "${FAIL_LOG}" ]]; then
    echo -e "ts\trun_tag\texperiment_name\tjob_id\tnote" > "${FAIL_LOG}"
  fi

  # 提交（注意：这里即便提交失败，也不要让整个脚本退出）
  set +e
  SUBMIT_OUT=$(ray job submit --address="${RAY_ADDR}" -- \
    python3 -m verl.trainer.main \
      config="${BASE_CONFIG}" \
      worker.actor.model.trust_remote_code=true \
      worker.rollout.trust_remote_code=true \
      trainer.experiment_name="${exp_name}" \
      trainer.nnodes=2 \
      trainer.nnodes_fast=1 \
      trainer.nnodes_slow=1 \
      trainer.n_gpus_per_node=8 \
      trainer.train_batch_size="${batch_size}" \
      trainer.disaggregate="${disaggregate}" \
      trainer.pipelined_micro_batch="${pipelined}" \
      worker.actor.disco="${disco}" \
      worker.rollout.sampling_steps="${num_steps}" \
      worker.rollout.num_frames="${num_frames}" \
      worker.rollout.height="${height}" \
      worker.rollout.width="${width}" 2>&1)
  SUBMIT_RC=$?
  set -e

  # 如果提交都失败（比如 ray address 不通），记录并继续
  if [[ ${SUBMIT_RC} -ne 0 ]]; then
    echo -e "$(date +%F_%T)\t${run_tag}\t${exp_name}\t-\tsubmit_failed: rc=${SUBMIT_RC}" >> "${FAIL_LOG}"
    echo "[WARN] submit failed for ${run_tag}, continue."
    return 0
  fi

  # 从输出中解析 job id（ray job submit 通常会打印 job id）
  JOB_ID=$(echo "${SUBMIT_OUT}" | sed -nE 's/.*Job ID: ([A-Za-z0-9_\-]+).*/\1/p' | tail -n 1)
  if [[ -z "${JOB_ID}" ]]; then
    # 有些版本输出格式不同，兜底：把提交输出保存，继续
    echo "${SUBMIT_OUT}" > "${OUT_DIR}/submit_out_${run_tag}.log"
    echo -e "$(date +%F_%T)\t${run_tag}\t${exp_name}\t-\tcannot_parse_job_id" >> "${FAIL_LOG}"
    echo "[WARN] cannot parse job id for ${run_tag}, continue."
    return 0
  fi

  # 轮询状态直到结束（可调：每 30s 查一次）
  local FINAL="UNKNOWN"
  while true; do
    STATUS_OUT=$(ray job status --address="${RAY_ADDR}" "${JOB_ID}" 2>&1 || true)
    # 常见状态：PENDING/RUNNING/SUCCEEDED/FAILED/STOPPED
    if echo "${STATUS_OUT}" | grep -q "SUCCEEDED"; then
      FINAL="SUCCEEDED"; break
    elif echo "${STATUS_OUT}" | grep -q "FAILED"; then
      FINAL="FAILED"; break
    elif echo "${STATUS_OUT}" | grep -q "STOPPED"; then
      FINAL="STOPPED"; break
    else
      sleep 30
    fi
  done

  echo -e "$(date +%F_%T)\t${run_tag}\t${exp_name}\t${JOB_ID}\t${FINAL}" >> "${STATUS_LOG}"

  if [[ "${FINAL}" != "SUCCEEDED" ]]; then
    echo -e "$(date +%F_%T)\t${run_tag}\t${exp_name}\t${JOB_ID}\tfinal_status=${FINAL}" >> "${FAIL_LOG}"
    echo "[WARN] job ${JOB_ID} ended with ${FINAL} for ${run_tag}, continue."
  fi

  return 0
}

# ============== 主循环：全组合 ==============
for m in "${METHOD_CASES[@]}"; do
  read -r DISAGG PIPE DISCO <<< "${m}"

  for v in "${VIDEO_CASES[@]}"; do
    read -r FRAMES H W <<< "${v}"

    for S in "${NUM_STEPS_LIST[@]}"; do

      for B in "${BATCH_SIZE[@]}"; do
        submit_one "${DISAGG}" "${PIPE}" "${DISCO}" "${S}" "${FRAMES}" "${H}" "${W}" "${B}"
      done
    done
  done
done

echo "All jobs submitted."
echo "Run manifest saved to: ${RUN_LOG}"
