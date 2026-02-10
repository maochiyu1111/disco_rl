#!/bin/bash
set -x

export PYTHONUNBUFFERED=1
export ENABLE_PROFILER=0



ray job submit --address="192.158.0.17:6379" \
  -- \
  python3 -m verl.trainer.main \
    config=examples/config_video_diffusion.yaml \
    worker.actor.model.trust_remote_code=true \
    worker.rollout.trust_remote_code=true \
    worker.actor.model.model_path=${MODEL_PATH} \
    trainer.experiment_name=video_generation_grpo \
    trainer.nnodes=2 \
    trainer.nnodes_fast=1 \
    trainer.nnodes_slow=1 \
    trainer.n_gpus_per_node=8 
