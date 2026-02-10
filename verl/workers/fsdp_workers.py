# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The main entry point to run the PPO algorithm
"""
from fastvideo.utils.load import load_vae
from diffusers.optimization import get_scheduler
from fastvideo.utils.fsdp_util import get_dit_fsdp_kwargs, apply_fsdp_checkpointing
from fastvideo.utils.load import load_transformer
from typing import Iterable, Tuple
import math
from tqdm.auto import tqdm
from verl.trainer.core_algos import AdvantageEstimator, AdvantageEstimator, FixedKLController, KLController, compute_kl, get_kl_controller
from verl.trainer import core_algos
import sys, time, threading, traceback
from typing import Literal, Optional, Union, cast
import os, socket
import numpy as np
from torch.profiler import record_function
import os, os.path as osp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
from torch.profiler import profile, ProfilerActivity, tensorboard_trace_handler
import psutil
import torch
from accelerate.utils import set_seed
import uuid
import gc
import torch.distributed as dist
from accelerate import init_empty_weights
from codetiming import Timer
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, OffloadPolicy, CPUOffloadPolicy, FSDPModule
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from verl.utils.fsdp_utils import (
    fsdp_version,
)
from torch.distributed.fsdp import BackwardPrefetch
from ..trainer.core_algos import average_loss, compute_kl, compute_policy_loss
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForTokenClassification,
    AutoModelForVision2Seq,
    GenerationConfig,
    PreTrainedModel,
    AutoModel,
)

from transformers.modeling_utils import no_init_weights
from diffusers import StableDiffusion3Pipeline, WanPipeline


from ..protocol import DataProto
from ..single_controller.base import Worker
from ..single_controller.base.decorator import Dispatch, register
from ..utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

from ..utils.fsdp_utils import (
    get_fsdp_wrap_policy,
    get_init_fn,
    load_fsdp_model,
    load_fsdp_optimizer,
    offload_fsdp_model,
    offload_fsdp_optimizer,
    get_fsdp_wrap_policy_n,
)
from ..utils.model_utils import print_gpu_memory_usage, print_model_size
"""
from ..utils.torch_dtypes import PrecisionType
from ..utils.torch_functional import AnyPrecisionAdamW, get_constant_schedule_with_warmup
from .config import ActorConfig, CriticConfig, FSDPConfig, ModelConfig, OptimConfig, WorkerConfig
from .rollout import vLLMRollout, StableDiffusionRollout, WanRollout
from .sharding_manager import FSDPVLLMShardingManager
from .sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager
from ..workers.reward import BatchFunctionRewardManager
"""
from .sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager
from .config import ActorConfig, CriticConfig, FSDPConfig, ModelConfig, OptimConfig, WorkerConfig
from diffusers.video_processor import VideoProcessor
def _bcast_cuda_chunks_into_(flat_tensor: torch.Tensor, src_group_rank: int, group, chunk_mb: int = 256):
        """对 CUDA 扁平张量做分块广播；接收端用 flat_tensor 作为就地接收缓冲"""
        assert flat_tensor.is_cuda, "flat_tensor must be CUDA tensor"
        ne = flat_tensor.numel()
        bytes_per_el = flat_tensor.element_size()
        chunk_elems = max(1, (chunk_mb * 1024 * 1024) // bytes_per_el)
        off = 0
        while off < ne:
            end = min(off + chunk_elems, ne)
            dist.broadcast(flat_tensor[off:end], src=src_group_rank, group=group)
            off = end

def _pick_iface_by_subnet(prefix="192.158.0."):
    import socket, psutil
    for name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family == socket.AF_INET and a.address.startswith(prefix):
                return name
    return None

def _setup_nic_env(prefix="192.158.0."):
    import os
    iface = _pick_iface_by_subnet(prefix)
    if iface is None:
        os.environ["NCCL_SOCKET_IFNAME"] = "^lo,docker0,flannel,cni0,veth"
        os.environ["GLOO_SOCKET_IFNAME"] = os.environ["NCCL_SOCKET_IFNAME"]
        print(f"[net] no iface with {prefix}; use exclude list for NCCL/GLOO")
    else:
        os.environ["NCCL_SOCKET_IFNAME"] = iface
        os.environ["GLOO_SOCKET_IFNAME"] = iface
        print(f"[net] use iface {iface} for NCCL/GLOO")
def module_device(mod) -> torch.device:
    
    for p in mod.parameters(recurse=True):
        return p.device
    for b in mod.buffers(recurse=True):
        return b.device
    raise ValueError("Module has no parameters or buffers; cannot infer device.")

def to_cpu(x, dtype=None):
    if torch.is_tensor(x):
        x = x.detach()
        if dtype is not None:
            x = x.to(dtype)
        return x.cpu()
    return x
class FSDPWorker(Worker):
    def __init__(
        self,
        config: WorkerConfig,
        role: Literal["actor", "critic", "rollout", "ref", "actor_rollout", "actor_rollout_ref"],
        init_info: Optional[dict] = None,
    ):
        super().__init__()
        self.config = config
        self.role = role
        self._cache = {}
        self._prof = None
        self._prof_enabled = False
        self._prof_active = False
        self._prof_logdir = "/workspace/Long-RL1/log4"
        self._enable_prof_env = False
        self._has_actor = self.role in ["actor", "actor_rollout_ref" ]
        self._has_critic = self.role == "critic"
        self._has_rollout = self.role in ["rollout_ref", "actor_rollout_ref"]
        self._has_ref = self.role in ["rollout_ref", "actor_rollout_ref"]
        self.colocated = True if self.role in ["actor_rollout", "actor_rollout_ref"] else False

        if init_info:
            for key, value in init_info.items():
                os.environ[key] = value
        if self.colocated:
            if not dist.is_initialized():
                # 关键：用 LOCAL_RANK 选设备（对 Ray/容器隔离也安全）
                local_rank = int(os.environ.get("LOCAL_RANK", "0"))

                # 如果 Ray/容器只暴露 1 张卡，local_rank 应该始终是 0
                if torch.cuda.device_count() == 0:
                    raise RuntimeError("No CUDA device visible in this process.")
                if local_rank >= torch.cuda.device_count():
                    # 兜底：避免越界（比如 LOCAL_RANK 没配好时）
                    local_rank = local_rank % torch.cuda.device_count()

                torch.cuda.set_device(local_rank)

                dist.init_process_group(backend="nccl", init_method="env://")
                self.global_rank = dist.get_rank()

                self.device = torch.device("cuda", local_rank)
        
        # improve numerical stability
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        
        if self._has_actor and self._has_critic:
            raise ValueError("Actor and critic cannot be both initialized.")

        if self.config.worker.actor.disable_kl:
            self._has_ref = False

        self._use_param_offload = False
        self._use_optimizer_offload = False
        self._use_ref_param_offload = False
        if self._has_actor:
            self._use_param_offload = self.config.worker.actor.offload.offload_params
            self._use_optimizer_offload = self.config.worker.actor.offload.offload_optimizer
            if self.colocated:
                self._init_dist_mesh(self.config.worker.actor, "actor")
        
        

        if self._has_critic:
            self._use_param_offload = self.config.critic.offload.offload_params
            self._use_optimizer_offload = self.config.critic.offload.offload_optimizer
            self._init_dist_mesh(self.config.critic, "critic")

        if self._has_ref:  # NOTE: it seems that manual offload is slower than FSDP offload
            self._use_ref_param_offload = self.config.worker.ref.offload.offload_params
        """
        if self.config.vila_model:
            self.config.worker.actor.vila_model = True
            self.config.worker.ref.vila_model = True
        """
        self.config.worker.ref.cached_embeds_dir = self.config.worker.actor.cached_embeds_dir
        self.diffusion = self.config.worker.actor.diffusion
        self.actor_pg = None
        self.rollout_ref_pg = None
        """
        self.reward_fn_diffusion = BatchFunctionRewardManager(self.config.reward, None)
        """

        def periodic_traceback(interval=30):
            def dumper():
                print("begin heartbeat for stack trace")
                while True:
                    time.sleep(interval)
                    print("=" * 40 + " STACK TRACE " + "=" * 40)
                    for thread_id, frame in sys._current_frames().items():
                        print(f"\n--- Thread ID: {thread_id} ---")
                        traceback.print_stack(frame)
            threading.Thread(target=dumper, daemon=True).start()

        # 初始化时调用一次
        #periodic_traceback(30)   

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def setup_dist(self, *, rank: int, world_size: int, master_addr: str, master_port: int, local_rank: int = 0, actor_group_ranks: Optional[list[int]] = None, rollout_ref_group_ranks: Optional[list[int]] = None):
        # 设 env，使用 env:// rendezvous
        _setup_nic_env("10.0.0.")
        os.environ["MASTER_ADDR"] = str(master_addr)
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)

        os.environ["NCCL_DEBUG"] = os.environ.get("NCCL_DEBUG", "INFO")
        """
        os.environ["NCCL_IB_DISABLE"] = "1"     # 强制禁用 RDMA
        os.environ["NCCL_NET"] = "Socket"       # 强制走 TCP
        os.environ["NCCL_COLLNET_ENABLE"] = "0" # 关 SHARP/CollNet 等 IB 相关
        os.environ["NCCL_SHARP_DISABLE"] = "1"
        """

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
            print("Initialized distributed process group with rank", dist.get_rank(), "and world size", dist.get_world_size())

        # 验证：这里打印的一定是全局 rank
        self.global_rank = rank
        
        print(f"self local rank: {local_rank}")
        self.local_rank = local_rank
        torch.cuda.set_device(0)
        self.device = torch.device("cuda", 0)
        self.local_rank = local_rank
        self.actor_group_ranks = actor_group_ranks
        self.rollout_ref_group_ranks = rollout_ref_group_ranks
        self.actor_pg = dist.new_group(ranks=actor_group_ranks) if actor_group_ranks is not None and len(actor_group_ranks) > 0 else None
        self.rollout_ref_pg = dist.new_group(ranks=rollout_ref_group_ranks) if rollout_ref_group_ranks is not None and len(rollout_ref_group_ranks) > 0 else None
        zero_global = dist.get_global_rank(self.actor_pg, 0)
        self.actor_rollout_pg = dist.new_group(ranks = [zero_global] + rollout_ref_group_ranks, backend="gloo")
        if self._has_actor:
            self.ranks = actor_group_ranks
        if self._has_rollout or self._has_ref:
            self.ranks = rollout_ref_group_ranks
        

    @register(dispatch_mode=Dispatch.ALL_TO_ALL)
    def prof_start(self, wait=1, warmup=1, active=1, repeat=1):
        print("RANK=", os.environ.get("RANK"),
        "NCCL_SOCKET_IFNAME=", os.environ.get("NCCL_SOCKET_IFNAME"),
        "GLOO_SOCKET_IFNAME=", os.environ.get("GLOO_SOCKET_IFNAME"))
        if self.rank != 0:
            return
        print("prof start!")
        if not self._enable_prof_env or self._prof_active:
            print("profiler not enabled or already active.")
            return
        subdir = f"{self.role}_rank{self.rank}_local{self._local_rank}"
        outdir = osp.join(self._prof_logdir, subdir)
        os.makedirs(outdir, exist_ok=True)
        self._prof = profile(
            activities=[ ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
            on_trace_ready=tensorboard_trace_handler(outdir),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_modules=False,
        )
        self._prof.__enter__()
        self._prof_enabled = True
        self._prof_active  = True

    @register(dispatch_mode=Dispatch.ALL_TO_ALL)
    def prof_step(self):
        
        
        if self._prof_enabled and self._prof is not None:
            print("prof step!")
            self._prof.step()

    @register(dispatch_mode=Dispatch.ALL_TO_ALL)
    def prof_stop(self):
        print("prof stop!")
        if self.rank != 0:
            return
        if self._prof_enabled and self._prof is not None:
            self._prof.__exit__(None, None, None)
        self._prof = None
        self._prof_enabled = False
        self._prof_active  = False




    def _init_dist_mesh(self, config: Union[ActorConfig, CriticConfig], role: Literal["actor", "critic"]):
        world_size = dist.get_world_size()
        print("worldddddd size:", world_size)
        # create main device mesh
        fsdp_size = config.fsdp.fsdp_size
        if fsdp_size <= 0 or fsdp_size >= world_size:
            self.device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("fsdp",))
        else:  # hsdp
            self.device_mesh = init_device_mesh(
                "cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=("ddp", "fsdp")
            )

        # create ulysses device mesh
        if config.ulysses_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                "cuda",
                mesh_shape=(world_size // config.ulysses_size, config.ulysses_size),
                mesh_dim_names=("dp", "sp"),
            )
        else:
            self.ulysses_device_mesh = None

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # validate and normalize config
        if self.config.worker.rollout.n > 1:
            config.global_batch_size *= self.config.worker.rollout.n
            self.print_rank0(f"{role} will use global batch size {config.global_batch_size}.")

        config.global_batch_size_per_device = (
            config.global_batch_size * config.ulysses_size
        ) // self.device_mesh.size()
        if config.global_batch_size_per_device == 0:
            raise ValueError(f"{role} global batch size * ulysses size must be larger than num gpus.")

        if config.global_batch_size_per_device % config.micro_batch_size_per_device_for_update != 0:
            raise ValueError(f"{role} global batch size per device must be divisible by the micro batch size.")

        if (
            config.fsdp.enable_cpu_offload
            and config.global_batch_size_per_device != config.micro_batch_size_per_device_for_update
        ):
            raise ValueError(f"{role} cannot use FSDP's CPU offload when gradient accumulation is enabled.")




    def _init_dist_mesh_dis(self, config: Union[ActorConfig, CriticConfig], role: Literal["actor", "critic", "ref"]):
        
        world_size = len(self.ranks)
        # create main device mesh
        fsdp_size = config.fsdp.fsdp_size
       
        if fsdp_size <= 0 or fsdp_size >= world_size:
            #self.device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("fsdp",), mesh_dim_groups=(local_group,))
            self.device_mesh = DeviceMesh(
                device_type="cuda",
                mesh_dim_names=("fsdp",), 
                mesh=[r for r in self.ranks],  
            )
        else:  # hsdp
            self.device_mesh = init_device_mesh(
                "cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=("ddp", "fsdp"), mesh_dim_groups=(local_group,)
            )

        # create ulysses device mesh
        if config.ulysses_size > 1:
            # ranks = 本组参与 ulysses 的全局 ranks（比如 actor 组的 ranks）
            group_world = len(self.ranks)
            sp = config.ulysses_size
            assert group_world % sp == 0, f"len(ranks)={group_world} 必须能被 ulysses_size={sp} 整除"

            dp = group_world // sp
            mesh_2d = [self.ranks[i*sp:(i+1)*sp] for i in range(dp)]  # 形如 [[0,1],[2,3],...[6,7]]

            self.ulysses_device_mesh = DeviceMesh(
                device_type="cuda",
                mesh_dim_names=("dp", "sp"),
                mesh=mesh_2d,
            )

        else:
            self.ulysses_device_mesh = None

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # validate and normalize config
        if self.config.worker.rollout.n > 1:
            config.global_batch_size *= self.config.worker.rollout.n
            self.print_rank0(f"{role} will use global batch size {config.global_batch_size}.")

        config.global_batch_size_per_device = (
            config.global_batch_size * config.ulysses_size
        ) // self.device_mesh.size()
        if config.global_batch_size_per_device == 0:
            raise ValueError(f"{role} global batch size * ulysses size must be larger than num gpus.")
        print("global batch size per device:", config.global_batch_size_per_device)
        print("micro batch size per device for update:", config.micro_batch_size_per_device_for_update)
        if config.global_batch_size_per_device % config.micro_batch_size_per_device_for_update != 0:
            raise ValueError(f"{role} global batch size per device must be divisible by the micro batch size.")

        if (
            config.fsdp.enable_cpu_offload
            and config.global_batch_size_per_device != config.micro_batch_size_per_device_for_update
        ):
            raise ValueError(f"{role} cannot use FSDP's CPU offload when gradient accumulation is enabled.")

    def _build_model_optimizer(
        self,
        model_config: ModelConfig,
        fsdp_config: FSDPConfig,
        optim_config: Optional[OptimConfig],
        ulysses_size: int,
        role: Literal["actor", "critic", "ref"],
    ) -> None:
        if self.diffusion:
            self._build_model_optimizer_diffusion(model_config, fsdp_config, optim_config, role)
            return

        if role != "ref":  # ref model's tokenizer is same as actor
            self.tokenizer = get_tokenizer(
                model_config.tokenizer_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
            )
            self.processor = get_processor(
                model_config.tokenizer_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
            )
            self.model_config = AutoConfig.from_pretrained(
                os.path.join(model_config.model_path, "llm") if self.config.vila_model else model_config.model_path,
                trust_remote_code=model_config.trust_remote_code,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                **model_config.override_config,
            )

            if hasattr(self.model_config, "num_attention_heads"):
                assert self.model_config.num_attention_heads % ulysses_size == 0, " num_attention_heads %d must be divisible by ulysses_size %d."%(self.model_config.num_attention_heads, ulysses_size)

            try:
                self.generation_config = GenerationConfig.from_pretrained(model_config.model_path)
            except Exception:
                self.generation_config = GenerationConfig.from_model_config(self.model_config)

            

        if ulysses_size > 1:
            apply_ulysses_patch(self.model_config.model_type)
            self.print_rank0("Ulysses patch applied!")

        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.float32 if role != "ref" else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if role == "critic":
            auto_class = AutoModelForTokenClassification
        elif type(self.model_config) in AutoModelForVision2Seq._model_mapping.keys():
            auto_class = AutoModelForVision2Seq
        else:
            auto_class = AutoModelForCausalLM

        if self.config.is_omni:
            auto_class = Qwen2_5OmniThinkerForConditionalGeneration
            auto_class._tp_plan = []
            self.model_config = Qwen2_5OmniThinkerConfig.from_pretrained(
                    model_config.model_path,
                    trust_remote_code=model_config.trust_remote_code,
                    bos_token_id="null",
                    eos_token_id=151645,
                    pad_token_id=151643,
                    **model_config.override_config,
                )
            self.generation_config.bos_token_id = "null"
            self.generation_config.eos_token_id = 151645
            self.generation_config.pad_token_id = 151643

        if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
            model = auto_class.from_pretrained(
                os.path.join(model_config.model_path, "llm") if self.config.vila_model else model_config.model_path,
                config=self.model_config,
                torch_dtype=torch_dtype,
                attn_implementation="flash_attention_2",
                device_map="cpu" if fsdp_config.enable_rank0_init else "cuda",
                low_cpu_mem_usage=True,
                trust_remote_code=model_config.trust_remote_code,
            )
        else:
            with no_init_weights(), init_empty_weights():
                if self.config.is_omni:
                    self.model_config.torch_dtype = torch_dtype
                    model = auto_class._from_config(
                        self.model_config,
                        torch_dtype=torch_dtype,
                        attn_implementation="flash_attention_2",
                    )
                else:
                    model = auto_class.from_config(
                            self.model_config,
                            torch_dtype=torch_dtype,
                            attn_implementation="flash_attention_2",
                            trust_remote_code=model_config.trust_remote_code,
                        )

        model = cast(PreTrainedModel, model)  # lint
        model.tie_weights()  # avoid hanging
        model = model.to(torch_dtype)
        if model_config.enable_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if role == "ref":
            model.requires_grad_(False)

        if model_config.freeze_vision_tower:
            if hasattr(model, "model") and hasattr(model.model, "visual"):  # transformers >= 4.52.0
                model.model.visual.requires_grad_(False)
                fsdp_config.use_orig_params = True
                self.print_rank0("Vision tower is set to not trainable.")
            elif hasattr(model, "visual"):  # transformers < 4.52.0
                model.visual.requires_grad_(False)
                fsdp_config.use_orig_params = True
                self.print_rank0("Vision tower is set to not trainable.")
            else:
                self.print_rank0("No vision tower found.")

        dist.barrier()
        print_model_size(model)
        print_gpu_memory_usage("After huggingface model init")
        mixed_precision = MixedPrecision(
            param_dtype=PrecisionType.to_dtype(fsdp_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(fsdp_config.mp_reduce_dtype),
            buffer_dtype=PrecisionType.to_dtype(fsdp_config.mp_buffer_dtype),
        )
        auto_wrap_policy = get_fsdp_wrap_policy(model)
        self.print_rank0(f"FSDP wrap policy: {auto_wrap_policy}.")

        if self.device_mesh.ndim == 2:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
            else:
                sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        else:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.FULL_SHARD
            else:
                sharding_strategy = ShardingStrategy.SHARD_GRAD_OP

        if fsdp_config.enable_cpu_offload:
            cpu_offload = CPUOffload(offload_params=True)
        else:
            cpu_offload = None

        if fsdp_config.enable_rank0_init:
            sync_module_states = True
            param_init_fn = get_init_fn(model, device="cuda") if self.rank != 0 else None
        else:
            sync_module_states = False
            param_init_fn = None

        fsdp_module = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            cpu_offload=cpu_offload,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            param_init_fn=param_init_fn,
            device_id=torch.cuda.current_device(),
            sync_module_states=sync_module_states,
            forward_prefetch=True,
            use_orig_params=fsdp_config.use_orig_params,
            device_mesh=self.device_mesh,
        )
        print_gpu_memory_usage("After FSDP module init")

        if role in ["actor", "critic"]:
            self.fsdp_module = fsdp_module
            if optim_config.strategy == "adamw":
                self.optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                    fused=True,
                )
            elif optim_config.strategy == "adamw_bf16":
                self.optimizer = AnyPrecisionAdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                )
            else:
                raise NotImplementedError(f"Optimizer {optim_config.strategy} not supported.")

            if optim_config.lr_warmup_steps is not None:
                num_warmup_steps = optim_config.lr_warmup_steps
            else:
                num_warmup_steps = int(optim_config.lr_warmup_ratio * optim_config.training_steps)

            self.lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer, num_warmup_steps=num_warmup_steps
            )
            print_gpu_memory_usage("After optimizer init")
            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)
                print_gpu_memory_usage(f"After offload {role} optimizer during init")
        else:
            self.ref_fsdp_module = fsdp_module
            if self._use_ref_param_offload:
                offload_fsdp_model(self.ref_fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

    


    
    def _build_model_optimizer_dance(self):
        
        
        if self.config.algorithm.seed is not None:
            # TODO: t within the same seq parallel group should be the same. Noise should be different.
            set_seed(self.config.algorithm.seed)
        if self.global_rank <= 0 and self.config.algorithm.output_dir is not None:
            os.makedirs(self.config.algorithm.output_dir, exist_ok=True)
        if self.role =="actor_rollout_ref" or self.role =="rollout_ref":
            self.inferencer = None
            if self.config.worker.reward.use_videoalign:
                from fastvideo.models.videoalign.inference import VideoVLMRewardInference
                load_from_pretrained = "/workspace/DanceGRPO/videoalign_ckpt"
                dtype = torch.bfloat16
                print("ready to load")
                self.inferencer = VideoVLMRewardInference(load_from_pretrained, device=self.device, dtype=dtype)
        print(f"--> loading model from {self.config.worker.actor.model.pretrained_model_name_or_path}")
        print(f"--> loading model from {self.config.worker.actor.model.model_type}")

        transformer = load_transformer(
            self.config.worker.actor.model.model_type,
            None,
            self.config.worker.actor.model.pretrained_model_name_or_path,
            torch.float32 if self.config.worker.actor.master_weight_type == "fp32" else torch.bfloat16,
        )
        print(
            f"--> Initializing FSDP with sharding strategy: {self.config.worker.actor.fsdp_sharding_strategy}"
        )
        fsdp_kwargs, no_split_modules = get_dit_fsdp_kwargs(
            transformer,
            self.config.worker.actor.fsdp_sharding_strategy,
            False,
            self.config.worker.actor.use_cpu_offload,
            self.config.worker.actor.master_weight_type,
        )
        print(f"--> FSDP kwargs: {fsdp_kwargs}")
        self.transformer = FSDP(transformer, **fsdp_kwargs,)
        print("dist world_size:", dist.get_world_size(), "rank:", dist.get_rank())
        cnt = sum(1 for m in self.transformer.modules() if isinstance(m, FSDP))
        print("FSDP module count:", cnt)
        print_gpu_memory_usage("After FSDP module init")
        print(f"--> model loaded")

        if self.config.worker.actor.gradient_checkpointing:
            apply_fsdp_checkpointing(
                transformer, no_split_modules, self.config.worker.actor.selective_checkpointing
            )
        self.transformer.train()
        params_to_optimize = self.transformer.parameters()
        params_to_optimize = list(filter(lambda p: p.requires_grad, params_to_optimize))

        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=self.config.algorithm.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=self.config.algorithm.weight_decay,
            eps=1e-8,
        )
        init_steps = 0
        

        self.lr_scheduler = get_scheduler(
            self.config.algorithm.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=self.config.algorithm.lr_warmup_steps,
            num_training_steps=1000000,
            num_cycles=self.config.algorithm.lr_num_cycles,
            power=self.config.algorithm.lr_power,
            last_epoch=init_steps - 1,
        )
        self.vae, autocast_type, fps = load_vae(self.config.worker.actor.model.model_type, self.config.worker.actor.model.vae_model_path)
        
    def _build_model_optimizer_dance_dis(self):
        
        self.inferencer = None
        if self.role =="rollout_ref":

            if self.config.worker.reward.use_videoalign:
                from fastvideo.models.videoalign.inference import VideoVLMRewardInference
                load_from_pretrained = "/workspace/DanceGRPO/videoalign_ckpt"
                dtype = torch.bfloat16
                print("ready to load")
                self.inferencer = VideoVLMRewardInference(load_from_pretrained, device=self.device, dtype=dtype)
        print(f"--> loading model from {self.config.worker.actor.model.pretrained_model_name_or_path}")
        print(f"--> loading model from {self.config.worker.actor.model.model_type}")
        if self.role =="actor":
            if self.config.worker.actor.disco == True:
                mesh = DeviceMesh(device_type="cuda",
                    mesh=torch.arange(len(self.ranks)).view(-1) # 1D mesh
                    )                
                self.rollout= load_transformer(
                    self.config.worker.actor.model.model_type,
                    None,
                    self.config.worker.actor.model.pretrained_model_name_or_path,
                    torch.bfloat16 if self.config.worker.actor.master_weight_type == "fp32" else torch.bfloat16,
                )
                #self.rollout = self.rollout.to(self.device)
                self.rollout.eval()
                
                mp_policy_r = MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16,
                    output_dtype=torch.bfloat16,
                    cast_forward_inputs=False,
                )
               
                offload_policy_r = CPUOffloadPolicy(pin_memory=False)
                for layer in self.rollout.transformer_blocks:
                    fully_shard(
                        layer,
                        mesh=mesh,
                        reshard_after_forward=True,
                        mp_policy = mp_policy_r,
                        offload_policy=offload_policy_r
                    )      
                for layer in self.rollout.single_transformer_blocks:
                    fully_shard(
                        layer,
                        mesh=mesh,
                        reshard_after_forward=False,
                        mp_policy = mp_policy_r,
                        offload_policy = offload_policy_r
                    )      
                fully_shard(
                    self.rollout,
                    mesh=mesh,
                    reshard_after_forward=True,
                    mp_policy = mp_policy_r,
                    offload_policy = offload_policy_r
                )     
                for layer in self.rollout.transformer_blocks:
                    layer.reshard()    
                for layer in self.rollout.single_transformer_blocks:
                    layer.reshard()        
                self.rollout.reshard()
                torch.cuda.empty_cache()
                
                self.vae, autocast_type, fps = load_vae(self.config.worker.actor.model.model_type, self.config.worker.actor.model.vae_model_path)
                if self.config.worker.reward.use_videoalign:
                    from fastvideo.models.videoalign.inference import VideoVLMRewardInference
                    load_from_pretrained = "/workspace/DanceGRPO/videoalign_ckpt"
                    dtype = torch.bfloat16
                    self.inferencer = VideoVLMRewardInference(load_from_pretrained, device=self.device, dtype=dtype)
            self.transformer = load_transformer(
                self.config.worker.actor.model.model_type,
                None,
                self.config.worker.actor.model.pretrained_model_name_or_path,
                torch.float32 if self.config.worker.actor.master_weight_type == "fp32" else torch.bfloat16,
            )
            fsdp_kwargs, no_split_modules = get_dit_fsdp_kwargs(
                self.transformer,
                self.config.worker.actor.fsdp_sharding_strategy,
                False,
                self.config.worker.actor.use_cpu_offload,
                self.config.worker.actor.master_weight_type,
            )
            """
            weight_type = torch.float32 if self.config.worker.actor.master_weight_type == "fp32" else torch.bfloat16
            mp_policy_t = MixedPrecisionPolicy(
                param_dtype=weight_type,
                reduce_dtype=weight_type,
                output_dtype=weight_type,
                cast_forward_inputs=False,
            )        
            if self.config.worker.actor.use_cpu_offload:
                offload_policy_t = CPUOffloadPolicy(pin_memory=False)
            else: 
                offload_policy_t = OffloadPolicy()
            
            for layer in self.transformer.transformer_blocks:
                fully_shard(
                    layer,
                    mesh=mesh,
                    reshard_after_forward=True,
                    mp_policy = mp_policy_t,
                    offload_policy = offload_policy_t
                )      
            for layer in self.transformer.single_transformer_blocks:
                fully_shard(
                    layer,
                    mesh=mesh,
                    reshard_after_forward=True,
                    mp_policy = mp_policy_t,
                    offload_policy = offload_policy_t
                )        
            fully_shard(
                self.transformer,
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy = mp_policy_t,
                offload_policy = offload_policy_t
            )  
            """       
            self.transformer = FSDP(self.transformer, process_group = self.actor_pg, forward_prefetch = True, **fsdp_kwargs,)  
            FSDP.set_state_dict_type(
                self.transformer,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            )    
        if self.role =="rollout_ref":
            transformer = load_transformer(
                self.config.worker.actor.model.model_type,
                None,
                self.config.worker.actor.model.pretrained_model_name_or_path,
                torch.bfloat16,
            )
            self.rollout = transformer.to(self.device)

        if self.role =="actor":
            
            if self.config.worker.actor.gradient_checkpointing:
                apply_fsdp_checkpointing(
                    self.transformer, no_split_modules, 1.0
                )            
            self.transformer.train()
            params_to_optimize = self.transformer.parameters()
            params_to_optimize = list(filter(lambda p: p.requires_grad, params_to_optimize))

            self.optimizer = torch.optim.AdamW(
                params_to_optimize,
                lr=self.config.algorithm.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=self.config.algorithm.weight_decay,
                eps=1e-8,
            )
            init_steps = 0
            

            self.lr_scheduler = get_scheduler(
                self.config.algorithm.lr_scheduler,
                optimizer=self.optimizer,
                num_warmup_steps=self.config.algorithm.lr_warmup_steps,
                num_training_steps=1000000,
                num_cycles=self.config.algorithm.lr_num_cycles,
                power=self.config.algorithm.lr_power,
                last_epoch=init_steps - 1,
            )
        else:
            self.rollout.eval()
            self.vae, autocast_type, fps = load_vae(self.config.worker.actor.model.model_type, self.config.worker.actor.model.vae_model_path)
        




    def _build_reference_disco(self, model_config: ModelConfig, fsdp_config: FSDPConfig, optim_config: Optional[OptimConfig], role: Literal["actor", "critic", "ref"]):

        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
            if "wan" in model_config.model_path.lower():
                model = WanPipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).transformer
            else:
                model = StableDiffusion3Pipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).transformer
            if fsdp_config.enable_rank0_init:
                model.to("cpu")
        else:
            with no_init_weights(), init_empty_weights():
                if "wan" in model_config.model_path.lower():
                    model = WanPipeline.from_pretrained(
                        model_config.model_path,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                    ).transformer
                else:
                    model = StableDiffusion3Pipeline.from_pretrained(
                        model_config.model_path,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                    ).transformer
            if fsdp_config.enable_rank0_init:
                model.to("cpu")

        model = cast(PreTrainedModel, model)  # lint
        # model.tie_weights()  # avoid hanging
        model = model.to(torch_dtype)
        model.requires_grad_(False)
        dist.barrier(self.actor_pg)
        print_model_size(model)
        print_gpu_memory_usage("After huggingface model init")
        mixed_precision = MixedPrecision(
            param_dtype=PrecisionType.to_dtype(fsdp_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(fsdp_config.mp_reduce_dtype),
            buffer_dtype=PrecisionType.to_dtype(fsdp_config.mp_buffer_dtype),
        )
        

        import torch.nn as nn
        from typing import Iterable

        def iter_paths(module: nn.Module, prefix: str = ""):
            for name, child in module.named_children():
                path = f"{prefix}.{name}" if prefix else name
                yield path, child
                yield from iter_paths(child, path)

        def list_block_containers(model: nn.Module, target_cls_name: str = "WanTransformerBlock"):
            print(f"=== Searching containers for elements of type: {target_cls_name} ===")
            hits = []
            for path, child in iter_paths(model):
                # 仅关心能装“很多层”的容器类型
                if isinstance(child, (nn.ModuleList, nn.Sequential)):
                    if len(child) == 0:
                        continue
                    elem = child[0]
                    elem_cls = type(elem).__name__
                    # 统计容器里目标类的占比，越高越可能是你要找的层列表
                    ratio = sum(type(x).__name__ == target_cls_name for x in child) / len(child)
                    hits.append((ratio, path, len(child), elem_cls))
            # 排序并打印
            hits.sort(key=lambda x: (x[0], x[2]), reverse=True)
            if not hits:
                print("No ModuleList/Sequential containers found.")
                return []
            for ratio, path, length, elem_cls in hits[:20]:
                print(f"[{ratio:.2f}] {path}  len={length}  elem_cls={elem_cls}")
            return hits

        # 用法：

        #_ = list_block_containers(model, target_cls_name="WanTransformerBlock")



        auto_wrap_policy = get_fsdp_wrap_policy(model)
        #auto_wrap_policy = get_fsdp_wrap_policy_n(model, group_every_n=1, block_list_paths=["blocks"])
        self.print_rank0(f"FSDP wrap policy in diffusion: {auto_wrap_policy}.")

        if self.device_mesh.ndim == 2:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
            else:
                sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        else:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.FULL_SHARD
            else:
                sharding_strategy = ShardingStrategy.SHARD_GRAD_OP

        if fsdp_config.enable_cpu_offload:
            cpu_offload = CPUOffload(offload_params=True)
        else:
            cpu_offload = None

        if fsdp_config.enable_rank0_init:
            sync_module_states = True
            param_init_fn = get_init_fn(model, device="cuda") if self.rank != 0 else None
        else:
            sync_module_states = False
            param_init_fn = None
        print("device mesh in actor ref",self.device_mesh)
        
        fsdp_module = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            cpu_offload=cpu_offload,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            param_init_fn=param_init_fn,
            device_id=torch.cuda.current_device(),
            sync_module_states=sync_module_states,
            forward_prefetch=True,
            use_orig_params=fsdp_config.use_orig_params,
            process_group = self.actor_pg,
            backward_prefetch = None,
        )
        print_gpu_memory_usage("After FSDP module init")

        
        self.ref_fsdp_module = fsdp_module
        
        if  not isinstance(self.ref_fsdp_module, FSDP):
            print("no fsdp module in ref disco")
        if self._use_ref_param_offload:
            offload_fsdp_model(self.ref_fsdp_module)
            print_gpu_memory_usage(f"After offload {role} model during init")








    def _build_rollout(self) -> None:
        if self.diffusion:
            self._build_rollout_diffusion()
            return

        tp_size = self.config.worker.rollout.tensor_parallel_size
        dp_size = self.world_size // tp_size
        if self.world_size % tp_size != 0:
            raise ValueError(f"rollout world size {self.world_size} is not divisible by tp size {tp_size}.")

        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))
        self.config.worker.rollout.use_cached_embeds = len(self.config.worker.actor.cached_embeds_dir)
        self.rollout = vLLMRollout(
            model_path=self.config.worker.actor.model.model_path,
            config=self.config.worker.rollout,
            tokenizer=self.tokenizer,
            processor=self.processor,
            model_vision_encoder=self.model_vision_encoder,
        )
        self.rollout_sharding_manager = FSDPVLLMShardingManager(
            module=self.fsdp_module,
            inference_engine=self.rollout.inference_engine,
            device_mesh=rollout_device_mesh,
            use_param_offload=self._use_param_offload,
            vila_model="vila" in self.config.worker.actor.model.model_path.lower(),
        )
        print_gpu_memory_usage("After vllm init")

    def _build_rollout_diffusion(self) -> None:
        if "wan" in self.config.worker.actor.model.model_path.lower():
            self.rollout = WanRollout(
                model_path=self.config.worker.actor.model.model_path,
                config=self.config.worker.rollout,
            )
        elif "stable-diffusion" in self.config.worker.actor.model.model_path.lower():
            self.rollout = StableDiffusionRollout(
            model_path=self.config.worker.actor.model.model_path,
            config=self.config.worker.rollout,
        )
        else:
            raise ValueError(f"Model {self.config.worker.actor.model.model_path} is not supported.")
        print_gpu_memory_usage("After Rollout init")

    def _build_model_optimizer_rollout_diffusion(self, model_config: ModelConfig, fsdp_config: FSDPConfig, optim_config: Optional[OptimConfig], role: Literal["actor", "critic", "ref"]):

        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.float32 if role != "ref" else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
            if "wan" in model_config.model_path.lower():
                model = WanPipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).transformer
                print_gpu_memory_usage("After WAN model load")
                self.rollout = WanRollout(
                    model_path=self.config.worker.actor.model.model_path,
                    config=self.config.worker.rollout,
                    para_type=torch.bfloat16
                )
                print_gpu_memory_usage("After WAN rollout init")
                del self.rollout.pipeline.transformer
                torch.cuda.empty_cache()
                print_gpu_memory_usage("After WAN rollout diffusion empty cache")
            else:
                model = StableDiffusion3Pipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).transformer
            if fsdp_config.enable_rank0_init:
                model.to("cpu")
        else:
            with no_init_weights(), init_empty_weights():
                if "wan" in model_config.model_path.lower():
                    model = WanPipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    ).transformer
                    self.rollout = WanRollout(
                    model_path=self.config.worker.actor.model.model_path,
                    config=self.config.worker.rollout,
                    para_type = torch.bfloat16
                    )
                else:
                    model = StableDiffusion3Pipeline.from_pretrained(
                        model_config.model_path,
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                    ).transformer
            if fsdp_config.enable_rank0_init:
                model.to("cpu")

        model = cast(PreTrainedModel, model)  # lint
        # model.tie_weights()  # avoid hanging
        model = model.to(torch_dtype)

        
        dist.barrier(self.actor_pg)
        print_model_size(model)
        print_gpu_memory_usage("After huggingface model init")
        mixed_precision = MixedPrecision(
            param_dtype=PrecisionType.to_dtype(fsdp_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(fsdp_config.mp_reduce_dtype),
            buffer_dtype=PrecisionType.to_dtype(fsdp_config.mp_buffer_dtype),
        )
        

        import torch.nn as nn
        from typing import Iterable

        def iter_paths(module: nn.Module, prefix: str = ""):
            for name, child in module.named_children():
                path = f"{prefix}.{name}" if prefix else name
                yield path, child
                yield from iter_paths(child, path)

        def list_block_containers(model: nn.Module, target_cls_name: str = "WanTransformerBlock"):
            print(f"=== Searching containers for elements of type: {target_cls_name} ===")
            hits = []
            for path, child in iter_paths(model):
                # 仅关心能装“很多层”的容器类型
                if isinstance(child, (nn.ModuleList, nn.Sequential)):
                    if len(child) == 0:
                        continue
                    elem = child[0]
                    elem_cls = type(elem).__name__
                    # 统计容器里目标类的占比，越高越可能是你要找的层列表
                    ratio = sum(type(x).__name__ == target_cls_name for x in child) / len(child)
                    hits.append((ratio, path, len(child), elem_cls))
            # 排序并打印
            hits.sort(key=lambda x: (x[0], x[2]), reverse=True)
            if not hits:
                print("No ModuleList/Sequential containers found.")
                return []
            for ratio, path, length, elem_cls in hits[:20]:
                print(f"[{ratio:.2f}] {path}  len={length}  elem_cls={elem_cls}")
            return hits

        # 用法：
        """
        _ = list_block_containers(model, target_cls_name="WanTransformerBlock")
        """


        auto_wrap_policy = get_fsdp_wrap_policy(model)
        """
        auto_wrap_policy = get_fsdp_wrap_policy_n(model, group_every_n=1, block_list_paths=["blocks"])
        """
        self.print_rank0(f"FSDP wrap policy in diffusion: {auto_wrap_policy}.")

        if self.device_mesh.ndim == 2:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
            else:
                sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        else:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.FULL_SHARD
            else:
                sharding_strategy = ShardingStrategy.SHARD_GRAD_OP

        if fsdp_config.enable_cpu_offload:
            cpu_offload = CPUOffload(offload_params=True)
        else:
            cpu_offload = None

        if fsdp_config.enable_rank0_init:
            sync_module_states = True
            param_init_fn = get_init_fn(model, device="cuda") if self.rank != 0 else None
        else:
            sync_module_states = False
            param_init_fn = None
        
        fsdp_module = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            cpu_offload=cpu_offload,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            param_init_fn=param_init_fn,
            device_id=torch.cuda.current_device(),
            sync_module_states=sync_module_states,
            forward_prefetch=True,
            use_orig_params=fsdp_config.use_orig_params,
            device_mesh=self.device_mesh,
            backward_prefetch = None,
        )
        print_gpu_memory_usage("After FSDP module init")

        if role in ["actor", "critic"]:
            self.fsdp_module = fsdp_module
            if optim_config.strategy == "adamw":
                self.optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                    fused=True,
                )
            elif optim_config.strategy == "adamw_bf16":
                self.optimizer = AnyPrecisionAdamW(
                    filter(lambda p: p.requires_grad, self.fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                )
            else:
                raise NotImplementedError(f"Optimizer {optim_config.strategy} not supported.")

            if optim_config.lr_warmup_steps is not None:
                num_warmup_steps = optim_config.lr_warmup_steps
            else:
                num_warmup_steps = int(optim_config.lr_warmup_ratio * optim_config.training_steps)

            self.lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer, num_warmup_steps=num_warmup_steps
            )
            print_gpu_memory_usage("After optimizer init")
            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)
                print_gpu_memory_usage(f"After offload {role} optimizer during init")
        
        
        self.rollout.pipeline.transformer = fsdp_module
        self.fsdp_module = self.rollout.pipeline.transformer
        del model
        del fsdp_module
        torch.cuda.empty_cache()
        print_gpu_memory_usage("After rollout diffusion fsdp module init")

    


    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def offload_rollout_to_cpu(self):
        self._offload_to_cpu()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def rollout_to_gpu(self):
        self._offload_to_gpu()



    def _offload_to_cpu(self):
        
        self.rollout = self.rollout.to("cpu")
        torch.cuda.empty_cache()
        return True

    def _offload_to_gpu(self):
        print(f"bef to gpu allocated {torch.cuda.memory_allocated() / 1024**3} with rank is {self.global_rank}")
        print(f"bef to gpu reserved {torch.cuda.memory_reserved() / 1024**3} with rank is {self.global_rank}")
        self.rollout = self.rollout.to(self.device)
        self.rollout.eval()
        return True


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        if self._has_critic:
            self._build_model_optimizer(
                model_config=self.config.critic.model,
                fsdp_config=self.config.critic.fsdp,
                optim_config=self.config.critic.optim,
                ulysses_size=self.config.critic.ulysses_size,
                role="critic",
            )
        
        if self._has_actor:
            self._build_model_optimizer(
                model_config=self.config.worker.actor.model,
                fsdp_config=self.config.worker.actor.fsdp,
                optim_config=self.config.worker.actor.optim,
                ulysses_size=self.config.worker.actor.ulysses_size,
                role="actor",
            )
        
        if self._has_rollout:  # must after actor
            self._build_rollout()
        
        
        

        if self._has_ref:
            self._build_model_optimizer(
                model_config=self.config.worker.actor.model,
                fsdp_config=self.config.worker.ref.fsdp,
                optim_config=None,
                ulysses_size=self.config.worker.ref.ulysses_size,
                role="ref",
            )

        self.model_vision_encoder = None
        if self._has_actor:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import
            if self.config.vila_model:
                self.model_vision_encoder = AutoModel.from_pretrained(self.config.worker.actor.model.model_path,
                                                                      trust_remote_code=True,
                                                                      torch_dtype=torch.bfloat16,
                                                                      device_map="auto",
                                                                      llm_only_need_embed=True)
            self.actor = DataParallelPPOActor(
                config=self.config.worker.actor,
                actor_module=self.fsdp_module,
                actor_optimizer=self.optimizer,
                model_vision_encoder=self.model_vision_encoder,
            )
        
        if self._has_critic:
            from .critic.dp_critic import DataParallelPPOCritic  # lazy import

            self.critic = DataParallelPPOCritic(
                config=self.config,
                critic_module=self.fsdp_module,
                critic_optimizer=self.optimizer,
            )
    
        

        if self._has_ref:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import

            self.ref_policy = DataParallelPPOActor(
                config=self.config.worker.ref,
                actor_module=self.ref_fsdp_module,
                model_vision_encoder=self.model_vision_encoder,
            )

        if self._has_actor or self._has_critic:
            if not self.diffusion:
                self.flops_counter = FlopsCounter(self.model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.fsdp_module,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                processing_class=None if self.diffusion else self.processor or self.tokenizer,
            )
        """
        if self.colocated:
            self._build_model_optimizer_dance()
        else:
            self._build_model_optimizer_dance_dis()
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model_disco(self):
        
        from .actor.dp_actor import DataParallelPPOActor
        self._build_model_optimizer_rollout_diffusion(
            model_config=self.config.worker.actor.model,
            fsdp_config=self.config.worker.actor.fsdp,
            optim_config=self.config.worker.actor.optim,
            role="actor",
        )
        

        self._build_reference_disco(
                model_config=self.config.worker.actor.model,
                fsdp_config=self.config.worker.ref.fsdp,
                optim_config=None,
                role="ref",
            )

        

        self.model_vision_encoder = None
        
        

        self.ref_policy = DataParallelPPOActor(
            config=self.config.worker.ref,
            actor_module=self.ref_fsdp_module,
            model_vision_encoder=self.model_vision_encoder,
        )
        
        if self.config.vila_model:
            self.model_vision_encoder = AutoModel.from_pretrained(self.config.worker.actor.model.model_path,
                                                                    trust_remote_code=True,
                                                                    torch_dtype=torch.bfloat16,
                                                                    device_map="auto",
                                                                    llm_only_need_embed=True)
        self.actor = DataParallelPPOActor(
            config=self.config.worker.actor,
            actor_module=self.fsdp_module,
            actor_optimizer=self.optimizer,
            model_vision_encoder=self.model_vision_encoder,
        )

        
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.fsdp_module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=None if self.diffusion else self.processor or self.tokenizer,
        )


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, path: str, save_model_only: bool = False):
        assert self._has_actor or self._has_critic
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        self.checkpoint_manager.save_checkpoint(path, save_model_only, self.diffusion)
        dist.barrier(self.local_group)
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, path: str):
        assert self._has_actor or self._has_critic
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        self.checkpoint_manager.load_checkpoint(path)
        dist.barrier(self.local_group)
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:  # avoid OOM in resuming
            offload_fsdp_optimizer(self.optimizer)

    def _process_multi_modal_inputs(self, data: DataProto):
        if "multi_modal_data" not in data.non_tensor_batch:
            return

        if "uid" in self._cache and not np.all(data.non_tensor_batch["uid"] == self._cache["uid"]):
            self._cache.clear()

        if not self.config.vila_model:
            if "multi_modal_inputs" not in self._cache:
                min_pixels = data.meta_info["min_pixels"]
                max_pixels = data.meta_info["max_pixels"]
                batch_multi_modal_inputs = []
                num_repeat = 1
                for i, multi_modal_data in enumerate(data.non_tensor_batch["multi_modal_data"]):
                    if "images" in multi_modal_data:
                        images = []
                        for image in multi_modal_data["images"]:
                            images.append(process_image(image, min_pixels=min_pixels, max_pixels=max_pixels))

                        if len(images) != 0:
                            # it's necessary to add `dict` to properly convert batch features to dict
                            # otherwise the batch features will be converted to dict keys
                            # see https://github.com/hiyouga/EasyR1/pull/339
                            multi_modal_inputs = dict(self.processor.image_processor(images=images, videos=None, return_tensors="pt"))
                            multi_modal_inputs = {k: v.to(torch.cuda.current_device()) for k, v in multi_modal_inputs.items()}
                            batch_multi_modal_inputs.append(multi_modal_inputs)
                        else:
                            batch_multi_modal_inputs.append({})
                    elif "video" in multi_modal_data:
                        videos = multi_modal_data["video"]
                        if len(videos) != 0:
                            # it's necessary to add `dict` to properly convert batch features to dict
                            # otherwise the batch features will be converted to dict keys
                            # see https://github.com/hiyouga/EasyR1/pull/339
                            if "num_repeat" in data.meta_info:
                                num_repeat = data.meta_info["num_repeat"]

                            if i % num_repeat > 0:
                                continue
                            multi_modal_inputs = dict(self.processor.video_processor(images=None, videos=[video.to(torch.cuda.current_device()) for video in videos], return_tensors="pt"))
                            multi_modal_inputs = {k: v.to(torch.cuda.current_device()) for k, v in multi_modal_inputs.items()}
                            for k in multi_modal_inputs:
                                if "pixel_values" in k:
                                    multi_modal_inputs[k] = multi_modal_inputs[k].to(torch.bfloat16)
                            batch_multi_modal_inputs.extend([multi_modal_inputs] * num_repeat)
                        else:
                            batch_multi_modal_inputs.append({})

                self._cache["uid"] = data.non_tensor_batch["uid"]
                self._cache["multi_modal_inputs"] = np.array(batch_multi_modal_inputs, dtype=object)

            data.non_tensor_batch["multi_modal_inputs"] = self._cache["multi_modal_inputs"]
        del data.non_tensor_batch["multi_modal_data"]

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        def flux_step(
            model_output: torch.Tensor,
            latents: torch.Tensor,
            eta: float,
            sigmas: torch.Tensor,
            index: int,
            prev_sample: torch.Tensor,
            grpo: bool,
            sde_solver: bool,
        ):
            sigma = sigmas[index]
            dsigma = sigmas[index + 1] - sigma
            prev_sample_mean = latents + dsigma * model_output

            pred_original_sample = latents - sigma * model_output

            delta_t = sigma - sigmas[index + 1]
            std_dev_t = eta * math.sqrt(delta_t)

            if sde_solver:
                score_estimate = -(latents-pred_original_sample*(1 - sigma))/sigma**2
                log_term = -0.5 * eta**2 * score_estimate
                prev_sample_mean = prev_sample_mean + log_term * dsigma

            if grpo and prev_sample is None:
                prev_sample = prev_sample_mean + torch.randn_like(prev_sample_mean) * std_dev_t 
                

            if grpo:
                # log prob of prev_sample given prev_sample_mean and std_dev_t
                log_prob = ((
                    -((prev_sample.detach().to(torch.float32) - prev_sample_mean.to(torch.float32)) ** 2) / (2 * (std_dev_t**2))
                )
                - math.log(std_dev_t)- torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))

                # mean along all but batch dimension
                log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                return prev_sample, pred_original_sample, log_prob
            else:
                return prev_sample_mean,pred_original_sample

        def grpo_one_step(
                    config,
                    latents,
                    pre_latents,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    timesteps,
                    i,
                    sigma_schedule,
        ):
            B = encoder_hidden_states.shape[0]
            with torch.autocast("cuda", torch.bfloat16):
                self.transformer.train()

                
                model_pred= self.transformer(
                    hidden_states=latents,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timesteps,
                    guidance=torch.tensor(
                        [6018.0],
                        device=latents.device,
                        dtype=torch.bfloat16
                    ),
                    encoder_attention_mask=encoder_attention_mask,  # B, L
                    return_dict=False,
                )[0]

            z, pred_original, log_prob = flux_step(model_pred, latents.to(torch.float32), config.worker.rollout.eta, sigma_schedule, i, prev_sample=pre_latents.to(torch.float32), grpo=True, sde_solver=True)
            return log_prob
        with record_function("worker/update_actor"):
            self.optimizer.zero_grad()
            samples = {k: (data.batch[k].to(self.device) if torch.is_tensor(data.batch[k]) else data.batch[k]) for k in data.batch.keys()}
           

            # 2) meta
            sigma_schedule = torch.as_tensor(
                data.meta_info["sigma_schedule"],
                device=data.batch.device,   # 或者 device="cuda"
                dtype=torch.float32,        # 你需要什么 dtype 就设什么
            )

            # 3) non-tensor
            """
            caption = data.non_tensor_batch.get("caption", None)
            if caption is not None:
                caption = caption.tolist()
            """
            n = len(samples["vq_rewards"]) // (self.config.worker.rollout.num_generations)
            vq_advantages = torch.zeros_like(samples["vq_rewards"])
            mq_advantages = torch.zeros_like(samples["mq_rewards"])
            
            for i in range(n):
                start_idx = i * self.config.worker.rollout.num_generations
                end_idx = (i + 1) * self.config.worker.rollout.num_generations
                group_rewards = samples["vq_rewards"][start_idx:end_idx]
                group_mean = group_rewards.mean()
                group_std = group_rewards.std() + 1e-8
                vq_advantages[start_idx:end_idx] = (group_rewards - group_mean) / group_std
            
            samples["vq_advantages"] = vq_advantages
            print("vq advantages",samples["vq_advantages"])
            for i in range(n):
                start_idx = i * self.config.worker.rollout.num_generations
                end_idx = (i + 1) * self.config.worker.rollout.num_generations
                group_rewards = samples["mq_rewards"][start_idx:end_idx]
                group_mean = group_rewards.mean()
                group_std = group_rewards.std() + 1e-8
                mq_advantages[start_idx:end_idx] = (group_rewards - group_mean) / group_std
            
            samples["mq_advantages"] = mq_advantages
            print("mq advantages",samples["mq_advantages"])
            # best-of-n
            total_scores = self.config.worker.rollout.vq_coef * samples["vq_advantages"] + self.config.worker.rollout.mq_coef * samples["mq_advantages"]
            print("total scores", total_scores)
            sorted_indices = torch.argsort(total_scores)

            top_indices = sorted_indices[-self.config.worker.rollout.bestofn//2:]     
            bottom_indices = sorted_indices[:self.config.worker.rollout.bestofn//2]     
            selected_indices = torch.cat([top_indices, bottom_indices])
            shuffled_order = torch.randperm(len(selected_indices), device=selected_indices.device)
            selected_indices = selected_indices[shuffled_order]     


            if self.config.worker.rollout.num_generations != self.config.worker.rollout.bestofn:
                for key in samples:
                    samples[key] = samples[key][selected_indices]
                batch_size = len(selected_indices)
            
            perms = torch.stack(
                [
                    torch.randperm(len(samples["timesteps"][0]))
                    for _ in range(batch_size)
                ]
            ).to(self.device) 
            for key in ["timesteps", "latents", "next_latents", "log_probs"]:
                samples[key] = samples[key][
                    torch.arange(batch_size).to(self.device) [:, None],
                    perms,
                ]
            samples_batched = {
                k: v.unsqueeze(1)
                for k, v in samples.items()
            }
            # dict of lists -> list of dicts for easier iteration
            samples_batched_list = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            train_timesteps = int(len(samples["timesteps"][0])*self.config.worker.actor.timestep_fraction)
            for i,sample in list(enumerate(samples_batched_list)):
                for _ in range(train_timesteps):
                    clip_range = 1e-4
                    adv_clip_max = 5.0
                                     
                    new_log_probs = grpo_one_step(
                        self.config,
                        sample["latents"][:,_],
                        sample["next_latents"][:,_],
                        sample["encoder_hidden_states"],
                        sample["encoder_attention_mask"],
                        sample["timesteps"][:,_],
                        perms[i][_],
                        sigma_schedule,
                    )
                    
                    ratio = torch.exp(new_log_probs - sample["log_probs"][:,_])
                    vq_advantages = torch.clamp(
                        sample["vq_advantages"],
                        -adv_clip_max,
                        adv_clip_max,
                    )
                    vq_unclipped_loss = -vq_advantages * ratio
                    vq_clipped_loss = -vq_advantages * torch.clamp(
                        ratio,
                        1.0 - clip_range,
                        1.0 + clip_range,
                    )
                    vq_loss = torch.mean(torch.maximum(vq_unclipped_loss, vq_clipped_loss)) / (self.config.worker.actor.gradient_accumulation_steps * train_timesteps)
            

                    mq_advantages = torch.clamp(
                        sample["mq_advantages"],
                        -adv_clip_max,
                        adv_clip_max,
                    )
                    mq_unclipped_loss = -mq_advantages * ratio
                    mq_clipped_loss = -mq_advantages * torch.clamp(
                        ratio,
                        1.0 - clip_range,
                        1.0 + clip_range,
                    )
                    mq_loss = torch.mean(torch.maximum(mq_unclipped_loss, mq_clipped_loss)) / (self.config.worker.actor.gradient_accumulation_steps * train_timesteps)

                    final_loss = self.config.worker.rollout.vq_coef*vq_loss + self.config.worker.rollout.mq_coef*mq_loss
                    final_loss.backward()
                    avg_loss = final_loss.detach().clone()
                if (i+1)%self.config.worker.actor.gradient_accumulation_steps==0:
                    grad_norm = self.transformer.clip_grad_norm_(self.config.worker.actor.max_grad_norm)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()   
            loss_np = np.asarray([float(avg_loss.item())], dtype=np.float32)  # shape (1,)
            output = DataProto(non_tensor_batch={"actor_loss": loss_np})
            return output
            
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def update_actor_asyn(self, data: DataProto):
        def flux_step(
            model_output: torch.Tensor,
            latents: torch.Tensor,
            eta: float,
            sigmas: torch.Tensor,
            index: int,
            prev_sample: torch.Tensor,
            grpo: bool,
            sde_solver: bool,
        ):  
        
            sigma = sigmas[index]
            dsigma = sigmas[index + 1] - sigma
            prev_sample_mean = latents + dsigma * model_output

            pred_original_sample = latents - sigma * model_output

            delta_t = sigma - sigmas[index + 1]
            std_dev_t = eta * math.sqrt(delta_t)

            if sde_solver:
                score_estimate = -(latents-pred_original_sample*(1 - sigma))/sigma**2
                log_term = -0.5 * eta**2 * score_estimate
                prev_sample_mean = prev_sample_mean + log_term * dsigma

            if grpo and prev_sample is None:
                prev_sample = prev_sample_mean + torch.randn_like(prev_sample_mean) * std_dev_t 
                

            if grpo:
                # log prob of prev_sample given prev_sample_mean and std_dev_t
                log_prob = ((
                    -((prev_sample.detach().to(torch.float32) - prev_sample_mean.to(torch.float32)) ** 2) / (2 * (std_dev_t**2))
                )
                - math.log(std_dev_t)- torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))

                # mean along all but batch dimension
                log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                return prev_sample, pred_original_sample, log_prob
            else:
                return prev_sample_mean,pred_original_sample

        def grpo_one_step(
                    config,
                    latents,
                    pre_latents,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    timesteps,
                    i,
                    sigma_schedule,
        ):
            B = encoder_hidden_states.shape[0]
            with torch.autocast("cuda", torch.bfloat16):
                self.transformer.train()

                
                model_pred= self.transformer(
                    hidden_states=latents,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timesteps,
                    guidance=torch.tensor(
                        [6018.0],
                        device=latents.device,
                        dtype=torch.bfloat16
                    ),
                    encoder_attention_mask=encoder_attention_mask,  # B, L
                    return_dict=False,
                )[0]

            z, pred_original, log_prob = flux_step(model_pred, latents.to(torch.float32), config.worker.rollout.eta, sigma_schedule, i, prev_sample=pre_latents.to(torch.float32), grpo=True, sde_solver=True)
            return log_prob
        with record_function("worker/update_actor"):
            time_start = time.time()
            """
            if self.config.worker.rollout.offloading and self.config.worker.actor.disco:
                dev_rollout = module_device(self.rollout)
                if dev_rollout.type == "cuda":
                    self.rollout = self.rollout.to("cpu")
                
                dev_vae = module_device(self.vae)
                if dev_vae.type =="cuda":
                    self.vae = self.vae.to("cpu")
            """

            print("updatingggggggg")
            self.optimizer.zero_grad()
            samples = {k: (data.batch[k].to(self.device) if torch.is_tensor(data.batch[k]) else data.batch[k]) for k in data.batch.keys()}
            step_weight = data.meta_info["step_weight"]

            # 2) meta
            sigma_schedule = torch.as_tensor(
                data.meta_info["sigma_schedule"],
                device=data.batch.device,   # 或者 device="cuda"
                dtype=torch.float32,        # 你需要什么 dtype 就设什么
            )

            # 3) non-tensor
            """
            caption = data.non_tensor_batch.get("caption", None)
            if caption is not None:
                caption = caption.tolist()
            """
            batch_size = len(samples["vq_rewards"])
            if self.local_rank==0:
                print(f"batch size: {batch_size}")
            perms = torch.stack(
                [
                    torch.randperm(len(samples["timesteps"][0]))
                    for _ in range(batch_size)
                ]
            ).to(self.device) 
            for key in ["timesteps", "latents", "next_latents", "log_probs"]:
                samples[key] = samples[key][
                    torch.arange(batch_size).to(self.device) [:, None],
                    perms,
                ]
            samples_batched = {
                k: v.unsqueeze(1)
                for k, v in samples.items()
            }
            # dict of lists -> list of dicts for easier iteration
            samples_batched_list = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            train_timesteps = int(len(samples["timesteps"][0])*self.config.worker.actor.timestep_fraction)
            print(f"preprocess time: {time.time()-time_start}")
            for i,sample in list(enumerate(samples_batched_list)):
                if self.local_rank==0:
                    print(f"starting sample {i} with step weight {step_weight}")
                    step_start_time = time.time()
                for _ in range(train_timesteps):
                    clip_range = 1e-4
                    adv_clip_max = 5.0
                                     
                    new_log_probs = grpo_one_step(
                        self.config,
                        sample["latents"][:,_],
                        sample["next_latents"][:,_],
                        sample["encoder_hidden_states"],
                        sample["encoder_attention_mask"],
                        sample["timesteps"][:,_],
                        perms[i][_],
                        sigma_schedule,
                    )
                    
                    ratio = torch.exp(new_log_probs - sample["log_probs"][:,_])
                    vq_advantages = torch.clamp(
                        sample["vq_advantages"],
                        -adv_clip_max,
                        adv_clip_max,
                    )
                    vq_unclipped_loss = -vq_advantages * ratio
                    vq_clipped_loss = -vq_advantages * torch.clamp(
                        ratio,
                        1.0 - clip_range,
                        1.0 + clip_range,
                    )
                    vq_loss = torch.mean(torch.maximum(vq_unclipped_loss, vq_clipped_loss)) / (self.config.worker.actor.gradient_accumulation_steps * train_timesteps)
            

                    mq_advantages = torch.clamp(
                        sample["mq_advantages"],
                        -adv_clip_max,
                        adv_clip_max,
                    )
                    mq_unclipped_loss = -mq_advantages * ratio
                    mq_clipped_loss = -mq_advantages * torch.clamp(
                        ratio,
                        1.0 - clip_range,
                        1.0 + clip_range,
                    )
                    mq_loss = torch.mean(torch.maximum(mq_unclipped_loss, mq_clipped_loss)) / (self.config.worker.actor.gradient_accumulation_steps * train_timesteps)

                    final_loss = self.config.worker.rollout.vq_coef*vq_loss + self.config.worker.rollout.mq_coef*mq_loss

                    final_loss.backward()
                    avg_loss = final_loss.detach().clone()
                if step_weight:
                    start_time = time.time()
                    grad_norm = self.transformer.clip_grad_norm_(self.config.worker.actor.max_grad_norm)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()   
                    print(f"step weight grad step time: {time.time()-start_time}")
                if self.local_rank==0:
                    print(f"finished sample {i} time {time.time()-step_start_time}")
            loss_np = np.asarray([float(avg_loss.item())], dtype=np.float32)  # shape (1,)
            output = DataProto(non_tensor_batch={"actor_loss": loss_np})
            output = output.to("cpu")
            torch.cuda.empty_cache()
            return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_rollout_engine(self):
        self.rollout_sharding_manager.load_vllm_and_sync_weights()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def release_rollout_engine(self):
        self.rollout_sharding_manager.offload_vllm()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        def sd3_time_shift(shift, t):
            return (shift * t) / (1 + (shift - 1) * t)
        def assert_eq(x, y, msg=None):
            assert x == y, f"{msg or 'Assertion failed'}: {x} != {y}"

        def flux_step(
            model_output: torch.Tensor,
            latents: torch.Tensor,
            eta: float,
            sigmas: torch.Tensor,
            index: int,
            prev_sample: torch.Tensor,
            grpo: bool,
            sde_solver: bool,
        ):
            sigma = sigmas[index]
            dsigma = sigmas[index + 1] - sigma
            prev_sample_mean = latents + dsigma * model_output

            pred_original_sample = latents - sigma * model_output

            delta_t = sigma - sigmas[index + 1]
            std_dev_t = eta * math.sqrt(delta_t)

            if sde_solver:
                score_estimate = -(latents-pred_original_sample*(1 - sigma))/sigma**2
                log_term = -0.5 * eta**2 * score_estimate
                prev_sample_mean = prev_sample_mean + log_term * dsigma

            if grpo and prev_sample is None:
                prev_sample = prev_sample_mean + torch.randn_like(prev_sample_mean) * std_dev_t 
                

            if grpo:
                # log prob of prev_sample given prev_sample_mean and std_dev_t
                log_prob = ((
                    -((prev_sample.detach().to(torch.float32) - prev_sample_mean.to(torch.float32)) ** 2) / (2 * (std_dev_t**2))
                )
                - math.log(std_dev_t)- torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))

                # mean along all but batch dimension
                log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                return prev_sample, pred_original_sample, log_prob
            else:
                return prev_sample_mean,pred_original_sample

        
        with record_function("worker/generate_sequences"):
            if self.diffusion:
                
                encoder_hidden_states = prompts.batch["encoder_hidden_states"].to(self.device)
                encoder_attention_mask = prompts.batch["encoder_attention_mask"].to(self.device)
                caption = prompts.meta_info["caption"]
                if self.config.worker.rollout.use_group:
                    def repeat_tensor(tensor):
                        if tensor is None:
                            return None
                        return torch.repeat_interleave(tensor, self.config.worker.rollout.num_generations, dim=0)

                    encoder_hidden_states = repeat_tensor(encoder_hidden_states)
                    encoder_attention_mask = repeat_tensor(encoder_attention_mask)

                    if isinstance(caption, str):
                        caption = [caption] * self.config.worker.rollout.num_generations
                    elif isinstance(caption, (list, tuple)):  # <- 关键：接收 tuple
                        caption = list(caption)               # <- 统一成 list
                        caption = [item for item in caption for _ in range(self.config.worker.rollout.num_generations)]
                    else:
                        raise ValueError(f"Unsupported caption type: {type(caption)}")

                w, h, t = self.config.worker.rollout.width, self.config.worker.rollout.height, self.config.worker.rollout.num_frames
                sample_steps = self.config.worker.rollout.sampling_steps
                sigma_schedule = torch.linspace(1, 0, sample_steps + 1)
                
                sigma_schedule = sd3_time_shift(self.config.worker.rollout.shift, sigma_schedule)

                assert_eq(
                    len(sigma_schedule),
                    sample_steps + 1,
                    "sigma_schedule must have length sample_steps + 1",
                )

                B = encoder_hidden_states.shape[0]
                SPATIAL_DOWNSAMPLE = 8
                TEMPORAL_DOWNSAMPLE = 4
                IN_CHANNELS = 16
                latent_t = ((t - 1) // TEMPORAL_DOWNSAMPLE) + 1
                latent_w, latent_h = w // SPATIAL_DOWNSAMPLE, h // SPATIAL_DOWNSAMPLE

                batch_size = 1  
                batch_indices = torch.chunk(torch.arange(B), B // batch_size)

                all_latents = []
                all_log_probs = []
                all_vq_rewards = []  
                all_mq_rewards = []
                if self.config.worker.rollout.use_same_noise:
                    input_latents = torch.randn(
                            (1, IN_CHANNELS, latent_t, latent_h, latent_w),  #（c,t,h,w)
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                for index, batch_idx in enumerate(batch_indices):
                    batch_encoder_hidden_states = encoder_hidden_states[batch_idx]
                    batch_encoder_attention_mask = encoder_attention_mask[batch_idx]
                    batch_caption = [caption[i] for i in batch_idx]
                    if not self.config.worker.rollout.use_same_noise:
                        generator = torch.Generator(device=self.device)
                        generator.manual_seed(42)
                        input_latents = torch.randn(
                            (len(batch_idx), IN_CHANNELS, latent_t, latent_h, latent_w),  #（c,t,h,w)
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                    grpo_sample=True
                    progress_bar = tqdm(range(0, sample_steps), desc="Sampling Progress")
                    with torch.no_grad():
                        if grpo_sample:
                            z = input_latents.clone()
                            all_latents_ = [z]
                            all_log_probs_ = []
                            for i in progress_bar:  # Add progress bar
                                B = batch_encoder_hidden_states.shape[0]
                                sigma = sigma_schedule[i]
                                timestep_value = int(sigma * 1000)
                                timesteps = torch.full([batch_encoder_hidden_states.shape[0]], timestep_value, device=z.device, dtype=torch.long)
                                if self.colocated:
                                    self.transformer.eval()
                                else:
                                    self.rollout.eval()
                                with torch.autocast("cuda", torch.bfloat16):

                                    if self.colocated:
                                        model_pred= self.transformer(
                                            hidden_states=z,
                                            encoder_hidden_states=batch_encoder_hidden_states,
                                            timestep=timesteps,
                                            guidance=torch.tensor(
                                                [6018.0],
                                                device=z.device,
                                                dtype=torch.bfloat16
                                            ),
                                            encoder_attention_mask=batch_encoder_attention_mask,  # B, L
                                            return_dict=False,
                                        )[0]
                                    else:
                                        model_pred= self.rollout(
                                            hidden_states=z,
                                            encoder_hidden_states=batch_encoder_hidden_states,
                                            timestep=timesteps,
                                            guidance=torch.tensor(
                                                [6018.0],
                                                device=z.device,
                                                dtype=torch.bfloat16
                                            ),
                                            encoder_attention_mask=batch_encoder_attention_mask,  # B, L
                                            return_dict=False,
                                        )[0]
                                z, pred_original, log_prob = flux_step(model_pred, z.to(torch.float32), self.config.worker.rollout.eta, sigmas=sigma_schedule, index=i, prev_sample=None, grpo=True, sde_solver=True)
                                z = z.to(torch.bfloat16)
                                all_latents_.append(z)
                                all_log_probs_.append(log_prob)
                            latents = pred_original.to(torch.float32)/0.476986
                            batch_latents = torch.stack(all_latents_, dim=1)  # (batch_size, num_steps + 1, 4, 64, 64)
                            batch_log_probs = torch.stack(all_log_probs_, dim=1)  # (batch_size, num_steps, 1)
                    
                    # 累积所有批次的latents和log_probs
                    all_latents.append(batch_latents)
                    all_log_probs.append(batch_log_probs)
                    self.vae.enable_tiling()
                    
                    video_processor = VideoProcessor(
                        vae_scale_factor=8)
                    
                    with torch.inference_mode():
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            video = self.vae.decode(latents, return_dict=False)[0]
                            videos = video_processor.postprocess_video(video)
                    rank = int(os.environ["RANK"])
                    from diffusers.utils import export_to_video
                    
                    export_to_video(videos[0], f"./videos/hunyuan_{rank}_{index}.mp4", fps=self.config.worker.rollout.fps)
                    if self.config.worker.reward.use_videoalign:
                        try:
                            with torch.no_grad():
                                absolute_path = os.path.abspath(f"./videos/hunyuan_{rank}_{index}.mp4")
                                #print("starting video align")
                                reward = self.inferencer.reward(
                                    [absolute_path],
                                    [batch_caption[0]],
                                    use_norm=True,
                                )
                                vq_reward = torch.tensor(reward[0]['VQ']).to(self.device)
                                all_vq_rewards.append(vq_reward.unsqueeze(0))
                                mq_reward = torch.tensor(reward[0]['MQ']).to(self.device)
                                all_mq_rewards.append(mq_reward.unsqueeze(0))
                        except Exception as e:
                            vq_reward = torch.tensor(-1.0).to(self.device)
                            all_vq_rewards.append(vq_reward.unsqueeze(0))
                            mq_reward = torch.tensor(-1.0).to(self.device)
                            all_mq_rewards.append(mq_reward.unsqueeze(0))
               
                all_latents = torch.cat(all_latents, dim=0)
                all_log_probs = torch.cat(all_log_probs, dim=0)
                all_vq_rewards = torch.cat(all_vq_rewards, dim=0)
                all_mq_rewards = torch.cat(all_mq_rewards, dim=0)

                batch_size = all_latents.shape[0]
                timestep_value = [int(sigma * 1000) for sigma in sigma_schedule][:self.config.worker.rollout.sampling_steps]
                timestep_values = [timestep_value[:] for _ in range(batch_size)]
                device = all_latents.device
                timesteps =  torch.tensor(timestep_values, device=all_latents.device, dtype=torch.long)
                
                samples = {
                    "timesteps": timesteps.detach().clone()[:, :-1],
                    "latents": all_latents[
                        :, :-1
                    ][:, :-1],  # each entry is the latent before timestep t
                    "next_latents": all_latents[
                        :, 1:
                    ][:, :-1],  # each entry is the latent after timestep t
                    "log_probs": all_log_probs[:, :-1],
                    "vq_rewards": all_vq_rewards.to(torch.float32),
                    "mq_rewards": all_mq_rewards.to(torch.float32),
                    "encoder_hidden_states": encoder_hidden_states,
                    "encoder_attention_mask": encoder_attention_mask,
                }
                print("the  vq rewards is:",samples["vq_rewards"])
                print("the mq rewards is:",samples["mq_rewards"])
                return DataProto.from_dict(
                    tensors=samples,  # 这里 samples 里别混入非 tensor
                    #non_tensors={"caption": np.array(batch_caption, dtype=object)},
                    meta_info={
                        "sigma_schedule": sigma_schedule.detach().cpu().numpy(),
                    },
                )
                

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def generate_sequences_asyn(self, prompts: DataProto):
        with record_function("worker/generate_sequences_asyn"):
             
            if self.diffusion:
                use_kl_loss = True
                start_time = time.time()
                output = self.rollout.generate_sequences(prompts=prompts)
                import numpy as np, uuid
                host_len = len(output.batch)          # 或 getattr(output, "batch_size", len(output.batch))
                uid = np.array([str(uuid.uuid4()) for _ in range(host_len)], dtype=object)
                if getattr(output, "non_tensor_batch", None) is None:
                    output.non_tensor_batch = {}
                output.non_tensor_batch["uid"] = uid
                reward_tensor, reward_metrics = self.reward_fn_diffusion.compute_reward(output)
                output.batch["token_level_scores"] = reward_tensor
                output.batch["token_level_rewards"] = reward_tensor
                if not use_kl_loss:
                    output.batch["token_level_rewards"] = reward_tensor
                if output.batch["videos"] is not None:
                    del output.batch["videos"]
                    print("delete videos in output batch to save memory")
                end_time = time.time()
                print(f"Diffusion generate_sequences time: {end_time - start_time} seconds")
            else:
                meta_info = {
                    "eos_token_id": self.generation_config.eos_token_id
                    if self.generation_config is not None
                    else self.tokenizer.eos_token_id,
                    "pad_token_id": self.generation_config.pad_token_id
                    if self.generation_config is not None
                    else self.tokenizer.pad_token_id,
                }
                prompts.meta_info.update(meta_info)

                prompts = self.rollout_sharding_manager.preprocess_data(prompts)
                output = self.rollout.generate_sequences(prompts=prompts)
                output = self.rollout_sharding_manager.postprocess_data(output)

        return output.to("cpu")



    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def generate_sequences_asyn_dance(self, prompts: DataProto):
        def sd3_time_shift(shift, t):
            return (shift * t) / (1 + (shift - 1) * t)
        def assert_eq(x, y, msg=None):
            assert x == y, f"{msg or 'Assertion failed'}: {x} != {y}"

        def flux_step(
            model_output: torch.Tensor,
            latents: torch.Tensor,
            eta: float,
            sigmas: torch.Tensor,
            index: int,
            prev_sample: torch.Tensor,
            grpo: bool,
            sde_solver: bool,
        ):
            sigma = sigmas[index]
            dsigma = sigmas[index + 1] - sigma
            prev_sample_mean = latents + dsigma * model_output

            pred_original_sample = latents - sigma * model_output

            delta_t = sigma - sigmas[index + 1]
            std_dev_t = eta * math.sqrt(delta_t)

            if sde_solver:
                score_estimate = -(latents-pred_original_sample*(1 - sigma))/sigma**2
                log_term = -0.5 * eta**2 * score_estimate
                prev_sample_mean = prev_sample_mean + log_term * dsigma

            if grpo and prev_sample is None:
                prev_sample = prev_sample_mean + torch.randn_like(prev_sample_mean) * std_dev_t 
                

            if grpo:
                # log prob of prev_sample given prev_sample_mean and std_dev_t
                log_prob = ((
                    -((prev_sample.detach().to(torch.float32) - prev_sample_mean.to(torch.float32)) ** 2) / (2 * (std_dev_t**2))
                )
                - math.log(std_dev_t)- torch.log(torch.sqrt(2 * torch.as_tensor(math.pi))))

                # mean along all but batch dimension
                log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
                return prev_sample, pred_original_sample, log_prob
            else:
                return prev_sample_mean,pred_original_sample

        
        with record_function("worker/generate_sequences"):
            if self.diffusion:
                print(f"before to gpu allocated {torch.cuda.memory_allocated() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank}")
                print(f"before to gpu reserved {torch.cuda.memory_reserved() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank}")
                """
                if self.config.worker.rollout.offloading and self.config.worker.actor.disco:
                    dev_rollout = module_device(self.rollout)
                    if dev_rollout.type == "cpu":
                        self.rollout = self.rollout.to(self.device)

                
                    dev_vae = module_device(self.vae)
                    if dev_vae.type =="cpu":
                        self.vae = self.vae.to(self.device)
                    
                """
                
                print(f"after to gpu allocated {torch.cuda.memory_allocated() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank}")
                print(f"after to gpu reserved {torch.cuda.memory_reserved() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank}")
                encoder_hidden_states = prompts.batch["encoder_hidden_states"].to(self.device)
                encoder_attention_mask = prompts.batch["encoder_attention_mask"].to(self.device)
                caption = prompts.non_tensor_batch["caption"]
                if prompts.meta_info["use_seed"]:
                    gen_seed = False
                    seed = prompts.batch["seed"]
                else:
                    gen_seed = True

                
                if self.config.worker.rollout.use_group and gen_seed:
                    def repeat_tensor(tensor):
                        if tensor is None:
                            return None
                        return torch.repeat_interleave(tensor, self.config.worker.rollout.num_generations, dim=0)

                    encoder_hidden_states = repeat_tensor(encoder_hidden_states)
                    encoder_attention_mask = repeat_tensor(encoder_attention_mask)

                    if isinstance(caption, str):
                        caption = [caption] * self.config.worker.rollout.num_generations
                    elif isinstance(caption, (list, tuple)):  # <- 关键：接收 tuple
                        caption = list(caption)               # <- 统一成 list
                        caption = [item for item in caption for _ in range(self.config.worker.rollout.num_generations)]
                    else:
                        raise ValueError(f"Unsupported caption type: {type(caption)}")

                w, h, t = self.config.worker.rollout.width, self.config.worker.rollout.height, self.config.worker.rollout.num_frames
                sample_steps = self.config.worker.rollout.sampling_steps
                sigma_schedule = torch.linspace(1, 0, sample_steps + 1)
                
                sigma_schedule = sd3_time_shift(self.config.worker.rollout.shift, sigma_schedule)

                assert_eq(
                    len(sigma_schedule),
                    sample_steps + 1,
                    "sigma_schedule must have length sample_steps + 1",
                )

                B = encoder_hidden_states.shape[0]
                SPATIAL_DOWNSAMPLE = 8
                TEMPORAL_DOWNSAMPLE = 4
                IN_CHANNELS = 16
                latent_t = ((t - 1) // TEMPORAL_DOWNSAMPLE) + 1
                latent_w, latent_h = w // SPATIAL_DOWNSAMPLE, h // SPATIAL_DOWNSAMPLE

                batch_size = 1  
                batch_indices = torch.chunk(torch.arange(B), B // batch_size)

                all_latents = []
                all_log_probs = []
                all_vq_rewards = []  
                all_mq_rewards = []
                if self.config.worker.rollout.use_same_noise:
                    input_latents = torch.randn(
                            (1, IN_CHANNELS, latent_t, latent_h, latent_w),  #（c,t,h,w)
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                for index, batch_idx in enumerate(batch_indices):
                    batch_encoder_hidden_states = encoder_hidden_states[batch_idx]
                    batch_encoder_attention_mask = encoder_attention_mask[batch_idx]
                    batch_caption = [caption[i] for i in batch_idx]
                    if not gen_seed:
                        batch_seed = seed[batch_idx]
                    if not self.config.worker.rollout.use_same_noise:
                        generator = torch.Generator(device=self.device)
                        if gen_seed:
                            generator.manual_seed(42+index)
                        else:
                            generator.manual_seed(batch_seed[0].item())
                        input_latents = torch.randn(
                            (len(batch_idx), IN_CHANNELS, latent_t, latent_h, latent_w),  #（c,t,h,w)
                            device=self.device,
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                    grpo_sample=True
                    progress_bar = tqdm(range(0, sample_steps), desc="Sampling Progress")
                    with torch.no_grad():
                        if grpo_sample:
                            z = input_latents.clone()
                            all_latents_ = [z]
                            all_log_probs_ = []
                            for i in progress_bar:  # Add progress bar
                                B = batch_encoder_hidden_states.shape[0]
                                sigma = sigma_schedule[i]
                                timestep_value = int(sigma * 1000)
                                timesteps = torch.full([batch_encoder_hidden_states.shape[0]], timestep_value, device=z.device, dtype=torch.long)
                                self.rollout.eval()
                                with torch.autocast("cuda", torch.bfloat16):

                                    print("the shape of z is:",z.shape)
                                    print("the shape of batch_encoder_hidden_states is:",batch_encoder_hidden_states.shape) 
                                    print(f"before pred allocated {torch.cuda.memory_allocated() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank} ")
                                    print(f"before pre reserved {torch.cuda.memory_reserved() / 1024**3} with step {prompts.meta_info['global_step']} role is {prompts.meta_info['role']} round is {prompts.meta_info['round']} rank is {self.local_rank} ")
                                    model_pred= self.rollout(
                                        hidden_states=z,
                                        encoder_hidden_states=batch_encoder_hidden_states,
                                        timestep=timesteps,
                                        guidance=torch.tensor(
                                            [6018.0],
                                            device=z.device,
                                            dtype=torch.bfloat16
                                        ),
                                        encoder_attention_mask=batch_encoder_attention_mask,  # B, L
                                        return_dict=False,
                                    )[0]
                                z, pred_original, log_prob = flux_step(model_pred, z.to(torch.float32), self.config.worker.rollout.eta, sigmas=sigma_schedule, index=i, prev_sample=None, grpo=True, sde_solver=True)
                                z.to(torch.bfloat16)
                                all_latents_.append(z)
                                all_log_probs_.append(log_prob)
                            latents = pred_original.to(torch.float32)/0.476986
                            batch_latents = torch.stack(all_latents_, dim=1)  # (batch_size, num_steps + 1, 4, 64, 64)
                            batch_log_probs = torch.stack(all_log_probs_, dim=1)  # (batch_size, num_steps, 1)
                    
                    # 累积所有批次的latents和log_probs
                    all_latents.append(batch_latents)
                    all_log_probs.append(batch_log_probs)
                    self.vae.enable_tiling()
                    
                    video_processor = VideoProcessor(
                        vae_scale_factor=8)
                    
                    with torch.inference_mode():
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            video = self.vae.decode(latents, return_dict=False)[0]
                            videos = video_processor.postprocess_video(video)
                    rank = int(os.environ["RANK"])
                    from diffusers.utils import export_to_video
                    
                    export_to_video(videos[0], f"./videos/hunyuan_{rank}_{index}.mp4", fps=self.config.worker.rollout.fps)
                    if self.config.worker.reward.use_videoalign:
                        try:
                            with torch.no_grad():
                                absolute_path = os.path.abspath(f"./videos/hunyuan_{rank}_{index}.mp4")
                                #print("starting video align")
                                reward = self.inferencer.reward(
                                    [absolute_path],
                                    [batch_caption[0]],
                                    use_norm=True,
                                )
                                vq_reward = torch.tensor(reward[0]['VQ']).to(self.device)
                                all_vq_rewards.append(vq_reward.unsqueeze(0))
                                mq_reward = torch.tensor(reward[0]['MQ']).to(self.device)
                                all_mq_rewards.append(mq_reward.unsqueeze(0))
                        except Exception as e:
                            vq_reward = torch.tensor(-1.0).to(self.device)
                            all_vq_rewards.append(vq_reward.unsqueeze(0))
                            mq_reward = torch.tensor(-1.0).to(self.device)
                            all_mq_rewards.append(mq_reward.unsqueeze(0))
               
                all_latents = torch.cat(all_latents, dim=0)
                all_log_probs = torch.cat(all_log_probs, dim=0)
                all_vq_rewards = torch.cat(all_vq_rewards, dim=0)
                all_mq_rewards = torch.cat(all_mq_rewards, dim=0)

                batch_size = all_latents.shape[0]
                timestep_value = [int(sigma * 1000) for sigma in sigma_schedule][:self.config.worker.rollout.sampling_steps]
                timestep_values = [timestep_value[:] for _ in range(batch_size)]
                device = all_latents.device
                timesteps =  torch.tensor(timestep_values, device=all_latents.device, dtype=torch.long)
                
                samples = {
                    "timesteps": timesteps.detach().clone()[:, :-1],
                    "latents": all_latents[
                        :, :-1
                    ][:, :-1],  # each entry is the latent before timestep t
                    "next_latents": all_latents[
                        :, 1:
                    ][:, :-1],  # each entry is the latent after timestep t
                    "log_probs": all_log_probs[:, :-1],
                    "vq_rewards": all_vq_rewards.to(torch.float32),
                    "mq_rewards": all_mq_rewards.to(torch.float32),
                    "encoder_hidden_states": encoder_hidden_states,
                    "encoder_attention_mask": encoder_attention_mask,
                }
                if self.role =="actor":
                    for layer in self.rollout.transformer_blocks:
                        layer.reshard()    
                    for layer in self.rollout.single_transformer_blocks:
                        layer.reshard()        
                    self.rollout.reshard()
                """
                for k in ["latents", "next_latents", "log_probs", "encoder_hidden_states", "encoder_attention_mask"]:
                    samples[k] = to_cpu(samples[k], None if k in ["latents","next_latents","log_probs","encoder_hidden_states"] else None)
                """
                output = DataProto.from_dict(
                    tensors=samples,  # 这里 samples 里别混入非 tensor
                    #non_tensors={"caption": np.array(batch_caption, dtype=object)},
                    meta_info={
                        "sigma_schedule": sigma_schedule.detach().cpu().numpy(),
                    },
                    )
                output = output.to("cpu")
                torch.cuda.empty_cache()
                return output
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_probs(self, data: DataProto):
        with record_function("worker/compute_log_probs"):
            assert self._has_actor

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_param_offload:
                load_fsdp_model(self.fsdp_module)

            # we should always recompute old_log_probs when it is HybridEngine
            data.meta_info["temperature"] = self.config.worker.rollout.temperature
            # perform recompute log_prob
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data)
                if self.diffusion:
                    log_probs, prev_sample_mean = self.actor.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"old_log_probs": log_probs, "old_prev_sample_mean": prev_sample_mean})
                else:
                    output = self.actor.compute_log_prob(data=data)
                    output = DataProto.from_dict(
                        tensors={"old_log_probs": output}, meta_info={"temperature": self.config.worker.rollout.temperature}
                    )
                output = self.ulysses_sharding_manager.postprocess_data(output)

            # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
            # unshard the root FSDP module
            if self.world_size > 1:
                self.fsdp_module._handle.reshard(True)

            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)

        return output.to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_probs(self, data: DataProto):
        with record_function("worker/compute_ref_log_probs"):
            

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_ref_param_offload:
                load_fsdp_model(self.ref_fsdp_module)

            data.meta_info["temperature"] = self.config.worker.rollout.temperature
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data)
                if self.diffusion:
                    
                    log_probs, prev_sample_mean = self.ref_policy.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"ref_log_probs": log_probs, "ref_prev_sample_mean": prev_sample_mean})
                else:
                    output = self.ref_policy.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"ref_log_probs": output})
                output = self.ulysses_sharding_manager.postprocess_data(output)

            # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
            # unshard the root FSDP module
            if self.world_size > 1:
                self.ref_fsdp_module._handle.reshard(True)

            if self._use_ref_param_offload:
                offload_fsdp_model(self.ref_fsdp_module)
        
        return output.to("cpu")
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def compute_ref_log_probs_asyn(self, data):
        start_time = time.time()
        """
        if hasattr(data, 'get'):
            data = data.get()
        """
        with record_function("worker/compute_ref_log_probs"):
            
            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            
            if self._use_ref_param_offload:
                load_fsdp_model(self.ref_fsdp_module)
            
            data.meta_info["temperature"] = self.config.worker.rollout.temperature
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data)
                
                if self.diffusion:
                    
                        
                    log_probs, prev_sample_mean = self.ref_policy.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"ref_log_probs": log_probs, "ref_prev_sample_mean": prev_sample_mean})
                else:
                    output = self.ref_policy.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"ref_log_probs": output})
                output = self.ulysses_sharding_manager.postprocess_data(output)

            # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
            # unshard the root FSDP module
            if self.world_size > 1:
                self.ref_fsdp_module._handle.reshard(True)

            if self._use_ref_param_offload:
                offload_fsdp_model(self.ref_fsdp_module)
        
        if isinstance(output, list):
            output = DataProto.concat(output)
        data = data.union(output)
        end_time = time.time()
        print(f"compute_ref_log_probs_asyn time: {end_time - start_time} seconds")
        return data

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        assert self._has_critic

        self._process_multi_modal_inputs(data)
        data = data.to(torch.cuda.current_device())

        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        return output.to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        assert self._has_critic

        self._process_multi_modal_inputs(data)
        data = data.to(torch.cuda.current_device())

        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)

            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu_critic"] = (
                estimated_flops * self.config.worker.actor.ppo_epochs / (promised_flops * self.world_size)
            )

            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            output = DataProto(
                non_tensor_batch={
                    metric: np.array([value] if np.isscalar(value) else value) for metric, value in metrics.items()
                }
            )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        return output.to("cpu")


    

    @register(dispatch_mode=Dispatch.ALL_TO_ALL)
    def sync_transformer_gdr_with_relay(
        self,
        chunk_mb: int = 256,
    ):
        """
        两段式 GDR 直写同步：
        段1：actor_src_global_rank → relay_global_rank（两人组 pair_pg）
            - 源端：聚合 FULL SD（尽量在 GPU），逐参数广播；dtype 以 relay 的 pipeline.<module> 为准
            - relay 端：直接 param.data.view(-1) 作为接收缓冲，就地写入
        段2：relay_global_rank → rollout_ranks 全体（rollout_pg）
            - 源端：以自身已更新的 param.data.view(-1) 作为发送缓冲
            - 其它 rollout：以 param.data.view(-1) 作为接收缓冲

        要求：
        - backend='nccl' 且各参与 rank 已 init_process_group
        - relay_global_rank ∈ rollout_ranks
        - pipeline.<module> 的参数 dtype 统一（否则报错）
        - 参数存储 contiguous（几乎总是 true；如不满足会报错）
        """
        world_rank = self.global_rank

        # ---------- 0) 构建通信组 ----------
        # pair 组（actor_src, relay）
        actor_src_global_rank = self.actor_group_ranks[0]
        relay_global_rank = self.rollout_ref_group_ranks[0]
        pair_ranks = [actor_src_global_rank, relay_global_rank]
        pair_pg = dist.new_group(ranks=pair_ranks)
        pair_src_idx = 0
        
        # rollout 组（全部 rollout ranks）
        rollout_src_idx = 0
        
        if world_rank in self.rollout_ref_group_ranks:
            pipe = getattr(self.rollout, "pipeline", None)
            if pipe is None or getattr(pipe, "transformer", None) is None:
                raise RuntimeError("rollout.pipeline or pipeline.transformer doesn't exist")

            pipeline_transformer = pipe.transformer

        if world_rank == relay_global_rank:
            assert pipeline_transformer is not None, "relay has to have rollout.pipeline"
            
            try:
                p0 = next(pipeline_transformer.parameters())
            except StopIteration:
                raise RuntimeError(f"pipeline has no parameters ")
            target_dtype = p0.dtype
            for p in pipeline_transformer.parameters():
                if p.dtype != target_dtype:
                    raise RuntimeError(f"pipeline has inconsistent dtype: {p.dtype} vs {target_dtype}")
            
            dtype_token = str(target_dtype).replace("torch.", "")
            obj = [dtype_token]
            dist.broadcast_object_list(obj, src=relay_global_rank, group=pair_pg)
            print(f"relay broadcasting dtype_token={dtype_token} to actor_src")

        elif world_rank == actor_src_global_rank:
            obj = [None]
            dist.broadcast_object_list(obj, src=relay_global_rank, group=pair_pg)  # 
            
            dtype_token = obj[0]
            print(f"actor_src got dtype_token={dtype_token} from relay")
            try:
                target_dtype = getattr(torch, dtype_token)
            except AttributeError:
                raise RuntimeError(f"can't find dtype: {dtype_token}")
        

        if world_rank in self.actor_group_ranks:
            names, src_gpu_tensors = [], []
            try:
                print("actor_src trying GPU FULL state dict in sync_transformer_gdr_with_relay")
                cfg = FullStateDictConfig(offload_to_cpu=False, rank0_only=True)  # GPU FULL
                with FSDP.state_dict_type(self.fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
                    sd_full = self.fsdp_module.state_dict()
                    print("actor_src using GPU FULL state dict in sync_transformer_gdr_with_relay")
                dev = torch.device("cuda", torch.cuda.current_device())
                for k, v in sd_full.items():
                    if isinstance(v, torch.Tensor):
                        if v.dtype != target_dtype:
                            v = v.to(dtype=target_dtype, non_blocking=True)
                        if not v.is_cuda:
                            v = v.to(dev, non_blocking=True)
                        names.append(k)
                        src_gpu_tensors.append(v)
                print(f"actor_src found {len(names)} tensors in its FULL state dict in GPU")
            except Exception:
                # 回退：CPU FULL + to(cuda, target_dtype)
                print("actor_src falling back to CPU FULL state dict in sync_transformer_gdr_with_relay")
                cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                with FSDP.state_dict_type(self.fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
                    sd_full = self.fsdp_module.state_dict()
                    print("Warning: actor_src falls back to CPU FULL state dict in sync_transformer_gdr_with_relay")
                dev = torch.device("cuda", torch.cuda.current_device())
                for k, v in sd_full.items():
                    if isinstance(v, torch.Tensor):
                        v = v.to(device=dev, dtype=target_dtype, non_blocking=True)
                        names.append(k)
                        src_gpu_tensors.append(v)
                print(f"actor_src found {len(names)} tensors in its FULL state dict in CPU")
            # 先发“参数个数”
            obj = [len(names)]
            print(f"actor_src broadcasting obj tensors to relay")
            dist.broadcast_object_list(obj, src=actor_src_global_rank, group=pair_pg)
            dist.barrier(pair_pg)
            print(f"actor_src broadcasting {len(names)} tensors to relay")
           
            for i, k in enumerate(names):
                meta = (k, tuple(src_gpu_tensors[i].shape))
                obj = [meta]
                dist.broadcast_object_list(obj, src=actor_src_global_rank, group=pair_pg)
                dist.barrier(pair_pg)
                flat_send = src_gpu_tensors[i].view(-1)
                _bcast_cuda_chunks_into_(flat_send, src_group_rank=actor_src_global_rank, group=pair_pg, chunk_mb=chunk_mb)
                dist.barrier(pair_pg)
                
        elif world_rank == relay_global_rank:
           
            obj = [None]
            print(f"relay receiving obj tensors from actor_src")
            dist.broadcast_object_list(obj, src=actor_src_global_rank, group=pair_pg)
            dist.barrier(pair_pg)
            num_tensors = obj[0]
            print(f"relay receiving {num_tensors} tensors from actor_src")
           
            name2param = dict(pipeline_transformer.named_parameters())

            
            names_in_order = []  
            for _ in range(num_tensors):
                
                obj = [None]
                dist.broadcast_object_list(obj, src=actor_src_global_rank, group=pair_pg)
                dist.barrier(pair_pg)
                name, shape = obj[0]
                
                names_in_order.append(name)

                assert name in name2param, f"relay lacks {name}"
                param = name2param[name]
                if tuple(param.shape) != tuple(shape):
                    raise RuntimeError(f"relay shape mapping error {name} recv={tuple(param.shape)} src={tuple(shape)}")
                if not param.data.is_cuda:
                    raise RuntimeError(f"relay params are not on cuda {name}")
                if not param.data.is_contiguous():
                    raise RuntimeError(f"relay params are not contiguous {name}")

                flat_recv = param.data.view(-1)
                _bcast_cuda_chunks_into_(flat_recv, src_group_rank=actor_src_global_rank, group=pair_pg, chunk_mb=chunk_mb)
                dist.barrier(pair_pg)
        
        if world_rank in self.rollout_ref_group_ranks:
            if world_rank == relay_global_rank:
                
                name2param = dict(pipeline_transformer.named_parameters())

                # 把“参数个数”广播给 rollout_pg 全体
                # 注意：这里的 num_tensors 必须用 relay 实际接收到的数（names_in_order 长度）
                num_tensors = len(name2param)  # 保险起见：也可把 names_in_order 从段1沿用
                # 为了严格对齐顺序，建议沿用段1顺序（存在 names_in_order 时使用它）
                try:
                    names_in_order  # noqa
                except NameError:
                    # 如果 relay 不是段1的接收者（理论上不会出现），退化为按当前 named_parameters 顺序
                    names_in_order = list(name2param.keys())

                obj = [len(names_in_order)]
                print(f"relay broadcasting obj tensors to rollout group")
                dist.broadcast_object_list(obj, src=relay_global_rank, group=self.rollout_ref_pg)
                dist.barrier(self.rollout_ref_pg)
                print(f"relay broadcasting {num_tensors} tensors to rollout group")
                # 逐参数：发 (name, shape) + 数据（源缓冲为 param.data.view(-1)）
                for name in names_in_order:
                    p = name2param[name]
                    meta = (name, tuple(p.shape))
                    obj = [meta]
                    dist.broadcast_object_list(obj, src=relay_global_rank, group=self.rollout_ref_pg)
                    dist.barrier(self.rollout_ref_pg)
                    flat_send = p.data.view(-1)
                    _bcast_cuda_chunks_into_(flat_send, src_group_rank=relay_global_rank, group=self.rollout_ref_pg, chunk_mb=chunk_mb)
                    dist.barrier(self.rollout_ref_pg)

            else:
                # 其它 rollout：就地写入到各自的 param.data
                assert pipeline_transformer is not None, "rollout rank must have pipeline"
                name2param = dict(pipeline_transformer.named_parameters())

                # 收“参数个数”
                obj = [None]
                print(f"rollout receiving obj tensors from relay")
                dist.broadcast_object_list(obj, src=relay_global_rank, group=self.rollout_ref_pg)
                dist.barrier(self.rollout_ref_pg)
                num_tensors = obj[0]
                print(f"rollout receiving {num_tensors} tensors from relay")
                for _ in range(num_tensors):
                    # 收 meta
                    obj = [None]
                    dist.broadcast_object_list(obj, src=relay_global_rank, group=self.rollout_ref_pg)
                    dist.barrier(self.rollout_ref_pg)
                    name, shape = obj[0]
                    assert name in name2param, f"rollout lacks {name}"
                    param = name2param[name]
                    if tuple(param.shape) != tuple(shape):
                        raise RuntimeError(f"rollout shape mapping error {name} recv={tuple(param.shape)} src={tuple(shape)}")
                    if not param.data.is_cuda:
                        raise RuntimeError(f"rollout params are not on cuda {name}")
                    if not param.data.is_contiguous():
                        raise RuntimeError(f"rollout params are not contiguous {name}")

                    flat_recv = param.data.view(-1)
                    _bcast_cuda_chunks_into_(flat_recv, src_group_rank=relay_global_rank, group=self.rollout_ref_pg, chunk_mb=chunk_mb)
                    dist.barrier(self.rollout_ref_pg)
        
        # ---------- 4) 完成 ----------
       
        if world_rank in self.rollout_ref_group_ranks:
            self.print_rank0(f"[GDR-Relay] pipeline. sync finished relay={relay_global_rank}, chunk={chunk_mb}MB")

    def rollout_load_weights(self, items: Iterable[Tuple[str, torch.Tensor]], strict: bool = True):
        """把 items 写入 rollout 模型（self.rollout）"""
        model = self.rollout  # 这里假设 rollout 是 nn.Module

        param_map = dict(model.named_parameters())
        buffer_map = dict(model.named_buffers())

        missing = []
        for key, t in items:
            if key in param_map:
                p = param_map[key]
                p.data.copy_(t.to(device=p.device, dtype=torch.bfloat16, non_blocking=True))
            elif key in buffer_map:
                b = buffer_map[key]
                b.data.copy_(t.to(device=b.device, dtype=torch.bfloat16, non_blocking=True))
            else:
                missing.append(key)

        if strict and missing:
            raise KeyError(f"Keys not found in rollout model: {missing[:20]} (total {len(missing)})")
    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def sync_rollout_weights(self):
        assert (self._has_actor or self._has_rollout) 
        assert hasattr(self, "_weights_info") and self._weights_info is not None

        params = self._get_actor_params() if self._has_actor else None
        global_src = dist.get_global_rank(self.actor_pg, 0)
        print(f"global_src for sync_rollout_weights is {global_src}, from actor_pg rank 0")
        # global rank -> actor_rollout_pg 内的 rank
        src_in_ar = dist.get_group_rank(self.actor_rollout_pg, global_src)
        print(f"src_in_ar for sync_rollout_weights is {src_in_ar} in actor_rollout_pg")
        
        
        for key, shape, dtype in self._weights_info:
            tensor = torch.empty(shape, dtype=dtype, device=self.device)
            if self._has_actor:
                assert key in params
                origin_data = params[key]
                if hasattr(origin_data, "full_tensor"):
                    origin_data = origin_data.full_tensor()
                if dist.get_rank(self.actor_pg) == 0:
                    tensor.copy_(origin_data)
            

            if (self._has_actor and dist.get_rank(group=self.actor_pg) == 0) or self._has_rollout:
                dist.broadcast(tensor, src=src_in_ar, group=self.actor_rollout_pg)
            if self._has_rollout:
                self.rollout_load_weights([(key, tensor)])
       
                        
    def _get_actor_params(self):
        assert self._has_actor
        params = self.transformer.state_dict()
        from verl.utils.model_utils import convert_weight_keys

        params = convert_weight_keys(
            params, getattr(self.transformer, "_fsdp_wrapped_module", self.transformer)
        )
        return params
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_actor_weights_info(self):
        assert self._has_actor
        if hasattr(self, "_weights_info"):
            return self._weights_info
        if fsdp_version(self.transformer) == 1:
            from torch.distributed.fsdp.api import ShardedStateDictConfig, StateDictType

            FSDP.set_state_dict_type(
                self.transformer,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )
        params = self._get_actor_params()
        ret = []
        for key, tensor in params.items():
            ret.append((key, tensor.size(), tensor.dtype))
        self._weights_info = ret
        print("weights_info[0] =", self._weights_info[0], "len =", len(self._weights_info[0]), flush=True)
        return ret
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_actor_weights_info(self, weights_info):
        assert self._has_rollout
        if isinstance(weights_info, (list, tuple)) and len(weights_info) == 1:
            wi0 = weights_info[0]
            # 如果第一项本身是 list/tuple 且里面像 (k,shape,dtype)
            if isinstance(wi0, (list, tuple)) and len(wi0) > 0 and isinstance(wi0[0], (list, tuple)) and len(wi0[0]) >= 3:
                weights_info = wi0
        print("[rollout] received weights_info[0] =", weights_info[0], "len=", len(weights_info[0]), flush=True)
        self._weights_info = weights_info


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def normalize_pipeline_dtype(self, module: str = "transformer", dtype: str = "bfloat16"):
        """
        将 rollout.pipeline.<module> 下的“浮点型”参数与缓冲区统一为指定 dtype，并打印/返回统计信息。
        - 仅在 rollout 节点（self._has_rollout）且扩散任务（self.diffusion）下调用。
        - 只转换浮点 tensor，整型/布尔型保持不变。
        - 对 buffers 采用遍历子模块并直接写 mod._buffers[name] 的方式，避免命名层级错位。
        """
        
        pipe = getattr(self.rollout, "pipeline", None)
        assert pipe is not None, "pipeline 未初始化"
        target_mod = getattr(pipe, module, None)
        assert target_mod is not None, f"pipeline.{module} 不存在"

        # 解析目标 dtype
        try:
            target_dtype = getattr(torch, dtype)
        except AttributeError:
            raise RuntimeError(f"未知 dtype: {dtype}")

        # 统计计数
        total_params = 0
        converted_params = 0
        total_buffers = 0
        converted_buffers = 0

        # 转参数
        with torch.no_grad():
            for p in target_mod.parameters(recurse=True):
                if p.is_floating_point():
                    total_params += 1
                    if p.dtype != target_dtype:
                        p.data = p.data.to(dtype=target_dtype, non_blocking=True)
                        converted_params += 1

            # 转 buffers（稳妥做法：逐子模块访问 _buffers）
            for mod in target_mod.modules():
                # mod._buffers 是一个有序字典：name -> Tensor 或 None
                for name, buf in list(mod._buffers.items()):
                    if buf is None:
                        continue
                    if torch.is_floating_point(buf):
                        total_buffers += 1
                        if buf.dtype != target_dtype:
                            mod._buffers[name] = buf.to(dtype=target_dtype, non_blocking=True)
                            converted_buffers += 1

        torch.cuda.synchronize()

        # 打印统计
        pct_p = (converted_params / total_params * 100.0) if total_params else 0.0
        pct_b = (converted_buffers / total_buffers * 100.0) if total_buffers else 0.0
        msg = (
            f"[rollout] pipeline.{module} -> {target_dtype} finish | "
            f"params: {converted_params}/{total_params} ({pct_p:.1f}%), "
            f"buffers: {converted_buffers}/{total_buffers} ({pct_b:.1f}%)"
        )
        self.print_rank0(msg)

        # 可选：返回统计数据，便于上层汇总或断言
        return {
            "module": module,
            "dtype": str(target_dtype),
            "total_params": total_params,
            "converted_params": converted_params,
            "total_buffers": total_buffers,
            "converted_buffers": converted_buffers,
            "params_pct": pct_p,
            "buffers_pct": pct_b,
        }



    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def accumulate_actor(self, data: DataProto):
        """
        外部累积（扩散）：
        - 对一个 chunk（再切成若干 micro-batches）做前向 + PG/(可选)KL + backward
        - 不做 optimizer.step/zero_grad/lr_scheduler.step
        - 为保证“一个窗口（由多个 chunk 组成）内的平均”，
        loss 会按 [chunks_per_update * micro_accum_per_chunk] 做缩放再 backward。
        需要：上层在 data.meta_info["chunks_per_update"] 写入窗口内 chunk 数（如 4）。
        """
        assert self._has_actor, "accumulate_actor: requires actor role"
        assert self.diffusion, "accumulate_actor is implemented for diffusion=True"

        # 将批数据放到本 GPU
        data = data.to(torch.cuda.current_device())

        #（如使用 FSDP param offload）反传前把参数拉回 GPU
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            # 仅取到当前 chunk 训练所需键
            select_keys = [
                "old_log_probs", "advantages",
                "latents", "next_latents", "timesteps",
                "prompt_embeds", "pooled_prompt_embeds",
                "negative_prompt_embeds", "negative_pooled_prompt_embeds",
            ]
            # 如果启用 KL，用于“均值 KL”的参考分布均值
            if getattr(self.config.worker.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.worker.actor.micro_batch_size_per_device_for_update
            assert total_per_device % micro_bs == 0, \
                f"chunk size per device ({total_per_device}) must be divisible by micro_batch_size ({micro_bs})"
            micro_accum_per_chunk = total_per_device // micro_bs

            # “窗口内 chunk 数”（由上层流水线传入）
            chunks_per_update = int(data.meta_info.get("chunks_per_update", 1))
            assert chunks_per_update >= 1

            # 窗口平均缩放系数
            scale = 1.0 / (chunks_per_update * micro_accum_per_chunk)

            micro_batches = work.split(micro_bs)
            metrics = {}

            for mb in micro_batches:
                mb_inputs = {**mb.batch, **mb.non_tensor_batch}

                # 扩散前向：返回 (log_probs, prev_sample_mean)
                # 这里复用 DataParallelPPOActor 的前向路径（已在 init_model 中创建 self.actor）
                log_probs, prev_sample_mean = self.actor._forward_micro_batch(mb_inputs, temperature=0.0)

                old_log_probs   = mb_inputs["old_log_probs"]
                advantages      = mb_inputs["advantages"]
                response_mask   = torch.ones_like(old_log_probs)  # 扩散通常为 (bs, 1)，直接全 1

                # PPO 主项
                pg_loss, pg_m = compute_policy_loss(
                    old_log_probs=old_log_probs,
                    log_probs=log_probs,
                    advantages=advantages,
                    response_mask=response_mask,
                    clip_ratio_low = self.config.worker.actor.clip_ratio_low,
                    clip_ratio_high= self.config.worker.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.worker.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.worker.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.worker.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.worker.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.worker.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.worker.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.worker.actor.kl_coef)

                # —— 窗口/微步缩放后反传（只 backward，不 step）——
                (loss * scale).backward()

                # 记录一些训练指标（最后一次 micro-batch 值即可）
                metrics.update({
                    "actor/pg_loss":           float(pg_loss.detach().item()),
                    "actor/pg_clipfrac_higher":float(pg_m["pg_clipfrac_higher"]),
                    "actor/pg_clipfrac_lower": float(pg_m["pg_clipfrac_lower"]),
                    "actor/entropy_loss":      float(pg_m["entropy_loss"]),
                    "actor/ppo_kl":            float(pg_m["ppo_kl"]),
                })

        # 反传后可把参数 offload 回去，降低驻留
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        # 返回简单指标
        return DataProto(
            non_tensor_batch={k: np.array([v]) for k, v in metrics.items()}
        ).to("cpu")
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def accumulate_actor_asyn(self, data):
        start_time = time.time()
        """
        外部累积（扩散）：
        - 对一个 chunk（再切成若干 micro-batches）做前向 + PG/(可选)KL + backward
        - 不做 optimizer.step/zero_grad/lr_scheduler.step
        - 为保证“一个窗口（由多个 chunk 组成）内的平均”，
        loss 会按 [chunks_per_update * micro_accum_per_chunk] 做缩放再 backward。
        需要：上层在 data.meta_info["chunks_per_update"] 写入窗口内 chunk 数（如 4）。
        """
        if hasattr(data, "get"):
            data = data.get()
        assert self._has_actor, "accumulate_actor: requires actor role"
        assert self.diffusion, "accumulate_actor is implemented for diffusion=True"

        # 将批数据放到本 GPU
        data = data.to(torch.cuda.current_device())

        #（如使用 FSDP param offload）反传前把参数拉回 GPU
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            # 仅取到当前 chunk 训练所需键
            select_keys = [
                "old_log_probs", "advantages",
                "latents", "next_latents", "timesteps",
                "prompt_embeds", "pooled_prompt_embeds",
                "negative_prompt_embeds", "negative_pooled_prompt_embeds",
            ]
            # 如果启用 KL，用于“均值 KL”的参考分布均值
            if getattr(self.config.worker.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.worker.actor.micro_batch_size_per_device_for_update
            assert total_per_device % micro_bs == 0, \
                f"chunk size per device ({total_per_device}) must be divisible by micro_batch_size ({micro_bs})"
            micro_accum_per_chunk = total_per_device // micro_bs

            # “窗口内 chunk 数”（由上层流水线传入）
            chunks_per_update = int(data.meta_info.get("chunks_per_update", 1))
            assert chunks_per_update >= 1

            # 窗口平均缩放系数
            scale = 1.0 / (chunks_per_update * micro_accum_per_chunk)

            micro_batches = work.split(micro_bs)
            metrics = {}

            for mb in micro_batches:
                mb_inputs = {**mb.batch, **mb.non_tensor_batch}

                # 扩散前向：返回 (log_probs, prev_sample_mean)
                # 这里复用 DataParallelPPOActor 的前向路径（已在 init_model 中创建 self.actor）
                log_probs, prev_sample_mean = self.actor._forward_micro_batch(mb_inputs, temperature=0.0)

                old_log_probs   = mb_inputs["old_log_probs"]
                advantages      = mb_inputs["advantages"]
                response_mask   = torch.ones_like(old_log_probs)  # 扩散通常为 (bs, 1)，直接全 1

                # PPO 主项
                pg_loss, pg_m = compute_policy_loss(
                    old_log_probs=old_log_probs,
                    log_probs=log_probs,
                    advantages=advantages,
                    response_mask=response_mask,
                    clip_ratio_low = self.config.worker.actor.clip_ratio_low,
                    clip_ratio_high= self.config.worker.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.worker.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.worker.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.worker.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.worker.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.worker.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.worker.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.worker.actor.kl_coef)

                # —— 窗口/微步缩放后反传（只 backward，不 step）——
                (loss * scale).backward()

                # 记录一些训练指标（最后一次 micro-batch 值即可）
                metrics.update({
                    "actor/pg_loss":           float(pg_loss.detach().item()),
                    "actor/pg_clipfrac_higher":float(pg_m["pg_clipfrac_higher"]),
                    "actor/pg_clipfrac_lower": float(pg_m["pg_clipfrac_lower"]),
                    "actor/entropy_loss":      float(pg_m["entropy_loss"]),
                    "actor/ppo_kl":            float(pg_m["ppo_kl"]),
                })

        # 反传后可把参数 offload 回去，降低驻留
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        # 返回简单指标
        end_time = time.time()
        print(f"accumulate_actor time: {end_time - start_time} seconds")
        return DataProto(
            non_tensor_batch={k: np.array([v]) for k, v in metrics.items()}
        ).to("cpu")

    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_METRIC, blocking=False, materialize_futures=True)
    def accumulate_actor_asyn_disco(self, data):
        start_time = time.time()
        """
        外部累积（扩散）：
        - 对一个 chunk（再切成若干 micro-batches）做前向 + PG/(可选)KL + backward
        - 不做 optimizer.step/zero_grad/lr_scheduler.step
        - 为保证“一个窗口（由多个 chunk 组成）内的平均”，
        loss 会按 [chunks_per_update * micro_accum_per_chunk] 做缩放再 backward。
        需要：上层在 data.meta_info["chunks_per_update"] 写入窗口内 chunk 数（如 4）。
        """
        """
        if hasattr(next_gen_ref, "get"):
            gen_out = next_gen_ref.get()
        """
    
        
        assert self._has_actor, "accumulate_actor: requires actor role"
        assert self.diffusion, "accumulate_actor is implemented for diffusion=True"

        # 将批数据放到本 GPU
        data = data.to(torch.cuda.current_device())

        #（如使用 FSDP param offload）反传前把参数拉回 GPU
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            # 仅取到当前 chunk 训练所需键
            select_keys = [
                "old_log_probs", "advantages",
                "latents", "next_latents", "timesteps",
                "prompt_embeds", "pooled_prompt_embeds",
                "negative_prompt_embeds", "negative_pooled_prompt_embeds",
            ]
            # 如果启用 KL，用于“均值 KL”的参考分布均值
            if getattr(self.config.worker.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.worker.actor.micro_batch_size_per_device_for_update
            assert total_per_device % micro_bs == 0, \
                f"chunk size per device ({total_per_device}) must be divisible by micro_batch_size ({micro_bs})"
            micro_accum_per_chunk = total_per_device // micro_bs

            # “窗口内 chunk 数”（由上层流水线传入）
            chunks_per_update = int(data.meta_info.get("chunks_per_update", 1))
            assert chunks_per_update >= 1

            # 窗口平均缩放系数
            scale = 1.0 / (chunks_per_update * micro_accum_per_chunk)

            micro_batches = work.split(micro_bs)
            metrics = {}

            for mb in micro_batches:
                mb_inputs = {**mb.batch, **mb.non_tensor_batch}

                # 扩散前向：返回 (log_probs, prev_sample_mean)
                # 这里复用 DataParallelPPOActor 的前向路径（已在 init_model 中创建 self.actor）
                log_probs, prev_sample_mean = self.actor._forward_micro_batch(mb_inputs, temperature=0.0)

                old_log_probs   = mb_inputs["old_log_probs"]
                advantages      = mb_inputs["advantages"]
                response_mask   = torch.ones_like(old_log_probs)  # 扩散通常为 (bs, 1)，直接全 1

                # PPO 主项
                pg_loss, pg_m = compute_policy_loss(
                    old_log_probs=old_log_probs,
                    log_probs=log_probs,
                    advantages=advantages,
                    response_mask=response_mask,
                    clip_ratio_low = self.config.worker.actor.clip_ratio_low,
                    clip_ratio_high= self.config.worker.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.worker.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.worker.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.worker.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.worker.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.worker.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.worker.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.worker.actor.kl_coef)

                # —— 窗口/微步缩放后反传（只 backward，不 step）——
                (loss * scale).backward()

                # 记录一些训练指标（最后一次 micro-batch 值即可）
                metrics.update({
                    "actor/pg_loss":           float(pg_loss.detach().item()),
                    "actor/pg_clipfrac_higher":float(pg_m["pg_clipfrac_higher"]),
                    "actor/pg_clipfrac_lower": float(pg_m["pg_clipfrac_lower"]),
                    "actor/entropy_loss":      float(pg_m["entropy_loss"]),
                    "actor/ppo_kl":            float(pg_m["ppo_kl"]),
                })

        # 反传后可把参数 offload 回去，降低驻留
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        # 返回简单指标
        end_time = time.time()
        print(f"accumulate_actor time: {end_time - start_time} seconds")
        return DataProto(
            non_tensor_batch={k: np.array([v]) for k, v in metrics.items()}
        ).to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_METRIC, blocking=False, materialize_futures=True)
    def accumulate_actor_asyn_dance(self, data):
        start_time = time.time()
        """
        外部累积（扩散）：
        - 对一个 chunk（再切成若干 micro-batches）做前向 + PG/(可选)KL + backward
        - 不做 optimizer.step/zero_grad/lr_scheduler.step
        - 为保证“一个窗口（由多个 chunk 组成）内的平均”，
        loss 会按 [chunks_per_update * micro_accum_per_chunk] 做缩放再 backward。
        需要：上层在 data.meta_info["chunks_per_update"] 写入窗口内 chunk 数（如 4）。
        """
        """
        if hasattr(next_gen_ref, "get"):
            gen_out = next_gen_ref.get()
        """
    
        
        assert self._has_actor, "accumulate_actor: requires actor role"
        assert self.diffusion, "accumulate_actor is implemented for diffusion=True"

        # 将批数据放到本 GPU
        data = data.to(torch.cuda.current_device())

        #（如使用 FSDP param offload）反传前把参数拉回 GPU
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            # 仅取到当前 chunk 训练所需键
            select_keys = [
                "old_log_probs", "advantages",
                "latents", "next_latents", "timesteps",
                "prompt_embeds", "pooled_prompt_embeds",
                "negative_prompt_embeds", "negative_pooled_prompt_embeds",
            ]
            # 如果启用 KL，用于“均值 KL”的参考分布均值
            if getattr(self.config.worker.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.worker.actor.micro_batch_size_per_device_for_update
            assert total_per_device % micro_bs == 0, \
                f"chunk size per device ({total_per_device}) must be divisible by micro_batch_size ({micro_bs})"
            micro_accum_per_chunk = total_per_device // micro_bs

            # “窗口内 chunk 数”（由上层流水线传入）
            chunks_per_update = int(data.meta_info.get("chunks_per_update", 1))
            assert chunks_per_update >= 1

            # 窗口平均缩放系数
            scale = 1.0 / (chunks_per_update * micro_accum_per_chunk)

            micro_batches = work.split(micro_bs)
            metrics = {}

            for mb in micro_batches:
                mb_inputs = {**mb.batch, **mb.non_tensor_batch}

                # 扩散前向：返回 (log_probs, prev_sample_mean)
                # 这里复用 DataParallelPPOActor 的前向路径（已在 init_model 中创建 self.actor）
                log_probs, prev_sample_mean = self.actor._forward_micro_batch(mb_inputs, temperature=0.0)

                old_log_probs   = mb_inputs["old_log_probs"]
                advantages      = mb_inputs["advantages"]
                response_mask   = torch.ones_like(old_log_probs)  # 扩散通常为 (bs, 1)，直接全 1

                # PPO 主项
                pg_loss, pg_m = compute_policy_loss(
                    old_log_probs=old_log_probs,
                    log_probs=log_probs,
                    advantages=advantages,
                    response_mask=response_mask,
                    clip_ratio_low = self.config.worker.actor.clip_ratio_low,
                    clip_ratio_high= self.config.worker.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.worker.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.worker.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.worker.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.worker.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.worker.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.worker.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.worker.actor.kl_coef)

                # —— 窗口/微步缩放后反传（只 backward，不 step）——
                (loss * scale).backward()

                # 记录一些训练指标（最后一次 micro-batch 值即可）
                metrics.update({
                    "actor/pg_loss":           float(pg_loss.detach().item()),
                    "actor/pg_clipfrac_higher":float(pg_m["pg_clipfrac_higher"]),
                    "actor/pg_clipfrac_lower": float(pg_m["pg_clipfrac_lower"]),
                    "actor/entropy_loss":      float(pg_m["entropy_loss"]),
                    "actor/ppo_kl":            float(pg_m["ppo_kl"]),
                })

        # 反传后可把参数 offload 回去，降低驻留
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        # 返回简单指标
        end_time = time.time()
        print(f"accumulate_actor time: {end_time - start_time} seconds")
        return DataProto(
            non_tensor_batch={k: np.array([v]) for k, v in metrics.items()}
        ).to("cpu")




    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def step_actor(self):
        """
        在若干次 accumulate_actor 之后调用：
        - clip_grad_norm_ → optimizer.step → zero_grad → lr_scheduler.step
        - 处理优化器 offload/load
        - 返回 step 级指标（lr、grad_norm）
        """
        assert self._has_actor, "step_actor: requires actor role"

        # 如使用优化器 offload，step 前拉回
        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        # clip & step
        if isinstance(self.fsdp_module, FSDP):
            grad_norm = self.fsdp_module.clip_grad_norm_(self.config.worker.actor.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.fsdp_module.parameters(), self.config.worker.actor.max_grad_norm)

        if not torch.isfinite(grad_norm):
            print("Gradient norm is not finite. Skip optimizer.step().")
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        self.lr_scheduler.step()
        lr = self.lr_scheduler.get_last_lr()[0]

        # step 后如需再次 offload 优化器
        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        metrics = {
            "actor/lr":         float(lr),
            "actor/grad_norm":  float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm),
        }
        return DataProto(non_tensor_batch={k: np.array([v]) for k, v in metrics.items()}).to("cpu")
    

    


    """
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def finalize_and_advantage_remote(self, batch_dp:DataProto, reward_fn, rollout_ref_wg,
                                    use_ref: bool, use_kl_loss: bool, adv_cfg, kl_ctrl, kl_penalty):
        
        def compute_advantage_diffusion(data: DataProto, adv_estimator: AdvantageEstimator, gamma: float = 1.0, lam: float = 1.0):
            token_level_rewards = data.batch["token_level_rewards"] # (batch_size, 1)
            if adv_estimator == AdvantageEstimator.GRPO:
                batch_size = token_level_rewards.shape[0]
                response_mask = torch.ones((batch_size, 1), dtype=torch.bool)
                index = torch.zeros((batch_size), dtype=torch.long)
                advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards, response_mask, index)
            else:
                raise NotImplementedError

            data.batch["advantages"] = advantages
            data.batch["returns"] = returns
            return data
        
        def apply_kl_penalty(data: DataProto, kl_ctrl: KLController, kl_penalty="kl"):
            token_level_scores = data.batch["token_level_scores"]
            batch_size = data.batch.batch_size[0]
            response_mask = data.batch["response_mask"]

            # compute kl between ref_policy and current policy
            kld = compute_kl(data.batch["old_log_probs"], data.batch["ref_log_probs"], kl_penalty=kl_penalty)
            kld = kld * response_mask  # (batch_size, response_length)

            data.batch["token_level_rewards"] = token_level_scores - kl_ctrl.kl_coef * kld

            current_kl = VF.masked_mean(kld, mask=response_mask, dim=-1)  # average over sequence
            current_kl = torch.mean(current_kl, dim=0).item()
            metrics = {"critic/kl": current_kl, "critic/kl_coef": kl_ctrl.kl_coef}

            # According to https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L880
            kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
            return data, metrics
        
        # 1) 奖励
        reward_tensor, reward_metrics = ray.get(reward_fn.compute_reward.remote(batch_dp))
        batch_dp.batch["token_level_scores"] = reward_tensor
        if not use_kl_loss:
            batch_dp.batch["token_level_rewards"] = reward_tensor

        # 2) 参考策略（可选）
        if use_ref:
            ref_dp = rollout_ref_wg.compute_ref_log_probs_asyn(batch_dp)  # 返回 DataProtoFuture
            ref_dp = ref_dp.get()  # 这里阻塞在 worker 侧，不占用控制器；你也可改成再包一层 remote
            if isinstance(ref_dp, list):
                ref_dp = DataProto.concat(ref_dp)
            batch_dp = batch_dp.union(ref_dp)

        # 3) KL 惩罚（如在 reward 层做）
        if (not use_kl_loss) and use_ref:
            batch_dp, _ = apply_kl_penalty(batch_dp, kl_ctrl, kl_penalty)

        # 4) 优势（扩散专用）
        batch_dp = compute_advantage_diffusion(
            batch_dp,
            adv_estimator=adv_cfg["estimator"],
            gamma=adv_cfg["gamma"],
            lam=adv_cfg["lam"],
        )
        return batch_dp

    """
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def build_batch_from_gen_remote(self, gen_out:DataProto):
        import numpy as np, uuid
        host_len = len(gen_out.batch)          # 或 getattr(gen_out, "batch_size", len(gen_out.batch))
        uid = np.array([str(uuid.uuid4()) for _ in range(host_len)], dtype=object)
        if getattr(gen_out, "non_tensor_batch", None) is None:
            gen_out.non_tensor_batch = {}
        gen_out.non_tensor_batch["uid"] = uid
        return gen_out