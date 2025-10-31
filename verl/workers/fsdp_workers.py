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
import uuid
import torch.distributed as dist
from accelerate import init_empty_weights
from codetiming import Timer
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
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
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniConfig, Qwen2_5OmniThinkerConfig)
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessor)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniPreTrainedModel, Qwen2_5OmniPreTrainedModelForConditionalGeneration,Qwen2_5OmniThinkerForConditionalGeneration
from transformers.modeling_utils import no_init_weights
from diffusers import StableDiffusion3Pipeline, WanPipeline

from ..models.monkey_patch import apply_ulysses_patch
from ..protocol import DataProto
from ..single_controller.base import Worker
from ..single_controller.base.decorator import Dispatch, register
from ..utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from ..utils.dataset import process_image
from ..utils.flops_counter import FlopsCounter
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
from ..utils.tokenizer import get_processor, get_tokenizer
from ..utils.torch_dtypes import PrecisionType
from ..utils.torch_functional import AnyPrecisionAdamW, get_constant_schedule_with_warmup
from .config import ActorConfig, CriticConfig, FSDPConfig, ModelConfig, OptimConfig, WorkerConfig
from .rollout import vLLMRollout, StableDiffusionRollout, WanRollout
from .sharding_manager import FSDPVLLMShardingManager
from .sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager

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
        self._prof_logdir = os.getenv("PROF_LOGDIR", "/workspace/Long-RL1/log4")
        self._enable_prof_env = bool(int(os.getenv("ENABLE_PROFILER", "0")))


        if init_info:
            for key, value in init_info.items():
                os.environ[key] = value
        """
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        world_rank = dist.get_rank()
        print(f"Hello from FSDPWorker {self.role} rank {world_rank}.")
        """
        # improve numerical stability
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self._has_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._has_critic = self.role == "critic"
        self._has_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref", "rollout_ref"]
        self._has_ref = self.role in ["ref", "actor_rollout_ref", "rollout_ref"]
        if self._has_actor and self._has_critic:
            raise ValueError("Actor and critic cannot be both initialized.")

        if self.config.actor.disable_kl:
            self._has_ref = False

        self._use_param_offload = False
        self._use_optimizer_offload = False
        self._use_ref_param_offload = False
        if self._has_actor:
            self._use_param_offload = self.config.actor.offload.offload_params
            self._use_optimizer_offload = self.config.actor.offload.offload_optimizer
            #self._init_dist_mesh(self.config.actor, "actor")
        """
        if self._has_ref:
            self._init_dist_mesh(self.config.actor, "ref")
        """

        if self._has_critic:
            self._use_param_offload = self.config.critic.offload.offload_params
            self._use_optimizer_offload = self.config.critic.offload.offload_optimizer
            self._init_dist_mesh(self.config.critic, "critic")

        if self._has_ref:  # NOTE: it seems that manual offload is slower than FSDP offload
            self._use_ref_param_offload = self.config.ref.offload.offload_params

        if self.config.vila_model:
            self.config.actor.vila_model = True
            self.config.ref.vila_model = True

        self.config.ref.cached_embeds_dir = self.config.actor.cached_embeds_dir
        self.diffusion = self.config.actor.diffusion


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
        _setup_nic_env("192.158.0.")
        os.environ["MASTER_ADDR"] = str(master_addr)
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)

        os.environ["NCCL_DEBUG"] = os.environ.get("NCCL_DEBUG", "INFO")
        os.environ["NCCL_IB_DISABLE"] = "1"     # 强制禁用 RDMA
        os.environ["NCCL_NET"] = "Socket"       # 强制走 TCP
        os.environ["NCCL_COLLNET_ENABLE"] = "0" # 关 SHARP/CollNet 等 IB 相关
        os.environ["NCCL_SHARP_DISABLE"] = "1"
        torch.cuda.set_device(0)

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")

        # 验证：这里打印的一定是全局 rank
        self.global_rank = rank
        self.actor_group_ranks = actor_group_ranks
        self.rollout_ref_group_ranks = rollout_ref_group_ranks
        self.actor_pg = dist.new_group(ranks=actor_group_ranks) if actor_group_ranks is not None and len(actor_group_ranks) > 0 else None
        self.rollout_ref_pg = dist.new_group(ranks=rollout_ref_group_ranks) if rollout_ref_group_ranks is not None and len(rollout_ref_group_ranks) > 0 else None
        if self._has_actor:
            self.ranks = actor_group_ranks
        if self._has_rollout or self._has_ref:
            self.ranks = rollout_ref_group_ranks
        if self._has_actor:
            self._init_dist_mesh(self.config.actor, "actor")
            
        if self._has_ref:
            self._init_dist_mesh(self.config.actor, "ref")
            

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
        print("prof step!")
        if self.rank != 0:
            return
        if self._prof_enabled and self._prof is not None:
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

    def _init_dist_mesh(self, config: Union[ActorConfig, CriticConfig], role: Literal["actor", "critic", "ref"]):
       
        world_size = len(self.ranks)
        # create main device mesh
        fsdp_size = config.fsdp.fsdp_size
        print(f"{role} world size: {world_size}, fsdp size: {fsdp_size}, ranks: {self.ranks}")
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
        if self.config.rollout.n > 1:
            config.global_batch_size *= self.config.rollout.n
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

            self.print_rank0(f"Model config: {self.model_config}")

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
            forward_prefetch=False,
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

    def _build_model_optimizer_diffusion(self, model_config: ModelConfig, fsdp_config: FSDPConfig, optim_config: Optional[OptimConfig], role: Literal["actor", "critic", "ref"]):
        if role != "ref":  # ref model's tokenizer is same as actor
            self.processor = get_processor(
                model_config.model_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
                diffusion=True,
            )
            if "wan" in model_config.model_path.lower():
                self.model_config = WanPipeline.load_config(model_config.model_path)
            else:
                self.model_config = StableDiffusion3Pipeline.load_config(model_config.model_path)
            self.print_rank0(f"Model config: {self.model_config}")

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

        if role == "ref":
            model.requires_grad_(False)
        if self._has_actor:
            print("ranksssssssssss:", dist.get_rank(self.actor_pg))
            dist.barrier(self.actor_pg)
        if self._has_ref:
            print("ranksssssssssss:", dist.get_rank(self.rollout_ref_pg))
            dist.barrier(self.rollout_ref_pg)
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
        _ = list_block_containers(model, target_cls_name="WanTransformerBlock")




        auto_wrap_policy = get_fsdp_wrap_policy_n(model, group_every_n=1, block_list_paths=["blocks"])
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
            forward_prefetch=False,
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
        else:
            self.ref_fsdp_module = fsdp_module
            if self._use_ref_param_offload:
                offload_fsdp_model(self.ref_fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

    def _build_rollout(self) -> None:
        if self.diffusion:
            self._build_rollout_diffusion()
            return

        tp_size = self.config.rollout.tensor_parallel_size
        dp_size = self.world_size // tp_size
        if self.world_size % tp_size != 0:
            raise ValueError(f"rollout world size {self.world_size} is not divisible by tp size {tp_size}.")

        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))
        self.config.rollout.use_cached_embeds = len(self.config.actor.cached_embeds_dir)
        self.rollout = vLLMRollout(
            model_path=self.config.actor.model.model_path,
            config=self.config.rollout,
            tokenizer=self.tokenizer,
            processor=self.processor,
            model_vision_encoder=self.model_vision_encoder,
        )
        self.rollout_sharding_manager = FSDPVLLMShardingManager(
            module=self.fsdp_module,
            inference_engine=self.rollout.inference_engine,
            device_mesh=rollout_device_mesh,
            use_param_offload=self._use_param_offload,
            vila_model="vila" in self.config.actor.model.model_path.lower(),
        )
        print_gpu_memory_usage("After vllm init")

    def _build_rollout_diffusion(self) -> None:
        if "wan" in self.config.actor.model.model_path.lower():
            self.rollout = WanRollout(
                model_path=self.config.actor.model.model_path,
                config=self.config.rollout,
            )
        elif "stable-diffusion" in self.config.actor.model.model_path.lower():
            self.rollout = StableDiffusionRollout(
            model_path=self.config.actor.model.model_path,
            config=self.config.rollout,
        )
        else:
            raise ValueError(f"Model {self.config.actor.model.model_path} is not supported.")
        print_gpu_memory_usage("After Rollout init")

    def _build_model_optimizer_rollout_diffusion(self, model_config: ModelConfig, fsdp_config: FSDPConfig, optim_config: Optional[OptimConfig], role: Literal["actor", "critic", "ref"]):
        if role != "ref":  # ref model's tokenizer is same as actor
            self.processor = get_processor(
                model_config.model_path,
                trust_remote_code=model_config.trust_remote_code,
                use_fast=True,
                diffusion=True,
            )
            if "wan" in model_config.model_path.lower():
                self.model_config = WanPipeline.load_config(model_config.model_path)
            else:
                self.model_config = StableDiffusion3Pipeline.load_config(model_config.model_path)
            self.print_rank0(f"Model config: {self.model_config}")

        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.float32 if role != "ref" else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
            model = WanPipeline.from_pretrained(
                    model_config.model_path,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                ).transformer
            if "wan" in model_config.model_path.lower():
                self.rollout = WanRollout(
                model_path=self.config.actor.model.model_path,
                config=self.config.rollout,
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
        else:
            with no_init_weights(), init_empty_weights():
                if "wan" in model_config.model_path.lower():
                    self.rollout = WanRollout(
                    model_path=self.config.actor.model.model_path,
                    config=self.config.rollout,
                    para_type = torch.bfloat16
                    )
                    model = self.rollout.pipeline.transformer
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

        if role == "ref":
            model.requires_grad_(False)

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
            forward_prefetch=False,
            use_orig_params=fsdp_config.use_orig_params,
            device_mesh=self.device_mesh,
        )
        print_gpu_memory_usage("After FSDP module init")

        if role in ["actor", "critic"]:
            
            if optim_config.strategy == "adamw":
                self.optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, fsdp_module.parameters()),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                    fused=True,
                )
            elif optim_config.strategy == "adamw_bf16":
                self.optimizer = AnyPrecisionAdamW(
                    filter(lambda p: p.requires_grad, fsdp_module.parameters()),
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
                offload_fsdp_model(fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)
                print_gpu_memory_usage(f"After offload {role} optimizer during init")
        else:
            self.ref_fsdp_module = fsdp_module
            if self._use_ref_param_offload:
                offload_fsdp_model(self.ref_fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")
        del self.rollout.pipeline.transformer
        self.rollout.pipeline.transformer = fsdp_module
        self.fsdp_module = self.rollout.pipeline.transformer
        del model
        del fsdp_module
        torch.cuda.empty_cache()













    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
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
                model_config=self.config.actor.model,
                fsdp_config=self.config.actor.fsdp,
                optim_config=self.config.actor.optim,
                ulysses_size=self.config.actor.ulysses_size,
                role="actor",
            )

        if self._has_ref:
            self._build_model_optimizer(
                model_config=self.config.actor.model,
                fsdp_config=self.config.ref.fsdp,
                optim_config=None,
                ulysses_size=self.config.ref.ulysses_size,
                role="ref",
            )

        self.model_vision_encoder = None
        if self._has_actor:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import
            if self.config.vila_model:
                self.model_vision_encoder = AutoModel.from_pretrained(self.config.actor.model.model_path,
                                                                      trust_remote_code=True,
                                                                      torch_dtype=torch.bfloat16,
                                                                      device_map="auto",
                                                                      llm_only_need_embed=True)
            self.actor = DataParallelPPOActor(
                config=self.config.actor,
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

        if self._has_rollout:  # must after actor
            self._build_rollout()

        if self._has_ref:
            from .actor.dp_actor import DataParallelPPOActor  # lazy import

            self.ref_policy = DataParallelPPOActor(
                config=self.config.ref,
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
        with record_function("worker/update_actor"):
            assert self._has_actor

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_param_offload:
                load_fsdp_model(self.fsdp_module)

            if self._use_optimizer_offload:
                load_fsdp_optimizer(optimizer=self.optimizer)
            
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data=data)
                with Timer(name="update_policy", logger=None) as timer:
                    metrics = self.actor.update_policy(data=data)

                delta_time = timer.last
                if not self.diffusion:
                    global_num_tokens = data.meta_info["global_token_num"]
                    estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
                    metrics["perf/mfu_actor"] = (
                        estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
                    )
                    metrics["perf/max_memory_allocated_gb"] = (
                        torch.cuda.max_memory_allocated() - self.rollout_sharding_manager.freed_bytes
                    ) / (1024**3)
                    metrics["perf/max_memory_reserved_gb"] = (
                        torch.cuda.max_memory_reserved() - self.rollout_sharding_manager.freed_bytes
                    ) / (1024**3)
                    metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

                self.lr_scheduler.step()
                lr = self.lr_scheduler.get_last_lr()[0]
                metrics["actor/lr"] = lr

                # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
                output = DataProto(
                    non_tensor_batch={
                        key: np.array([value] if np.isscalar(value) else value) for key, value in metrics.items()
                    }
                )

            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)

        return output.to("cpu")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_rollout_engine(self):
        self.rollout_sharding_manager.load_vllm_and_sync_weights()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def release_rollout_engine(self):
        self.rollout_sharding_manager.offload_vllm()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        with record_function("worker/generate_sequences"):
            assert self._has_rollout
            if self.diffusion:
                
                output = self.rollout.generate_sequences(prompts=prompts)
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
        print("output in generate_sequences:", output)
        return output.to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def generate_sequences_asyn(self, prompts: DataProto):
        with record_function("worker/generate_sequences"):
            assert self._has_rollout
            if self.diffusion:

                output = self.rollout.generate_sequences(prompts=prompts)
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
        print("output in generate_sequences:", output)
        return output.to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_probs(self, data: DataProto):
        with record_function("worker/compute_log_probs"):
            assert self._has_actor

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_param_offload:
                load_fsdp_model(self.fsdp_module)

            # we should always recompute old_log_probs when it is HybridEngine
            data.meta_info["temperature"] = self.config.rollout.temperature
            # perform recompute log_prob
            with self.ulysses_sharding_manager:
                data = self.ulysses_sharding_manager.preprocess_data(data)
                if self.diffusion:
                    log_probs, prev_sample_mean = self.actor.compute_log_prob(data=data)
                    output = DataProto.from_dict(tensors={"old_log_probs": log_probs, "old_prev_sample_mean": prev_sample_mean})
                else:
                    output = self.actor.compute_log_prob(data=data)
                    output = DataProto.from_dict(
                        tensors={"old_log_probs": output}, meta_info={"temperature": self.config.rollout.temperature}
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
            assert self._has_ref

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_ref_param_offload:
                load_fsdp_model(self.ref_fsdp_module)

            data.meta_info["temperature"] = self.config.rollout.temperature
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
        print("output in compute_ref_log_probs:", output)
        return output.to("cpu")
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO, blocking=False)
    def compute_ref_log_probs_asyn(self, data):
        if hasattr(data, 'get'):
            data = data.get()
        with record_function("worker/compute_ref_log_probs"):
            assert self._has_ref

            self._process_multi_modal_inputs(data)
            data = data.to(torch.cuda.current_device())

            if self._use_ref_param_offload:
                load_fsdp_model(self.ref_fsdp_module)

            data.meta_info["temperature"] = self.config.rollout.temperature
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
        print("output in compute_ref_log_probs:", output)
        return output.to("cpu")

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
                estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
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

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def normalize_pipeline_dtype(self, module: str = "transformer", dtype: str = "bfloat16"):
        """
        将 rollout.pipeline.<module> 下的“浮点型”参数与缓冲区统一为指定 dtype，并打印/返回统计信息。
        - 仅在 rollout 节点（self._has_rollout）且扩散任务（self.diffusion）下调用。
        - 只转换浮点 tensor，整型/布尔型保持不变。
        - 对 buffers 采用遍历子模块并直接写 mod._buffers[name] 的方式，避免命名层级错位。
        """
        assert self._has_rollout and self.diffusion, "该方法应在 rollout/扩散节点上调用"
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
            if getattr(self.config.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.actor.micro_batch_size_per_device_for_update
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
                    clip_ratio_low = self.config.actor.clip_ratio_low,
                    clip_ratio_high= self.config.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.actor.kl_coef)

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
            if getattr(self.config.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.actor.micro_batch_size_per_device_for_update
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
                    clip_ratio_low = self.config.actor.clip_ratio_low,
                    clip_ratio_high= self.config.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.actor.kl_coef)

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
    def accumulate_actor_asyn_disco(self, next_host, next_gen_ref):
        """
        外部累积（扩散）：
        - 对一个 chunk（再切成若干 micro-batches）做前向 + PG/(可选)KL + backward
        - 不做 optimizer.step/zero_grad/lr_scheduler.step
        - 为保证“一个窗口（由多个 chunk 组成）内的平均”，
        loss 会按 [chunks_per_update * micro_accum_per_chunk] 做缩放再 backward。
        需要：上层在 data.meta_info["chunks_per_update"] 写入窗口内 chunk 数（如 4）。
        """
        if hasattr(next_gen_ref, "get"):
            gen_out = next_gen_ref.get()

        next_host.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(next_host.batch))], dtype=object
            )
        batch = next_host.union(gen_out)

        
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
            if getattr(self.config.actor, "use_kl_loss", False):
                select_keys += ["ref_prev_sample_mean"]
            non_tensor_select_keys=[]
            work = data.select(select_keys, non_tensor_select_keys)

            # 计算“chunk 内 micro-accum 次数”
            total_per_device = len(work)
            micro_bs = self.config.actor.micro_batch_size_per_device_for_update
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
                    clip_ratio_low = self.config.actor.clip_ratio_low,
                    clip_ratio_high= self.config.actor.clip_ratio_high,
                    clip_ratio_dual= self.config.actor.clip_ratio_dual,
                    loss_avg_mode  = self.config.actor.loss_avg_mode,
                )
                loss = pg_loss

                # 可选 KL（扩散常用“均值 KL”）：对 prev_sample_mean 做 KL
                if getattr(self.config.actor, "use_kl_loss", False) and ("ref_prev_sample_mean" in mb_inputs):
                    kld = compute_kl(
                        log_probs=prev_sample_mean,
                        ref_log_probs=mb_inputs["ref_prev_sample_mean"],
                        kl_penalty=self.config.actor.kl_penalty,
                    )
                    kl_loss = average_loss(kld, torch.ones_like(kld), mode=self.config.actor.loss_avg_mode)
                    loss = loss + kl_loss * self.config.actor.kl_coef
                    metrics["actor/kl_loss"] = float(kl_loss.detach().item())
                    metrics["actor/kl_coef"] = float(self.config.actor.kl_coef)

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
            grad_norm = self.fsdp_module.clip_grad_norm_(self.config.actor.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.fsdp_module.parameters(), self.config.actor.max_grad_norm)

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