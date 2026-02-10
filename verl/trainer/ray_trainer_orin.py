# Adopted from https://github.com/hiyouga/EasyR1. Below is the original copyright:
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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""
from collections import deque
import json
import os
import uuid
import sys
from torch.profiler import record_function
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Any, Dict, List, Optional, Type
import time
import numpy as np
import ray
import torch
from tqdm.auto import tqdm
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PreTrainedTokenizer, ProcessorMixin
from torch.profiler import record_function, profile, ProfilerActivity, tensorboard_trace_handler

from ..protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from ..single_controller.base import Worker
from ..single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from ..single_controller.ray.base import create_colocated_worker_cls
from ..utils import torch_functional as VF
from ..utils.checkpoint import CHECKPOINT_TRACKER, remove_obsolete_ckpt
from ..utils.logger import Tracker
from ..utils.py_functional import convert_dict_to_str, timer
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import FunctionRewardManager
from . import core_algos
from .config import PPOConfig
from .core_algos import AdvantageEstimator, FixedKLController, KLController, compute_kl, get_kl_controller
from .metrics import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics, reduce_metrics


class Role(IntEnum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = auto()
    Rollout = auto()
    ActorRollout = auto()
    Critic = auto()
    RefPolicy = auto()
    RewardModel = auto()
    ActorRolloutRef = auto()
    RolloutRef = auto()


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker."""
        return self.resource_pool_dict[self.mapping[role]]

    def get_num_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        gpus_available = ray.available_resources().get("GPU", 0)
        gpus_required = self.get_num_gpus()
        if gpus_available < gpus_required:
            raise ValueError(f"Total available GPUs {gpus_available} is less than total desired GPUs {gpus_required}.")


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


def compute_advantage(data: DataProto, adv_estimator: AdvantageEstimator, gamma: float = 1.0, lam: float = 1.0):
    token_level_rewards = data.batch["token_level_rewards"]
    response_mask = data.batch["response_mask"]
    index = data.non_tensor_batch["uid"]
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch["values"]
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards, values, response_mask, gamma, lam
        )
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards, response_mask, index)
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards, response_mask, gamma
        )
    elif adv_estimator == AdvantageEstimator.REMAX:
        reward_baselines = data.batch["reward_baselines"]
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards, reward_baselines, response_mask
        )
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(token_level_rewards, response_mask, index)
    else:
        raise NotImplementedError

    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data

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


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def __init__(
        self,
        config: PPOConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        train_dataloader: StatefulDataLoader,
        val_dataloader: StatefulDataLoader,
        role_worker_mapping: dict[Role, Type[Worker]],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: Type[RayWorkerGroup] = RayWorkerGroup,
        reward_fn: Optional[FunctionRewardManager] = None,
        val_reward_fn: Optional[FunctionRewardManager] = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.val_reward_score = 0.0
        self.best_val_reward_score = -1.0
        self.best_global_step = None

        self.hybrid_engine = config.worker.hybrid_engine
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reward_model = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        self.diffusion = config.trainer.diffusion
        self.disco = config.worker.actor.disco
        # define KL control
        if config.algorithm.disable_kl:
            self.use_reference_policy = False
            self.kl_ctrl = FixedKLController(init_kl_coef=0.0)
            print("KL is disabled, no KL metrics will be logged. Please set `kl_coef=0` to log KL metrics.")
        else:
            self.use_reference_policy = True
            self.kl_ctrl = get_kl_controller(config.algorithm)

        if config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        else:
            self.use_critic = False

        if config.algorithm.adv_estimator not in list(AdvantageEstimator):
            raise NotImplementedError(f"Unknown advantage estimator: {config.algorithm.adv_estimator}.")
        """
        if config.data.rollout_batch_size % config.worker.actor.global_batch_size != 0:
            
            raise ValueError("Rollout batch size must be divisible by actor global batch size.")
        """
        if (
            config.data.rollout_batch_size * config.worker.rollout.n
        ) % config.worker.actor.micro_batch_size_per_device_for_experience != 0:
            raise ValueError(
                "Rollout batch size * rollout.n must be divisible by actor micro batch size for experience."
            )

        if self.use_critic:
            if config.data.rollout_batch_size % config.worker.critic.global_batch_size != 0:
                raise ValueError("Rollout batch size must be divisible by critic global batch size.")

            if (
                config.data.rollout_batch_size * config.worker.rollout.n
            ) % config.worker.critic.micro_batch_size_per_device_for_experience != 0:
                raise ValueError(
                    "Rollout batch size * rollout.n must be divisible by critic micro batch size for experience."
                )
        """
        if (
            config.algorithm.adv_estimator in (AdvantageEstimator.GRPO, AdvantageEstimator.RLOO)
            and config.worker.rollout.n == 1
        ):
            raise ValueError("GRPO and RLOO algorithm need `config.worker.rollout.n > 1`.")
        """
        if config.trainer.max_steps is not None:
            self.training_steps = config.trainer.max_steps
        elif config.data.mini_rollout_batch_size is not None:
            num_examples = len(train_dataloader) * config.data.mini_rollout_batch_size
            self.training_steps = num_examples // config.data.rollout_batch_size * config.trainer.total_epochs
        else:
            self.training_steps = len(train_dataloader) * config.trainer.total_epochs

        config.worker.actor.optim.training_steps = self.training_steps
        config.worker.critic.optim.training_steps = self.training_steps
        print(f"Total training steps: {self.training_steps}")

        self.use_profiler_driver = False
        if self.use_profiler_driver:
            self.profiler_logdir = "/workspace/Long-RL1/log4_driver"


    def init_workers(self) -> None:
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRolloutRef)
            actor_rollout_ref_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRolloutRef], config=self.config, role="actor_rollout_ref"
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout_ref"] = actor_rollout_ref_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config, role="critic"
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create a reward model if reward_fn is None
        if self.use_reward_model:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RewardModel], config=self.config, role="reward"
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg: Dict[str, FSDPWorker] = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reward_model:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_ref_wg = all_wg["actor_rollout_ref"]
        self.actor_rollout_ref_wg.init_model()



    def init_workers_dis(self) -> None:
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.RolloutRef)
        rollout_ref_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.RolloutRef], config=self.config, role="rollout_ref"
        )
        self.resource_pool_to_cls[resource_pool]["rollout_ref"] = rollout_ref_cls

        resource_pool = self.resource_pool_manager.get_resource_pool(Role.Actor)
        actor_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.Actor], config=self.config, role="actor"
        )
        self.resource_pool_to_cls[resource_pool]["actor"] = actor_cls

        


        all_wg: Dict[str, FSDPWorker] = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.rollout_ref_wg = all_wg["rollout_ref"]
        self.actor_wg = all_wg["actor"]

        master_addr = "192.158.0.15"
        master_port = 29400

        # 组大小
        n_actor = self.actor_wg.world_size
        n_roll  = self.rollout_ref_wg.world_size
        world_size = n_actor + n_roll

        # 全局 rank 规划
        actor_ranks   = list(range(0, n_actor))
        rollout_ranks = list(range(n_actor, n_actor + n_roll))

        # local_rank 规划（简单版本：按每节点 GPU 数取模；如果两个组分布在不同节点且每节点 GPU 数不同，建议改为 RAY_LOCAL_RANK 方案——见下）
        gpu_num_per_node = self.config.trainer.n_gpus_per_node
        actor_local  = [i % gpu_num_per_node for i in range(n_actor)]
        roll_local   = [i % gpu_num_per_node for i in range(n_roll)]

        # 统一下发 PG 参数（execute_all_sync 支持把列表按 index 分发）
        refs = []
        for i, w in enumerate(self.actor_wg.workers):
            refs.append(w.actor_setup_dist.remote(
                rank=actor_ranks[i],
                world_size=world_size,
                master_addr=master_addr,
                master_port=master_port,
                local_rank=actor_local[i],
                actor_group_ranks = actor_ranks,
                rollout_ref_group_ranks = rollout_ranks  # actor 组内互通 + rollout 组内互通 + actor-rollout 组间互通
            ))
        for i, w in enumerate(self.rollout_ref_wg.workers):
            refs.append(w.rollout_ref_setup_dist.remote(
                rank=rollout_ranks[i],
                world_size=world_size,
                master_addr=master_addr,
                master_port=master_port,
                local_rank=roll_local[i],
                actor_group_ranks=actor_ranks,
                rollout_ref_group_ranks=rollout_ranks  # actor 组内互通 + rollout 组内互通 + actor-rollout 组间互通
            ))


        ray.get(refs)
        self.rollout_ref_wg.init_model()
        if self.disco:
            self.actor_wg.init_model_disco()
        else:
            self.actor_wg.init_model()
        
        
        
        
    def _save_checkpoint(self) -> None:
        # path: {save_checkpoint_path}/global_step_{global_step}/{actor,critic}
        if self.val_reward_score > self.best_val_reward_score:
            self.best_val_reward_score = self.val_reward_score
            self.best_global_step = self.global_step

        remove_obsolete_ckpt(
            self.config.trainer.save_checkpoint_path,
            self.global_step,
            self.best_global_step,
            self.config.trainer.save_limit,
        )
        folder_path = os.path.join(self.config.trainer.save_checkpoint_path, f"global_step_{self.global_step}")
        actor_path = os.path.join(folder_path, "actor")
        self.actor_wg.save_checkpoint(actor_path, save_model_only=self.config.trainer.save_model_only)

        if self.use_critic:
            critic_path = os.path.join(folder_path, "critic")
            self.critic_wg.save_checkpoint(critic_path, save_model_only=self.config.trainer.save_model_only)

        dataloader_path = os.path.join(folder_path, "dataloader.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_path)

        checkpointer_tracker_info = {
            "best_global_step": self.best_global_step,
            "best_val_reward_score": round(self.best_val_reward_score, 4),
            "last_global_step": self.global_step,
            "last_actor_path": os.path.abspath(actor_path),
        }
        checkpointer_tracker_path = os.path.join(self.config.trainer.save_checkpoint_path, CHECKPOINT_TRACKER)
        with open(checkpointer_tracker_path, "w") as f:
            json.dump(checkpointer_tracker_info, f, ensure_ascii=False, indent=2)

    def _load_checkpoint(self) -> None:
        if self.config.trainer.load_checkpoint_path is None:
            return

        step_file = os.path.join(self.config.trainer.load_checkpoint_path, "checkpoint_tracker.json")
        if os.path.exists(step_file):
            load_step = json.load(open(step_file))["last_global_step"]
            self.config.trainer.load_checkpoint_path = os.path.join(self.config.trainer.load_checkpoint_path, "global_step_%d"%load_step)

        if "global_step_" not in self.config.trainer.load_checkpoint_path.strip(os.path.sep).split(os.path.sep)[-1]:
            raise ValueError("`load_checkpoint_path` should end with `global_step_*`.")

        print(f"Load from checkpoint: {self.config.trainer.load_checkpoint_path}.")
        self.global_step = int(self.config.trainer.load_checkpoint_path.strip(os.path.sep).split("global_step_")[-1])
        actor_path = os.path.join(self.config.trainer.load_checkpoint_path, "actor")
        self.actor_wg.load_checkpoint(actor_path)
        if self.use_critic:
            critic_path = os.path.join(self.config.trainer.load_checkpoint_path, "critic")
            self.critic_wg.load_checkpoint(critic_path)

        dataloader_path = os.path.join(self.config.trainer.load_checkpoint_path, "dataloader.pt")
        if os.path.exists(dataloader_path):
            dataloader_state_dict = torch.load(dataloader_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"No dataloader state found at {dataloader_path}, will start from scratch.")

    def _maybe_log_val_generations(
        self, inputs: List[str], outputs: List[str], labels: List[str], scores: List[float]
    ) -> None:
        """Log a table of validation samples"""
        if self.config.trainer.val_generations_to_log <= 0:
            return

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, labels, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        samples = samples[: self.config.trainer.val_generations_to_log]
        self.logger.log_generation(samples, self.global_step)

    def _validate(self) -> Dict[str, Any]:
        reward_tensor_lst = []
        # Lists to collect samples for the table
        sample_inputs, sample_outputs, sample_labels, sample_scores = [], [], [], []
        reward_metrics_lst = defaultdict(list)
        print("Start validation...")

        if not self.diffusion:
            self.actor_rollout_ref_wg.prepare_rollout_engine()
        print("***len(val_dataloader)***", len(self.val_dataloader))
        for idx, batch_dict in enumerate(self.val_dataloader):
            test_batch = DataProto.from_single_dict(batch_dict)

            if self.diffusion:
                # For diffusion models, pop embedding-related keys
                test_gen_batch = test_batch.pop(
                    batch_keys=["prompt_embeds", "pooled_prompt_embeds", "negative_prompt_embeds",
                                "negative_pooled_prompt_embeds"]
                )
                repeat_times = self.config.worker.rollout.val_override_config.get("n", 1)
                test_gen_batch.meta_info = self.config.worker.rollout.val_override_config
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                )
                repeat_times = self.config.worker.rollout.val_override_config.get("n", 1)
                test_gen_batch.meta_info = self.config.worker.rollout.val_override_config
                test_gen_batch.meta_info["min_pixels"] = self.config.data.min_pixels
                test_gen_batch.meta_info["max_pixels"] = self.config.data.max_pixels

            if not self.diffusion:
                test_gen_batch, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_ref_wg.world_size)
                test_output_gen_batch = self.actor_rollout_ref_wg.generate_sequences(test_gen_batch)
                test_output_gen_batch = unpad_dataproto(test_output_gen_batch, pad_size=pad_size * repeat_times)
            else:
                # For diffusion, directly generate without padding/unpadding
                test_output_gen_batch = self.rollout_ref_wg.generate_sequences(test_gen_batch)

            # repeat to align with repeated responses in rollout
            if not self.diffusion:
                test_batch = test_batch.repeat(repeat_times=repeat_times, interleave=True)
            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            reward_tensor, reward_metrics = ray.get(self.val_reward_fn.compute_reward.remote(test_batch))

            # store generations
            if not self.diffusion:
                input_ids = test_batch.batch["prompts"]
                input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
                output_ids = test_batch.batch["responses"]
                output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            else:
                # For diffusion, handle differently based on what's available
                # Assume prompt_text and generated images are available in the batch
                if "text" in test_batch.non_tensor_batch:
                    input_texts = test_batch.non_tensor_batch["text"].tolist()
                else:
                    # Fallback to placeholder if no text prompts available
                    input_texts = [f"Diffusion prompt {i}" for i in range(len(test_batch))]

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_inputs.extend(input_texts)
            sample_scores.extend(scores)
            if not self.diffusion:
                sample_outputs.extend(output_texts)
                sample_labels.extend(test_batch.non_tensor_batch["ground_truth"].tolist())

            reward_tensor_lst.append(reward_tensor)
            for key, value in reward_metrics.items():
                reward_metrics_lst[key].extend(value)

        if not self.diffusion:
            self.actor_rollout_ref_wg.release_rollout_engine()

        self._maybe_log_val_generations(sample_inputs, sample_outputs, sample_labels, sample_scores)
        self.val_reward_score = torch.cat(reward_tensor_lst, dim=0).sum(-1).mean().item()
        val_reward_metrics = {f"val/{key}_reward": value for key, value in reduce_metrics(reward_metrics_lst).items()}
        print("Finish validation.")
        return {"val/reward_score": self.val_reward_score, **val_reward_metrics}

    def _balance_batch(self, batch: DataProto, metrics: Dict[str, Any], logging_prefix: str = "global_seqlen") -> None:
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_ref_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)
    
    def _make_batch_data(self, metrics: Dict[str, Any]) -> DataProto:
        batch = None
        all_metrics = defaultdict(list)
        num_try_make_batch = 0
        print("Start generating batch...")
        while True:
            num_try_make_batch += 1
            try:
                batch_dict = next(self.data_iterator)
            except StopIteration:
                self.data_iterator = iter(self.train_dataloader)
                batch_dict = next(self.data_iterator)

            meta_info = {"min_pixels": self.config.data.min_pixels, "max_pixels": self.config.data.max_pixels}
            new_batch: DataProto = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
            if self.diffusion:
                gen_batch = new_batch.pop(batch_keys=["prompt_embeds", "pooled_prompt_embeds", "negative_prompt_embeds", "negative_pooled_prompt_embeds"])
            else:
                # pop those keys for generation
                gen_batch = new_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "ground_truth"],
                    meta_info_keys=["min_pixels", "max_pixels"],
                )

            # generate a batch
            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)

            if self.config.algorithm.adv_estimator == "remax":
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["temperature"] = 0
                gen_baseline_batch.meta_info["n"] = 1
                gen_baseline_output = self.actor_rollout_ref_wg.generate_sequences(gen_baseline_batch)

                new_batch = new_batch.union(gen_baseline_output)
                reward_baseline_tensor, _ = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                new_batch.batch["reward_baselines"] = reward_baseline_tensor
                del gen_baseline_batch, gen_baseline_output

            new_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
            )
            # repeat to align with repeated responses in rollout
            if not self.diffusion:
                new_batch = new_batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
            new_batch = new_batch.union(gen_batch_output)

            # filter group
            if self.config.algorithm.online_filtering:
                reward_tensor, reward_metrics = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                new_batch.batch["token_level_scores"] = reward_tensor
                for k, v in reward_metrics.items():
                    all_metrics[k].extend(v)

                filter_scores = reward_metrics[self.config.algorithm.filter_key]
                uids = new_batch.non_tensor_batch["uid"]
                uid2scores = defaultdict(list)
                for uid, score in zip(uids, filter_scores):
                    uid2scores[uid].append(score)

                uid2mean = {uid: np.mean(scores) for uid, scores in uid2scores.items()}
                kept_uids = [
                    uid
                    for uid, avg_score in uid2mean.items()
                    if avg_score > self.config.algorithm.filter_low and avg_score < self.config.algorithm.filter_high
                ]
                kept_sample_idxs = [idx for idx, uid in enumerate(uids) if uid in kept_uids]
                if len(kept_sample_idxs) > 0:
                    new_batch = new_batch[kept_sample_idxs]

            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch
            current_batch_size = len(batch) // self.config.worker.rollout.n
            rollout_batch_size = self.config.data.rollout_batch_size
            if current_batch_size < rollout_batch_size:
                print(f"{current_batch_size=} < {rollout_batch_size=}")
                max_try_make_batch = self.config.trainer.max_try_make_batch
                if max_try_make_batch <= 0 or num_try_make_batch < max_try_make_batch:
                    print(f"{num_try_make_batch=}. Continue generating...")
                else:
                    raise ValueError(
                        f"{num_try_make_batch=} >= {max_try_make_batch=}. Generated too many. Please check your data."
                    )
            else:
                print(f"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.")
                if self.config.algorithm.online_filtering:
                    metrics.update({f"reward/{k}": v for k, v in reduce_metrics(all_metrics).items()})

                return batch[: self.config.data.rollout_batch_size * self.config.worker.rollout.n]




    def _make_batch_data_dis(self, metrics: Dict[str, Any]) -> DataProto:
        batch = None
        all_metrics = defaultdict(list)
        num_try_make_batch = 0
        print("Start generating batch...")
        while True:
            num_try_make_batch += 1
            try:
                batch_dict = next(self.data_iterator)
            except StopIteration:
                self.data_iterator = iter(self.train_dataloader)
                batch_dict = next(self.data_iterator)

            meta_info = {"min_pixels": self.config.data.min_pixels, "max_pixels": self.config.data.max_pixels}
            new_batch: DataProto = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
            if self.diffusion:
                gen_batch = new_batch.pop(batch_keys=["prompt_embeds", "pooled_prompt_embeds", "negative_prompt_embeds", "negative_pooled_prompt_embeds"])
            else:
                # pop those keys for generation
                gen_batch = new_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "ground_truth"],
                    meta_info_keys=["min_pixels", "max_pixels"],
                )

            # generate a batch
            gen_batch_output = self.rollout_ref_wg.generate_sequences(gen_batch)

            if self.config.algorithm.adv_estimator == "remax":
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["temperature"] = 0
                gen_baseline_batch.meta_info["n"] = 1
                gen_baseline_output = self.rollout_ref_wg.generate_sequences(gen_baseline_batch)

                new_batch = new_batch.union(gen_baseline_output)
                reward_baseline_tensor, _ = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))
                new_batch.batch["reward_baselines"] = reward_baseline_tensor
                del gen_baseline_batch, gen_baseline_output

            new_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
            )
            # repeat to align with repeated responses in rollout
            if not self.diffusion:
                new_batch = new_batch.repeat(repeat_times=self.config.worker.rollout.n, interleave=True)
            new_batch = new_batch.union(gen_batch_output)

            # filter group
            if self.config.algorithm.online_filtering:
                reward_tensor, reward_metrics = ray.get(self.reward_fn.compute_reward.remote(new_batch))
                new_batch.batch["token_level_scores"] = reward_tensor
                for k, v in reward_metrics.items():
                    all_metrics[k].extend(v)

                filter_scores = reward_metrics[self.config.algorithm.filter_key]
                uids = new_batch.non_tensor_batch["uid"]
                uid2scores = defaultdict(list)
                for uid, score in zip(uids, filter_scores):
                    uid2scores[uid].append(score)

                uid2mean = {uid: np.mean(scores) for uid, scores in uid2scores.items()}
                kept_uids = [
                    uid
                    for uid, avg_score in uid2mean.items()
                    if avg_score > self.config.algorithm.filter_low and avg_score < self.config.algorithm.filter_high
                ]
                kept_sample_idxs = [idx for idx, uid in enumerate(uids) if uid in kept_uids]
                if len(kept_sample_idxs) > 0:
                    new_batch = new_batch[kept_sample_idxs]

            batch = DataProto.concat([batch, new_batch]) if batch is not None else new_batch
            print("batch size in make batch data is", len(batch))
            current_batch_size = len(batch) // self.config.worker.rollout.n
            rollout_batch_size = self.config.data.rollout_batch_size
            if current_batch_size < rollout_batch_size:
                print(f"{current_batch_size=} < {rollout_batch_size=}")
                max_try_make_batch = self.config.trainer.max_try_make_batch
                if max_try_make_batch <= 0 or num_try_make_batch < max_try_make_batch:
                    print(f"{num_try_make_batch=}. Continue generating...")
                else:
                    raise ValueError(
                        f"{num_try_make_batch=} >= {max_try_make_batch=}. Generated too many. Please check your data."
                    )
            else:
                print(f"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.")
                if self.config.algorithm.online_filtering:
                    metrics.update({f"reward/{k}": v for k, v in reduce_metrics(all_metrics).items()})

                return batch[: self.config.data.rollout_batch_size * self.config.worker.rollout.n]
    


    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        init_steps = 0
        progress_bar = tqdm(
            range(0, 100000),
            initial=init_steps,
            desc="Steps",
            # Only show the progress bar once on each machi
        )


        step_times = deque(maxlen=100)

        # todo future
        for epoch in range(1):
            

            for step in range(init_steps+1, self.config.trainer.max_train_steps+1):
                start_time = time.time()
                if step % self.config.trainer.checkpointing_steps == 0:
                    save_checkpoint(self.actor_rollout_ref_wg.transformer, 0, self.config.trainer.output_dir,
                                    step, epoch)
                    dist.barrier()

                (
                    encoder_hidden_states,
                    encoder_attention_mask,
                    caption,
                ) =  next(iter(self.train_dataloader))
                batch_dict = {
                    "encoder_hidden_states": encoder_hidden_states,
                    "encoder_attention_mask": encoder_attention_mask,
                }
                meta_info = {"caption": caption}
                new_batch = DataProto.from_single_dict(batch_dict, meta_info=meta_info)


                batch = self.actor_rollout_ref_wg.generate_sequences(new_batch)
                print("batch after gen is", batch)
                print("vq reward is", batch.batch["vq_rewards"])
                print("vq reward is", batch["vq_rewards"])
                output =  self.actor_rollout_ref_wg.update_actor(batch)
                step_time = time.time() - start_time
                step_times.append(step_time)
                avg_step_time = sum(step_times) / len(step_times)
        
                progress_bar.set_postfix(
                    {
                      
                        "step_time": f"{step_time:.2f}s",
                    
                    }
                )
                progress_bar.update(1)
                
                
       


    def fit_dis(self):
        init_steps = 0
        progress_bar = tqdm(
            range(0, 100000),
            initial=init_steps,
            desc="Steps",
            # Only show the progress bar once on each machi
        )


        step_times = deque(maxlen=100)

        # todo future
        for epoch in range(1):
            

            for step in range(init_steps+1, self.config.trainer.max_train_steps+1):
                """
                refs = []
                sync_start = time.time()
                refs += self.rollout_ref_wg.execute_all_async("rollout_ref_sync_transformer_gdr_with_relay", chunk_mb=256)
                refs += self.actor_wg.execute_all_async("actor_sync_transformer_gdr_with_relay",    chunk_mb=256)
                sync_end = time.time()
                ray.get(refs)
                print(f"synccccccccc time: {sync_end - sync_start}")
                """
                start_time = time.time()
                if step % self.config.trainer.checkpointing_steps == 0:
                    save_checkpoint(self.actor_wg.transformer, 0, self.config.trainer.output_dir,
                                    step, epoch)
                    dist.barrier()

                (
                    encoder_hidden_states,
                    encoder_attention_mask,
                    caption,
                ) =  next(iter(self.train_dataloader))
                batch_dict = {
                    "encoder_hidden_states": encoder_hidden_states,
                    "encoder_attention_mask": encoder_attention_mask,
                }
                meta_info = {"caption": caption}
                new_batch = DataProto.from_single_dict(batch_dict, meta_info=meta_info)


                batch = self.rollout_ref_wg.generate_sequences(new_batch)
                output =  self.actor_wg.update_actor(batch)
                step_time = time.time() - start_time
                step_times.append(step_time)
                avg_step_time = sum(step_times) / len(step_times)
        
                progress_bar.set_postfix(
                    {
                      
                        "step_time": f"{step_time:.2f}s",
                    
                    }
                )
                progress_bar.update(1)
        
    def fit_pipelined_single_window(
        self,
        *,
        chunk_samples: int = 1,         # 每个小块的样本数（与你的 rollout worker 数一致）
        global_update_samples: int = 32,# 一个窗口内累计到这个样本数再 step
        do_gdr_sync: bool = True,       # 每个窗口开始是否做一次 GDR Relay 同步（扩散权重直写）
    ):
        """
        单窗口流水线（扩散版）：
        - 一个“窗口”包含 global_update_samples 个样本（例如 32）
        - 每个窗口被切成 chunks_per_update = global_update_samples // chunk_samples 个小块（例如 4 个 8）
        - 流水线节奏：第 i 个小块在做 reward/old/ref/values + accumulate 的同时，异步生成第 i+1 个小块
        - 严格保证：窗口内 in-flight 生成任务最多为 1；不跨窗口预取
        """

        assert self.diffusion, "This pipelined trainer is implemented for diffusion=True."
        assert global_update_samples % chunk_samples == 0, \
            f"global_update_samples({global_update_samples}) must be divisible by chunk_samples({chunk_samples})."
        chunks_per_update = (global_update_samples // chunk_samples) //8

        # 日志、进度、检查点初始化
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        self.global_step = 0
        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)
        self._load_checkpoint()
        main_tqdm.update(self.global_step)

        # 校验：扩散路径常用的数据键
        _DIFF_PROMPT_KEYS = [
            "prompt_embeds", "pooled_prompt_embeds",
            "negative_prompt_embeds", "negative_pooled_prompt_embeds"
        ]

        # —— 小工具：从 dataloader 取 chunk_samples 条样本，并拆成 (host_batch, gen_inputs) —— #
        def _next_gen_chunk_prompts(num_samples: int):
            items = []
            while len(items) < num_samples:
                try:
                    item = next(self.data_iterator)
                except StopIteration:
                    self.data_iterator = iter(self.train_dataloader)
                    item = next(self.data_iterator)
                items.append(item)
            # concat 成 DataProto
            meta = {"min_pixels": self.config.data.min_pixels, "max_pixels": self.config.data.max_pixels}
            dp_list = [DataProto.from_single_dict(d, meta_info=meta) for d in items]
            print(f"Fetched {len(dp_list)} samples for generation chunk.")
            new_batch = DataProto.concat(dp_list)
            # 扩散：gen_inputs 仅保留 prompt 相关嵌入
            gen_inputs = new_batch.pop(batch_keys=_DIFF_PROMPT_KEYS)
            return new_batch, gen_inputs

        # —— 小工具：把生成结果 union 回去，打上 uid，返回可用于后续 reward/logprob 的 batch —— #
        def _build_batch_from_gen(host_batch: DataProto, gen_out: DataProto) -> DataProto:
            host_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(host_batch.batch))], dtype=object
            )
            return host_batch.union(gen_out)

        # —— 小工具：并发发起 reward / old / ref / values —— #
        def _launch_async_metrics(batch: DataProto):
            futures = {}
            if not self.diffusion:
                futures["old"] = self.actor_wg.execute_all_async("actor_compute_log_probs", batch)
            futures["reward"] = self.reward_fn.compute_reward.remote(batch)
            if self.use_reference_policy:
                futures["ref"] = self.rollout_ref_wg.compute_ref_log_probs_asyn(batch)
            if self.use_critic:
                futures["val"] = self.critic_wg.execute_all_async("critic_compute_values", batch)
            return futures

        # —— 小工具：收集 futures，合并进 batch，做 KL/优势（扩散版） —— #
        def _gather_and_finalize_batch(batch: DataProto, futures: dict):
            # 1) 奖励
            reward_tensor, reward_metrics = ray.get(futures["reward"])
            batch.batch["token_level_scores"] = reward_tensor  # (bs, 1)
            metrics = {f"reward/{k}": v for k, v in reduce_metrics(reward_metrics).items()}

            # 2) old / ref / values（都是 DataProto 或张量，再 union）
            if futures.get("old") is not None:
                old_dp = ray.get(futures["old"])
                batch = batch.union(old_dp)
            if futures.get("ref") is not None:
                ref_dp = futures["ref"].get()
                
                if isinstance(ref_dp, list):
                    ref_dp = DataProto.concat(ref_dp) 
                
                batch = batch.union(ref_dp)
            if futures.get("val") is not None:
                val_dp = ray.get(futures["val"])
                batch = batch.union(val_dp)

            # 3) KL 处理：扩散中通常在 update_policy_diffusion 里用 prev_sample_mean 做 KL loss
            #    如果启用了 use_kl_loss=True，这里不提前惩罚 reward，统一在 actor accumulate 里处理；
            #    如果禁用 use_kl_loss，则直接把 scores 作为 rewards。
            if not self.config.algorithm.use_kl_loss and self.use_reference_policy:
                # 扩散下也允许把 KL 作为 reward 惩罚（很少这么用）；如用，ref/old 应已在 'old/ref' 中
                batch, klm = apply_kl_penalty(batch, self.kl_ctrl, self.config.algorithm.kl_penalty)
                metrics.update(klm)
            else:
                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

            # 4) 优势：扩散用 compute_advantage_diffusion（GRPO/RLOO 之类）
            batch = compute_advantage_diffusion(
                batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
            )
            return batch, metrics

        def _normalize_step_metrics(ret):
            """ret 可能是 DataProto 或 List[DataProto]，统一转成普通 dict"""
            import numpy as np

            def to_dict(dp):
                # 你的 step_actor 返回的是 DataProto(non_tensor_batch=...), 取出来就是 dict
                return dp.non_tensor_batch if hasattr(dp, "non_tensor_batch") else dp

            if isinstance(ret, list):
                # List[DataProto] -> 聚合（取均值或取第一个）
                dicts = [to_dict(x) for x in ret]
                merged = {}
                for d in dicts:
                    for k, v in d.items():
                        # v 可能是 np.array([value])，先取标量
                        if isinstance(v, (list, tuple)) and len(v) == 1:
                            v = v[0]
                        if hasattr(v, "item"):
                            v = v.item()
                        merged.setdefault(k, []).append(v)
                # 聚合（均值或取 rank0）
                merged = {k: float(np.mean(vals)) for k, vals in merged.items()}
                return merged
            else:
                # 单个 DataProto
                d = to_dict(ret)
                norm = {}
                for k, v in d.items():
                    if isinstance(v, (list, tuple)) and len(v) == 1:
                        v = v[0]
                    if hasattr(v, "item"):
                        v = v.item()
                    norm[k] = float(v)
                return norm

        # 预热：剖析器/归一化 dtype、数据迭代器
        self.data_iterator = iter(self.train_dataloader)
        self.rollout_ref_wg.prof_start(wait=1, warmup=1, active=1, repeat=1)
        self.actor_wg.prof_start(wait=1, warmup=1, active=1, repeat=1)
        # 扩散：把 rollout.pipeline.transformer 浮点 dtype 统一（一次即可，也可按你需要每窗口做）
        self.rollout_ref_wg.normalize_pipeline_dtype()
        start_time = 0
        end_time = 0
        # ============ 主训练循环（按“窗口”步进） ============ #
        while self.global_step < self.training_steps:
            # （可选）窗口开始：做一次 GDR 直写同步，保证 rollout 用到最新 actor 权重
            if self.global_step == 1:
                start_time = time.time()
            if self.global_step ==3:
                end_time = time.time()
                with open("/workspace/Long-RL1/output_pipe.txt", "a") as f:
                    sys.stdout = f  # 重定向标准输出到文件
                    print("two steps time",end_time-start_time)
                    sys.stdout = sys.__stdout__  # 恢复标准输出
            if do_gdr_sync:
                refs = []
                refs += self.rollout_ref_wg.execute_all_async("rollout_ref_sync_transformer_gdr_with_relay", chunk_mb=256)
                refs += self.actor_wg.execute_all_async("actor_sync_transformer_gdr_with_relay", chunk_mb=256)
                ray.get(refs)
            
            # 1) 预取第一个 chunk（异步）——只保留一个 slot，保证 in-flight 生成=1
            next_host, next_gen_in = _next_gen_chunk_prompts(chunk_samples)
            
            #next_gen_ref = self.rollout_ref_wg.execute_all_async("rollout_ref_generate_sequences", next_gen_in)
            first_time = time.time()
            next_gen_ref = self.rollout_ref_wg.generate_sequences_asyn(next_gen_in)
            

            # 窗口内累加的小块计数
            acc_chunks = 0
            window_metrics_accum = {}
            actor_handles = []
            for i in range(chunks_per_update):
                print(f"Window {self.global_step}, chunk {i+1}/{chunks_per_update} ...")
                # 2) 拿回当前 in-flight 生成结果（消费掉 → in-flight=0）
                """
                ready_refs, _ = ray.wait(next_gen_ref, num_returns=1)
                
                gen_out = ray.get(ready_refs[0])
                """
                
                gen_out = next_gen_ref.get()
                if i==0:
                    second_time = time.time()
                    print("one chunk time",second_time-first_time)

                batch_i = _build_batch_from_gen(next_host, gen_out)

                # 3) 并发发起 reward/old/ref/values
                futures_i = _launch_async_metrics(batch_i)

                # 4) 立刻预取下一块（只保留一个 in-flight 生成 → in-flight=1）
                if i < chunks_per_update - 1:
                    next_host, next_gen_in = _next_gen_chunk_prompts(chunk_samples)
                    next_gen_ref = self.rollout_ref_wg.generate_sequences_asyn(next_gen_in)

                # 5) 等 metrics → KL/优势（扩散版）→ 累积反传（不 step）
                batch_i_ready, metrics_i = _gather_and_finalize_batch(batch_i, futures_i)

                # critic（可选）：建议也做 accumulate_critic，以与 actor 对齐
                if self.use_critic:
                    self.critic_wg.accumulate_critic.remote(batch_i_ready)

                # actor：只反传不 step（扩散下调用你的 accumulate 实现）
                actor_handles.append(self.actor_wg.accumulate_actor_asyn(batch_i_ready))
                acc_chunks += 1
                # 可以在 window_metrics_accum 里简单聚合一下指标（示意：取最后一次为主）
                window_metrics_accum.update(metrics_i)

            # 6) 窗口结束：统一 step 一次
            for fut in actor_handles:
                fut.get()
            actor_step_ret = self.actor_wg.step_actor()  # 注意不是 remote，这里按你的封装风格来
            actor_step_metrics = _normalize_step_metrics(actor_step_ret)
            window_metrics_accum.update(actor_step_metrics)
            if self.use_critic:
                critic_step_metrics = self.critic_wg.step_critic()
                window_metrics_accum.update(critic_step_metrics)

            # 7) 记录 + 进度（你也可以补上 compute_*_metrics；扩散通常没有 token-level timing）
            self.logger.log(data=window_metrics_accum, step=self.global_step)
            main_tqdm.update()
            self.rollout_ref_wg.prof_step()
            self.actor_wg.prof_step()

            self.global_step += 1

            # 验证 / 保存（沿用你原逻辑）

            if (
                self.val_reward_fn is not None
                and self.config.trainer.val_freq > 0
                and self.global_step % self.config.trainer.val_freq == 0
            ):
                val_metrics = self._validate()
                self.logger.log(data=val_metrics, step=self.global_step)

            if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                self._save_checkpoint()

        # 收尾
        self.rollout_ref_wg.prof_stop()
        self.actor_wg.prof_stop()
        # 最后一次的校验与保存
        if self.val_reward_fn is not None:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)
        self._save_checkpoint()



    def fit_pipelined_single_window_disco(
        self,
        *,
        chunk_samples: int = 1,         # 每个小块的样本数（与你的 rollout worker 数一致）
        global_update_samples: int = 32,# 一个窗口内累计到这个样本数再 step
        do_gdr_sync: bool = True,       # 每个窗口开始是否做一次 GDR Relay 同步（扩散权重直写）
    ):
        """
        单窗口流水线（扩散版）：
        - 一个“窗口”包含 global_update_samples 个样本（例如 32）
        - 每个窗口被切成 chunks_per_update = global_update_samples // chunk_samples 个小块（例如 4 个 8）
        - 流水线节奏：第 i 个小块在做 reward/old/ref/values + accumulate 的同时，异步生成第 i+1 个小块
        - 严格保证：窗口内 in-flight 生成任务最多为 1；不跨窗口预取
        """

        assert self.diffusion, "This pipelined trainer is implemented for diffusion=True."
        assert global_update_samples % chunk_samples == 0, \
            f"global_update_samples({global_update_samples}) must be divisible by chunk_samples({chunk_samples})."
        chunks_per_update = (global_update_samples // chunk_samples) //8

        # 日志、进度、检查点初始化
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        self.global_step = 0
        main_tqdm = tqdm(range(self.training_steps), desc="Running step", position=0)
        self._load_checkpoint()
        main_tqdm.update(self.global_step)
        from verl.protocol import DataProtoFuture
        # 校验：扩散路径常用的数据键
        _DIFF_PROMPT_KEYS = [
            "prompt_embeds", "pooled_prompt_embeds",
            "negative_prompt_embeds", "negative_pooled_prompt_embeds"
        ]

        # —— 小工具：从 dataloader 取 chunk_samples 条样本，并拆成 (host_batch, gen_inputs) —— #
        @ray.remote
        def _next_gen_chunk_prompts(num_samples: int):
            items = []
            while len(items) < num_samples:
                try:
                    item = next(self.data_iterator)
                    print("next item obtained")
                except StopIteration:
                    self.data_iterator = iter(self.train_dataloader)
                    item = next(self.data_iterator)
                items.append(item)
            # concat 成 DataProto
            meta = {"min_pixels": self.config.data.min_pixels, "max_pixels": self.config.data.max_pixels}
            dp_list = [DataProto.from_single_dict(d, meta_info=meta) for d in items]
            new_batch = DataProto.concat(dp_list)
            # 扩散：gen_inputs 仅保留 prompt 相关嵌入
            gen_inputs = new_batch.pop(batch_keys=_DIFF_PROMPT_KEYS)
            return new_batch, gen_inputs

        def _make_batch_prompts(num_batches: int, num_samples: int):
            micro_batches = []
            (
                encoder_hidden_states,
                encoder_attention_mask,
                caption,
            ) =  next(iter(self.train_dataloader))  
            device = encoder_hidden_states.device     
            if self.config.rollout.num_generations % self.rollout_ref_wg.world_size !=0:
                if self.configtrainer.train_batch_size % self.rollout_ref_wg.world_size !=0:
                    raise ValueError("can't find the proper dimension to divide the data")
                else:
                    batch_num = self.config.trainer.train_batch_size // self.rollout_ref_wg.world_size
                    for i in range(batch_num):
                        batch_dict = {
                            "encoder_hidden_states": encoder_hidden_states[i*self.rollout_ref_wg.world_size: (i+1)*self.rollout_ref_wg.world_size],
                            "encoder_attention_mask": encoder_attention_mask[i*self.rollout_ref_wg.world_size: (i+1)*self.rollout_ref_wg.world_size],
                        }
                        meta_info = {"caption": caption[i*self.rollout_ref_wg.world_size: (i+1)*self.rollout_ref_wg.world_size]}
                        new_batch = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
                        micro_batches.append(new_batch)
            else:
                for i in range(self.config.trainer.train_batch_size):
                    batch_num_gen = self.config.rollout.num_generations // self.rollout_ref_wg.world_size
                    for j in range(batch_num_gen):
                        seed = torch.arange(42 + j*self.rollout_ref_wg.world_size, 42 + (j+1)*self.rollout_ref_wg.world_size,device = device)
                        batch_dict = {
                            "encoder_hidden_states": encoder_hidden_states[i:i+1].repeat(self.rollout_ref_wg.world_size,1,1),
                            "encoder_attention_mask": encoder_attention_mask[i:i+1].repeat(self.rollout_ref_wg.world_size,1),
                            "seed": seed
                        }
                        meta_info = {"caption": caption[i:i+1].repeat(self.rollout_ref_wg.world_size)}
                        new_batch = DataProto.from_single_dict(batch_dict, meta_info=meta_info)
                        micro_batches.append(new_batch)

                          




            print("Start generating prompts")
            batches = []
            print("num_batches:", num_batches)
            for _ in range(num_batches):
                items = []
                while len(items) < num_samples:
                    try:
                        item = next(self.data_iterator)
                        print("next item obtained")
                    except StopIteration:
                        self.data_iterator = iter(self.train_dataloader)
                        item = next(self.data_iterator)
                    items.append(item)
                # concat 成 DataProto
                meta = {"min_pixels": self.config.data.min_pixels, "max_pixels": self.config.data.max_pixels}
                dp_list = [DataProto.from_single_dict(d, meta_info=meta) for d in items]
                new_batch = DataProto.concat(dp_list)
                # 扩散：gen_inputs 仅保留 prompt 相关嵌入
                gen_inputs = new_batch.pop(batch_keys=_DIFF_PROMPT_KEYS)
                batches.append(gen_inputs)
                print("the length of dp list:", len(dp_list))
            print("the length of batches:", len(batches))
            return batches





        def _normalize_step_metrics(ret):
            """ret 可能是 DataProto 或 List[DataProto]，统一转成普通 dict"""
            import numpy as np

            def to_dict(dp):
                # 你的 step_actor 返回的是 DataProto(non_tensor_batch=...), 取出来就是 dict
                return dp.non_tensor_batch if hasattr(dp, "non_tensor_batch") else dp

            if isinstance(ret, list):
                # List[DataProto] -> 聚合（取均值或取第一个）
                dicts = [to_dict(x) for x in ret]
                merged = {}
                for d in dicts:
                    for k, v in d.items():
                        # v 可能是 np.array([value])，先取标量
                        if isinstance(v, (list, tuple)) and len(v) == 1:
                            v = v[0]
                        if hasattr(v, "item"):
                            v = v.item()
                        merged.setdefault(k, []).append(v)
                # 聚合（均值或取 rank0）
                merged = {k: float(np.mean(vals)) for k, vals in merged.items()}
                return merged
            else:
                # 单个 DataProto
                d = to_dict(ret)
                norm = {}
                for k, v in d.items():
                    if isinstance(v, (list, tuple)) and len(v) == 1:
                        v = v[0]
                    if hasattr(v, "item"):
                        v = v.item()
                    norm[k] = float(v)
                return norm

        # 预热：剖析器/归一化 dtype、数据迭代器
        self.data_iterator = iter(self.train_dataloader)
        self.rollout_ref_wg.prof_start(wait=1, warmup=1, active=1, repeat=1)
        self.actor_wg.prof_start(wait=1, warmup=1, active=1, repeat=1)
        # 扩散：把 rollout.pipeline.transformer 浮点 dtype 统一（一次即可，也可按你需要每窗口做）
        self.rollout_ref_wg.normalize_pipeline_dtype()
        


        

        # ============ 主训练循环（按“窗口”步进） ============ #
        while self.global_step < self.training_steps:
            if self.global_step == 1:
                start_time = time.time()
            if self.global_step ==3:
                end_time = time.time()
                with open("/workspace/Long-RL1/output_disco.txt", "a") as f:
                    sys.stdout = f  # 重定向标准输出到文件
                    print("two steps time",end_time-start_time)
                    sys.stdout = sys.__stdout__  # 恢复标准输出
            # 建议：把这两个配额放到 config；这里示例写死
            window_metrics_accum = {}
            actor_batch_num   = getattr(self, "actor_batch_num", 2)
            rollout_batch_num = max(0, chunks_per_update - actor_batch_num)
            


            # 可选：把奖励、ref logprob、优势+KL 合并为一个远程函数，吃 future、出 future
            @ray.remote
            def finalize_and_advantage_remote(src: str, batch_dp, reward_fn,
                                            use_ref: bool, use_kl_loss: bool, adv_cfg, kl_ctrl, kl_penalty):
                # 1) 奖励
                if src == "actor":
                    print("finalize from actor")
                else:
                    print("finalize from rollout")
                if isinstance(batch_dp, DataProtoFuture):
                    batch_dp = batch_dp.get()   
                reward_tensor, reward_metrics = ray.get(reward_fn.compute_reward.remote(batch_dp))
                batch_dp.batch["token_level_scores"] = reward_tensor
                batch_dp.batch["token_level_rewards"] = reward_tensor
                if not use_kl_loss:
                    batch_dp.batch["token_level_rewards"] = reward_tensor

                # 2) 参考策略（可选）
                if use_ref:
                    
                    if src == "actor":
                        ref_dp = self.actor_wg.compute_ref_log_probs_asyn(batch_dp)  # 返回 DataProtoFuture
                    else:
                        ref_dp = self.rollout_ref_wg.compute_ref_log_probs_asyn(batch_dp)  # 返回 DataProtoFuture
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

            @ray.remote
            def get_reward(src: str, batch_dp, reward_fn,
                                             use_kl_loss: bool, ):
                # 1) 奖励
                
                if isinstance(batch_dp, DataProtoFuture):
                    batch_dp = batch_dp.get()   
                reward_tensor, reward_metrics = ray.get(reward_fn.compute_reward.remote(batch_dp))
                batch_dp.batch["token_level_scores"] = reward_tensor
                batch_dp.batch["token_level_rewards"] = reward_tensor
                if not use_kl_loss:
                    batch_dp.batch["token_level_rewards"] = reward_tensor

                return batch_dp
            

            @ray.remote(num_cpus=1)
            def after_ref(batch_dp, use_ref: bool, use_kl_loss: bool, adv_cfg, kl_ctrl, kl_penalty):
                
                batch_dp = batch_dp.get()  # 这里阻塞在 worker 侧，不占用控制器；你也可改成再包一层 remote
                

                # 3) KL 惩罚（如在 reward 层做）
                if (not use_kl_loss) and use_ref:
                    batch_dp, _ = apply_kl_penalty(batch_dp, kl_ctrl, kl_penalty)

                # 4) 优势（扩散专用）
                batch_dp = batch_dp.to("cpu")
                batch_dp = compute_advantage_diffusion(
                    batch_dp,
                    adv_estimator=adv_cfg["estimator"],
                    gamma=adv_cfg["gamma"],
                    lam=adv_cfg["lam"],
                )
                
                return batch_dp
            
            

                


            # ====== 一个窗口开始 ======
            if do_gdr_sync:
                refs = []
                refs += self.rollout_ref_wg.execute_all_async("rollout_ref_sync_transformer_gdr_with_relay", chunk_mb=256)
                refs += self.actor_wg.execute_all_async("actor_sync_transformer_gdr_with_relay", chunk_mb=256)
                ray.get(refs)

            # 一次性并发提交所有 rollout 任务（actor 路 & rollout 路）
            accum_futs = []

            prompt_batches = _make_batch_prompts(actor_batch_num + rollout_batch_num, 1)
            
            def _submit_one_rollout(src: str, gen_in=None):
                assert gen_in is not None
                # 取数据 & 切出 prompts
                nonlocal accum_futs
                print("this is _submit_one_rollout, src=", src)
                
                
                print("got next gen chunk prompts")
                """
                host_len = len(host)   
                gen_in.non_tensor_batch["host_len"] = host_len
                """
                # 异步生成（吃 DataProto / DataProtoFuture，返回 DataProtoFuture）
                if src == "actor":
                    
                    gen_fut = self.actor_wg.generate_sequences_asyn(gen_in)
                    
                    """
                    batch_fut = self.actor_wg.build_batch_from_gen_remote(gen_fut)
                    
                    
                    batch_dp = get_reward.remote(src, batch_fut, self.reward_fn,
                                             self.config.algorithm.use_kl_loss,)
                    
                    batch_dp_fut = DataProtoFuture.concat([batch_dp])
                    """
                    
                    ref_dp = self.actor_wg.compute_ref_log_probs_asyn(gen_fut)
                    fin_objref = after_ref.remote(ref_dp, self.use_reference_policy, self.config.algorithm.use_kl_loss,
                    {"estimator": self.config.algorithm.adv_estimator,
                    "gamma": self.config.algorithm.gamma,
                    "lam": self.config.algorithm.lam},
                    self.kl_ctrl, self.config.algorithm.kl_penalty)
                    """
                    fin_objref = finalize_and_advantage_remote.remote(
                    src, batch_fut, self.reward_fn,
                    self.use_reference_policy, self.config.algorithm.use_kl_loss,
                    {"estimator": self.config.algorithm.adv_estimator,
                    "gamma": self.config.algorithm.gamma,
                    "lam": self.config.algorithm.lam},
                    self.kl_ctrl, self.config.algorithm.kl_penalty
                 )  
                    """
                    
                   
                    
                else:
                    
                    gen_fut = self.rollout_ref_wg.generate_sequences_asyn(gen_in)
                   
                    
                    batch_fut = self.rollout_ref_wg.build_batch_from_gen_remote(gen_fut)
                    
                    
                    batch_dp = get_reward.remote(src, batch_fut, self.reward_fn,
                                             self.config.algorithm.use_kl_loss,)
                    batch_dp_fut = DataProtoFuture.concat([batch_dp])
                    ref_dp = self.rollout_ref_wg.compute_ref_log_probs_asyn(batch_dp_fut)
                    fin_objref = after_ref.remote(ref_dp, self.use_reference_policy, self.config.algorithm.use_kl_loss,
                    {"estimator": self.config.algorithm.adv_estimator,
                    "gamma": self.config.algorithm.gamma,
                    "lam": self.config.algorithm.lam},
                    self.kl_ctrl, self.config.algorithm.kl_penalty)
                    """
                    fin_objref = finalize_and_advantage_remote.remote(
                    src, batch_fut, self.reward_fn, 
                    self.use_reference_policy, self.config.algorithm.use_kl_loss,
                    {"estimator": self.config.algorithm.adv_estimator,
                    "gamma": self.config.algorithm.gamma,
                    "lam": self.config.algorithm.lam},
                    self.kl_ctrl, self.config.algorithm.kl_penalty
                 )  
                    """
                   
                    

                fin_fut = DataProtoFuture.concat([fin_objref])
                
                return self.actor_wg.accumulate_actor_asyn_disco(fin_fut)  # blocking=False 的 DP_COMPUTE_PROTO
                """
                accum_end_time = time.time()
                print("accumulated actor asyn disco with time:",accum_end_time - accum_start_time)
                accum_futs += accum_refs
                print("submitted one rollout from", src)
                """

            
   
            for i in range(actor_batch_num):
                accum_futs += _submit_one_rollout("actor", prompt_batches[i])
           
            
            
            for i in range(rollout_batch_num):
                accum_futs += _submit_one_rollout("rollout_ref", prompt_batches[i + actor_batch_num])
            
            

            # 等所有累积完成，再 step
            print("accum_futs length:",len(accum_futs))
            ray.get(accum_futs)
            accum_futs.clear()

            # 统一 step（ONE_TO_ALL；返回 DataProto 或 list[DataProto]，做个规整）
            actor_step_ret = self.actor_wg.step_actor()
            actor_step_metrics = _normalize_step_metrics(actor_step_ret)  # 你已有的工具
            window_metrics_accum.update(actor_step_metrics)

            if self.use_critic:
                critic_step_metrics = self.critic_wg.step_critic()
                window_metrics_accum.update(critic_step_metrics)


            # 7) 记录 + 进度（你也可以补上 compute_*_metrics；扩散通常没有 token-level timing）
            self.logger.log(data=window_metrics_accum, step=self.global_step)
            main_tqdm.update()
            self.rollout_ref_wg.prof_step()
            self.actor_wg.prof_step()

            self.global_step += 1

            # 验证 / 保存（沿用你原逻辑）
            if (
                self.val_reward_fn is not None
                and self.config.trainer.val_freq > 0
                and self.global_step % self.config.trainer.val_freq == 0
            ):
                val_metrics = self._validate()
                self.logger.log(data=val_metrics, step=self.global_step)

            if self.config.trainer.save_freq > 0 and self.global_step % self.config.trainer.save_freq == 0:
                self._save_checkpoint()

            if self.global_step == 3:
                
                self.rollout_ref_wg.prof_stop()
                self.actor_wg.prof_stop()
            if prof is not None:
                prof.step()
        # 最后一次的校验与保存
        if self.val_reward_fn is not None:
            val_metrics = self._validate()
            self.logger.log(data=val_metrics, step=self.global_step)
        self._save_checkpoint()
