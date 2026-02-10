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

import json
import wandb
import ray
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from ..single_controller.ray import RayWorkerGroup
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import BatchFunctionRewardManager, SequentialFunctionRewardManager
from .config import PPOConfig
#from .data_loader import create_dataloader
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
from fastvideo.dataset.latent_rl_datasets import LatentDataset, latent_collate_function
from fastvideo.utils.communications import sp_parallel_dataloader_wrapper, broadcast
# please make sure main_task is not scheduled on head
@ray.remote(num_cpus=1)
class Runner:
    """A runner for RL training."""

    def run(self, config: PPOConfig):
        

        # define worker classes
        ray_worker_group_cls = RayWorkerGroup
        if config.trainer.disaggregate:

            role_worker_mapping = {
                Role.RolloutRef: ray.remote(FSDPWorker),
                Role.Actor: ray.remote(FSDPWorker),
                Role.Critic: ray.remote(FSDPWorker),
            }
            #global_pool_id = "global_pool"
            
            resource_pool_spec = {
                #global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
                "pool_fast": [config.trainer.n_gpus_per_node] * config.trainer.nnodes_fast,
                "pool_slow": [config.trainer.n_gpus_per_node] * config.trainer.nnodes_slow,
            }
            mapping = {
                Role.RolloutRef: "pool_fast",
                Role.Critic: "pool_slow",
                Role.Actor: "pool_slow",
            }
        else:
            role_worker_mapping = {
            Role.ActorRolloutRef: ray.remote(FSDPWorker),
            Role.Critic: ray.remote(FSDPWorker),
            }
            global_pool_id = "global_pool"
            resource_pool_spec = {
                global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
            }
            mapping = {
                Role.ActorRolloutRef: global_pool_id,
                Role.Critic: global_pool_id,
            }

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        
        
        if config.worker.actor.disco:
            assert not config.trainer.pipelined_micro_batch, "disco and pipelined_micro_batch cannot be both true."
        if config.trainer.pipelined_micro_batch:
            assert not config.worker.actor.disco, "disco and pipelined_micro_batch cannot be both true."
        """
        RemoteRewardManager = ray.remote(RewardManager).options(num_cpus=config.worker.reward.num_cpus)
        reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        val_reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        """
        train_dataset = LatentDataset(config.data.data_json_path, config.data.t, config.data.cfg)
        train_dataloader = DataLoader(
            train_dataset,
            shuffle=True,  # 单机用 DataLoader 自带 shuffle 即可
            collate_fn=latent_collate_function,
            pin_memory=True,
            batch_size=config.trainer.train_batch_size,
            num_workers=config.trainer.dataloader_num_workers,
            drop_last=True,   # 单机其实可 True/False 都行；想对齐训练步数就 True
        )

        trainer = RayPPOTrainer(
            config=config,
            tokenizer=None,
            processor=None,
            train_dataloader=train_dataloader,
            val_dataloader = None,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=None,
            val_reward_fn=None,
        )
        if config.trainer.disaggregate:
            trainer.init_workers_dis()
            if config.worker.actor.disco or config.trainer.pipelined_micro_batch:
                trainer.fit_disco_pipelined()
            else:
                trainer.fit_dis()   
        else:
            trainer.init_workers()
            trainer.fit()

          
        

def main():

    wandb.login(key="512387f8c9a7778c2fd35046d78359067f5029f3")
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PPOConfig())

    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    ppo_config = OmegaConf.merge(default_config, cli_args)
    ppo_config: PPOConfig = OmegaConf.to_object(ppo_config)
    ppo_config.deep_post_init()

    if not ray.is_initialized():
        runtime_env = {
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "WARN",
                "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTHONUNBUFFERED": "1",
               
            }
        }
        ray.init(runtime_env=runtime_env)

    runner = Runner.remote()
    ray.get(runner.run.remote(ppo_config))


if __name__ == "__main__":
    main()
