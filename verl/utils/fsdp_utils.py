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

import gc
from collections import defaultdict
from functools import partial
from typing import Callable, Union

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from packaging import version
if version.parse(torch.__version__) >= version.parse("2.6"):
    from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._runtime_utils import _lazy_init
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.optim import Optimizer
from transformers import PreTrainedModel
from transformers.trainer_pt_utils import get_module_class_from_name


def get_init_fn(model: nn.Module, device: Union[str, torch.device]) -> Callable[[nn.Module], None]:
    param_occurrence = defaultdict(int)
    for _, param in model.named_parameters(remove_duplicate=False):
        param_occurrence[param] += 1

    duplicated_params = {param for param in param_occurrence.keys() if param_occurrence[param] > 1}
    materialized_params = {}

    def init_fn(module: nn.Module):
        for name, param in module.named_parameters(recurse=False):
            if param in duplicated_params:
                module._parameters[name] = materialized_params.setdefault(
                    param, nn.Parameter(torch.empty_like(param.data, device=device), requires_grad=param.requires_grad)
                )
            else:
                module._parameters[name] = nn.Parameter(
                    torch.empty_like(param.data, device=device), requires_grad=param.requires_grad
                )

    return init_fn


def get_fsdp_wrap_policy(model: PreTrainedModel):
    """Get FSDP wrap policy for the model.

    Args:
        module: The module to get wrap policy for
    """
    transformer_cls_to_wrap = set()
    for module in model._no_split_modules:
        transformer_cls = get_module_class_from_name(model, module)
        if transformer_cls is None:
            raise Exception(f"Cannot find {module} in pretrained model.")
        else:
            transformer_cls_to_wrap.add(transformer_cls)

    return partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_cls_to_wrap)


@torch.no_grad()
def offload_fsdp_model(model: FSDP, empty_cache: bool = True):
    # lazy init FSDP model
    _lazy_init(model, model)
    assert model._is_root, "Only support root model offloading to CPU"
    for handle in model._all_handles:
        if handle._offload_params:
            continue

        flat_param = handle.flat_param
        assert (
            flat_param.data.data_ptr() == flat_param._local_shard.data_ptr()
            and id(flat_param.data) != id(flat_param._local_shard)
            and flat_param.data.size() == flat_param._local_shard.size()
        )
        handle.flat_param_to("cpu", non_blocking=True)
        # the following still keeps id(._local_shard) != id(.data)
        flat_param._local_shard = flat_param.data
        assert id(flat_param._local_shard) != id(flat_param.data)

    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp_model(model: FSDP, empty_cache: bool = True):
    # lazy init FSDP model
    _lazy_init(model, model)
    assert model._is_root, "Only support root model loading to GPU"
    for handle in model._all_handles:
        if handle._offload_params:
            continue

        flat_param = handle.flat_param
        handle.flat_param_to("cuda", non_blocking=True)
        # the following still keeps id(._local_shard) != id(.data)
        flat_param._local_shard = flat_param.data

    if empty_cache:
        gc.collect()


@torch.no_grad()
def offload_fsdp_optimizer(optimizer: Optimizer, empty_cache: bool = True):
    if not optimizer.state:
        return

    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)

    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp_optimizer(optimizer: Optimizer, empty_cache: bool = True):
    if not optimizer.state:
        return

    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cuda", non_blocking=True)

    if empty_cache:
        gc.collect()



from functools import partial
from typing import List, Optional, Tuple, Type
import torch.nn as nn
from torch.distributed.fsdp.wrap import ModuleWrapPolicy, transformer_auto_wrap_policy
from transformers.modeling_utils import PreTrainedModel

# ---- 辅助：容器，把若干连续层当作一个整体 ----
class BlockBundle(nn.Module):
    def __init__(self, blocks: List[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, *args, **kwargs):
        # 尽量通用地透传参数
        if args:
            x, rest = args[0], args[1:]
            for blk in self.blocks:
                x = blk(x, *rest, **kwargs)
            return x
        else:
            # 允许使用关键字 x=...
            x = kwargs.pop("x")
            for blk in self.blocks:
                x = blk(x, **kwargs)
            return x

# ---- 辅助：猜测常见的“层列表(ModuleList)”路径 ----
def _guess_block_list_paths(model: nn.Module) -> List[str]:
    candidates = [
        "model.layers",       # LLaMA 系
        "transformer.h",      # GPT 系
        "encoder.layers",     # ViT/Encoder
        "decoder.layers",     # Decoder
    ]
    paths = []
    for p in candidates:
        try:
            parent = model
            parts = p.split(".")
            for t in parts[:-1]:
                parent = getattr(parent, t)
            last = parts[-1]
            ml = getattr(parent, last, None)
            if isinstance(ml, nn.ModuleList) and len(ml) > 0:
                paths.append(p)
        except Exception:
            pass
    return paths

# ---- 辅助：把某个 ModuleList 按每 k 个合并为 BlockBundle ----
def _bundle_every_k_in_modulelist(
    model: nn.Module,
    blocks_attr_path: str,
    k: int,
    allow_class_filter: Optional[Tuple[Type[nn.Module], ...]] = None
) -> None:
    parent = model
    parts = blocks_attr_path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    list_name = parts[-1]
    blocks: nn.ModuleList = getattr(parent, list_name)
    assert isinstance(blocks, nn.ModuleList), f"{blocks_attr_path} 必须是 nn.ModuleList"

    def _is_target_block(m: nn.Module) -> bool:
        return True if allow_class_filter is None else isinstance(m, allow_class_filter)

    new_list = nn.ModuleList()
    buf: List[nn.Module] = []
    for blk in blocks:
        if _is_target_block(blk):
            buf.append(blk)
            if len(buf) == k:
                new_list.append(BlockBundle(buf))
                buf = []
        else:
            if buf:
                new_list.append(BlockBundle(buf))
                buf = []
            new_list.append(blk)
    if buf:
        new_list.append(BlockBundle(buf))

    setattr(parent, list_name, new_list)

# ---- 主函数：在原始逻辑基础上，支持“隔 n 层一打包” ----
def get_fsdp_wrap_policy_n(
    model: PreTrainedModel,
    group_every_n: Optional[int] = None,
    block_list_paths: Optional[List[str]] = None,
):
    """
    Get FSDP wrap policy for the model, with optional grouping of every n layers.

    Args:
        model: HF PreTrainedModel
        group_every_n: 若为 None 或 <=1，则保持原行为（逐层 wrap）；
                       若 >=2，则先把候选层每 n 个合并为 BlockBundle，再只对 BlockBundle wrap。
        block_list_paths: 显式指定层列表路径（如 ["model.layers"]）。若为 None，则自动猜测常见路径。
    """
    # 原有：从 _no_split_modules 解析需要 wrap 的层类
    transformer_cls_to_wrap = set()
    for module_name in getattr(model, "_no_split_modules", []):
        transformer_cls = get_module_class_from_name(model, module_name)
        if transformer_cls is None:
            raise Exception(f"Cannot find {module_name} in pretrained model.")
        transformer_cls_to_wrap.add(transformer_cls)

    # 若不分组，保持原策略：对这些类逐层 wrap
    if not group_every_n or group_every_n <= 1:
        return partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_cls_to_wrap)

    # 分组：仅对这些类的层进行“每 n 个打包”
    cls_filter: Optional[Tuple[Type[nn.Module], ...]] = (
        tuple(transformer_cls_to_wrap) if transformer_cls_to_wrap else None
    )

    # 找到层列表路径（ModuleList），对每个路径执行分组
    paths = block_list_paths or _guess_block_list_paths(model)
    if not paths:
        # 找不到路径则回退到原策略（逐层 wrap），以免中断
        print("Warning: cannot guess any block list paths for grouping; fallback to no-grouping policy.")
        return partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_cls_to_wrap)

    for p in paths:
        _bundle_every_k_in_modulelist(model, p, group_every_n, allow_class_filter=cls_filter)

    # 只对 BlockBundle 打壳（这样一个 FSDP 单元就是 n 层）
    def _bundle_only_policy(module, recurse, nonwrapped_numel):
        return isinstance(module, BlockBundle)
    print("finishing wrapping (policy fn) ...")
    return _bundle_only_policy

def fsdp_version(model):
    if isinstance(model, FSDP):
        return 1
    elif isinstance(model, FSDPModule):
        return 2
    else:
        return 0