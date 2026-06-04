"""通用工具:模型加载、KV cache 长度查询 / 物理裁剪 / 任意位置 evict、计时器、确定性。

三种 KV cache 操作:
1. ``kv_cache_length(past)``                     —— 查询当前长度
2. ``trim_kv_cache(past, target_len)``           —— 从尾部砍到指定长度(PLD 回滚用)
3. ``evict_kv_cache(past, keep_indices)``        —— 按位置索引保留(CLE 用)

兼容 legacy tuple-of-(k,v) 与新版 ``DynamicCache``。
"""
from __future__ import annotations

import contextlib
import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import DynamicCache
    _HAS_DYNAMIC = True
except ImportError:
    DynamicCache = None
    _HAS_DYNAMIC = False


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------
def load_model_and_tokenizer(
    model_name: str = "EleutherAI/pythia-70m",
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
):
    """加载 Pythia 模型与 tokenizer。"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer, device, dtype


# ---------------------------------------------------------------------------
# KV cache 低层访问
# ---------------------------------------------------------------------------
def _has_layers_api(past) -> bool:
    """transformers >= 4.57:DynamicCache.layers 列表"""
    return hasattr(past, "layers") and isinstance(past.layers, list)


def _has_keycache_api(past) -> bool:
    """transformers 4.38–4.56:DynamicCache.key_cache 列表"""
    return hasattr(past, "key_cache")


def _n_layers(past) -> int:
    if _has_layers_api(past):
        return len(past.layers)
    if _has_keycache_api(past):
        return len(past.key_cache)
    return len(past)


def _get_kv(past, i: int):
    """返回 layer i 的 (k, v) 张量,形状 [B, H, T, D]。"""
    if _has_layers_api(past):
        layer = past.layers[i]
        return layer.keys, layer.values
    if _has_keycache_api(past):
        return past.key_cache[i], past.value_cache[i]
    return past[i][0], past[i][1]


def _build(original_past, keys: List[torch.Tensor], vals: List[torch.Tensor]):
    """根据 keys/vals 构造同型 cache 对象。"""
    if _HAS_DYNAMIC and (_has_layers_api(original_past) or _has_keycache_api(original_past)):
        new = DynamicCache()
        if _has_layers_api(original_past):
            for i, (k, v) in enumerate(zip(keys, vals)):
                new.update(k, v, i)
                new.layers[i].keys = k
                new.layers[i].values = v
        else:
            for i, (k, v) in enumerate(zip(keys, vals)):
                new.update(k, v, i)
            if keys and hasattr(new, "_seen_tokens"):
                new._seen_tokens = keys[0].shape[-2]
        return new
    return tuple(zip(keys, vals))


def kv_cache_length(past_key_values) -> int:
    """返回 past_key_values 当前序列长度(time 维)。"""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return past_key_values.get_seq_length()
    return _get_kv(past_key_values, 0)[0].shape[-2]


# ---------------------------------------------------------------------------
# Op #1:从尾部砍到指定长度(PLD 回滚)
# ---------------------------------------------------------------------------
def trim_kv_cache(past_key_values, target_length: int):
    """把 KV cache 截短到 ``target_length`` 个 token(从尾部砍)。"""
    if past_key_values is None or target_length < 0:
        return past_key_values
    cur = kv_cache_length(past_key_values)
    if cur <= target_length:
        return past_key_values

    if hasattr(past_key_values, "crop"):
        past_key_values.crop(target_length)
        return past_key_values

    keys: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    for i in range(_n_layers(past_key_values)):
        k, v = _get_kv(past_key_values, i)
        keys.append(k[..., :target_length, :])
        vals.append(v[..., :target_length, :])
    return _build(past_key_values, keys, vals)


# ---------------------------------------------------------------------------
# Op #2:按位置索引保留(CLE 一次性 eviction)
# ---------------------------------------------------------------------------
def evict_kv_cache(past_key_values, keep_indices: torch.Tensor):
    """返回只包含 ``keep_indices`` 位置的 KV cache。

    Args:
        keep_indices: 1-D LongTensor,**已排序的、唯一的**保留位置(time 维)。
    """
    keys: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    for i in range(_n_layers(past_key_values)):
        k, v = _get_kv(past_key_values, i)
        keys.append(k[:, :, keep_indices, :])
        vals.append(v[:, :, keep_indices, :])
    new_cache = _build(past_key_values, keys, vals)
    # 修正 _seen_tokens(DynamicCache)
    kept = int(keep_indices.shape[0])
    if hasattr(new_cache, "_seen_tokens"):
        new_cache._seen_tokens = kept
    return new_cache


# ---------------------------------------------------------------------------
# 跨层重要度评分(CLE 核心,key-norm proxy)
# ---------------------------------------------------------------------------
def compute_cross_layer_importance(past_key_values) -> torch.Tensor:
    """对每个 token 位置算"跨层 K 向量 L2 范数均值"作重要度评分。

    高范数 token 平均能吸引更多 attention,是 attention 输出无关的可靠 proxy。
    返回 ``[seq_len]`` 的 float32 张量。
    """
    n = _n_layers(past_key_values)
    layer_scores: List[torch.Tensor] = []
    for i in range(n):
        k, _ = _get_kv(past_key_values, i)
        # k: [B, H, T, D] → norm over D → mean over H → [T]
        score = k.float().norm(dim=-1).mean(dim=1).squeeze(0)
        layer_scores.append(score)
    return torch.stack(layer_scores).mean(dim=0)


# ---------------------------------------------------------------------------
# 计时器
# ---------------------------------------------------------------------------
@dataclass
class Timer:
    device: str = "cuda"
    _start: float = 0.0
    elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._sync()
        self.elapsed = time.perf_counter() - self._start

    def _sync(self) -> None:
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()


@contextlib.contextmanager
def cuda_sync_timer(device: str = "cuda"):
    t = Timer(device=device)
    with t:
        yield t


# ---------------------------------------------------------------------------
# 确定性
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
