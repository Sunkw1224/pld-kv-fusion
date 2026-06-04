"""通用工具:模型加载、KV cache 裁剪 / 流式窗口、计时器、确定性设置。

两个核心操作:
1. ``trim_kv_cache(past, target_len)``      —— PLD 验证失败时回滚 cache 到接受长度
2. ``streaming_trim(past, sink, window)``   —— StreamingLLM 风格:保留前 sink 个 + 最后 window 个
"""
from __future__ import annotations

import contextlib
import os
import random
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------
def load_model_and_tokenizer(
    model_name: str = "EleutherAI/pythia-70m",
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
):
    """加载 Pythia 模型与 tokenizer。

    Args:
        model_name: HuggingFace 模型 ID。
        device: ``"cuda"`` / ``"cpu"``。``None`` 时自动选择。
        dtype: 权重精度。GPU 默认 fp16,CPU 默认 fp32。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # transformers 4.45+ 改名:torch_dtype -> dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return model, tokenizer, device, dtype


# ---------------------------------------------------------------------------
# KV cache 长度查询(支持新版 DynamicCache 与 legacy tuple)
# ---------------------------------------------------------------------------
def kv_cache_length(past_key_values) -> int:
    """返回 past_key_values 当前的序列长度(time 维)。"""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return past_key_values.get_seq_length()
    # legacy tuple format: ((k, v), ...) 每个张量形状 [B, H, T, D]
    return past_key_values[0][0].shape[-2]


# ---------------------------------------------------------------------------
# Trim #1:PLD 拒绝后回滚到精确长度
# ---------------------------------------------------------------------------
def trim_kv_cache(past_key_values, target_length: int):
    """把 KV cache 截短到 ``target_length`` 个 token(从尾部砍)。"""
    if past_key_values is None or target_length < 0:
        return past_key_values

    cur = kv_cache_length(past_key_values)
    if cur <= target_length:
        return past_key_values

    # 新版 transformers 使用 DynamicCache
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(target_length)
        return past_key_values

    # legacy tuple-of-tuples
    trimmed = tuple(
        (k[..., :target_length, :], v[..., :target_length, :])
        for (k, v) in past_key_values
    )
    return trimmed


# ---------------------------------------------------------------------------
# Trim #2:StreamingLLM 风格 = 前 sink 个 + 末尾 window 个,中间扔掉
# ---------------------------------------------------------------------------
def streaming_trim(past_key_values, sink_size: int, window_size: int):
    """按 StreamingLLM(Attention Sinks)策略裁剪 KV cache。

    若当前长度 <= sink_size + window_size,直接返回(无需裁剪)。
    否则保留:
      - 前 ``sink_size`` 个 token 的 KV(注意力 sink,稳定分布)
      - 最后 ``window_size`` 个 token 的 KV(滑动窗口,近期上下文)

    **位置嵌入注意**:Pythia 的 RoPE 由 HF 按 cache 当前长度推算位置,
    截断后"被保留的 recent token"会被赋予新的(更小的)位置。
    这是 StreamingLLM 原始实现的已知行为,接受这一近似即可。
    """
    if past_key_values is None:
        return past_key_values
    cur = kv_cache_length(past_key_values)
    keep = sink_size + window_size
    if cur <= keep:
        return past_key_values

    # 新版 DynamicCache:用 layers 接口
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            k, v = layer.keys, layer.values
            sink_k, sink_v = k[:, :, :sink_size, :], v[:, :, :sink_size, :]
            recent_k = k[:, :, -window_size:, :]
            recent_v = v[:, :, -window_size:, :]
            layer.keys = torch.cat([sink_k, recent_k], dim=2)
            layer.values = torch.cat([sink_v, recent_v], dim=2)
        # DynamicCache 内部会按 keys 形状重新汇报长度
        return past_key_values

    # legacy tuple
    new = []
    for (k, v) in past_key_values:
        sink_k, sink_v = k[..., :sink_size, :], v[..., :sink_size, :]
        recent_k = k[..., -window_size:, :]
        recent_v = v[..., -window_size:, :]
        new.append((
            torch.cat([sink_k, recent_k], dim=-2),
            torch.cat([sink_v, recent_v], dim=-2),
        ))
    return tuple(new)


# ---------------------------------------------------------------------------
# 计时器
# ---------------------------------------------------------------------------
@dataclass
class Timer:
    """同步计时器(GPU 上必须 sync 才能拿到准确时间)。"""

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
