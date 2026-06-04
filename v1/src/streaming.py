"""StreamingLLM(Attention Sinks)风格的 KV cache 限长生成。

KV cache 永远只保留:前 ``sink_size`` 个 token + 最后 ``window_size`` 个 token。
"中间" 的 token 注意力被丢弃,使长生成的显存 / attention 计算保持恒定。

为了和 baseline / PLD 直接对比,本实现改为 **greedy**(原始论文版本是 sampling)。
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .baseline import GenerationResult
from .utils import cuda_sync_timer, kv_cache_length, streaming_trim


# lazy trim:只在 cache 超过 sink+window+SLACK 时才截断。
# 减少每步分配/cat 开销;peakKV 会比 sink+window 高至多 SLACK 个 token。
STREAMING_SLACK = 32


def _maybe_trim(past_kv, sink_size: int, window_size: int):
    if kv_cache_length(past_kv) > sink_size + window_size + STREAMING_SLACK:
        return streaming_trim(past_kv, sink_size, window_size)
    return past_kv


@torch.no_grad()
def streaming_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    sink_size: int = 4,
    window_size: int = 128,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> GenerationResult:
    """greedy 自回归 + sink+window KV cache。

    与 baseline 的唯一区别:每步 forward 后对 ``past_kv`` 做 ``streaming_trim``。
    """
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "仅支持 batch=1"
    model.eval()

    prompt_len = input_ids.size(1)
    generated = input_ids
    past_kv = None
    per_step: List[float] = []
    peak_kv = 0

    with cuda_sync_timer(device) as total_timer:
        # ---- prefill:跑完整 prompt,然后立刻截窗口 ----
        with cuda_sync_timer(device) as step_timer:
            out = model(generated, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            past_kv = _maybe_trim(past_kv, sink_size, window_size)
        per_step.append(step_timer.elapsed)
        peak_kv = max(peak_kv, kv_cache_length(past_kv))

        if eos_token_id is not None and next_token.item() == eos_token_id:
            return _wrap(generated, prompt_len, total_timer.elapsed, per_step, peak_kv)

        # ---- 后续步 ----
        for _ in range(max_new_tokens - 1):
            with cuda_sync_timer(device) as step_timer:
                out = model(next_token, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=-1)
                past_kv = _maybe_trim(past_kv, sink_size, window_size)
            per_step.append(step_timer.elapsed)
            peak_kv = max(peak_kv, kv_cache_length(past_kv))

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

    return _wrap(generated, prompt_len, total_timer.elapsed, per_step, peak_kv)


def _wrap(generated, prompt_len, elapsed, per_step, peak_kv):
    return GenerationResult(
        output_ids=generated,
        n_generated=generated.size(1) - prompt_len,
        elapsed=elapsed,
        n_steps=len(per_step),
        per_step_times=per_step,
        peak_kv_len=peak_kv,
    )
