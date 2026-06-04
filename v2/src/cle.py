"""Cross-Layer KV Eviction(CLE)实现 —— training-free 的 KV cache 压缩。

算法
----
1. prefill 整条 prompt
2. 计算"跨层 key-norm 均值"作为每个 prompt 位置的重要度
3. 强制保留前 ``n_sink`` 个 token,选 top-budget 个位置
4. **一次性** evict KV cache,只留 budget 个位置
5. decode 时新生成的 token 永远追加,不再 evict

关键工程点:**手动传 position_ids**。eviction 让 cache_len < real_pos,
HF 默认会按 cache_len 推 position,RoPE 用错位置就会输出 garbage。
故每次 forward 都显式指定真实位置。
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .baseline import GenerationResult
from .utils import (
    compute_cross_layer_importance,
    cuda_sync_timer,
    evict_kv_cache,
    kv_cache_length,
)


@torch.no_grad()
def cle_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    budget_ratio: float = 0.5,
    n_sink: int = 4,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> GenerationResult:
    """greedy 自回归 + prefill 后一次性 CLE eviction。

    Args:
        budget_ratio: 保留 prompt KV 的比例(0~1)。budget = max(n_sink+1, prompt_len * ratio)。
        n_sink: 前 N 个 token 强制保留(attention sink)。
    """
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "仅支持 batch=1"
    model.eval()

    prompt_len = input_ids.size(1)
    generated = input_ids
    per_step: List[float] = []
    peak_kv = 0

    with cuda_sync_timer(device) as total_timer:
        # ---- prefill ----
        with cuda_sync_timer(device) as step_timer:
            out = model(input_ids, use_cache=True)
            past_kv = out.past_key_values
            peak_kv = max(peak_kv, kv_cache_length(past_kv))

            # ---- CLE 一次性 eviction ----
            budget = max(n_sink + 1, int(prompt_len * budget_ratio))
            budget = min(budget, prompt_len)
            if budget < prompt_len:
                importance = compute_cross_layer_importance(past_kv)
                importance[:n_sink] = float("inf")  # sink 强制保留
                keep_indices = importance.topk(budget).indices.sort().values
                past_kv = evict_kv_cache(past_kv, keep_indices)

            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
        per_step.append(step_timer.elapsed)

        if eos_token_id is not None and next_token.item() == eos_token_id:
            return _wrap(generated, prompt_len, total_timer.elapsed, per_step, peak_kv)

        # ---- decode:手动 position_ids 追踪真实位置 ----
        real_pos = prompt_len  # 下一次 forward 的 token 位置
        for _ in range(max_new_tokens - 1):
            pos_ids = torch.tensor([[real_pos]], device=device, dtype=torch.long)
            with cuda_sync_timer(device) as step_timer:
                out = model(next_token, past_key_values=past_kv,
                            position_ids=pos_ids, use_cache=True)
                past_kv = out.past_key_values
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=-1)
            per_step.append(step_timer.elapsed)
            peak_kv = max(peak_kv, kv_cache_length(past_kv))
            real_pos += 1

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
