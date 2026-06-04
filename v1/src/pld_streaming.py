"""PLD + StreamingLLM 融合实现。

把 PLD(每步并行验证 K 个草稿)与 StreamingLLM(KV cache 仅保留 sink+window)
组合起来:**每步前进多个 token,且 cache 永远不长大**。

设计要点
--------
1. n-gram 草稿仍从完整的 ``generated`` 中查找(token id 序列,廉价,全留)。
   截断的只是 KV cache;草稿质量不受影响。
2. cache 长度不再等于 generated 长度,所以 PLD 原本依赖的
   ``cache_len_before = kv_cache_length(past_kv)`` 仍然成立 —— 它是 *物理* 长度。
3. 每轮顺序:
     prefill ─► streaming_trim(让 prompt 也满足窗口)
     loop:
       拼 anchor + candidates ─► forward ─► greedy 比对
       trim_kv_cache(到接受位置)            ← 逻辑回滚:扔掉被拒草稿
       streaming_trim(sink+window)          ← 物理预算:保持窗口大小
   两个 trim 的顺序不可换:先回滚再截窗口,否则可能把刚接受的 token 扔掉。
4. **不再保证与 baseline greedy 输出一致**(StreamingLLM 改变了注意力上下文)。
   仅在 max_new_tokens 较小、未触发 streaming_trim 时退化为纯 PLD,此时仍一致。
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .baseline import GenerationResult
from .pld import find_candidate_pred_tokens
from .utils import cuda_sync_timer, kv_cache_length, streaming_trim, trim_kv_cache


# lazy trim:只在 cache 超过 sink+window+SLACK 时才截断。
# 减少每步分配/cat 开销;peakKV 会比 sink+window 高至多 SLACK 个 token。
STREAMING_SLACK = 32


def _maybe_trim(past_kv, sink_size: int, window_size: int):
    if kv_cache_length(past_kv) > sink_size + window_size + STREAMING_SLACK:
        return streaming_trim(past_kv, sink_size, window_size)
    return past_kv


@torch.no_grad()
def pld_streaming_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    K: int = 5,
    max_ngram_size: int = 3,
    sink_size: int = 4,
    window_size: int = 128,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> GenerationResult:
    """Prompt Lookup speculative decoding + StreamingLLM 窗口 KV cache。"""
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "仅支持 batch=1"
    model.eval()

    prompt_len = input_ids.size(1)
    generated = input_ids
    past_kv = None
    per_step: List[float] = []
    n_proposed_total = 0
    n_accepted_total = 0
    peak_kv = 0
    eos_hit = False

    with cuda_sync_timer(device) as total_timer:
        # ---- prefill ----
        with cuda_sync_timer(device) as step_timer:
            out = model(generated, use_cache=True)
            past_kv = out.past_key_values
            anchor = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, anchor], dim=-1)
            # 让长 prompt 也立刻满足窗口预算
            past_kv = _maybe_trim(past_kv, sink_size, window_size)
        per_step.append(step_timer.elapsed)
        peak_kv = max(peak_kv, kv_cache_length(past_kv))

        if eos_token_id is not None and anchor.item() == eos_token_id:
            return _build_result(generated, prompt_len, total_timer.elapsed,
                                 per_step, n_proposed_total, n_accepted_total, peak_kv)

        # ---- 主循环 ----
        while generated.size(1) - prompt_len < max_new_tokens:
            # 1) 草稿:在完整 token id 历史里查 n-gram(与 KV 状态无关)
            candidates = find_candidate_pred_tokens(
                generated,
                max_ngram_size=max_ngram_size,
                num_pred_tokens=K,
            )
            num_cand = int(candidates.numel())

            # 2) forward 输入:anchor + 候选
            if num_cand == 0:
                fwd_input = anchor
            else:
                fwd_input = torch.cat([anchor, candidates.unsqueeze(0)], dim=-1)

            cache_len_before = kv_cache_length(past_kv)

            # 3) 并行验证
            with cuda_sync_timer(device) as step_timer:
                out = model(fwd_input, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits = out.logits
            per_step.append(step_timer.elapsed)
            peak_kv = max(peak_kv, kv_cache_length(past_kv))

            target_preds = logits[0].argmax(dim=-1)

            # 4) 接受 + bonus
            if num_cand == 0:
                n_accepted = 0
                bonus = target_preds[0:1].unsqueeze(0)
            else:
                matches = (target_preds[:num_cand] == candidates).int()
                n_accepted = int(matches.cumprod(dim=0).sum().item())
                bonus = target_preds[n_accepted:n_accepted + 1].unsqueeze(0)

                # 5a) **逻辑回滚**:扔掉被拒草稿对应的 KV
                target_cache_len = cache_len_before + 1 + n_accepted
                past_kv = trim_kv_cache(past_kv, target_cache_len)

            # 5b) **物理预算**:维持 sink+window 大小
            past_kv = _maybe_trim(past_kv, sink_size, window_size)
            peak_kv = max(peak_kv, kv_cache_length(past_kv))

            # 6) 落盘
            if n_accepted > 0:
                accepted = candidates[:n_accepted].unsqueeze(0)
                generated = torch.cat([generated, accepted, bonus], dim=-1)
            else:
                generated = torch.cat([generated, bonus], dim=-1)

            anchor = bonus
            n_proposed_total += num_cand
            n_accepted_total += n_accepted

            if eos_token_id is not None:
                new_tokens = generated[0, -(n_accepted + 1):].tolist()
                if eos_token_id in new_tokens:
                    eos_hit = True
                    break

    final = generated[:, : prompt_len + max_new_tokens]
    if eos_hit:
        final = generated

    return _build_result(
        final, prompt_len, total_timer.elapsed,
        per_step, n_proposed_total, n_accepted_total, peak_kv,
    )


def _build_result(generated, prompt_len, elapsed, per_step,
                  n_proposed, n_accepted, peak_kv):
    return GenerationResult(
        output_ids=generated,
        n_generated=generated.size(1) - prompt_len,
        elapsed=elapsed,
        n_steps=len(per_step),
        per_step_times=per_step,
        n_proposed=n_proposed,
        n_accepted=n_accepted,
        peak_kv_len=peak_kv,
    )
