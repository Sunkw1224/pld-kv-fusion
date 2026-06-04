"""PLD + CLE 融合实现。

设计要点
--------
1. **prefill 后一次性 CLE eviction**:KV cache 从 prompt_len 砍到 budget。
2. **PLD 主循环**:每步从 ``generated`` 找 K 个草稿,并行 forward 验证,
   接受 n+1 个 token,被拒草稿从 cache 尾部 trim 掉。
3. **手动 position_ids**:cache_len 已经不等于真实位置(被 evict 砍过),
   必须显式告诉模型 anchor + 候选的真实位置 ``[real_pos, real_pos+1, ..., real_pos+K]``,
   否则 RoPE 会用错位置输出 garbage。
4. **decode 阶段产生的 KV 永远不再被 evict**:CLE 只 evict prefill,新 token 全保留。
   这与 CLE 原始语义一致(decode tokens 总是 append)。

不变量(每次进入 while 前):
    real_pos == prompt_len + (已 commit 的新 token 数)
    kv_cache_length(past_kv) == budget + (已 commit 的新 token 数)
    anchor 还没进 cache,下一次 forward 的位置就是 real_pos
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .baseline import GenerationResult
from .pld import find_candidate_pred_tokens
from .utils import (
    compute_cross_layer_importance,
    cuda_sync_timer,
    evict_kv_cache,
    kv_cache_length,
    trim_kv_cache,
)


@torch.no_grad()
def pld_cle_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    K: int = 5,
    max_ngram_size: int = 3,
    budget_ratio: float = 0.5,
    n_sink: int = 4,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> GenerationResult:
    """Prompt Lookup speculative decoding + Cross-Layer KV Eviction。"""
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "仅支持 batch=1"
    model.eval()

    prompt_len = input_ids.size(1)
    generated = input_ids
    per_step: List[float] = []
    n_proposed_total = 0
    n_accepted_total = 0
    peak_kv = 0
    eos_hit = False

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
                importance[:n_sink] = float("inf")
                keep_indices = importance.topk(budget).indices.sort().values
                past_kv = evict_kv_cache(past_kv, keep_indices)

            anchor = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, anchor], dim=-1)
        per_step.append(step_timer.elapsed)
        peak_kv = max(peak_kv, kv_cache_length(past_kv))

        if eos_token_id is not None and anchor.item() == eos_token_id:
            return _build_result(generated, prompt_len, total_timer.elapsed,
                                 per_step, n_proposed_total, n_accepted_total, peak_kv)

        real_pos = prompt_len  # anchor 的真实位置

        # ---- PLD 主循环 ----
        while generated.size(1) - prompt_len < max_new_tokens:
            # 1) 草稿:从完整 token id 历史里查 n-gram
            candidates = find_candidate_pred_tokens(
                generated,
                max_ngram_size=max_ngram_size,
                num_pred_tokens=K,
            )
            num_cand = int(candidates.numel())

            # 2) forward 输入 + 真实位置 ids
            if num_cand == 0:
                fwd_input = anchor
                pos_ids = torch.tensor([[real_pos]], device=device, dtype=torch.long)
            else:
                fwd_input = torch.cat([anchor, candidates.unsqueeze(0)], dim=-1)
                pos_ids = torch.arange(
                    real_pos, real_pos + 1 + num_cand,
                    device=device, dtype=torch.long,
                ).unsqueeze(0)

            cache_len_before = kv_cache_length(past_kv)

            # 3) 并行验证
            with cuda_sync_timer(device) as step_timer:
                out = model(fwd_input, past_key_values=past_kv,
                            position_ids=pos_ids, use_cache=True)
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

                # 5) 回滚被拒草稿:cache 尾部 trim 到 cache_len_before + 1 + n_accepted
                target_cache_len = cache_len_before + 1 + n_accepted
                past_kv = trim_kv_cache(past_kv, target_cache_len)

            # 6) 落盘
            if n_accepted > 0:
                accepted = candidates[:n_accepted].unsqueeze(0)
                generated = torch.cat([generated, accepted, bonus], dim=-1)
            else:
                generated = torch.cat([generated, bonus], dim=-1)

            anchor = bonus
            real_pos += n_accepted + 1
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
