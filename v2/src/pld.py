"""Prompt Lookup Decoding(PLD)实现 —— 无 draft 模型版的 speculative decoding。

从已有上下文中通过 n-gram 匹配直接"借用"未来 token 作为草稿,
再让 target 一次性并行验证。

不变量:每次进入 while 循环前
    generated.length == kv_cache_length(past_kv) + 1
即"最后一个 token 的 KV 还没进 cache,它就是下一次 forward 的 anchor"。
"""
from __future__ import annotations

from typing import List, Optional

import torch

from .baseline import GenerationResult
from .utils import cuda_sync_timer, kv_cache_length, trim_kv_cache


@torch.no_grad()
def find_candidate_pred_tokens(
    input_ids: torch.Tensor,
    max_ngram_size: int = 3,
    num_pred_tokens: int = 10,
) -> torch.Tensor:
    """在 ``input_ids`` 中查找最近的 n-gram 重复,返回其后的 ``num_pred_tokens`` 个 token。

    搜索策略:
    - 从大到小枚举 ngram_size
    - 取末尾 ngram_size 个 token 作为查询
    - 从右向左扫描(优先匹配最近的)
    - 找到即返回匹配位置后的 K 个 token
    """
    assert input_ids.dim() == 2 and input_ids.size(0) == 1
    input_length = input_ids.size(1)
    device = input_ids.device

    for ngram_size in range(max_ngram_size, 0, -1):
        if input_length <= ngram_size:
            continue
        ngram = input_ids[0, -ngram_size:].tolist()
        for i in range(input_length - ngram_size - 1, -1, -1):
            if input_ids[0, i:i + ngram_size].tolist() == ngram:
                start = i + ngram_size
                end = min(start + num_pred_tokens, input_length)
                if end > start:
                    return input_ids[0, start:end]

    return torch.empty(0, dtype=torch.long, device=device)


@torch.no_grad()
def pld_generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    K: int = 5,
    max_ngram_size: int = 3,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> GenerationResult:
    """Prompt Lookup speculative decoding(greedy 模式)。"""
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
        per_step.append(step_timer.elapsed)
        peak_kv = max(peak_kv, kv_cache_length(past_kv))

        if eos_token_id is not None and anchor.item() == eos_token_id:
            return _build_result(generated, prompt_len, total_timer.elapsed,
                                 per_step, n_proposed_total, n_accepted_total, peak_kv)

        # ---- 主循环 ----
        while generated.size(1) - prompt_len < max_new_tokens:
            candidates = find_candidate_pred_tokens(
                generated,
                max_ngram_size=max_ngram_size,
                num_pred_tokens=K,
            )
            num_cand = int(candidates.numel())

            if num_cand == 0:
                fwd_input = anchor
            else:
                fwd_input = torch.cat([anchor, candidates.unsqueeze(0)], dim=-1)

            cache_len_before = kv_cache_length(past_kv)

            with cuda_sync_timer(device) as step_timer:
                out = model(fwd_input, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits = out.logits
            per_step.append(step_timer.elapsed)
            peak_kv = max(peak_kv, kv_cache_length(past_kv))

            target_preds = logits[0].argmax(dim=-1)

            if num_cand == 0:
                n_accepted = 0
                bonus = target_preds[0:1].unsqueeze(0)
            else:
                matches = (target_preds[:num_cand] == candidates).int()
                n_accepted = int(matches.cumprod(dim=0).sum().item())
                bonus = target_preds[n_accepted:n_accepted + 1].unsqueeze(0)
                target_cache_len = cache_len_before + 1 + n_accepted
                past_kv = trim_kv_cache(past_kv, target_cache_len)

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


def _build_result(
    generated: torch.Tensor,
    prompt_len: int,
    elapsed: float,
    per_step: List[float],
    n_proposed: int,
    n_accepted: int,
    peak_kv: int,
) -> GenerationResult:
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
