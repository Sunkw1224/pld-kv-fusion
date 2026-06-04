"""WikiText 滑窗 PPL,full 与 CLE 两种注意力模式。

为什么只需两个版本而不是 4 个
-----------------------------
PPL 是 teacher-forced 的。PLD / pld_cle 都不改模型输出分布:
    PPL(baseline) == PPL(pld)
    PPL(cle)      == PPL(pld_cle)
所以只跑 full + cle 两路即可覆盖四方法的质量评测。

CLE PPL 实现策略(对齐 kvcache/-kv-compress/src/eval_ppl.py)
-----------------------------------------------------------
对每个滑窗:
  1. 把窗口前 ``budget`` 个 token 当 "prompt" 喂入,做 cross-layer eviction;
  2. 剩余 token teacher-forced,模型只看到 budget 个保留位置 + 已 decode 部分。

CLI 用法
--------
    python -m src.eval_ppl --mode full
    python -m src.eval_ppl --mode cle --budget-ratio 0.5
    python -m src.eval_ppl --mode both --window 1024 --budget-ratio 0.5
"""
from __future__ import annotations

if __name__ == "__main__" and (__package__ is None or __package__ == ""):
    import pathlib
    import sys
    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    __package__ = "src"

import argparse
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .data import load_wikitext_text
from .utils import (
    compute_cross_layer_importance,
    evict_kv_cache,
    load_model_and_tokenizer,
    set_seed,
)


# ---------------------------------------------------------------------------
# 标准滑窗 PPL(代表 baseline / pld)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ppl_full(
    model, tokenizer, text,
    max_length: int = 1024, stride: int = 512,
    device: str = "cuda", max_tokens: Optional[int] = None,
) -> float:
    """全注意力滑窗 PPL。"""
    model.eval()
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    seq_len = input_ids.size(1)
    if max_tokens is not None:
        seq_len = min(seq_len, max_tokens)
        input_ids = input_ids[:, :seq_len]

    nlls = []
    prev_end = 0
    for begin in tqdm(range(0, seq_len, stride), desc="ppl_full", leave=False):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        ids = input_ids[:, begin:end]
        labels = ids.clone()
        labels[:, :-trg_len] = -100

        out = model(ids, labels=labels)
        nlls.append(out.loss * trg_len)

        prev_end = end
        if end == seq_len:
            break

    total_nll = torch.stack(nlls).sum()
    return torch.exp(total_nll / seq_len).item()


# ---------------------------------------------------------------------------
# CLE 滑窗 PPL(代表 cle / pld_cle)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ppl_cle(
    model, tokenizer, text,
    window: int = 1024,
    budget_ratio: float = 0.5,
    n_sink: int = 16,
    device: str = "cuda",
    max_tokens: Optional[int] = None,
) -> float:
    """CLE 注意力下的滑窗 PPL,贴合 ``cle_generate`` 的推理路径。

    每个 ``window`` 长度的滑窗内:
      1. 用上半窗(``window/2``)做 prefill,得到完整 K/V;
      2. 调 ``evict_kv_cache`` 砍到 ``budget = prompt_len * budget_ratio`` 个位置;
      3. teacher-force 下半窗,逐 token 累加 NLL,新 K/V 追加进 cache(不再 evict);
      4. 每窗 reset,模拟"每次推理一次性 evict"的真实场景。

    **关键**:每个窗口独立 prefill 时,HF 默认把 prefill 当作 ``位置 0..prompt_len-1``。
    因此后续 teacher-forced token 的 ``position_ids`` 必须从 ``prompt_len`` 开始(窗口
    内的局部位置),而不是 ``begin + prompt_len``(文本全局位置)。
    """
    model.eval()
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    seq_len = input_ids.size(1)
    if max_tokens is not None:
        seq_len = min(seq_len, max_tokens)
        input_ids = input_ids[:, :seq_len]

    nll_sum = 0.0
    total_tokens = 0

    pbar = tqdm(range(0, seq_len, window), desc="ppl_cle", leave=False)
    for begin in pbar:
        end = min(begin + window, seq_len)
        prompt_len = (end - begin) // 2
        if prompt_len <= n_sink + 1:
            break

        # 1) prefill
        prompt_ids = input_ids[:, begin:begin + prompt_len]
        out = model(prompt_ids, use_cache=True)
        past_kv = out.past_key_values

        # 2) 一次性 CLE eviction
        budget = max(n_sink + 1, int(prompt_len * budget_ratio))
        budget = min(budget, prompt_len)
        if budget < prompt_len:
            importance = compute_cross_layer_importance(past_kv)
            importance[:n_sink] = float("inf")
            keep_indices = importance.topk(budget).indices.sort().values
            past_kv = evict_kv_cache(past_kv, keep_indices)

        # 3) teacher-force 下半窗
        target_ids = input_ids[:, begin + prompt_len:end]
        if target_ids.size(1) == 0:
            break

        prev_logits = out.logits[:, -1, :]   # prefill 末位 logits 预测第一个 target
        real_pos = prompt_len                # ★ 窗口内局部位置,不是 begin + prompt_len

        for t in range(target_ids.size(1)):
            tgt = target_ids[0, t].item()
            log_probs = F.log_softmax(prev_logits.float(), dim=-1)
            nll_sum += -log_probs[0, tgt].item()
            total_tokens += 1

            cur_id = target_ids[:, t:t + 1]
            pos_ids = torch.tensor([[real_pos]], device=device, dtype=torch.long)
            out = model(cur_id, past_key_values=past_kv,
                        position_ids=pos_ids, use_cache=True)
            past_kv = out.past_key_values
            prev_logits = out.logits[:, -1, :]
            real_pos += 1

        if end >= seq_len:
            break

    if total_tokens == 0:
        return float("inf")
    return torch.exp(torch.tensor(nll_sum / total_tokens)).item()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="WikiText 滑窗 PPL(full / cle)")
    p.add_argument("--model", default="EleutherAI/pythia-70m")
    p.add_argument("--dataset", default="wikitext")
    p.add_argument("--subset", default="wikitext-2-raw-v1")
    p.add_argument("--split", default="test")
    p.add_argument("--mode", choices=["full", "cle", "both"], default="both")
    # full
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    # cle
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--budget-ratio", type=float, default=0.5)
    p.add_argument("--n-sink", type=int, default=16)
    # 限制评测 token 数
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default="results/ppl.json")
    args = p.parse_args()

    set_seed(args.seed)
    print(f"[load] {args.model}")
    model, tokenizer, device, dtype = load_model_and_tokenizer(args.model)
    print(f"       device={device} dtype={dtype}")

    print(f"[data] {args.dataset}/{args.subset}/{args.split}")
    text = load_wikitext_text(args.subset, args.split)
    print(f"       chars: {len(text):,}")

    results = {
        "model": args.model,
        "dataset": f"{args.dataset}/{args.subset}/{args.split}",
        "max_tokens": args.max_tokens,
    }

    if args.mode in ("full", "both"):
        ppl_full = compute_ppl_full(
            model, tokenizer, text,
            max_length=args.max_length, stride=args.stride,
            device=device, max_tokens=args.max_tokens,
        )
        print(f"[full] PPL = {ppl_full:.4f}   (max_len={args.max_length}, stride={args.stride})")
        results["ppl_full"] = ppl_full

    if args.mode in ("cle", "both"):
        ppl_cle = compute_ppl_cle(
            model, tokenizer, text,
            window=args.window, budget_ratio=args.budget_ratio, n_sink=args.n_sink,
            device=device, max_tokens=args.max_tokens,
        )
        print(f"[cle]  PPL = {ppl_cle:.4f}   "
              f"(window={args.window}, budget_ratio={args.budget_ratio}, n_sink={args.n_sink})")
        results["ppl_cle"] = ppl_cle
        results["cle_cfg"] = {
            "window": args.window, "budget_ratio": args.budget_ratio, "n_sink": args.n_sink,
        }

    if args.mode == "both":
        delta = results["ppl_cle"] - results["ppl_full"]
        rel = delta / results["ppl_full"] * 100.0
        print(f"\n[delta] cle - full = {delta:+.4f}  ({rel:+.2f}%)")
        results["delta_abs"] = delta
        results["delta_pct"] = rel

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[save] {out}")


if __name__ == "__main__":
    main()
