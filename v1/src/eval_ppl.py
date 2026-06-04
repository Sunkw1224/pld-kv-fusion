"""WikiText 滑窗 PPL 评测,支持两种注意力模式。

为什么只需要两个版本而不是 4 个
--------------------------------
PPL 是 teacher-forced 的(每步 label 是 ground-truth 下一个 token)。
PLD 是推理时的草稿-验证策略,不改变模型输出分布,所以:

    PPL(baseline) == PPL(pld)
    PPL(streaming) == PPL(pld_streaming)

故只跑两路:
- ``compute_ppl_full``      : 标准滑窗,代表 baseline / pld
- ``compute_ppl_streaming`` : sink + window 注意力,代表 streaming / pld_streaming

CLI 用法
--------
    python -m src.eval_ppl --mode full
    python -m src.eval_ppl --mode streaming --sink-size 4 --window-size 64
    python -m src.eval_ppl --mode both                    # 一次跑两路并对比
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
from tqdm import tqdm

from .data import load_wikitext_text
from .utils import load_model_and_tokenizer, set_seed


# ---------------------------------------------------------------------------
# 标准滑窗 PPL(参考 HuggingFace transformers 文档)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ppl_full(
    model,
    tokenizer,
    text: str,
    max_length: int = 1024,
    stride: int = 512,
    device: str = "cuda",
    max_tokens: Optional[int] = None,
) -> float:
    """全注意力滑窗 PPL。

    长度 ``max_length`` 的窗口、步长 ``stride``,每个 token 被算 NLL 恰好一次。
    """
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
# Streaming 滑窗 PPL(参考 kvcache/spec-kvcache/evaluate.py)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_ppl_streaming(
    model,
    tokenizer,
    text: str,
    sink_size: int = 4,
    window_size: int = 128,
    stride: int = 128,
    device: str = "cuda",
    max_tokens: Optional[int] = None,
) -> float:
    """Sink + window 注意力下的滑窗 PPL。

    每个目标块的"上下文"由两部分拼成:
      - 前 ``sink_size`` 个 token(注意力 sink)
      - 紧挨目标块前面的 ``window_size`` 个 token(滑动窗口)
    模拟 StreamingLLM 长生成时模型实际看到的注意力范围。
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

    for begin in tqdm(range(1, seq_len, stride), desc="ppl_streaming", leave=False):
        end = min(begin + stride, seq_len)

        start_idx = max(sink_size, begin - window_size)
        if start_idx <= sink_size:
            context = input_ids[:, :begin]
        else:
            sink = input_ids[:, :sink_size]
            recent = input_ids[:, start_idx:begin]
            context = torch.cat([sink, recent], dim=1)

        target = input_ids[:, begin:end]
        full_input = torch.cat([context, target], dim=1)
        labels = full_input.clone()
        labels[:, :context.size(1)] = -100

        out = model(full_input, labels=labels)
        trg_len = end - begin
        nll_sum += out.loss.item() * trg_len
        total_tokens += trg_len

        if end >= seq_len:
            break

    return torch.exp(torch.tensor(nll_sum / total_tokens)).item()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="WikiText 滑窗 PPL(full / streaming)")
    p.add_argument("--model", default="EleutherAI/pythia-70m")
    p.add_argument("--dataset", default="wikitext")
    p.add_argument("--subset", default="wikitext-2-raw-v1")
    p.add_argument("--split", default="test")
    p.add_argument("--mode", choices=["full", "streaming", "both"], default="both")
    # full
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    # streaming
    p.add_argument("--sink-size", type=int, default=4)
    p.add_argument("--window-size", type=int, default=128)
    p.add_argument("--streaming-stride", type=int, default=128)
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
        print(f"[full]      PPL = {ppl_full:.4f}   (max_len={args.max_length}, stride={args.stride})")
        results["ppl_full"] = ppl_full
        results["full_cfg"] = {"max_length": args.max_length, "stride": args.stride}

    if args.mode in ("streaming", "both"):
        ppl_stream = compute_ppl_streaming(
            model, tokenizer, text,
            sink_size=args.sink_size, window_size=args.window_size,
            stride=args.streaming_stride,
            device=device, max_tokens=args.max_tokens,
        )
        print(f"[streaming] PPL = {ppl_stream:.4f}   "
              f"(sink={args.sink_size}, window={args.window_size}, stride={args.streaming_stride})")
        results["ppl_streaming"] = ppl_stream
        results["streaming_cfg"] = {
            "sink_size": args.sink_size,
            "window_size": args.window_size,
            "stride": args.streaming_stride,
        }

    if args.mode == "both":
        delta = results["ppl_streaming"] - results["ppl_full"]
        rel = delta / results["ppl_full"] * 100.0
        print(f"\n[delta] streaming - full = {delta:+.4f}  ({rel:+.2f}%)")
        results["delta_abs"] = delta
        results["delta_pct"] = rel

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[save] {out}")


if __name__ == "__main__":
    main()
