"""四方法对比基准:baseline / pld / cle / pld_cle。

CLI 示例
--------
python -m src.benchmark --prompt-file prompts/sample.txt \\
    --max-new-tokens 512 --K 3 --budget-ratio 0.5 --n-sink 4 \\
    --n-runs 3 --output-csv results/compare.csv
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
import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .baseline import GenerationResult, greedy_generate
from .cle import cle_generate
from .data import load_wikitext_text, slice_prompts
from .pld import pld_generate
from .pld_cle import pld_cle_generate
from .utils import load_model_and_tokenizer, set_seed


# ---------------------------------------------------------------------------
# 单次跑分统计
# ---------------------------------------------------------------------------
@dataclass
class RunStats:
    method: str
    K: int
    prompt_len: int
    n_generated: int
    ttft_ms: List[float] = field(default_factory=list)
    tpot_ms: List[float] = field(default_factory=list)
    throughput: List[float] = field(default_factory=list)
    acceptance_rates: List[float] = field(default_factory=list)
    peak_kv_lens: List[int] = field(default_factory=list)

    def add(self, r: GenerationResult) -> None:
        self.ttft_ms.append(r.per_step_times[0] * 1000.0 if r.per_step_times else 0.0)
        self.tpot_ms.append(r.tpot * 1000.0)
        self.throughput.append(r.throughput)
        # 接受率仅对 pld / pld_cle 有意义
        if self.method.startswith("pld"):
            self.acceptance_rates.append(r.acceptance_rate)
        self.peak_kv_lens.append(r.peak_kv_len)

    def summary(self) -> Dict[str, float]:
        def _stat(xs):
            if not xs:
                return {"mean": 0.0, "std": 0.0, "min": 0.0}
            return {
                "mean": statistics.mean(xs),
                "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
                "min": min(xs),
            }

        out = {
            "method": self.method,
            "K": self.K,
            "prompt_len": self.prompt_len,
            "n_generated": self.n_generated,
            "ttft_ms": _stat(self.ttft_ms),
            "tpot_ms": _stat(self.tpot_ms),
            "throughput": _stat(self.throughput),
            "peak_kv_len": _stat(self.peak_kv_lens),
        }
        if self.acceptance_rates:
            out["acceptance_rate"] = _stat(self.acceptance_rates)
        return out


# ---------------------------------------------------------------------------
# 跑分主流程
# ---------------------------------------------------------------------------
def run_method(name, fn, n_warmup, n_runs, K, prompt_len) -> RunStats:
    for _ in range(n_warmup):
        _ = fn()
    stats = RunStats(method=name, K=K, prompt_len=prompt_len, n_generated=0)
    last = None
    for _ in range(n_runs):
        r = fn()
        stats.add(r)
        last = r
    if last is not None:
        stats.n_generated = last.n_generated
    return stats


def benchmark_prompt(
    model, tokenizer, prompt_text, max_new_tokens,
    K, max_ngram_size, n_sink, budget_ratio,
    n_warmup, n_runs, device, eos_token_id=None,
) -> Dict[str, RunStats]:
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    prompt_len = input_ids.size(1)

    ratio_tag = int(budget_ratio * 100)
    methods = {
        "baseline": lambda: greedy_generate(
            model, input_ids, max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id, device=device,
        ),
        f"pld_K{K}": lambda: pld_generate(
            model, input_ids, max_new_tokens=max_new_tokens,
            K=K, max_ngram_size=max_ngram_size,
            eos_token_id=eos_token_id, device=device,
        ),
        f"cle_b{ratio_tag}": lambda: cle_generate(
            model, input_ids, max_new_tokens=max_new_tokens,
            budget_ratio=budget_ratio, n_sink=n_sink,
            eos_token_id=eos_token_id, device=device,
        ),
        f"pld_cle_K{K}_b{ratio_tag}": lambda: pld_cle_generate(
            model, input_ids, max_new_tokens=max_new_tokens,
            K=K, max_ngram_size=max_ngram_size,
            budget_ratio=budget_ratio, n_sink=n_sink,
            eos_token_id=eos_token_id, device=device,
        ),
    }

    print(f"\n[prompt] len={prompt_len} chars={len(prompt_text)}")
    print("  >>", prompt_text[:80].replace("\n", " "), "...")

    out: Dict[str, RunStats] = {}
    for name, fn in methods.items():
        out[name] = run_method(
            name, fn,
            n_warmup=n_warmup, n_runs=n_runs,
            K=K if name.startswith("pld") else 0,
            prompt_len=prompt_len,
        )
    return out


def format_table(results: List[Dict[str, RunStats]]) -> str:
    rows = []
    header = (
        f"{'method':<28} {'K':>3} {'plen':>5} {'ngen':>5} "
        f"{'TTFT(ms)':>10} {'TPOT(ms)':>10} {'tok/s':>9} "
        f"{'peakKV':>7} {'accept':>8} {'speedup':>8}"
    )
    rows.append(header)
    rows.append("-" * len(header))

    for entry in results:
        base = entry["baseline"].summary()
        base_tpot = base["tpot_ms"]["mean"]
        for name, st in entry.items():
            s = st.summary()
            tpot = s["tpot_ms"]["mean"]
            speedup = base_tpot / tpot if tpot > 0 else 0.0
            acc = s.get("acceptance_rate", {}).get("mean", 0.0) * 100 \
                if "acceptance_rate" in s else 0.0
            peak_kv = int(s["peak_kv_len"]["mean"])
            rows.append(
                f"{s['method']:<28} {s['K']:>3} {s['prompt_len']:>5} "
                f"{s['n_generated']:>5} "
                f"{s['ttft_ms']['mean']:>10.2f} {tpot:>10.2f} "
                f"{s['throughput']['mean']:>9.1f} "
                f"{peak_kv:>7d} "
                f"{acc:>7.1f}% {speedup:>7.2f}x"
            )
    return "\n".join(rows)


def save_csv(results: List[Dict[str, RunStats]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "prompt_idx", "method", "K", "prompt_len", "n_generated",
            "ttft_mean_ms", "ttft_std_ms",
            "tpot_mean_ms", "tpot_std_ms",
            "throughput_mean", "throughput_std",
            "peak_kv_mean", "acceptance_mean",
        ])
        for idx, entry in enumerate(results):
            for st in entry.values():
                s = st.summary()
                acc = s.get("acceptance_rate", {}).get("mean", 0.0)
                w.writerow([
                    idx, s["method"], s["K"], s["prompt_len"], s["n_generated"],
                    f"{s['ttft_ms']['mean']:.4f}", f"{s['ttft_ms']['std']:.4f}",
                    f"{s['tpot_ms']['mean']:.4f}", f"{s['tpot_ms']['std']:.4f}",
                    f"{s['throughput']['mean']:.4f}", f"{s['throughput']['std']:.4f}",
                    f"{s['peak_kv_len']['mean']:.1f}",
                    f"{acc:.6f}",
                ])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_prompts(args, tokenizer=None) -> List[str]:
    """三种来源,优先级:--dataset wikitext > --prompt-file > --prompt > 内置默认。"""
    if args.dataset == "wikitext":
        assert tokenizer is not None, "wikitext 模式需要先加载 tokenizer"
        print(f"[data] wikitext/{args.subset}/{args.split} "
              f"→ {args.num_prompts} 段 × {args.prompt_tokens} token")
        text = load_wikitext_text(args.subset, args.split)
        return slice_prompts(
            text, tokenizer,
            n_prompts=args.num_prompts,
            tokens_per_prompt=args.prompt_tokens,
            start_offset_tokens=args.prompt_offset,
        )
    if args.prompt_file:
        text = Path(args.prompt_file).read_text(encoding="utf-8")
        return [p.strip() for p in text.split("\n\n") if p.strip()]
    if args.prompt:
        return [args.prompt]
    return [
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the "
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="PLD + StreamingLLM 四方法对比")
    p.add_argument("--model", default="EleutherAI/pythia-70m")
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--prompt-file", type=str, default=None)
    # WikiText 数据源
    p.add_argument("--dataset", choices=["none", "wikitext"], default="none")
    p.add_argument("--subset", default="wikitext-2-raw-v1")
    p.add_argument("--split", default="test")
    p.add_argument("--num-prompts", type=int, default=6,
                   help="从 WikiText 切多少段做 prompt")
    p.add_argument("--prompt-tokens", type=int, default=64,
                   help="每段 prompt 的 token 数")
    p.add_argument("--prompt-offset", type=int, default=0,
                   help="跳过 text 开头的 N 个 token")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--max-ngram-size", type=int, default=2)
    p.add_argument("--n-sink", type=int, default=4,
                   help="CLE 中强制保留的前 N 个 token(attention sink)")
    p.add_argument("--budget-ratio", type=float, default=0.5,
                   help="CLE 保留 prompt KV 的比例")
    p.add_argument("--n-warmup", type=int, default=1)
    p.add_argument("--n-runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-csv", type=str, default="results/compare.csv")
    p.add_argument("--output-json", type=str, default=None)
    args = p.parse_args()

    set_seed(args.seed)
    print(f"[load] {args.model}")
    model, tokenizer, device, dtype = load_model_and_tokenizer(args.model)
    print(f"       device={device} dtype={dtype}")

    prompts = _load_prompts(args, tokenizer=tokenizer)
    print(f"[bench] {len(prompts)} prompt(s), K={args.K}, max_new={args.max_new_tokens}, "
          f"n_sink={args.n_sink}, budget_ratio={args.budget_ratio}, n_runs={args.n_runs}")

    results: List[Dict[str, RunStats]] = []
    for text in prompts:
        results.append(benchmark_prompt(
            model, tokenizer, text,
            max_new_tokens=args.max_new_tokens,
            K=args.K, max_ngram_size=args.max_ngram_size,
            n_sink=args.n_sink, budget_ratio=args.budget_ratio,
            n_warmup=args.n_warmup, n_runs=args.n_runs,
            device=device,
        ))

    print()
    print(format_table(results))

    if args.output_csv:
        out_csv = Path(args.output_csv)
        save_csv(results, out_csv)
        print(f"\n[save] {out_csv}")
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps([{k: v.summary() for k, v in e.items()} for e in results],
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[save] {out_json}")


if __name__ == "__main__":
    main()
