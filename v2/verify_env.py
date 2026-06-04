"""环境自检 + 四方法冒烟。

  python verify_env.py

四种方法各跑一次,打印 TPOT / speedup / peakKV / acceptance。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.baseline import greedy_generate
from src.cle import cle_generate
from src.pld import pld_generate
from src.pld_cle import pld_cle_generate
from src.utils import load_model_and_tokenizer, set_seed


def main() -> None:
    print(f"torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    set_seed(42)
    # fp32 让 baseline == pld 严格成立,便于自检
    model, tokenizer, device, dtype = load_model_and_tokenizer(dtype=torch.float32)
    print(f"device={device} dtype={dtype}")

    prompt = (
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the "
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    base = greedy_generate(model, ids, max_new_tokens=64, device=device)
    pld = pld_generate(model, ids, max_new_tokens=64, K=3, max_ngram_size=2, device=device)
    cle = cle_generate(model, ids, max_new_tokens=64,
                       budget_ratio=0.5, n_sink=4, device=device)
    fuse = pld_cle_generate(model, ids, max_new_tokens=64,
                            K=3, max_ngram_size=2,
                            budget_ratio=0.5, n_sink=4, device=device)

    print()
    print(f"baseline    TPOT={base.tpot*1000:.2f}ms  peakKV={base.peak_kv_len}")
    print(f"pld         TPOT={pld.tpot*1000:.2f}ms  peakKV={pld.peak_kv_len}  "
          f"speedup={base.tpot/pld.tpot:.2f}x  accept={pld.acceptance_rate:.1%}")
    print(f"cle         TPOT={cle.tpot*1000:.2f}ms  peakKV={cle.peak_kv_len}  "
          f"speedup={base.tpot/cle.tpot:.2f}x")
    print(f"pld_cle     TPOT={fuse.tpot*1000:.2f}ms  peakKV={fuse.peak_kv_len}  "
          f"speedup={base.tpot/fuse.tpot:.2f}x  accept={fuse.acceptance_rate:.1%}")

    # 等价性:greedy 下 baseline == pld
    eq1 = torch.equal(base.output_ids, pld.output_ids)
    print(f"\n[check] baseline == pld           : {eq1}")
    print("[check] cle / pld_cle 不保证与 baseline 一致(注意力上下文被裁)")


if __name__ == "__main__":
    main()
