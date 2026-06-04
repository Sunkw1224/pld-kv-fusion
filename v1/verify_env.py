"""环境自检 + 四方法冒烟。

跑一次:
  python verify_env.py
若全部 OK,会打印 baseline / pld / streaming / pld_streaming 各自的 TPOT 与 speedup。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.baseline import greedy_generate
from src.pld import pld_generate
from src.pld_streaming import pld_streaming_generate
from src.streaming import streaming_generate
from src.utils import load_model_and_tokenizer, set_seed


def main() -> None:
    print(f"torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    set_seed(42)
    model, tokenizer, device, dtype = load_model_and_tokenizer(dtype=torch.float32)
    print(f"device={device} dtype={dtype}")

    prompt = (
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the lazy dog. "
        "The quick brown fox jumps over the "
    )
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    base = greedy_generate(model, ids, max_new_tokens=64, device=device)
    pld = pld_generate(model, ids, max_new_tokens=64, K=5, device=device)
    stm = streaming_generate(model, ids, max_new_tokens=64,
                             sink_size=4, window_size=32, device=device)
    fuse = pld_streaming_generate(model, ids, max_new_tokens=64,
                                  K=5, sink_size=4, window_size=32, device=device)

    print()
    print(f"baseline       TPOT={base.tpot*1000:.2f}ms  peakKV={base.peak_kv_len}")
    print(f"pld            TPOT={pld.tpot*1000:.2f}ms  peakKV={pld.peak_kv_len}  "
          f"speedup={base.tpot/pld.tpot:.2f}x  accept={pld.acceptance_rate:.1%}")
    print(f"streaming      TPOT={stm.tpot*1000:.2f}ms  peakKV={stm.peak_kv_len}  "
          f"speedup={base.tpot/stm.tpot:.2f}x")
    print(f"pld_streaming  TPOT={fuse.tpot*1000:.2f}ms  peakKV={fuse.peak_kv_len}  "
          f"speedup={base.tpot/fuse.tpot:.2f}x  accept={fuse.acceptance_rate:.1%}")

    # 等价性自检:short 输出 + 大窗口 => streaming/pld_streaming 应等于 baseline / pld
    eq1 = torch.equal(base.output_ids, pld.output_ids)
    print(f"\n[check] baseline == pld           : {eq1}")
    print( "[check] (streaming / pld_streaming 在 window 足够大时也应等于 baseline / pld;"
           "当前 window=32 可能已触发截断)")


if __name__ == "__main__":
    main()
