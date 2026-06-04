#!/usr/bin/env bash
# pld_streaming 消融:扫 window_size,观察接受率与 peak_kv 的 trade-off。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

for W in 16 32 64 128 256; do
    echo
    echo "============================================================"
    echo "window_size = $W"
    echo "============================================================"
    python -m src.benchmark \
        --prompt-file prompts/sample.txt \
        --max-new-tokens 256 \
        --K 5 \
        --max-ngram-size 3 \
        --sink-size 4 \
        --window-size $W \
        --n-runs 3 \
        --output-csv "results/ablation_w${W}.csv" \
        | tee "results/ablation_w${W}.log"
done

echo "Done."
