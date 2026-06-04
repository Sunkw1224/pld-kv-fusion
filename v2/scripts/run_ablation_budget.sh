#!/usr/bin/env bash
# pld_cle 消融:扫 budget_ratio,看接受率 / peakKV / TPOT 的 trade-off。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

for R in 0.2 0.3 0.5 0.7 0.8; do
    echo
    echo "============================================================"
    echo "budget_ratio = $R"
    echo "============================================================"
    python -m src.benchmark \
        --dataset wikitext --subset wikitext-2-raw-v1 --split test \
        --num-prompts 6 --prompt-tokens 128 --prompt-offset 256 \
        --max-new-tokens 256 \
        --K 3 --max-ngram-size 2 \
        --n-sink 4 --budget-ratio $R \
        --n-runs 3 \
        --output-csv "results/ablation_b${R}.csv" \
        | tee "results/ablation_b${R}.log"
done
echo "Done."
