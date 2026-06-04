#!/usr/bin/env bash
# 四方法对比:baseline / pld / cle / pld_cle。
# 在 WikiText-2 上扫三档输出长度。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

for L in 128 256 512; do
    echo
    echo "============================================================"
    echo "max_new_tokens = $L"
    echo "============================================================"
    python -m src.benchmark \
        --dataset wikitext --subset wikitext-2-raw-v1 --split test \
        --num-prompts 6 --prompt-tokens 128 --prompt-offset 256 \
        --max-new-tokens $L \
        --K 3 --max-ngram-size 2 \
        --n-sink 4 --budget-ratio 0.5 \
        --n-runs 3 \
        --output-csv "results/compare_len${L}.csv" \
        | tee "results/compare_len${L}.log"
done
echo "Done."
