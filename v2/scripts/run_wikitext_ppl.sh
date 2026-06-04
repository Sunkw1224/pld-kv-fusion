#!/usr/bin/env bash
# WikiText-2 test PPL:full(代表 baseline/pld)vs cle(代表 cle/pld_cle)。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

# 主对比(默认 budget_ratio=0.5)
python -m src.eval_ppl \
    --mode both \
    --subset wikitext-2-raw-v1 --split test \
    --max-length 1024 --stride 512 \
    --window 1024 --budget-ratio 0.5 --n-sink 16 \
    --max-tokens 50000 \
    --output-json results/ppl_default.json \
    | tee results/ppl_default.log

# 扫不同 budget_ratio,看 PPL 退化曲线
for R in 0.2 0.3 0.5 0.7 0.8; do
    echo
    echo "==== cle PPL, budget_ratio=$R ===="
    python -m src.eval_ppl \
        --mode cle \
        --subset wikitext-2-raw-v1 --split test \
        --window 1024 --budget-ratio $R --n-sink 16 \
        --max-tokens 100000 \
        --output-json "results/ppl_cle_b${R}.json" \
        | tee "results/ppl_cle_b${R}.log"
done

echo "Done."
