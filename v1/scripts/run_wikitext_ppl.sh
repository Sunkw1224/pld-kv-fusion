#!/usr/bin/env bash
# 在 WikiText-2 test 上跑 PPL 对比:full(baseline/pld) vs streaming(streaming/pld_streaming)。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

# 先把两路同时跑一遍(用默认 window=64)
python -m src.eval_ppl \
    --mode both \
    --subset wikitext-2-raw-v1 \
    --split test \
    --max-length 1024 --stride 512 \
    --sink-size 4 --window-size 64 --streaming-stride 64 \
    --max-tokens 100000 \
    --output-json results/ppl_default.json \
    | tee results/ppl_default.log

# 再扫几个 window_size 看 PPL trade-off
for W in 32 64 128 256; do
    echo
    echo "==== streaming PPL, window=$W ===="
    python -m src.eval_ppl \
        --mode streaming \
        --subset wikitext-2-raw-v1 \
        --split test \
        --sink-size 4 --window-size $W --streaming-stride $W \
        --max-tokens 100000 \
        --output-json "results/ppl_stream_w${W}.json" \
        | tee "results/ppl_stream_w${W}.log"
done

echo "Done."
