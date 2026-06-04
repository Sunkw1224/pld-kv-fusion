#!/usr/bin/env bash
# 四方法主对比:baseline / pld / streaming / pld_streaming
# 长输出 + 小窗口才能凸显 streaming 与 pld_streaming 的差异(峰值 KV 被截住)。
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p results

PROMPT_FILE="prompts/sample.txt"
PROMPT_FLAG="--prompt-file $PROMPT_FILE"
if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "[warn] 未找到 $PROMPT_FILE,使用内置默认 prompt"
    PROMPT_FLAG=""
fi

for L in 128 256 512; do
    echo
    echo "============================================================"
    echo "max_new_tokens = $L"
    echo "============================================================"
    python -m src.benchmark \
        $PROMPT_FLAG \
        --max-new-tokens $L \
        --K 5 \
        --max-ngram-size 3 \
        --sink-size 4 \
        --window-size 64 \
        --n-runs 3 \
        --output-csv "results/compare_len${L}.csv" \
        | tee "results/compare_len${L}.log"
done

echo
echo "Done."
