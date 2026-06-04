# PLD × KV Cache Compression

Code for **"Speculative Decoding Meets KV Cache Compression: A Tale of Two
Truncations"** (Sun, Zhao, Zhao). Pythia-70M experiments on WikiText-2.

## Layout

| Dir              | Contents                                                  |
|------------------|-----------------------------------------------------------|
| `pld-baseline/`  | Pure Prompt Lookup Decoding on Pythia-70M (shared baseline) |
| `v1/`            | **PLD + StreamingLLM** (sink+window KV cache)             |
| `v2/`            | **PLD + CLE** (attention-norm cache eviction)             |

Each subdir is a self-contained Python project with its own `README.md`,
`requirements.txt`, `src/`, `scripts/`, and committed `results/` from our runs.

## Quick start

```bash
cd v2                              # or v1, or pld-baseline
pip install -r requirements.txt
python verify_env.py               # 30-second smoke test
bash scripts/run_wikitext_bench.sh # full benchmark (a few minutes)
```

## Reproducing the paper's tables

| Paper Table              | Script                                                              |
|--------------------------|---------------------------------------------------------------------|
| Table 2 (v1 sweep)       | `v1/scripts/run_wikitext_bench.sh`                                  |
| Table 3 (v2 budget sweep)| `v2/scripts/run_wikitext_bench.sh`                                  |
| Table 4 (PPL)            | `v1/scripts/run_wikitext_ppl.sh`, `v2/scripts/run_wikitext_ppl.sh`  |
| Table 5 (head-to-head)   | Aggregate of `v1/results/wikitext_plen512.csv` and `v2/results/compare.csv` |

CSV/JSON outputs of all runs we report are committed under each project's
`results/` for direct inspection.

## Citation

```bibtex
@misc{sun2025pldkv,
  title  = {Speculative Decoding Meets KV Cache Compression: A Tale of Two Truncations},
  author = {Sun, Kangwei and Zhao, Yihan and Zhao, Bo},
  year   = {2025},
  note   = {Course project, School of AI, Shanghai Jiao Tong University}
}
```
