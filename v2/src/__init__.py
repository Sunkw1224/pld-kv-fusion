"""combined-v2: PLD (speculative) + CLE (Cross-Layer KV Eviction).

两个 training-free 加速技术的融合实现。
- baseline.py  : 标准 greedy 自回归(参考)
- pld.py       : 纯 PLD
- cle.py       : 纯 CLE(一次性 post-prefill eviction)
- pld_cle.py   : ★ 二者融合
- utils.py     : 模型加载 / KV cache 工具(trim + evict + cross-layer importance)
- benchmark.py : 四方法对比测速
- eval_ppl.py  : full vs cle 的滑窗 PPL
"""
