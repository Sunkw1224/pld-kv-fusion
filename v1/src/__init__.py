"""combined: PLD (speculative) + StreamingLLM (sink+window KV cache).

两个 training-free 加速技术的融合实现。
- baseline.py        : 标准 greedy 自回归(参考)
- pld.py             : 纯 PLD
- streaming.py       : 纯 StreamingLLM(改 greedy)
- pld_streaming.py   : ★ 二者融合
- utils.py           : 模型加载 / KV cache 工具(含 streaming_trim)
- benchmark.py       : 四方法对比测速
"""
