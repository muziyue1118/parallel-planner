# 双历史层 Indexer · 16 × H200

**REPLAY · 内存预算内 · Custom Runtime**

单步 2,042.44 ms，模拟吞吐 128,348 tokens/s，每卡 8,021.8，MFU 13.0%，峰值 23.98 GB。
条件吞吐上界 990,207 tokens/s，模拟方案达到 13.0%。

DP 2 · TP 2 · PP 4 · CP 1 · EP 1 · ETP 1 · EDP 4 · VP 1
每微批 1 个样本，每次更新 16 个微批，使用 1f1b 和 direct。
分段层数 [2, 3, 3, 4]。按虚拟块优先排列。

禁止算通重叠 3554.75 ms，实际调度模拟 2042.44 ms，零通信 1000.73 ms。
重叠净收益 1512.31 ms，暴露代价 1041.72 ms。

## 敏感性

| 情景 | 每卡 tokens/s | 峰值 GB | 容量 |
|---|---:|---:|---|
| ideal | 10,794.9 | 23.98 | 通过 |
| calibrated | 8,021.8 | 23.98 | 通过 |
| robust | 6,289.6 | 23.98 | 通过 |

以上是模拟结果。情景差异不等于统计置信区间。物理界仅对指定数学工作和峰值成立。工程参数需要在目标训练栈核验。
- Custom model or cross-layer contract required
- Auxiliary P2P / custom backward or score kernel required
- 需要逐层模型适配，检查辅助张量及反向传播路径。
- 稀疏、索引或滑窗注意力需要模型专用的内核和掩码配方。
- 存在逐层异构维度或注意力，单组 GPT 参数不能描述。
