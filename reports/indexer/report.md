# 双历史层 Indexer · 16 × H200

**PROVEN_OPTIMAL · 内存预算内 · Research**

单步 653.18 ms，模拟吞吐 401,336 tokens/s，每卡 25,083.5，MFU 40.8%，峰值 17.08 GB。
条件吞吐上界 990,207 tokens/s，模拟方案达到 40.5%。

DP 2 · TP 2 · PP 2 · CP 2 · EP 1 · ETP 1 · EDP 8 · VP 1
每微批 1 个样本，每次更新 16 个微批，使用 zero_bubble 和 recompute。
分段层数 [6, 6]。按虚拟块优先排列。

禁止算通重叠 730.39 ms，实际调度模拟 653.18 ms，零通信 634.21 ms。
重叠净收益 77.21 ms，暴露代价 18.97 ms。

搜索覆盖 320/320，回放 280，安全剪枝 0。
同一有限域、同一模拟器内的最大剩余加速 0.00%。

相对输入配置的模拟吞吐变化 +212.69%。

## 敏感性

| 情景 | 每卡 tokens/s | 峰值 GB | 容量 |
|---|---:|---:|---|
| ideal | 39,729.1 | 17.08 | 通过 |
| calibrated | 25,083.5 | 17.08 | 通过 |
| robust | 21,309.7 | 17.08 | 通过 |

以上是模拟结果。情景差异不等于统计置信区间。物理界仅对指定数学工作和峰值成立。工程参数需要在目标训练栈核验。
- Custom model or cross-layer contract required
- Auxiliary P2P / custom backward or score kernel required
- Custom scheduler; no stock Megatron flags
- 需要目标框架之外的流水线调度器。
- 需要逐层模型适配，检查辅助张量及反向传播路径。
- 稀疏、索引或滑窗注意力需要模型专用的内核和掩码配方。
- 存在逐层异构维度或注意力，单组 GPT 参数不能描述。
