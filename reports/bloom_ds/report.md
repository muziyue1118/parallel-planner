# BLOOM 176B · Megatron-DeepSpeed

**REPLAY · 内存预算内 · Adapter**

单步 15,906.18 ms，模拟吞吐 24,721 tokens/s，每卡 64.4，MFU 22.1%，峰值 49.00 GB。
条件吞吐上界 111,997 tokens/s，模拟方案达到 22.1%。

DP 8 · TP 4 · PP 12 · CP 1 · EP 1 · ETP 1 · EDP 32 · VP 1
每微批 1 个样本，每次更新 24 个微批，使用 1f1b 和 direct。
分段层数 [5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5]。按虚拟块优先排列。

禁止算通重叠 16263.94 ms，实际调度模拟 15906.18 ms，零通信 12617.55 ms。
重叠净收益 357.76 ms，暴露代价 3288.62 ms。

## megatron_deepspeed 显存窗口

方案准入显存 48.998 GB，名义峰值 48.998 GB。缓冲区提前释放与同时驻留情景分别为 48.866 与 49.394 GB。
最大预计分配 42.839 GiB。启动峰值不含预留为 27.822 GiB。

| 阶段 | 解码层 | 在途微批 | 峰值阶段 | 分配 GiB |
|---|---|---|---|---|
| 0 | 5 | 12 | accumulated_grad | 42.839 |
| 1 | 6 | 11 | forward | 37.376 |
| 2 | 6 | 10 | forward | 37.034 |
| 3 | 6 | 9 | forward | 36.692 |
| 4 | 6 | 8 | forward | 36.350 |
| 5 | 6 | 7 | gradient_reduction | 36.214 |
| 6 | 6 | 6 | gradient_reduction | 36.214 |
| 7 | 6 | 5 | gradient_reduction | 36.214 |
| 8 | 6 | 4 | gradient_reduction | 36.214 |
| 9 | 6 | 3 | gradient_reduction | 36.214 |
| 10 | 6 | 2 | gradient_reduction | 36.214 |
| 11 | 5 | 1 | gradient_reduction | 40.689 |

## 敏感性

| 情景 | 每卡 tokens/s | 峰值 GB | 容量 |
|---|---:|---:|---|
| ideal | 100.5 | 49.00 | 通过 |
| calibrated | 64.4 | 49.00 | 通过 |
| robust | 53.9 | 49.00 | 通过 |

以上是模拟结果。情景差异不等于统计置信区间。物理界仅对指定数学工作和峰值成立。工程参数需要在目标训练栈核验。
- 此显存约定针对 Megatron-DeepSpeed，不能由 Megatron-Core 参数复现。
- 旧版 Megatron-DeepSpeed 的梯度、优化器分片和激活内存需历史配方。
