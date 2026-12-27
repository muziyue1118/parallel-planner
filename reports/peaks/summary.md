# Nanotron 历史显存日志复核

固定诊断样本中的 13 份成功日志，首卡前反向窗口峰值的平均绝对百分比误差为 **0.448%**。这组样本用于排查实现差异，不代表独立盲测或整个集群的误差。

记录来自[固定版本 CSV](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/bench_final2_mfu2.csv)。每个可下载日志均核对启动作业号、运行名中模型规模以外的字段和 14 项配置。原始文件的 SHA-256、测量行号及输入见 [manifest.json](manifest.json)。清单保留规模前缀不一致的标记。

## 两个独立的测量窗口

前反向取 DP、PP、TP 均为零的进程在基准表之前最后一次训练区间的分配峰值，不含预留。CSV 的显存字段对应前反向之后重置计数器到写表之间的优化器窗口。两列单位不同。

| 日志 | 前反向实测 MiB | 前反向预测 MiB | CSV 实测 GiB | 优化器预测 GiB |
|---|---:|---:|---:|---:|
| [14097158](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14097158-bench_80G_dp1_tp8_pp4_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 63818.34 | 63603.68 | 45.29 | 45.28 |
| [14098532](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098532-bench_1.34G_dp1_tp2_pp4_acc32_mbs8_seq4096_zero0_tpmodeRED_vocab131k.out) | 39486.80 | 39213.35 | 5.38 | 5.38 |
| [14098541](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098541-bench_1.34G_dp4_tp1_pp2_acc16_mbs4_seq4096_zero1_tpmodeRED_vocab131k.out) | 42128.18 | 41839.85 | 11.88 | 11.88 |
| [14098552](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098552-bench_3.57G_dp1_tp1_pp8_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 30868.72 | 30756.42 | 14.41 | 14.41 |
| [14098564](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098564-bench_8.86G_dp1_tp1_pp8_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 61307.26 | 61082.95 | 29.46 | 29.46 |
| [14098565](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098565-bench_8.86G_dp1_tp2_pp4_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 37572.07 | 37459.83 | 22.99 | 22.99 |
| [14098624](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098624-bench_3.57G_dp1_tp1_pp16_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 27063.19 | 26961.67 | 10.61 | 10.61 |
| [14098990](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098990-bench_1.34G_dp2_tp8_pp8_acc8_mbs16_seq4096_zero1_tpmodeRED_vocab131k.out) | 21600.24 | 21531.14 | 1.49 | 1.49 |
| [14102868](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14102868-bench_1.34G_dp1_tp8_pp16_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 2675.16 | 2645.27 | 0.94 | 0.94 |
| [14102878](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14102878-bench_80G_dp1_tp4_pp32_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 55194.11 | 54971.92 | 16.93 | 16.93 |
| [14113218](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113218-bench_1.34G_dp32_tp1_pp4_acc8_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | 20109.69 | 20013.52 | 11.32 | 11.32 |
| [14113500](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113500-bench_1.34G_dp8_tp4_pp1_acc2_mbs16_seq4096_zero1_tpmodeRED_vocab131k.out) | 46160.35 | 46154.55 | 4.25 | 4.24 |
| [14280956](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14280956-bench_80G_dp1_tp4_pp16_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | 59204.73 | 58983.08 | 26.21 | 26.21 |

## 旧版漏报诊断

18 条历史 OOM 中有 17 份日志能复核。按 80 GB 容量、3 GB 预留，当前名义情景识别 9 条，保守情景提示 15 条。这是特意选出的旧版漏报子集，不能计算整体召回率。

位置取交织日志中首个可识别异常附近的调用栈。已分配和缓存未用是异常当刻的 PyTorch 统计。未用块可能不连续或仍被其他流占用。容量判定使用所有阶段的预测峰值，包含预留。

| 日志 | 失败位置线索 | 申请 MiB | 已分配 MiB | 缓存未用 MiB | 名义 GB | 保守 GB |
|---|---|---:|---:|---:|---:|---:|
| [14113494](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113494-bench_1.34G_dp16_tp2_pp1_acc2_mbs8_seq4096_zero0_tpmodeRED_vocab131k.out) | loss center | 8192.00 | 48107.52 | 14110.72 | 62.03 | 67.67 |
| [14113351](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113351-bench_1.34G_dp64_tp1_pp1_acc1_mbs4_seq4096_zero0_tpmodeRED_vocab131k.out) | loss cast | 8192.00 | 56555.52 | 6215.68 | 75.19 | 82.17 |
| [14113361](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113361-bench_1.34G_dp32_tp1_pp1_acc2_mbs4_seq4096_zero0_tpmodeRED_vocab131k.out) | loss center | 8192.00 | 50411.52 | 12072.96 | 75.19 | 82.17 |
| [14113511](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113511-bench_8.86G_dp8_tp2_pp1_acc16_mbs2_seq4096_zero1_tpmodeRED_vocab131k.out) | 原链接缺失 | — | — | — | 66.61 | 76.54 |
| [14311348](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14311348-bench_78.7G_dp2_tp4_pp16_acc64_mbs2_seq4096_zero1_tpmodeRED_vocab49k_gqa8.out) | row shard | 32.00 | 68638.72 | 1587.20 | 85.42 | 88.57 |
| [14113365](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113365-bench_3.57G_dp32_tp2_pp1_acc2_mbs4_seq4096_zero0_tpmodeRED_vocab131k.out) | loss cast | 4096.00 | 64317.44 | 4147.20 | 76.88 | 82.60 |
| [14280989](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14280989-bench_469G_dp1_tp8_pp32_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | NCCL | 10.00 | — | — | 80.41 | 82.10 |
| [14113510](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113510-bench_8.86G_dp4_tp2_pp1_acc32_mbs2_seq4096_zero1_tpmodeRED_vocab131k.out) | loss cast | 2048.00 | 63928.32 | 5570.56 | 73.25 | 83.18 |
| [14113515](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113515-bench_8.86G_dp2_tp4_pp1_acc32_mbs4_seq4096_zero0_tpmodeRED_vocab131k.out) | loss cast | 2048.00 | 68280.32 | 1863.68 | 77.82 | 83.32 |
| [14311336](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14311336-bench_78.7G_dp1_tp4_pp8_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab49k_gqa8.out) | SwiGLU | 56.00 | 65003.52 | 857.49 | 78.47 | 82.50 |
| [14311334](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14311334-bench_80G_dp1_tp8_pp4_acc128_mbs2_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | row projection | 128.00 | 67829.76 | 702.08 | 74.92 | 79.95 |
| [14113220](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113220-bench_8.86G_dp32_tp1_pp4_acc8_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | KV concat | 64.00 | 68505.60 | 86.26 | 86.80 | 92.44 |
| [14113238](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113238-bench_8.86G_dp64_tp1_pp4_acc4_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | SiLU | 112.00 | 68823.04 | 117.75 | 86.80 | 92.44 |
| [14280946](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14280946-bench_80G_dp1_tp4_pp8_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | row projection | 64.00 | 65085.44 | 783.59 | 81.83 | 85.85 |
| [14280960](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14280960-bench_80G_dp2_tp4_pp8_acc128_mbs1_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | SiLU | 56.00 | 66334.72 | 636.38 | 87.07 | 91.09 |
| [14280978](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14280978-bench_80G_dp4_tp4_pp8_acc64_mbs1_seq4096_zero0_tpmodeRED_vocab131k_gqa8.out) | row projection | 64.00 | 66519.04 | 662.12 | 87.07 | 91.09 |
| [14311340](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14311340-bench_78.7G_dp2_tp4_pp8_acc64_mbs2_seq4096_zero1_tpmodeRED_vocab49k_gqa8.out) | SwiGLU | 112.00 | 68782.08 | 1576.96 | 92.82 | 98.11 |
| [14278914](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14278914-bench_80G_dp1_tp4_pp8_acc256_mbs1_seq4096_zero0_tpmodeRED_vocab131k.out) | backward | 512.00 | 63057.92 | 4976.64 | 93.13 | 97.85 |

方法、复测命令和适用范围见[显存模型说明](../../docs/nano_memory.md)。
