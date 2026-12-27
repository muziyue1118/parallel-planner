# Nanotron 高 TP 误差的证据与复查方法

**高 TP 下少算了哪些工作，有源码和日志可查。每项多花了多少时间，仍需目标集群的成对实验。** 以下限于 Ultra-Scale Playbook 旧数据。现场日志用于核对当次配置和标签，相近版本源码用于解释机制，本机 CPU 测试只衡量该机制对进程数的敏感性。

## 先核对吞吐和重跑

[冻结 CSV][csv] 的 `tok/s/gpu` 是每卡每秒的训练 token 数。设全局 batch 为 G，序列长度为 S，卡数 N = DP × PP × TP，单步时长为 t 秒。则 G = DP × 微批大小 × 梯度累积次数，每卡吞吐为 G × S / (N × t)。PP 与 TP 均不复制有效 token。日志显示值经过舍入，复算时优先用汇总表。

| 归档作业 | 并行度 DP / PP / TP | 第 1 至 4 步耗时，秒 | 汇总 tok/s/GPU | 按吞吐反推秒/步 |
|---|---|---|---:|---:|
| [14099238][tp8] | 8 / 4 / 8 | 22.7、1.78、1.83、1.85 | 2217.33 | 1.8473 |
| [14113536][tp32] | 1 / 1 / 32 | 456、452、453、453 | 72.34 | 452.97 |

两条日志均在第 4 步输出汇总，G = 256，S = 4096。TP32 的慢速在第 2、3 步也出现。452.97 秒除以 64 个微批和 80 层得到 **88.47 ms/层/微批**，其中包括首尾层、优化器和等待的摊销，不能直接解读成一次通信或一个算子的耗时。[相近 Nanotron 源码][timer] 在第 3 步汇总，不能视作当次运行的精确版本。

- [14018394][rerun1] 与 [14098810][rerun2] 同为 1.34G、DP1/PP4/TP16、微批 32、累积 8、ZeRO-0，均导出 `TORCH_DISTRIBUTED_DEBUG=DETAIL`。前者第 3 步为 1356.63 tok/s/GPU，后者第 4 步为 7305.50，相差 5.39 倍。两次 decoder 分布分别是 [6,5,5,0] 与 [5,5,5,1]，NCCL 分别为 2.18.5 与 2.18.6。全局 AllGather 测速仅从 55.36 变为 54.31 GB/s。配置名相同的重跑存在其他变量，不能把差值归给某一个设置。
- `after_pp_fix=True` 共 996 行。剔除 31 行 Other、28 行 Success 但 `oom_error=True`、两个重复且配置冲突的作业号 14098548 与 14278907 共 4 行后，剩 834 条吞吐、99 条 OOM。此为 CSV 标签筛选。抽查 [14098777][terminated]，CSV 标 Success，但对应归档在迭代前因信号 15 终止。日志与标签不能保证一一匹配。反之，第 4 步记录完成后才出现终止消息的作业仍有可核对的吞吐。

## 从进程组还原物理通信

[进程组代码][rank] 在 EP=1 时采用 `rank = (pp_rank × DP + dp_rank) × TP + tp_rank`。TP 连续，DP 步长 TP，PP 步长 DP × TP。按照日志每机 8 进程连续分配，TP8 在机内，TP16/32 分别跨 2/4 机。PP 与 DP 是否跨机也依赖这个映射。[官方实验解读][book] 特别讨论了 TP 跨机的代价。

[14099238 日志][tp8] 可搜索 `NV18`、`found 32 nics`、`aws-ofi-nccl 1.13.2` 和 `Internode latency set at 75.0 us`。75 μs 是插件设置值。[AWS P5][aws] 给出 3200 Gbit/s，即节点总计 400 GB/s，[EFA 文档][efa] 说明网卡配置。均分到 8 个 GPU 得 50 GB/s 只是预算。并发组要共享节点出口。旧版 [带宽测试代码][bw] 使用 world_pg 与 local_pg，默认 FP32 下 256 × 2²⁰ 个元素为 1 GiB，计时 10 次并乘通信量系数。不能再把全局测速当作独立 TP 组的链路带宽，或重复乘一次系数。

**以 TP32 为例。** 微批 4，S = 4096，隐藏维 8192，BF16 完整激活 X = 256 MiB。一次 AllGather 或 ReduceScatter 的环算法每秩发送量为 31X/32 = 248 MiB。若四机各持 1/4 分片，先在机内聚合并理想平衡网卡，跨节点单方向每机至少传输 3X/4 = 192 MiB 的等量数据。每层十次对应的出口服务时间下界为 10 × 192 MiB / 400 GB/s ≈ **5.03 ms**。这一项假设稠密、无压缩、指定分片和通信次数，未含机内搬运、延时、竞争、调试或计算。它与计算可重叠，也不能直接拿 248 MiB 除以单卡 50 GB/s 认定跨网耗时。

## 按实现统计次数和重叠窗口

抽查日志中的 TP 模式为 REDUCE_SCATTER，启用异步通信和 `tp_recompute_allgather=True`。令 T = TP，A = X × (T−1)/T 为一次环通信每秩单向字节数。只看普通稠密 decoder 的两次列并行线性层和两次行并行线性层，T > 1 时有下表。

| 阶段 | 每层每微批 | 可重叠的工作 |
|---|---|---|
| [列并行前向][col] | 2 次 AllGather | 先计算本地约 1/T 份输入，余下输入需等收齐 |
| [行并行前向][row] | 2 次 ReduceScatter | 依赖本次 GEMM 的输出，后续残差需等结果 |
| [行并行反向][row] | 2 次 AllGather | 先处理本地梯度分片 |
| [列并行反向][colb] | 2 次重取输入的 AllGather，2 次 ReduceScatter | 前者可与输入梯度计算重叠，后者可与权重梯度计算重叠 |

合计 6 次 AllGather 和 4 次 ReduceScatter，单向约 10A。若保留完整输入，少 2 次重取，需增加驻留显存。Embedding、LM head、交叉熵、归一化参数同步与 PP 点对点传输另计。

- **DP**　[DDP 条件][ddp] 和 [梯度同步][grad] 显示，FP32 累加配 ZeRO-1 时走手动全量 AllReduce，随后 [聚合更新后的参数][zero]。按本地参数 P、BF16 权重、D = DP，忽略填充和特殊参数，单步每秩约 (2 × 4 + 2) × P × (D−1)/D 字节。这一分支的同步主要在步尾。ZeRO-0 可使用 DDP 桶，不能直接沿用同一重叠窗口。
- **PP**　[层成本][cost] 按 4h² + 3h × FFN 估算普通 decoder，按词表大小 V × h 估算输出头，未列出的模块计零。[分配代码][layout] 按累计成本切段，边界条件会随版本变化。实际 [14099238][tp8] 的 28 层分成 [8,8,8,4]，[14098725][pp8] 则为 [4,4,4,4,4,4,4,0]。末段即使没有 decoder 仍有归一化、输出头与损失。
- **显存**　[输出头][head] 转 FP32，[分片交叉熵][ce] 还有中间量和三次 AllReduce。[14098648][oom] 在 `x.float()` 申请 8 GiB 失败，恰好等于 4 × 64 × 4096 × 131072 / 16 字节。[汇总显存][memory] 来自记录进程的本地峰值，不能证明其他 PP 段也能放下。

## 调试路径的证据强度

[14099238][tp8] 与 [14113536][tp32] 的启动回显均明确导出 DETAIL，后者同时使用 `NCCL_DEBUG=WARN`，两个开关相互独立。[14098648][oom] 在 OOM 后还有 `ProcessGroupGloo.cpp` 的 monitoredBarrier 报错。失败时等待超时不能用来估正常延迟。

以 PyTorch 2.1.2 为可核查参照，具备 Gloo 时 [DETAIL 会创建进程组包装器][c10]。[AllGather][ag] 与 [ReduceScatter][rs] 在提交实际通信前执行 [monitoredBarrier 和指纹检查][wrap]。[校验函数][fp] 先收集形状，再收集指纹，各一次 AllGather。这种主机端等待会推迟异步提交。现场 Python 包精确版本、哪些进程组实际被包装、每次等待多少时间均没有逐项 trace。

本机 Windows、PyTorch 2.11.0+cpu、单线程进程。关闭自动包装，显式执行一次 monitored_barrier 和两次短 AllGather，9/15 个 int64 的指纹按 6∶4 混合。预热 20 次，记录 120 次。每轮先取各秩总时长最大值，再统计分位数。

| 组大小 × 组数 | 中位数 ms | P90 ms | 每组中位数 ms |
|---|---:|---:|---|
| [2 × 1](../tools/probes/gloo-2.json) | 0.308 | 0.428 | 0.308 |
| [2 × 4](../tools/probes/gloo-2x4.json) | 0.412 | 0.655 | 0.367、0.367、0.362、0.377 |
| [4 × 1](../tools/probes/gloo-4.json) | 0.612 | 0.760 | 0.612 |
| [4 × 2](../tools/probes/gloo-4x2.json) | 0.782 | 0.944 | 0.724、0.709 |
| [8 × 1](../tools/probes/gloo-8.json) | 1.347 | 1.608 | 1.347 |
| [16 × 1](../tools/probes/gloo-16x1.json) | 3.197 | 3.507 | 3.197 |

[单组脚本](../tools/probes/gloo_check.py) 和 [并发脚本](../tools/probes/gloo_groups.py) 只需支持 Gloo 的 CPU PyTorch。并发组各用独立初始化文件，共同起跑，组间无逐轮屏障。按采样序号取最大值体现尾部敏感性，并非严格的同一时刻。两种多组测试的共同运行窗口占比分别为 95.4%、95.9%。同时改变了并发和取最大值的样本数，不能把全部增量归因于 CPU 竞争。

**尚不能判定 DETAIL 解释了多少高 TP 偏差。** 抽查旧归档未找到同软件、同布局、同机器分配且明确标注 OFF/DETAIL 的有效成对运行。缺少变量回显也不能证明关闭。这里没有 H100、EFA 或 TP32 实测，不能用本机数字乘次数后宣称解释了全部差距。验证时应固定训练代码、PyTorch/NCCL 版本、节点分配、PP 层表及批量，交替运行 OFF 与 DETAIL，分别记录稳定步吞吐、CPU collective 提交耗时、GPU NCCL 活跃时长、各节点收发字节及 PP 空闲区间。检查等待是否已计入实测带宽，避免重复收费。

[csv]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/bench_final2_mfu2.csv
[tp8]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14099238-bench_3.57G_dp8_tp8_pp4_acc8_mbs4_seq4096_zero1_tpmodeRED_vocab131k.out
[tp32]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14113536-bench_80G_dp1_tp32_pp1_acc64_mbs4_seq4096_zero0_tpmodeRED_vocab131k.out
[pp8]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098725-bench_3.57G_dp4_tp1_pp8_acc64_mbs1_seq4096_zero1_tpmodeRED_vocab131k.out
[oom]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098648-bench_1.34G_dp1_tp16_pp2_acc4_mbs64_seq4096_zero0_tpmodeRED_vocab131k.out
[terminated]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098777-bench_1.34G_dp32_tp1_pp2_acc1_mbs8_seq4096_zero0_tpmodeRED_vocab131k.out
[rerun1]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14018394-bench_1.34G_dp1_tp16_pp4_acc8_mbs32_seq4096_zero0_tpmodeRED_vocab131k.out
[rerun2]: https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098810-bench_1.34G_dp1_tp16_pp4_acc8_mbs32_seq4096_zero0_tpmodeRED_vocab131k.out
[book]: https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/ultra_blog.md#L1388
[aws]: https://aws.amazon.com/ec2/instance-types/p5/
[efa]: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-acc-inst-types.html
[timer]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L601-L690
[rank]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/context.py#L65-L85
[bw]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L1074-L1223
[col]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L123-L246
[colb]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L268-L348
[row]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L455-L584
[ddp]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L797-L865
[grad]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L523-L540
[zero]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/optim/zero.py#L217-L251
[cost]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/llama.py#L913-L925
[layout]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/base.py#L211-L240
[head]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/llama.py#L855-L911
[ce]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L31-L109
[memory]: https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/helpers.py#L607-L617
[c10]: https://github.com/pytorch/pytorch/blob/v2.1.2/torch/distributed/distributed_c10d.py#L1317-L1342
[ag]: https://github.com/pytorch/pytorch/blob/v2.1.2/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L430-L436
[rs]: https://github.com/pytorch/pytorch/blob/v2.1.2/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L540-L546
[wrap]: https://github.com/pytorch/pytorch/blob/v2.1.2/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L553-L580
[fp]: https://github.com/pytorch/pytorch/blob/v2.1.2/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp#L74-L166
