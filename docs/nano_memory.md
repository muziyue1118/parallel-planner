# Nanotron 的显存时间窗口

启用 `training.framework = "nanotron"` 后，模型按 BF16、FP32 梯度累积、SwiGLU、序列并行、无激活重算、1F1B 和 ZeRO 0 或 1 计算。覆盖同构 MHA 和 GQA 解码器。它不读取训练日志、观测标签或作业编号。日志只用于核查实现和独立复算输出。

## 先区分三个数

| 返回字段 | 含义 | 比较对象 |
|---|---|---|
| `memory_profile.reported_alloc_bytes` | 全局 rank 0 在前反向结束后重置计数器，到基准表写出为止的优化器窗口估计 | 历史 CSV 的 Mem Alloc。该列写 GB，计算时除以 2³⁰。 |
| `memory_profile.stages[r].phases` | 阶段 r 的前向、损失、反向及更新分项峰值，不含用户预留 | 分阶段日志。核对前反向时只取更新以外的最大项。 |
| `peak_bytes` | 所有阶段、所有建模窗口的最大分配量加 `reserve_gb × 10⁹` | 名义容量判定。PyTorch 已保留但未分配的块、驱动、通信库等未逐笔仿真。 |

例如 [14098532 的原始日志](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/d58841ceda472c103c127a49a83526ec111f55d4/logs/14098532-bench_1.34G_dp1_tp2_pp4_acc32_mbs8_seq4096_zero0_tpmodeRED_vocab131k.out) 中，第 667 行首卡前反向峰值为 39,486.80 MiB，表内分配量只有 5.38 GiB。两者来自不同窗口。[训练器](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L486-L515) 在前反向前后记录显存，[记录函数](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/logging.py#L245-L259) 随后重置峰值。[基准表](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/helpers.py#L588-L633) 取新的峰值，由[全局首卡写出](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/helpers.py#L744-L779)。

## 分层和常驻量

设隐藏维 H、前馈维 F、词表 V、解码层数 L、流水线宽度 P。[公开基准分支的层权重](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/llama.py#L913-L925) 给解码层分配 C = 4H² + 3HF，输出投影分配 VH。该代理对 GQA 同样使用完整 MHA 成本。实际参数量另按 KV 头数计算。

默认分层按 ceil((LC + VH)/(PC)) 逐阶段填入解码层，并为每个后续非末端阶段至少留下一个解码层。末阶段可以只放最终归一化、输出头及损失。此规则根据公开层成本和基准日志中的本地参数数核对得到。历史作业的准确源码提交未随日志发布，[公开分支中的累计阈值实现](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/base.py#L215-L238) 在整除边界或深流水线可能给出不同结果。遇到明确给出的分配时优先使用 `strategy.lengths`。主回放限制 P ≤ L+1，分层辅助函数可额外表达仅含嵌入或输出操作的阶段。

每个阶段独立计算本地参数数 N。投影和词表按 TP 切分，两份 RMSNorm 权重均在 TP 内复制。同进程内的共享输入输出权重仅有一份，跨阶段仍各持一份。令 U 为本 rank 更新的参数数。ZeRO 0 时 U=N。ZeRO 1 对[每个参数分别平分并取首片](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/optim/zero.py#L150-L192)，U 是各张量向上整除 DP 后的和。

- 基础状态为 2N 字节权重、4N 字节连续梯度、4U 字节主副本和 8U 字节 Adam 一、二阶矩。[梯度累积器](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/optim/gradient_accumulator.py#L65-L120) 在 ZeRO 1 下仍为完整本地权重保存 FP32 梯度。
- 仅 DP 大于 1 且 ZeRO 0 时启用 [DDP](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L795-L865)，另计 2N 的 BF16 桶。常规梯度会在每次反向结束后累加并清空。没有把每个微批的参数梯度累加到常驻内存中。
- TP 大于 1 时，解码器保留[列并行](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L153-L156)与[行并行反向](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L487-L503)的两个全宽 BF16 AllGather 缓冲，按进程单例计。只有输出投影时只需一个。每层额外计 RoPE 缓存。
- 历史 H100 日志为 CUDA 12.1。参照 [PyTorch 的 cuBLAS 工作区](https://github.com/pytorch/pytorch/blob/v2.3.0/aten/src/ATen/cuda/CublasHandlePool.cpp#L85-L176)，Hopper 默认按前向和自动求导各一个 handle，每个 32 MiB。执行环境不同可用整数 `hardware.nanotron_cublas_workspace_bytes` 覆盖进程总字节数，包括设为零。

## 哪个生命周期决定峰值

每个物理阶段取前向、损失、输出头反向、解码器反向、梯度累积及更新六个窗口的最大值。令 B 为微批样本数，S 为序列长度。X=2BSH/TP 是分片隐藏状态字节数，Y=2BSF/TP 是分片 FFN 中间量字节数，K 是一个分片 K 张量的 BF16 字节数。

1. [1F1B 预热与交替](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/pipeline_parallel/engine.py#L248-L310) 令从零开始的阶段 r 最多保留 min(微批总数, P−r) 份激活。每层保存两次归一化的输入及输出共 4X。注意力保存 Q、K、V、输出共 2X+2K。MHA 拆分时 Q 视图仍引用整个打包张量，而训练又[单独拼接 KV](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/llama.py#L649-L692)，故增加 2K。GQA 对 Q 单独连续化。再计归一化统计、[FlashAttention 的 LSE 与序列偏移](https://github.com/Dao-AILab/flash-attention/blob/v2.6.3/flash_attn/flash_attn_interface.py#L636-L641)，以及[未融合 SwiGLU](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/models/llama.py#L192-L246) 的双投影、SiLU 输出、下投影输入共 4Y。
2. 令 Z=BSV/TP 为分片 logits 元素数。输出转 FP32 时两份合计 6Z 字节，随后[减去最大值](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/parallel/tensor_parallel/functional.py#L31-L107) 同时持有两份 FP32 张量，需 8Z。指数和反向会复用存储。名义模型取 8Z，异步暂时保留 BF16 输出时按 10Z 做压力检查。
3. 随反向进行，用释放的激活交换新增的 BF16 参数梯度。由于同构解码层中总量随反向层数线性变化，只需对首尾两个位置及全梯度时刻求最大值。未逐笔建模融合内核私有工作区和每条 CUDA 流上的实际延迟释放。
4. ZeRO 1 的参数回收由[扁平化输入、输出列表](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/distributed.py#L189-L215)及 [NCCL 等长 AllGather 的扁平输出](https://github.com/pytorch/pytorch/blob/v2.3.0/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L3256-L3314) 构成。DP 大于 1 时临时量按 2U + 4N 计。若后端消去最后一次复制，乐观情景少计 2N。

乐观情景假设临时区及时复用。保守情景假设未完成的异步工作可能同时保留整份梯度、激活和前向临时量。用 `training.memory_policy = "conservative"` 按保守情景做容量筛选。二者只覆盖所列张量的生命周期假设，不能保证真实进程不超出范围。启动带宽测试单列 `bandwidth_probe_bytes`，依据[带宽测试的独立分配](https://github.com/huggingface/nanotron/blob/67c5ebb6a925cb47026b22013af8bd1bb6c46d93/src/nanotron/trainer.py#L1085-L1128)，避免与尚未建立的训练状态相加。

## 复测历史作业

从项目根目录运行以下命令。第一条离线重算清单，第二条核对固定 CSV 与公开日志，第三条运行纯算术测试。

```sh
python tools/peak_probe.py
python tools/peak_probe.py --fetch
python -m unittest discover -s tests -p test_nano_memory.py -v
```

原始日志默认只缓存到工作目录的 `work/nano_diag`，已有文件可通过 `--cache` 与 `--csv` 指定。使用 `--parse` 解析本地文件并逐项核对清单。只有 `--write` 才写出报告，可用 `--out` 指定另一个目录。

[历史清单](../reports/peaks/manifest.json) 和[复核表](../reports/peaks/summary.md)固定 13 份具有完整重置区间的成功日志，以及旧版等分层容量检查漏报的 18 条 OOM。这些样本专用于诊断。原始 CSV 的 3 个作业将模型规模前缀写成 80G，日志为 78.7G，清单用 `name_prefix_match` 标明，并核对启动作业号、运行名后缀和结构字段。14113511 的固定日志地址返回 404，保留其 CSV 状态，无法确认异常位置。NCCL 分配失败和 PyTorch 异常在清单中分开处理。多 rank 日志交织时调用点只作诊断线索。不要将失败时已分配量当作该作业本可完成的峰值，也不要用优化器窗口的误差代表全程预测精度。
