# 怎样用公开训练数据检验规划器

这个验证流程回答两个问题。给定已知并行策略，模拟的吞吐与显存是否可信？面对一批相同工作负载的候选，规划器选到的方案在实测中损失了多少吞吐？两个问题独立计分。所有计算在 CPU 上完成，不需要访问 GPU 集群。

## 复现

本页说明历史公开套件。v0.2 新增的先预测后评分流程和最新参数见[复测说明](v02.md)。历史集中的调试检查延迟由独立 CPU 原语探针给出。

在源码项目根目录执行。第一条调用使用包内样本，完全离线。第二条下载约 1.47 MB 的固定版本 CSV 并校验。第三条重放所有筛选后的记录及厂商场景。报告目录分别包含 `validation.md` 和供自动分析的 `validation.json`。

```shell
python -c "from parallel_planner.validation import validate; validate('public', 'reports/sample')"
python tools/refresh_public.py
python -c "from parallel_planner.validation import validate; validate('full', 'reports/full')"
```

| 套件 | 数据与用途 |
|---|---|
| `public` | 默认。29 条社区样本及 7 个厂商场景，快速检查 |
| `nanotron` | 只运行 29 条社区样本 |
| `reports` | 只运行厂商场景、重算敏感性及候选替换 |
| `full` | 933 条社区记录和 7 个厂商场景。完成一次缓存后即可离线执行 |

脚本会打印缓存的绝对路径。在本项目的交付目录结构下，默认写入项目外的 `../../work/nanotron_full.json`。独立源码目录则写入项目内的 `work/nanotron_full.json`。如需离线转移，使用 `--csv 本地源文件` 从原始 CSV 生成缓存，或通过 `--dest 目标文件` 指定缓存路径，再将环境变量 `PARALLEL_PLANNER_VALIDATION_CACHE` 设为该文件绝对路径。重放时校验规范化 JSON 的 SHA-256，禁止用小样本冒充完整套件。用 `--sample` 可重新生成离线选择供核对。

## Nanotron 实测组

来源为 Hugging Face Nanotron 团队的 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook/blob/main/src/index.html) 和 [固定版本数据与逐次运行配置](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/tree/d58841ceda472c103c127a49a83526ec111f55d4)。实验覆盖每节点 8 张 H100 的 1 至 64 个节点。保留原始任务 ID 便于追溯。原数据集没有明确声明可再分发的独立许可，因此交付包选取少量事实测点，不附原始 CSV、源码或日志。获取和使用源数据请遵守上游条款。

**数据筛选。** 源文件 `bench_final2_mfu2.csv` 有 4,104 条记录，SHA-256 为 `2b20c1ecbab9de9af9627c3ebb727f72bad447ceca1b5503e00abd74ac5e7958`。保留 `after_pp_fix=True`，再保留成功且无 OOM 标记的 838 条、明确 OOM 且带标记的 99 条。剔除任务 14098548 与 14278907 的各两条相互矛盾的吞吐记录，余下 834 条成功、99 条 OOM。小样本在五个预设工作负载中按任务 ID 的 SHA-256 排序，每组选前五个成功任务和最多一个 OOM 任务。抽样没有按吞吐筛选，小样本的 OOM 比例不能外推。

**输入重建。** 成功记录用样本数表示 GBS，而 OOM 记录用 token 数表示。统一重建为 DP × MBS × 梯度累积次数，并与原值核对。根据每个架构的 YAML 确定中间层宽度，隐藏维度 2048、3072、4096、8192、16384 分别对应 8192、8192、14336、28672、53248。前两种共享词嵌入与输出层。记录名的 `_gqa8` 标记对应 8 个 KV 头，其余使用 MHA。OOM 缺失的架构及训练字段由同系列配置推断。使用 BF16、1F1B、序列并行、25 MB 梯度桶、无重算和预设 H100 拓扑。实测带宽、实测显存、吞吐和 OOM 标签都不进入模拟器。

**误差与选择。** 在实测成功且模拟判为可行者中计算逐条绝对相对误差，并给出中位数与最近秩 P90。误判为超限、漏掉 OOM 和无法建模分别计数。工作负载按模型结构、序长、全局批次与卡数分组，至少有 5 条实测成功记录才计算排序。每组在所有预测可行记录中选最快，使用实测吞吐计算损失 `1 − 所选实测值 / 组内最快实测值`。选到 OOM 或未选出配置计为 100% 损失。组内 Spearman 用平均秩处理并列，排除不可行及无实测吞吐的记录。常数序列和不足两条的组无相关系数。组间中位数等权重，避免大组主导结果。

**步时与物理上限。** 固定训练任务中，每卡每步 token 数为序长 × 全局批次 ÷ 卡数。用这个数除以公开单卡吞吐反推步时。步时绝对相对误差为 `|实测吞吐 / 模拟吞吐 − 1|`，与吞吐误差使用相反的比值。厂商数据只对三项 NeMo 基准计算步时误差，排除全程平均、配置不明和 FLOP 折算。所有实测成功项都和相应条件上限比较，包括被模拟器判超限的任务。JSON 的 `all_workloads` 包含不足五个成功任务的组。未观察到超上限只说明此次比较未发现矛盾，不能证明模型准确。

**显存统计窗口与漏报。** 旧版曾用首段前反向峰值对比重置后的优化器统计窗口。v0.2 按各自窗口比较，CSV 的 Mem Alloc 单位为 GiB，不能代替集群峰值。保守准入另算所有阶段最重并存场景和预留。漏报率只在实测 OOM 集上计算。详见[显存说明](nano_memory.md)与[独立检验](../reports/memory_holdout/memory_holdout.md)。

**误差诊断。** 报告按 TP 分层显示原始吞吐倍率。另将具有相同隐藏宽度的所有模型、集群和配置一起留出，在其他至少两种宽度、至少十条有效记录上计算相同 TP 的实测值除以模拟值的中位数。只将此倍率用于留出组的诊断，并用条件上限截断。这一经验校正依赖同一框架的历史测点，不参与原始预测、排序、物理证书或厂商对照。公开数据在开发时已可见，这属于可复现的回顾性评估，不能替代独立新集群盲测。

## 厂商与基模报告

示例放在 `examples/published/`，可作为独立输入重放。包内保存同一组场景的快照以支持安装后使用。程序在调用模拟器前先移除 `evidence` 标签。架构来自公开模型配置，如 [DeepSeek-V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)。并行度、证据等级和比较口径如下。

| 来源 | 已知信息 | 限制 |
|---|---|---|
| [NVIDIA Megatron Bridge 25.11](https://docs.nvidia.com/nemo/megatron-bridge/0.5.0/performance-summary-archive.html) | Llama 3 70B，64×H100，FP8-CS，1602 token/s/GPU。Llama 3.1 405B，128×B200，FP8-CS，661。DeepSeek-V3，256×B200，MXFP8，2139 | 按表中 TP、PP、CP、VP、EP 及批次重放。MoE 有 MTP，强制平衡、不丢 token。缺少完整的重算、优化器状态和内核重叠细节 |
| [DeepSeek-V3 表 1 与 §3](https://arxiv.org/pdf/2412.19437#page=5) | 2048×H800，PP16、EP64、ZeRO-1、DualPipe。14.8 万亿 token 除以 266.4 万 GPU 小时得到约 1543 token/s/GPU | 仅预训练，排除扩窗与后训练。公开数是全程均值，模拟使用最终批次。无法精确复原节点受限路由、自定义通信和 SM 分配 |
| [Meta 表 4](https://arxiv.org/pdf/2407.21783#page=10) 和 [ISCA 2025 §3、§7](https://aisystemcodesign.github.io/papers/Llama3-ISCA25.pdf) | 405B，16384×H100，S8192、TP8、PP16、DP128、CP1；400 TFLOP/s/GPU | 以 GPipe 和 ZeRO-2 近似灵活流水，按模拟 MFU × BF16 峰值换算。文档掩码、分片实现与 FLOP 计数差异均会影响比较 |
| [NVIDIA NeMo 24.01-alpha 表 1](https://developer.nvidia.com/blog/new-nvidia-nemo-framework-features-and-nvidia-h200-supercharge-llm-training-performance-and-versatility/) | 8×H200，S4096、GBS128，Llama 2 13B、70B 分别为 9432、1880 token/s/GPU | 完整并行布局与训练精度缺失。FP8 和并行度为假设。厂商采用了混合精度优化器，默认 AdamW 可能高估状态显存，应保留超限判断 |

候选是在相同模型、硬件和训练工作量下预设的少量并行策略改动。参考假设若超限，会依次测试无重算、选择性重算、全重算，选第一种可行假设并展示各自峰值。预测增益为替代模拟吞吐除以参考模拟吞吐再减一。所有重算都超限时不计算该值。替代策略没有厂商实测背书，尤其在模型偏差较大或候选差距很小时，只适合作为进一步测试的假说。跨层稀疏索引、异构网络及自定义调度没有在这组历史实验中直接验证。

每个厂商场景还执行一次固定参考策略、关闭同卡通信与计算并发的对照。跨卡流水和依赖保持原样。开启重叠的吞吐增益包含通信占用 SM、HBM 以及调度顺序变化带来的影响，与简单的通信时间占比含义不同。仅在两次重放都通过显存与主机内存检查时报告增益。候选比较若仅在模拟中变快但仍低于公开数字，报告会明确提示这一差距。
