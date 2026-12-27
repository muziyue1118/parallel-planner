# 第三轮外部验证与证据

[预注册](protocol.md)先于选集。整理者核查公开数据并冻结文件，未运行规划器。预测者先固定引擎和配置，预测写盘后才评分。文件 SHA-256 用于发现修改，不构成加密隐藏、第三方托管或可信时间戳。原始论文和 CSV 公开可查，结果的独立性取决于操作分工。以下均为真实硬件上的训练测量，不能代表整个预训练周期的吞吐或最终精度。

## 离线复现

把本目录完整保留。在含有 parallel_planner/ 的项目根目录执行，按实际位置修改脚本路径。预测阶段可将 sealed/ 暂时置于另一台机器。将控制台返回的哈希独立记录，评分时恢复 sealed/。

```powershell
python -B tools/holdout03/score.py --project . --out replay-03/moe --predict-only
python -B tools/holdout03/score.py --project . --out replay-03/moe --score-only --forecast-sha256 <第一次输出的哈希>
```

不传阶段参数时按同样的顺序一次完成。默认 94 例。仅处理 27 项直接吞吐时两条命令都加 `--suite throughput`，仅做补充排序时加 `--suite eos`，请为不同批次指定不同输出目录。引擎指纹涵盖包下 Python、JSON 和 TOML 文件。评分脚本校验预注册、输入、标签、预测顺序、引擎和脚本自身指纹。输出 predictions.json、scores.json 和 holdout.md。不要用测试误差反推后再把原数据称作未见样本。

| 证据 | 硬件 | 个数 | 评价范围 |
|---|---|---:|---|
| BioNeMo 原生 TE | 单节点 8×B300 SXM | 8 | 新权重架构与独立 GPU 型号。主验证，另按两种精度分开排序 |
| BioNeMo 原生 TE | 单节点 8×B200 | 8 | 已用硬件，分精度复核 |
| NeMo 25.07 | H100、B200、GB200 | 10 | 已用硬件，厂商跨节点单配方 |
| Bridge 26.06 | GB300 | 1 | 已用硬件，跨优化器近似，单列 |
| NVIDIA Eos | H100 | 67 | 已用硬件，16 组 MFU 排序，不估算实测绝对吞吐 |

B300 是独立八卡系统，和先前 GB300 同属 Blackwell Ultra，不能据此声称跨芯片架构或跨厂商泛化。B200 及其他历史硬件沿用已见设定。调查了 AMD Primus、ROCm、Trainium、TPU 等资料。支持型号的脚本、缺少并行参数的汇总 MFU、推理、LoRA、已见模型和单算子微基准均不作为替代样本。

## BioNeMo 原生训练基准

[NVIDIA 源码目录](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/tree/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te)固定版本 76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7。[B300 CSV](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/mixtral_8x7b_8xB300.csv)和[B200 CSV](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/mixtral_8x7b_8xB200.csv)两个文件均取全表。两种精度、EP 1/2/4/8、DP 子域 8/4/2/1，共四组，每组四个选择。训练采用 PyTorch 26.06、预训练的 Mixtral-8x7B-v0.1 和指定版本 DCLM 数据，完整正向、反向和优化器更新。没有使用 HF 参考实现的 EP 表，其注意力数据重复、目标批次不同。

- 配置以 benchmarks/benchmark_8xGPU.sh、hydra_config/L1_8x7B_B200.yaml 和 defaults.yaml 为准。B300 每卡 16384 token，最长 8192，换算成 MBS 2、GBS 16。B200 每卡 4096 token，最长 4096，换算成 MBS 1、GBS 8。梯度累计均为 1。这里的批次是等价满长序列，实际 THD 打包的样本长度未公开。按满长近似一般高估注意力工作量，故涉及具体数据流的条件上界只作诊断。原始吞吐含 input_ids 张量全部元素和 32 对齐填充。
- [训练记录器](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/perf_logger.py)和汇总脚本用第 30、40、50 步对应的三个稳定窗口。吞吐取 tokens_per_s_per_gpu，步时单独取 step_time_s。平均值不必精确互逆。**mem_gb 单位实际是 GiB**，由步后 torch.cuda.memory_allocated() 除以 1024³ 后平均。它不代表激活高峰、reserved 或 nvidia-smi 占用。仅保留原数值，不给峰值误差。
- [并行实现](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/distributed_setup.py)使用二维网格 (dp, ep)，rank 先遍历 ep。规划器的注意力 DP 始终为 8，dense_shard_size 等于 CSV 的 dp。dp>1 时为 ZeRO-3 近似，各层只在 dp 子域 fully_shard，局部 dense 梯度逐张量跨 ep 做 AllReduce。dp=1 完全跳过 FSDP，以 ZeRO-0 表示。按 [PyTorch FSDP2 默认规则](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)，解码层前向后重新分片，根模块保留到反向。规划器对根模块使用相同的层级近似。
- [专家实现](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/modeling_mixtral_te.py)在来源端逐专家填充至 256 行倍数后发包，先交换 int32 计数，随后分别发送 BF16 hidden 和 FP32 prob。回收 hidden 同为 BF16。梯度以模型 BF16、每元素 2 字节近似。两种精度均选用 fused_grouped_mlp 配置，实际表现受后端是否触发融合影响。MXFP8 涵盖专家计算，参数初始化使用持久低精度表示。BF16 的 FP32 主权重通过额外 16 位余数维护。模型的参数与优化器存储、元数据同步只作近似。未观察实际路由轨迹，使用 uniform，不根据实测吞吐反推不均衡。
- 峰值取基准脚本的无稀疏 BF16/FP8 算力、[DGX B300 规格](https://www.nvidia.com/en-us/data-center/dgx-b300/)和[Blackwell Ultra 资料](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)。单卡 HBM 288 GB 标称、8 TB/s，NVLink 900 GB/s 单向。按 [FlashInfer 的 B300 测试条件](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/experimental/cake_kimi_k3_attn_res/README.md)使用 148 个 SM。未借用 GB300 整柜连通性。
- FusedAdam 未覆写动量数据类型，按 [Transformer Engine 优化器](https://github.com/NVIDIA/TransformerEngine/blob/v2.16/transformer_engine/pytorch/optimizers/fused_adam.py)的默认 FP32 一、二阶状态。没有配置激活重算。MXFP8 明确要求前向 CuteDSL 融合支持，BF16 使用相同的 grouped gate/up、ScaledSwiGLU、grouped down 链，具体融合范围不能由配置保证。

## 厂商跨节点配方

- [NeMo 25.07 归档](https://docs.nvidia.com/nemo-framework/user-guide/25.11/performance/archive/25.07-performance-summary.html)的预训练表中全部 Mixtral 行。括号外是当步 per-tensor FP8，括号内是 MXFP8。显式采用原始 TP、PP、CP、VP、EP、MBS、GBS 和序长。补全假设为 ETP 1、分布式优化器 ZeRO-1、无重算、路由 uniform。只有 H100 Mixtral-8x22B 的 GA 与批次不一致。采用 GBS 256、MBS 1、GPU 256、TP 4、PP 4、CP 8，得到 DP 2 和 GA 128。原表给出 GA 32。保留该行与原 GA，不能断言原始运行的真实批次。
- [Bridge 0.8.0 归档](https://docs.nvidia.com/nemo/megatron-bridge/0.8.0/performance-summary-archive.html)选择出现 Kimi_K2 的最新容器 26.06，使用预训练模式。原实验是 Muon，工具只实现 AdamW。保留为单独附录。使用真实 61 层、首层 dense、其余 60 层 MoE、MLA、单共享专家。部分工作量、内存和通信不等价。
- 模型配置来自 [Mixtral-8x7B](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/config.json)、[Mixtral-8x22B](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1/blob/e1cd34ff1747406fb2277635ed25242803009bc2/config.json)、[Qwen2-57B-A14B](https://huggingface.co/Qwen/Qwen2-57B-A14B/blob/f29d6a182178ddf39f68f403361779b2d37fdce8/config.json)和 [Kimi-K2-Base](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/ce72df012259dcc55d945e890f815fe7ef69159c/config.json)。Qwen2 的共享专家宽度 20480，按 8 份宽度 2560 等价表示。并非声明它实际启用 8 个独立共享核。

## 论文排序

[Liu 等，MoE Parallel Folding，v3，第 4 节及附录表 3 和 4](https://arxiv.org/pdf/2504.14960v3#page=18)。使用 NVIDIA Eos H100、PyTorch 2.5.0、CUDA 12.6、BF16。统一序列 4096，表 3 为 GBS 256，表 4 为 GBS 1024。单卡 BF16 峰值按论文 989.5 TFLOP/s，单向 NVLink 450 GB/s，网间 400 Gbit/s。混合了已有 Dense 模型 Llama3-70B 的衍生架构不入集。保留 Mixtral-8x22B、其 64 专家 top8 细粒度变体 G8T8、Qwen2-57B-A14B 的全部策略和规模。表 5 含相互重复的跨模型配置，且部分 PP/TP 与模型不匹配，不把该表作为新增独立样本。

表 3 每组有 FSDP、FSDP + EP、TP + EP + DP、MCore 和 MCore w/ Folding 五项。表 4 每组四项，按论文说明复用表 3 维度。FSDP 两种方法映射到 ZeRO-3，其余映射到 ZeRO-1。没有 folding 时假设 ETP 等于 TP，folding 使用表中 ETP 1。所有方法使用统一的 MBS 1、VP 1、1F1B、无重算。原文 token dropping 的容量因子为 1，以均衡容量作代理。MFU 原始单位为百分数，同硬件、模型和 workload 下按比例排序，避免将未知的 FLOPs 计算口径换算成绝对吞吐。实测来自论文在每类策略下找到的代表方案。排序损失只针对这些候选，不能证明搜索空间的最优性。

## 复查与封存

评分后可联网核查冻结记录，额外需要 pypdf。命令为 `python -B tools/holdout03/verify_sources.py --scores reports/holdout03/scores.json`。该脚本核对 [sources.json](sources.json) 中 16 个上游文件的 SHA-256，解析两份原始 CSV、两张厂商页面及论文表格。标签以事实数值摘录，未附带第三方软件、原始文档、数据集或权重。上游页面重建或代码路径调整会导致校验失败，脚本不会自动替换封存记录。

- 预注册 SHA-256 为 d0ab77ac7b74b61ecec0414274b0842ceb694d1769c51603954bee529b146800。
- 初版输入为 9671fb15ebbb098a5cc572f49d763c1270f35737ca8245478c77696529ec8701。根据 TE 路由源代码，在预测前加入来源端填充、发送与接收字节数、计数交换格式，得到 8b7789c60a1555a2f6aef89381a026e2179c186d0814002226ba15e4a361d426。
- 核查启动脚本后，仅为 BioNeMo BF16 8 项添加 2 字节余数。最终输入 SHA-256 为 3da16711483533b62f1906473427fc6bdaabe65e62f725f2d8abb5b076d1b116。
- 观测 SHA-256 固定为 5e22ab1eb07dca6f7647463cda461d04cd60b8e8d4e8b7e564333ace409112f7。两次字段补充均未改变观测、样本、分组及评分规则。
- 最终评分脚本 SHA-256 为 87d19d366c78a467d46637b24c0d9ce7423716e4398de00723a73c89453b27ce。标签与输入严格分文件，评分前不要阅读 sealed/。
