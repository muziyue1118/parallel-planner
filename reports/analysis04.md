# Blackwell 的一步训练时间去了哪里

[快速开始](../README.zh-CN.md) · [交互看板](../overview.html) · [计算假设与复现](../docs/v04.md) · [逐项消融](study04.json) · [内核核对](kernel_check04.json)

**结论**　B200 和 B300 上一轮的回退有两部分。原来把异步提交当成随时可用的预取，漏掉数据依赖。算子又采用能看见所有专家形状的最优分块，默认操作数只穿过 HBM 一次。两者组合对底层实现要求太高。补上这些成本能解释一部分，但不能从论文和 CSV 唯一推断慢在哪里。没有把 0.617 秒设置成罚时，也没有用任何端到端标签调整系数。下文的回放、同形微基准和新模型验收是三组独立统计。

## 1　先核实 0.617 秒的含义

[原始 B300 表](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/mixtral_8x7b_8xB300.csv) 给出 Mixtral 8×7B BF16、八卡、EP=1 的平均步时 2.043 秒和每卡 8,113 tokens/s。上一版的名义估计 1.0614 秒，差 **0.9816 秒**。把那版的通信全部串行是 1.4089 秒。对满足指定对齐、路由守恒和那版成本公式的任意路由都取上包络，得到 [1.425708 秒](route_ceiling.json)。因而旧模型即使做这些极端变动，仍差至少 **2.043 − 1.425708 = 0.617292 秒**。这是对旧解释能力的反证。没有哪个内核被测出运行了 617 ms。旧包络不约束新增的缓存、主机或分配操作。

[计时器](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/perf_logger.py#L135-L178) 每 10 步按主机墙钟求均值，末尾的指标更新可能同步流并影响下个窗口。[脚本](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/benchmark_8xGPU.sh#L100-L155) 用本地 parquet、打包与分词。B300 对应每卡名义 16,384 token、最大长度 8,192，B200 为 4,096 与 4,096。实际打包、对齐与窗口平均使 16,384/2.043=8,020.6 不等于 8,113。吞吐和步时分别使用原始标签，没有用其中一个覆盖另一个。模拟将其近似为定长序列，未获得文档边界，可能高估注意力工作。显存列的窗口和单位也不能直接作为整步 allocation 校准值。

### 拆开同一个 EP=1 样本

每行只在上一行基础上继续改动。次序会改变增量。以下均为模拟秒数，串行列是禁止算通重叠的反事实。第一行与第二行还包含版本的其他小变更。

|步骤|步时|增量 ms|串行|与 2.043 的差|
|---|---:|---:|---:|---:|
|v0.3 归档|1.0614|—|1.4089|0.9816|
|v0.4 仍选最优 tile、只读一次、无 FSDP 搬运|1.0633|1.9|1.4109|0.9797|
|按平均形状选 tile|1.0638|0.4|1.4113|0.9792|
|有限 L2、N 优先|1.1649|101.1|1.5124|0.8781|
|FSDP 分片打包和收集后复制，即新版常规路径|1.2678|102.9|1.6142|0.7752|
|主机依赖限制下一层提交，直接时延仍为零|1.3776|109.8|1.6142|0.6654|
|分参数梯度范数、延后副本同步|1.3836|6.0|1.6202|0.6594|
|本地排列和 16 B/token 批数据，按源码补充的执行情景|1.3935|9.9|1.6321|0.6495|
|额外假设 BF16 激活分解成独立算子|1.4921|98.6|1.7307|0.5509|

**主要解释是数据搬运和依赖，不是 tile 选择本身。** 最后一行只作敏感性。按执行情景，完全串行仍差 411 ms。若 BF16 激活分解，串行仍差 312 ms。两者均为固定路由下的差，不能和旧版的任意路由界做等价比较。[可直接重放第八行](../examples/runtime04.yaml)。B200 BF16 EP=1 的分解情景为 0.649 秒、串行 0.877 秒、实测 0.938 秒。B200 MXFP8 EP=1 为 0.585、0.733、0.634 秒。后一项已落在两个情景之间，给所有平台加同一惩罚会破坏这种差别。

## 2　逐个检验原因

### 实际内核与供数效率

[Transformer Engine 的 grouped cuBLASLt 路径](https://github.com/NVIDIA/TransformerEngine/blob/v2.16/transformer_engine/common/gemm/cublaslt_grouped_gemm.cu#L980-L998) 将各问题的平均 M、N、K 交给启发式选型。[CUTLASS](https://docs.nvidia.com/cutlass/4.3.0/media/docs/cpp/grouped_scheduler.html) 描述了分组工作分配。不能假设每个前向、输入梯度、权重梯度都能在相同数据上挑到实际代价最低的路径。BioNeMo 对 [MXFP8 强制要求融合](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/modeling_mixtral_te.py#L330-L365)，TE 2.16 与 2.17 的前反向覆盖也不同。BF16 实际是否分解、CuTeDSL/库算法、cluster 和物理 tile 未由日志给出。

下表是 B300 BF16 EP=1 的某一层，所有专家合并后的单次投影。有效 TFLOP/s 为有用工作除以服务时间。利用率是波次调度指标，不能解读为 SM 实测占用。采用 128×256 和 126 MiB 缓存假设。

|投影|方向|有效 TFLOP/s|波次利用率|额外 HBM GB|限制因素|
|---|---|---:|---:|---:|---|
|门与上投影|F|918|99.5%|46.21|HBM|
||dX|1,478|99.9%|5.81|矩阵|
||dW|1,495|99.5%|0|矩阵|
|下投影|F|1,478|99.8%|2.91|矩阵|
||dX|1,466|99.0%|0|矩阵|
||dW|1,495|99.5%|9.18|矩阵|

32 层专家矩阵服务合计 0.8493 秒，按有用工作加权为 1,305 TFLOP/s。额外操作数读取合计约 2.05 TB，只有从矩阵受限切换到带宽受限的部分才会延长关键路径。换为 M 优先，分解情景从 1.492 秒降到 1.415 秒。固定六种 tile 给出 1.411–2.428 秒。64×128 恰好给出 2.037 秒，**没有证据实际用了这个 tile，因此不采用它**。这个例子表明仅凭整步时间无法辨认内核。

- [MIT ORCD 的 60 秒 cuBLASLt 对照 `4](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/COMPARISON-b200-vs-b300.md) 给出优化过的单矩阵 BF16 约 1,396 / 1,437 TFLOP/s，FP8 约 2,524 / 2,524。B300 名义 BF16 口径在不同资料中有 2,250 与 2,500 的差异。保持原回放 2,500，单独以观测持续速率为上限，分解情景增至 1.543 秒，不能独自解释差额。不同形状、功率与分组后端不可通用换算。以[独立 L2 微基准](https://arxiv.org/pdf/2612.19167#page=9)的有效 23 TB/s 额外限速在此情景中没有改变关键路径。
- **冻结后核对实际内核。** 采用 [Olmo-core 附录 A.11 表 44](https://www.taotianhua.com/olmo-core-moe/appendices/a-kernel-interfaces-and-profiling-reference/) 的 4 / 8 组 BF16 前向、K=8192、总 N=81920、CUDA Graph，按该研究口径 2,250 TFLOP/s。公开的 24 个舍入点上，默认遍历误差中位数 **12.60%**，只算一次读取为 14.14%。M≤128 时 **43.22%**，256–4096 时 **3.48%**，≥8192 时 **16.12%**。8 组、M=4096 预测 1,376、实测 1,331，M=65536 预测 1,391、实测 1,167。小 M 低估固定发射和访存成本，大 M 的持续功耗限制、缓存驻留和执行频率仍未解决。该证据只有前向，不覆盖 Mixtral 的反向和精度转换。[脚本](../tools/kernel_check04.py)。
- [Olmo-core 图 59](https://arxiv.org/pdf/2611.18956#page=97) 中量化、scale 重排和反量化可占 BF16 累计内核时间的 3.0%–10.3%。跨流时长之和与墙钟的差别很大。v0.4 沿用显式转换流量，不能由一个 FP8 峰值推断整步翻倍。

### 主机队列和数据准备

[初始化](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/distributed_setup.py#L167-L192) 把 EP 进程组传给所有层，包括大小为 1 的组。[分发代码](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/modeling_mixtral_te.py#L1438-L1494) 按组是否为空选择路径，读取三组 split 列表，排序并复制。[融合专家入口](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/modeling_mixtral_te.py#L620-L631) 再把拆分列表送回设备。按每层三个读取和一个上传建立 128 次依赖。设备已有工作期间 CPU 等待可被掩盖，等待不应全额相加。与自动预取比较，强制提前提交为 1.385 秒，按需拉取为 1.720 秒，差异在队列可提交的时刻。[另一套八卡 B300 的真实时间线](https://arxiv.org/pdf/2611.18956#page=147) 也观察到同步组反复出现 GPU 间隙，但该图不能量化本例延迟。

若把 617 ms **全**归在 128 个直接往返，每次都要额外暴露约 4.82 ms。设为 10 / 100 µs，分解情景只增加 1.29 / 12.90 ms，含裁剪检查。改设每内核的主机发射为 10 / 100 µs，得到 1.508 / 1.738 秒。这些是压力测试，参数不进入正式预测。CPU 排队、空闲、同步与 GPU 活动必须用时间区间交集检查。

[实际数据设置](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/hydra_config/L1_8x7B_B200.yaml#L18-L41) 为每 rank 一个 worker，读取本地 parquet，4 条一批分词、打包。[训练循环](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/train_fsdp2_ep.py#L218-L256) 逐个张量转设备，反向结束再同步稠密副本、计算混合裁剪和更新。以 16 B/token、64 GB/s 算，批数据本身约 4.1 µs，未计 pageable 内存、拷贝启动、文档边界和主机等待。每 worker 持续 100k tokens/s 时计算可覆盖准备，10k 时步时至少为 1.6384 秒。若仅靠稳态生产限速达到 2.043 秒，最慢 rank 需降到约 8.02k tokens/s。如果改用阻塞迭代器，100k 时整步为 1.656 秒。**没有各 rank 取数时间或队列深度，就无法证明实际发生过饥饿。** 预取耗尽、长文档突发、定期日志与最慢 rank 放大仍需轨迹。

### 通信与运行时调度

EP=1 消除了跨卡专家交换。八路数据分片仍有每卡约 8.43 GB 普通参数组和 236.76 GB 专家分片组的模拟链路流量。[FSDP2](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py) 包括扁平缓冲填充和拆出。按读取加写入计算新增服务 101.83 ms。对梯度范数采用[逐参数归约](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/distributed_setup.py#L90-L123)，按每个局部分片读一次，裁剪是否真正触发另设开关。EP=8 时 DP 分片宽度降至 1，FSDP 修正消失。B300 BF16 EP=8 按源码情景约 1.213 秒，实测 2.197 秒，相差 0.984 秒。故修正预取仍无法解释所有 EP 的共同偏差，还需要关注大批次 grouped GEMM、同目的地偏斜、路由辅助归约、量化重排和 NCCL 等待。

## 3　开发回放与独立验收分列

[旧版回放](analysis03.md)中，v0.2 到 v0.3 的吞吐误差由 B200 67.44% 变成 91.27%，B300 60.17% 变成 79.45%。在 v0.3 仅禁止预取分别为 64.45% 与 61.55%，说明新增的重叠假设是回退的重要来源。以下为同 16 条已知记录，分别按每条 |预测 / 观测 − 1| 取中位数。各列均保留所有测点。

|每组 8 条|v0.3 吞吐|v0.4 常规吞吐 / 步时|源码情景吞吐 / 步时|再假设 BF16 激活分解|
|---|---:|---:|---:|---:|
|[B200](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/mixtral_8x7b_8xB200.csv)|91.27%|56.61% / 37.28%|48.05% / 33.50%|44.10% / 31.83%|
|[B300](https://github.com/NVIDIA-BioNeMo/bionemo-recipes/blob/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks/mixtral_8x7b_8xB300.csv)|79.45%|60.41% / 38.37%|55.31% / 36.38%|44.51% / 31.59%|

B200 两种精度的源码情景排序都正确。B300 的 Spearman 分别为 −0.4 和 −0.2，错误地都选 EP=8。MXFP8 实测首选 EP=2，BF16 首选 EP=4，相对损失各 7.65%、8.31%。以这台 B300 为例，要保留 2、4、8 同工作量复跑。模拟首选没有达到 5% 目标。

### 冻结后才评分的主集

[协议与来源](../tools/holdout04/README.md) · [v0.4 每一行](holdout04/holdout.md) · [v0.3 相同输入](holdout04_v03/holdout.md) · [显存原始口径](../tools/memory_holdout04/sealed/sources.md)

|验收项|阈值|结果|结论|
|---|---:|---|---|
|稠密 GPT 吞吐 / 步时补充|各 ≤10%|[MIT ORCD 27 个作业](dense04.md)为 26.74% / 21.10%|未过|
|MoE 主集吞吐 / 步时|各 ≤15%|15/15 可计算。旧 28.4% / 30.0%，新 28.4% / 30.5%。新版 P90 为 66.9% / 42.3%|未过，步时略退|
|新平台与同系列新尺寸|各 ≤15%|VR200、GPT-OSS 20B，4 条为 55.4% / 35.6%|未过|
|新尺寸，已有设备|各 ≤15%|B200 五条 22.6% / 29.2%，B300 两条 18.0% / 22.0%，GB200/300 三条 33.7% / 26.8%|未过|
|新架构，已有设备|各 ≤15%|H100 OLMoE 一条 214.3% / 68.2%|未过|
|排序与首选损失|≥0.85 / ≤5%|主集没有严格配对。独立补充组只有一对重算候选，ρ=1，损失 0|主集缺证据|
|[分配峰值](memory_holdout04/memory_holdout.md)|≤10%|11 条，[旧版](memory_holdout04_v03/memory_holdout.md) 42.2%，新版 20.1%，P90 25.2%|未过|
|OOM 漏报|≤5%|19 条，漏报 2/4 → 0/4，误报 1/15 → 0/15|本集通过，样本不足|
|超过条件物理上界|0|主集 0/15，另 3 条软件对照和 2 条重算对照也没有超界|本集通过|
|小网格最优值与穷举一致|100%|[穷举测试](../tests/test_planner.py)、[专家布局验证](../tests/test_routing_v03.py)通过|限测试网格|

**冻结后的稠密模型补充检验。** [MIT ORCD 原始作业与规则](../tools/dense04/README.md)覆盖单节点 1–8 卡、36 层、4096 维、BF16 的 GPT。27 个成功作业均高估吞吐，B200 11 个的中位误差为 25.99%，B300 16 个为 30.62%。每条工作量固定，步时误差可从正吞吐误差 e 换算为 e/(1+e)。B200 单卡偏高 24.19%，B300 单卡偏高 26.23% 与 29.67%。原日志单卡 forward-backward 为 11.286、10.707、10.421 秒，已经超过模拟整步约 2.1–2.4 秒。batch-generator 为 42–49 ms，optimizer 为 67–68 ms，前者与前反向计时嵌套，不能重复扣除。单卡没有 EP、DP 网络或跨机争用，说明仍有基础投影、注意力、损失、发射和执行栈偏差。此处是同一项目中未参与建模的训练日志，多个重复作业，不与预先登记的 MoE 样本混算。

主集有 6 个高估、9 个低估。[MLCommons 固定提交](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7) 的 17 种提交、169 次成功训练，用去首块后训练区间重算，14 种进主集、3 种作对照。这是非官方再分析。B200 和 B300 的 7 条新记录**全部低估**，与旧 BioNeMo 的方向相反。旧案例使用主机控制 FSDP2，而新组用整步图和融合分发近似。同样的 VR200 8 卡输入，两个软件版本每卡实测约 82,924 与 103,014，工具均给 125,485。补齐跨节点实际拓扑、融合通信粒度、scale 重排和图覆盖度比统一调低 Blackwell 效率更有意义。

[MINT 表 7](https://arxiv.org/pdf/2612.29748#page=21) 的 OLMoE，预测 1.094 秒、实测 3.438 秒。每次更新有 16 个微批，重复 16 层，平均每个微批每层需多暴露约 9.16 ms 才能补齐。该换算不能证明成本都在专家层。需要真实专家计数、TP/ETP 归约、图覆盖与 CPU 时间线。没有因为离群而排除。[独立 B300 二选一](holdout04/pair-scores.json) 的 Olmo-core 模型，实测不重算 54,680、整块重算 43,220，预测 62,033、46,374，吞吐与步时中位误差 10.37% 和 9.33%。[部分结构来自参数量约束](../tools/holdout04/pair.md)，旧引擎缺自定义硬件的 FP8 字段而拒绝，不能据此声称优于旧版。没有同时在全新家族和新平台上的充分测量。

### 显存漏报为什么改善

旧模型在通用训练中难以分辨 FP32 autocast、分片主权重、低精度 Adam 矩、全词表损失和不同反向生存期。新版按阶段算同时存活的字节。[旧 A30 等 10 条回放](memory_study04.json) 在没有补全布局时仍漏报 1/4，补全后为 0/4，另有一次预留导致的误拒。新组识别了 RTX 4090 两个大微批 OOM，另两个来自 A100 与 L4。新设备还包括 RTX 5090 与 RTX PRO 6000。只有四个真 OOM，若勉强视为独立同分布，零漏报对应的单侧 95% 精确上限仍为 1−0.05^(1/4)≈52.7%。即使零失败也需至少 59 个独立 OOM 才能把这个上限压到 5%。这些实际样本还存在相关性。不能据此承诺新模型不 OOM。

[显存逐项审计](../docs/memory-audit04.md) 中，GPT‑2 的六个成功点全高估。微批 16、序长 1024、词表 50304，多持有一份 BF16 logits 就差 1.535 GiB，仍不足以解释全部偏差。Qwen 四个可比成功点反而偏低，不能统一缩小预留。显式存储窗口目前限规则稠密 DP。MoE、流水线和跨层场景依旧依赖事件生存期模拟。

## 4　怎样在真实训练中排查

先在实际 EP=1、2、4、8 上保持每卡有效 token 和输入文档一致。分别跑预装设备批、固定 CPU 批、真实分词打包，记录每 rank 的取数等待、拷贝和日志窗口。同时采集带标记的 F、dX、dW、预取、裁剪和 optimizer 时间。只有实际屏障之间的未覆盖区间能计入增量。用[轨迹审计](../docs/trace_audit.md) 求设备活动并集和主机交集，单独测无 profiler 时的稳态总吞吐。再按真实分块、功率、HBM/L2 计数和路由直方图约束模型。未拿到该配方对应的实机时间线，因此这版保留未归因部分。
