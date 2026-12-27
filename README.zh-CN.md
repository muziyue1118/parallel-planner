# Parallel Planner v0.4.0 · 大模型预训练并行规划器

[English](README.md) · [下载](https://github.com/muziyue1118/parallel-planner/releases/tag/v0.4.0) · [离线看板](overview.html) · [计算方法](docs/v04.md) · [Blackwell 误差复盘](reports/analysis04.md) · [显存核查](docs/memory-audit04.md)

给一个模型和一组机器，先估计一步要多久、每张卡能处理多少 token、哪个阶段最容易 OOM，再把候选并行方式和跨层张量传递排进一条时间线。适合新模型立项、集群选型前的粗筛和实测前缩小搜索范围。

```bash
python -m pip install https://github.com/muziyue1118/parallel-planner/releases/download/v0.4.0/parallel_planner-0.4.0-py3-none-any.whl
parallel-planner estimate --hf Qwen/Qwen2.5-1.5B --gpu H100 --gpus 8 --seq 4096 --batch 64 -o results/qwen
```

把 `--hf Qwen/Qwen2.5-1.5B` 换成本地 `./config.json` 或模型目录即可离线运行。也可先跑 `parallel-planner estimate demo-moe`。`--batch` 表示一次更新的全局序列条数。`--hf` 只取公开配置，不下载权重。支持的命令行预设有 A100、H100、H800、H200、B200 和 B300，其他硬件可在 YAML 自定义。

打开输出的 `report.html`，查看时间线和条件上限。`summary.json` 给出候选与拒绝情况，`case.json` 可复查输入。下载源码包后还可以打开 `overview.html` 生成命令和浏览验收数据。请使用新输出目录。稠密纯 DP 建议按实际实现选 [显存布局](examples/memory04.yaml)，MoE 请补充 [主机同步与融合信息](examples/runtime04.yaml)。HF 配置无法自动还原任意跨层算法，参考[前两层注意力 Indexer 示例](examples/indexer.yaml)。

![离线命令生成器](docs/overview.png)

**本版未全面达标。** [15 个新 MoE 测点](reports/holdout04/holdout.md)吞吐和步时中位绝对百分比误差为 28.4%、30.5%。[19 个容量样本](reports/memory_holdout04/memory_holdout.md)漏报从 2/4 降为 0/4，误报从 1/15 降为 0/15，11 个可比峰值误差从 42.2% 降为 20.1%。小样本不能保证新场景不 OOM。B300 的 EP 排序仍不可靠，推荐多保留几组方案做实机验证。原始代码使用 [MIT](LICENSE)，[第三方数据单独说明](NOTICE.md)，默认不含 ScalePlan 表。

这是一个在 CPU 上运行的研究原型。它将 Dense / MoE 训练图和硬件参数转换成候选并行布局、流水线轨迹、条件吞吐上界和可复查的模拟结果。最适合筛选需要实测的配置及排查设计瓶颈。报告含一步训练的前向、反向、梯度通信和 AdamW 更新。

**适用范围**　上界依赖固定训练算子与给定峰值。搜索证书只覆盖打印出的离散网格和当前代价模型。公开数据中绝对速度和显存误差仍大，不能用单次模拟承诺实际吞吐、显存合规、训练质量或投资回报。

## 运行一个案例

需要 Python 3.10+。打开项目目录。Windows、macOS 和 Linux 均可使用 Python 模块入口。已在 Windows、Python 3.13 上测试。

```bash
python -m pip install .
python -m parallel_planner solve examples/route_trace.yaml --backend both --budget 60 -o results/route
python -m parallel_planner replay examples/bloom_ds.yaml -o results/bloom
python -m parallel_planner solve examples/indexer.yaml --backend both --budget 60 -o results/indexer
```

用浏览器打开生成的 `results/indexer/report.html`，页面完全离线。上方可切换阶段和缩放时间线，下方展示每个阶段的显存峰值、跨层依赖、通信量及条件界。同目录有 `result.json`、可回放的 `selected.json`、`ranks.json`、`trace.json`（Perfetto）、Megatron 的兼容性诊断以及可表达时的参数片段。

如果已安装 PyYAML 与 SciPy，在源码目录可直接运行第二条命令。可选功能的安装与验证方法如下。

```bash
python -m pip install ".[exact,test]"
python -m pytest -q
python -m parallel_planner --help
```

`exact` 启用 OR-Tools 的 CP-SAT **切点子问题**。有限网格证明与 CPU 模拟默认不依赖它。导入可信本地模型可选 `.[torch]`，已有 PyTorch 环境可直接使用。刷新微基准另需 `.[refresh]`。包目录另附一个 wheel，可从它安装命令行和 Python 库。源代码包包括可运行的 YAML、测试、说明和报告。

## 换成自己的模型

复制 [跨层示例](examples/indexer.yaml) 或 [MoE 示例](examples/moe.yaml)。若已有 Hugging Face 配置，可写 `model: ./config.json`，路径相对场景文件。导入自定义 PyTorch 时仅对可信代码使用 `--trusted`，该操作会执行本地 Python。模型无需真实训练权重。论文与文字输入由 Skill 结构化，来源、缺失信息和假设需要保留。

```yaml
name: My pretraining run
model: {hidden: 4096, heads: 32, kv_heads: 8, layers: 32, ffn: 11008, vocab: 32000}
hardware: {gpu: H200, gpus: 16, per_node: 8, nics: 8, nic_gbps: 50, reserve_gb: 6}
training: {seq: 4096, global_batch: 64, precision: bf16}
strategy: {tp: 2, pp: 2, cp: 1, mbs: 1, zero: 1, schedule: 1f1b}
search:
  grid:
    tp: [1, 2, 4]
    pp: [1, 2, 4]
    cp: [1, 2]
    mbs: [1, 2]
    recompute: [none, selective, full]
    pipeline: [[1f1b, 1], [interleaved, 2]]
```

硬件字段中的 `*_gbps` 是每方向 GB/s。每张 400 Gb/s 网卡填 50。预设为同构 SXM 集群，默认每节点 8 张卡、8 张 NIC。不同硬件、超售和 CPU 卸载需要据实覆盖。每步有效 token 由全局批量和序列决定，不乘 CP 或 EP。Attention 网格满足 G = TP × PP × CP × DP，专家网格满足 G = ETP × EP × EDP × PP。丢弃路由、低秩替换和精度改变须作为新的比较条件。

| 文档 | 用途 |
|---|---|
| [模型与硬件输入](docs/inputs.md) | 历史层、梯度、共享张量、图输入、HF 和 PyTorch 工厂 |
| [数学推导](docs/mathematics.md) | 必要工作、割集、LP 对偶、上下界及证书前提 |
| [调度与显存](docs/simulation.md) | 并发争用、微批调度、重算、反事实和时间字段 |
| [验证方法](docs/validation.md) | H100 实测标签、数据清洗与七个厂商案例 |
| [校正实验](docs/transfer.md) | 同数据集分组留出与外推限制 |
| [数据及许可](docs/data.md) | 微基准归属、非商业许可和数据来源 |

## 搜索设置与输出

指定 `search.grid` 会取代默认搜索轴，未提及的轴继承输入策略。显式 `pipeline` 是调度和 VP 的配对。无网格时用卡数因子、常用微批和重算组合生成探索域。默认域有意限制规模，扩展研究需显式列出轴。可额外搜索 `etp`、`ep`、`zero`、`placement: [compact, striped]`、`bucket_mb`、`cp_algo: [ring,a2a]`、`collective: [ring,tree]`、`sp`、`offload`、`overlap` 以及下面两类参数。

- `partition: [even,dp,sat]` 分别用均分、动态规划和 CP-SAT 生成分段。要逐个比较明确方案，设置 `lengths: [[2,3,3,4],[3,3,3,3]]`，同时将 PP 固定为 4、VP 固定为 1。每种布局都要保持总层数。
- `cross: [local,direct,relay,recompute,stream,offload]` 是跨层张量的保留和发送策略。重算与流式路径限受支持的停止梯度分数。保持逐层原始选取规则。对来源层的分数分别取 Top-K 然后合并，可能遗漏正确结果。见 [精确分片选择参考实现](parallel_planner/indexer.py)。

`--backend both` 搜索所有等级，必要时单独写出 `engineering/`。`--backend megatron` 限 Native 和 Adapter，`research` 允许所有等级。只有 Native 输出训练参数片段，其他等级报告所需改动。`--budget` 以秒计，默认 60。长任务可用 900 或 7200。时间预算在候选之间检查，不会中断单次模拟。用相同后端、代码、参数与目录加 `--resume` 续跑。改变批量或精度后单独报告，不比较到达相同模型质量所需时间。

```bash
python -m parallel_planner bound examples/moe.yaml -o results/bounds
python -m parallel_planner replay examples/indexer.yaml -o results/baseline
python -m parallel_planner solve examples/indexer.yaml --limit 10 -o results/trial
python -m parallel_planner solve examples/indexer.yaml --resume -o results/trial
python -m parallel_planner compare examples/indexer.yaml results/trial/selected.json -o results/check
python -m parallel_planner sweep examples/toy.yaml --budget 5 -o results/frontier
python -m parallel_planner validate --suite public -o results/public
```

```python
from parallel_planner import bound, replay, solve

r = solve("examples/indexer.yaml", backend="both", budget=60)
print(r["status"], r["cursor"], r["count"], r["gap"])
if r["best"]:
    best = r["best"]
    print(best["strategy"], best["tps_gpu"], best["bound"]["ceiling"])
    print(best["stage_peaks"], best["fixed_order_exposure"])
```

## v0.3 实验存档

[旧看板](overview-v03.html) · [误差分析](reports/analysis03.md) · [v0.3 输入](docs/v03.md)

v0.3 可检查路由分布、域间流量、Grouped GEMM 的 F / dX / dW、显存存活窗口和并发争用。按 [新版输入](docs/v03.md) 设置，明细见输出目录的 report.md 和 result.json。98 项测试通过。

- [四卡合成热点搜索](reports/route_trace/report.html) 含 36 种候选。仅调整专家顺序，原配置的模拟步时就从 23.33 ms 变为 15.59 ms。新字段包括 `strategy.expert_order`、`ep_chunks`、`dispatcher`，以及 `training.routing.assignment_counts`。
- [32 卡 B200 完整网格](reports/moe03/report.html) 穷举 192 项。[BLOOM 示例](reports/bloom_ds/report.md) 按 [历史实现](docs/ds_memory.md) 拆分显存。[运行时差异诊断](docs/storage_windows.md) 仅用于定位 A30 和 Qwen 误差。
- [v0.3 public 套件](reports/public03/validation.md) 包含历史示例和厂商报告。冻结预测与复核工具在 tools/holdout03、tools/memory_holdout03。没有将任何新吞吐观测拟合回预测器。

### v0.2 实验存档

[旧看板](overview-v02.html) 和 [旧审计](reports/analysis.md) 保留旧引擎的结果。以下是当时的测量和说明。

- [四卡微型案例](reports/toy/report.html) 检查有限网格。测试对所有合法点独立枚举，核验剪枝没有改变最佳值。[自定义图](reports/graph/report.html) 展示一个分叉再汇合的计算图。
- [前两层 Indexer](reports/indexer/study.md) 比较保留、重算和切点调整。生成报告后可运行 `python tools/indexer_study.py` 复算消融。
- [MoE 示例](reports/moe/report.html) 含 32 张 B200，附 [Megatron 参数片段](reports/moe/megatron.args.txt)。`Native` 只说明参数映射通过静态检查。
- [厂商报告](reports/audit/validation.md) 提供 H100、H200、H800、B200 的历史对照。离线 public 套件为 29 条社区样本及 7 个公开案例。完整检验与 26 个外部场景的复测见 [v0.2 说明](docs/v02.md)。

### v0.2 验收记录

67 项自动化测试通过。历史 H100 固定 833 条吞吐误差中位数从 60.4% 降至 31.5%，P90 从 716.9% 降至 59.5%。保守容量筛选漏报 3/99，误拒 1 条。筛选后 832 条的吞吐误差为 31.6%。23 组中位排序相关 0.943，首选损失中位数 0.24%，仍有 1 组首选为真实 OOM。

外部 A100 Dense 吞吐误差中位数 7.85%，GB200/GB300 MoE 为 39.89%。BLOOM 两个显存快照的最大峰值中位误差 25.41%。外部容量分类 9/9 正确，其中只有 5 个已知 OOM。历史集用于开发，不能混入独立评分。旧版残差校正实验仅供追溯，未写入成本模型。

### 实现边界

- 按阶段代表性 rank 和切段事件建模，适配同构集群。支持源 rank × 专家计数、路由份额和统计估算，不逐 token 重建真实路由，也不逐包模拟交换机。任意异构设备混排、逐算子不同 TP 网格、专家热复制、自定义融合内核和跨步异步更新需要额外实现。树与环通信使用相同的等效数据量、不同启动轮次，不能代替 NCCL 实测。
- 跨层图可表达非相邻边与扇出。普通主干按拓扑序推进，独立分支不会自由并发。相同来源和目的阶段可复用。稀疏索引、容量限制与注意力掩码由输入描述决定。任意聚合函数请用自定义节点提供代价。
- GPipe、1F1B、交错调度、延后权重梯度、Combined 与双向流水线提供机制级回放。服务时间与真实内核有偏差。未在目标多卡环境执行训练、验证数值收敛或保证没有 OOM。当前侧重预训练及相同计算图的全参数更新，不模拟推理。

## 使用 Skill

[Skill 入口](skills/parallel-planner/SKILL.md) 可在源码树直接使用，或解压独立 Skill 包到 Codex 的技能目录。独立包包含运行脚本、计算内核、示例和说明，使用当前 Python 环境。请求示例：

> 使用 $parallel-planner 分析 examples/indexer.yaml。固定训练批量和精度，分别报告原方案、工程候选、研究方案、跨层传输量和不能证明的结论。
