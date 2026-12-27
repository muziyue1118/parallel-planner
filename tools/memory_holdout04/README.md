# 独立显存与 OOM 验证 · 第四轮

本目录提供固定配置的离线重放程序。[协议](protocol.md)在检索本轮原始数据前写入。整理人员按上游训练代码和硬件记录冻结配置，没有调用真实预测器或用观测值修正模型。预测者只在保存预测之后才读取 `sealed`。哈希可检测文件变动，无法代替盲审机构或可信时间戳。

**正式预测前更正记录。** 首次整理后复查 NVIDIA 服务器卡规格，将 rtxpro-olmoe 的 hbm_tbps 从工作站的 1.792 改为服务器版的 1.597。首次输入 SHA-256 为 `ff96d5ad57a3e1030b9efd6ade1b2618b2ac5814083a7b221014f956188a1f6f`，首次评分器 SHA-256 为 `811a667850ce494f9ad48c526e12d3aa0b0b3e84d605c422ddbd2d7f7585169a`。已逐字节核对仅有上述字段和评分器输入摘要变化，协议、标签、硬件容量均未改变。最终版本以下表为准。

## 评估范围

19 个互异可表达输入，另有 4 条相同输入的编译对照。此前未做容量或速度验证的 GPU 型号有 RTX 4090、RTX 5090、L4 和 RTX PRO 6000 Blackwell Server Edition，共 12 个输入。其余 7 个在已使用的 H100 和 A100 上。模型为 GPT-2 124M、五种规模的 Qwen2.5 Instruct 和 OLMoE 1B-7B。新模型实例不表示家族未见，模型与软件栈复用使样本相关。相同实机运行若还用于速度分析，两个指标共享来源。

| 组别 | 单独计分配置 | 处理范围 |
|---|---:|---|
| gptbench | 8 | 两款设备各四种微批与重算组合。等量输入优先未编译基线，重复编译运行仅作对照 |
| gptscale | 4 | 相同全局批量的四个 DP 规模，只验容量 |
| qwen25 | 6 | 两种设备上的完整全参数 SFT 子集 |
| olmoe | 1 | 全参数 MoE，原生 BF16 优化器 |

## 先预测，后对照

从源码根目录运行。勿复用已有输出目录。若只执行预测，可先把 `sealed` 单独保管。原始 SHA-256 严格按文件字节计算，复制时不要转换换行。

```bash
python -B tools/memory_holdout04/score.py --project . --out replay-04/mem --predict-only
python -B tools/memory_holdout04/score.py --project . --out replay-04/mem --score-only --expected-forecast FORECAST_HASH
```

第二步将 FORECAST_HASH 替换为第一步打印并另存的预测文件摘要。程序复核输入、协议、预测器文件、评分器、条目顺序和标签。输出包括 `predictions.json`、`predictions.sha256`、`scores.json`、`memory_holdout.md`。报告同时列出覆盖率、正负例数量和缺失。训练峰值分数使用最大已分配量去掉人工预留，OOM 判断保留 3 GB 预算。没有故意收窄每卡容量，也没有依照标签更改预留。

可在以上两步都加入 `--v03`，并将 `--project` 指向解压后的 v0.3.0 项目，结果另存其他目录。旧版使用相同模型、批量、策略、容量、梯度和主权重字节数。只移除旧引擎无法识别的 storage 和 moment_bytes，autocast 的主副本按 0 字节、梯度按 4 字节传入。旧版默认两份矩为 FP32 且固定按低精度参数估算，无法完全表达这些新路径。

揭晓之后可查 [来源和限制](sealed/sources.md)、[原始来源文件摘要](sealed/evidence.json)。脚本只内置重放所需的事实与数值，不含第三方训练代码、权重、原始日志或训练文本。已揭晓样本再次使用属于回放。

| 文件 | SHA-256 |
|---|---|
| protocol.md | `4a0f3492e347833403817ef742e67694c44d4d042376c7a6f0fdc3d1c569ec85` |
| inputs.json | `5574b3da231bf5b6385c9d976d4c8f41f22455cb7d9d20620fdb1f3dcaaf102d` |
| score.py | `1e012468caf5a19250834265b1fb5179c768f39d97243ff4b5de2068a1cc102a` |
| sealed/observations.json | `a5dc11c646184d7b6a8763253a18e425ab564fab5cfd700d1c84b802b784d07b` |
| sealed/evidence.json | `73a67018cdb6f7e2672978c9d84f3620cdc0a9afb2dd68d567251d1a7b54948a` |
