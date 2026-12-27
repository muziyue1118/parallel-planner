# 第四轮外部吞吐验证

这组数据用于检验训练吞吐预测，含 15 个主测点和 3 个软件或部署对照。所有测点均为 MoE。开发与数据整理由不同执行者完成。整理者可见公开论文与训练日志，不运行待评估引擎。开发者先根据静态输入预测，记录摘要后再评分。已公开的数据适用于重复验证，今后的开发应另找新样本做盲验。

## 从项目根目录复现

```shell
python -B tools/holdout04/score.py --project . --out replay-04/moe --predict-only
python -B tools/holdout04/score.py --project . --out replay-04/moe --score-only --forecast-sha256 <第一条命令打印的64位摘要>
```

每次预测使用新目录。第一步只需要协议、脚本、输入和引擎，封存的是预测文件的原始字节。第二步核对引擎、脚本、协议、预测、输入、来源及标签的摘要与全量 ID，再生成 `scores.json` 和 `holdout.md`。保留 LF 行尾，避免改变原文件摘要。模型与硬件规格直接写入 `inputs.json`，所有案例均禁用实测曲线。

可选的来源审计会接触真实标签，应放在预测完成之后。运行 `python -B tools/holdout04/verify_sources.py` 按固定版本在线下载并校验 MLCommons 文件。如已有本地检出，可传 `--checkout <仓库根目录>`。加上 `--paper <MINT论文PDF路径>` 或 `--pair-paper <Olmo-core论文PDF路径>` 可分别核对 [MINT v1](https://arxiv.org/pdf/2612.29748v1) 和 [Olmo-core v1](https://arxiv.org/pdf/2611.18956v1) 的论文版本与数据，需另装支持 layout 提取的 pypdf。文件清单与 SHA-256 见 `sources.json` 和[补充配对检验](pair.md)。本仓库只记录必要事实、观测时间与来源，原日志和论文由原站点提供。

## 覆盖范围与计量

|主测点|配置数|相对前几轮的变化|
|---|---:|---|
|MLPerf GPT-OSS 20B × VR200|4|新硬件与同系列新尺寸。NVIDIA 8/64/512 卡，Nebius 64 卡。EP 分别为 1/1/8/4|
|同模型 × B200|5|University of Florida 16/32/64/128/256 卡。已有硬件，新尺寸|
|同模型 × B300|2|Crusoe 64/128 卡。已有硬件，新尺寸|
|同模型 × GB200 / GB300|3|CoreWeave 72 卡和 NVIDIA 64/512 卡。已有硬件，新尺寸|
|OLMoE-1B-7B × H100|1|新架构，已有硬件。本轮容量组另有同架构观测，无共享性能标签|

GPT-OSS 系列此前评估过 120B。VR200 在之前吞吐组和显存组均未使用。OLMoE 的单个 H100 结果与 GPT-OSS 在 VR200 的结果分别衡量跨架构和跨平台表现，无法据此验证同时跨全新架构与全新平台的准确度。另保留 NVIDIA VR200 8 卡 plus、Cisco B300 64 卡、Nebius GB300 64 卡作为补充，避免重复布局增加主统计权重。不同软件或集群下的两组 64 卡 VR200 不构成严格匹配的策略组，主测不计 Spearman 和首选损失。逐点误差为绝对相对误差，P90 用最近秩。分别报告可行项和所有可计算项，后者保留被判 OOM 的反事实预测。这里的配置都曾跑通，可用于发现误报，无法据此估计 OOM 漏报率。

### MLCommons

使用 [training_results_v6.1 固定提交](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7) 下 NVIDIA、Nebius、University-of-Florida、Crusoe、Cisco、CoreWeave 的 NVIDIA GPU GPT-OSS 20B 日志、系统定义和实现配置。当前评估不覆盖无法同口径表示的 AMD FP4 实现。具体路径见 `sources.json`。这里独立重算稳态区间的吞吐，MLPerf 官方成绩衡量达标时间，两者口径不同。

每个配置对应十次提交。170 份日志有 169 次成功，Florida 32 卡的 result_4 遇到 DistNetworkError，缺少成功的 run_stop，不作 OOM 处理。每次成功运行去掉首个完整训练块，以其余训练块的 block_stop 和 block_start 时间差总和除以对应步数总和，保留块内开销，排除块间评估。取有效运行的步时中位数。每卡吞吐为全局批量 × 8192 ÷ 卡数 ÷ 中位步时。逐次运行的块数、总时间和步数见 `sealed/observations.json`。

模型采用[基准实现](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/benchmarks/gpt_oss_20b/implementations/hecate_ngpu8_ngc26.09_nemo)的尺寸与注意力设置。24 层、宽度 2880、64 个查询头、8 个 KV 头、头宽 64、32 选 4、专家中间宽度 2880、词表 128256、首尾权重独立。全局与局部注意力交替，局部宽度按实现为 128 或 129。输入按日志核对全局批量等于 DP × 微批量 × 梯度累积次数。整步 CUDA Graph、分布式 AdamW、梯度裁剪、MXFP8、Grouped MLP、融合分发、数据线程等按提交脚本和实现设定。具体实现可能存在环境覆盖。对未逐算子公开的差异采用统一近似，包括用 ZeRO-1 表示分布式优化器，梯度字节数取 2，CP 按 all-to-all，ETP 取 1，不重算。注意力精度、专家通信数据格式、路由尾部、融合内核和图覆盖度仍可能不同。未披露路由直方图时采用均匀分布，不根据吞吐回推。

VR200 的 [DGX Vera Rubin NVL72 规格第 3 页](https://dam-cdn.nvd.orangelogic.com/AssetLink/xlok8qk1p45a3f6je64211v3d4cf8jaa.pdf#page=3) 给出整机指标。每卡 HBM 容量按 288 GB，带宽取 1400/72 TB/s，单向 NVLink 取 216000/72/2 GB/s，稠密 MXFP8 取 1260/72 PFLOP/s。按 [Rubin 架构](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/) 用 224 个 SM，具体 SKU 启用数有不确定性。BF16 用 MXFP8 的四分之一估算，参见[第三方规格](https://hmc-tech.com/gpus/nvidia-rubin)，这一项置信度较低。按每托盘 4 卡、NVLink 域上限 72、每卡 100 GB/s 网卡估计。

其余 Blackwell 设备沿用名义值。B200 取 180 GB，GB200 取 192 GB，B300 和 GB300 取 288 GB。B200 的 BF16 / FP8 为 2250 / 4500 TFLOP/s，其他三种为 2500 / 5000 TFLOP/s。HBM 8 TB/s、单向 NVLink 900 GB/s、SM 数 148。B200 和 GB200 网卡取 50 GB/s，其余取 100 GB/s。未精确还原可见容量、主机链路、时钟、网络过订阅和设备放置。

### MINT

使用 [MINT 训练配置](https://arxiv.org/pdf/2612.29748#page=9)及[表 7](https://arxiv.org/pdf/2612.29748#page=21) 中关闭监控的 OLMoE 训练行。保留原始平均步时和总吞吐，验证与监控模式不参与。模型维度来自 [OLMoE-1B-7B-0924 配置](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/main/config.json)。8 卡 H100 SXM，TP/ETP 均为 2、EP/PP/CP 均为 1、DP 为 4、全局批量 64、微批量 1、序长 4096、BF16。分布式优化器按 ZeRO-1，梯度按 FP32，专家路由按无丢弃且均匀处理，未开启重算与卸载。局部图执行按通用运行时处理，无法由表中平均值判断具体的主机停顿或尾延迟。
