# 第四轮外部 MoE 训练吞吐核查

主验证采用 NVIDIA Vera Rubin VR200 上的 MLPerf GPT-OSS 20B。同系列 120B 已在过去使用，20B 为未见规模且使用基准专用模型。另有既有平台和新架构 OLMoE。相同输入的框架或机器变化单列。

## 可行项与全量反事实

仅可行行进入部署列。全量列含判为超限的可计算行，不能将其作为可部署候选。所有误差均取逐项绝对相对误差，P90 为最近秩。

| 分组 | 可行 / 总数 | 超限 | 不支持 | 部署吞吐中位 | 部署步时中位 | 全量吞吐中位 / P90 | 全量步时中位 / P90 | 实测超界 / 检查 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VR200 · 新平台与新尺寸 | 4/4 | 0 | 0 | 55.4% | 35.6% | 55.4% / 66.9% | 35.6% / 40.1% | 0/4 |
| B200 · 新尺寸 | 5/5 | 0 | 0 | 22.6% | 29.2% | 22.6% / 28.4% | 29.2% / 39.7% | 0/5 |
| B300 · 新尺寸 | 2/2 | 0 | 0 | 18.0% | 22.0% | 18.0% / 19.1% | 22.0% / 23.7% | 0/2 |
| GB200 / GB300 · 新尺寸 | 3/3 | 0 | 0 | 33.7% | 26.8% | 33.7% / 36.6% | 26.8% / 42.3% | 0/3 |
| H100 · OLMoE 新架构 | 1/1 | 0 | 0 | 214.3% | 68.2% | 214.3% / 214.3% | 68.2% / 68.2% | 0/1 |
| 同布局的软件或部署对照 | 3/3 | 0 | 0 | 21.8% | 21.5% | 21.8% / 29.8% | 21.5% / 42.4% | 0/3 |
| 主集汇总，不含对照 | 15/15 | 0 | 0 | 28.4% | 30.5% | 28.4% / 66.9% | 30.5% / 42.3% | 0/15 |

## 测点

吞吐及条件上界单位为 tokens/s/GPU。步时单位为秒，峰值为含预留的模拟 GB。† 表示反事实值。

| 数据来源 | EP | 完成试验 | 实测 | 预测 | 吞吐偏差 | 实测步时 | 预测步时 | 条件上界 | 峰值 GB | 准入 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [vr200-nv-8](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/hecate_ngpu8_ngc26.09_nemo/gpt_oss_20b) | 1 | 10 | 82,923.9 | 125,485.1 | +51.3% | 0.2964 | 0.1958 | 764,993 | 200.04 | 通过 |
| [vr200-nv-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/hecate_ngpu64_ngc26.09_nemo/gpt_oss_20b) | 1 | 10 | 53,483.1 | 40,983.8 | -23.4% | 0.1532 | 0.1999 | 764,993 | 116.92 | 通过 |
| [vr200-ne-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/Nebius/results/nebius_vr200_n16/gpt_oss_20b) | 4 | 10 | 59,265.8 | 98,898.8 | +66.9% | 0.1382 | 0.0828 | 764,993 | 59.67 | 通过 |
| [vr200-nv-512](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/hecate_ngpu512_ngc26.09_nemo/gpt_oss_20b) | 8 | 10 | 15,552.4 | 24,811.0 | +59.5% | 0.0658 | 0.0413 | 764,993 | 19.36 | 通过 |
| [b200-uf-16](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/University-of-Florida/results/hpg.dgxb200x8.n2/gpt_oss_20b) | 4 | 10 | 27,439.9 | 27,199.3 | -0.9% | 0.2985 | 0.3012 | 196,717 | 71.19 | 通过 |
| [b200-uf-32](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/University-of-Florida/results/hpg.dgxb200x8.n4/gpt_oss_20b) | 4 | 9 | 27,319.5 | 22,216.2 | -18.7% | 0.2999 | 0.3687 | 196,717 | 63.51 | 通过 |
| [b200-uf-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/University-of-Florida/results/hpg.dgxb200x8.n8/gpt_oss_20b) | 4 | 10 | 26,057.4 | 20,175.7 | -22.6% | 0.3144 | 0.4060 | 196,717 | 59.67 | 通过 |
| [b200-uf-128](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/University-of-Florida/results/hpg.dgxb200x8.n16/gpt_oss_20b) | 4 | 10 | 15,503.0 | 11,096.1 | -28.4% | 0.2642 | 0.3691 | 196,717 | 43.66 | 通过 |
| [b200-uf-256](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/University-of-Florida/results/hpg.dgxb200x8.n32/gpt_oss_20b) | 4 | 10 | 7,586.3 | 5,627.6 | -25.8% | 0.2700 | 0.3639 | 196,717 | 35.66 | 通过 |
| [b300-cr-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/Crusoe/results/crusoe_b300_n8_ngc26.04_nemo/gpt_oss_20b) | 4 | 10 | 22,436.2 | 18,652.5 | -16.9% | 0.1826 | 0.2196 | 218,575 | 45.58 | 通过 |
| [b300-cr-128](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/Crusoe/results/crusoe_b300_n16_ngc26.04_nemo/gpt_oss_20b) | 4 | 10 | 21,396.6 | 17,299.6 | -19.1% | 0.1914 | 0.2368 | 218,575 | 43.66 | 通过 |
| [gb300-nv-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/theia-jhb_ngpu64_ngc26.09_nemo/gpt_oss_20b) | 1 | 10 | 36,016.5 | 25,314.9 | -29.7% | 0.2275 | 0.3236 | 218,569 | 116.92 | 通过 |
| [gb200-cw-72](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/CoreWeave/results/CoreWeave_GB200_18x4/gpt_oss_20b) | 4 | 10 | 27,956.9 | 37,368.0 | +33.7% | 0.1465 | 0.1096 | 218,569 | 42.41 | 通过 |
| [gb300-nv-512](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/theia-jhb_ngpu512_ngc26.09_nemo/gpt_oss_20b) | 8 | 10 | 12,564.7 | 17,157.3 | +36.6% | 0.0815 | 0.0597 | 218,569 | 19.36 | 通过 |
| [vr200-nv-8-plus](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/NVIDIA/results/hecate_ngpu8_ngc26.09_nemo_plus/gpt_oss_20b) | 1 | 10 | 103,014.4 | 125,485.1 | +21.8% | 0.2386 | 0.1958 | 764,993 | 200.04 | 通过 |
| [b300-ci-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/Cisco/results/Zeus_8xB300_SXM_288GB_multi_planar/gpt_oss_20b) | 4 | 10 | 22,657.9 | 18,652.5 | -17.7% | 0.1808 | 0.2196 | 218,575 | 45.58 | 通过 |
| [gb300-ne-64](https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/Nebius/results/nebius_gb300_n16/gpt_oss_20b) | 1 | 10 | 36,039.9 | 25,314.9 | -29.8% | 0.2273 | 0.3236 | 218,569 | 116.92 | 通过 |
| [mint-olmoe](https://arxiv.org/pdf/2612.29748#page=21) | 1 | — | 9,531.9 | 29,956.1 | +214.3% | 3.4380 | 1.0939 | 125,529 | 39.34 | 通过 |

- MLPerf Training v6.1 的每份日志跳过第一训练块，后续闭合块的总时长除以对应总步数，再对完成试验取中位数。原始记录为墙钟边界，非逐核时间。单卡吞吐按固定 token 数反算。
- 这是对公开日志的非官方再分析，未声称为 MLCommons 的官方成绩。MINT 使用论文独立公布的总吞吐和时间。
- 同平台的不同规模、软件栈或提交方不能视为同一组可选策略。没有满足严格同条件的排序组，Spearman 和首选损失不评分。
- 所有观测都来自完成的训练。不可行意味着模拟器误拒该公开配置或假设不一致。本组无法计算真实 OOM 漏报。
- 原始日志、版本与硬件假设见试验包 README.md。

## 校验

- protocol_sha256　`b4cd209d2853457a82aa85423972db032e19496851245e7ad805b3f11709ab98`
- inputs_sha256　`ce571f4904ab8f140860fc81e6c850eec0e1ea3ced2e7290af824c004d5670e5`
- engine_sha256　`b65322958902604e6f5e6db0f25179689a0ffb0ef9b1fe764338441f331cc4d4`
- script_sha256　`9260d7eaaeb445e6592b1eddc8222ce59ea735ce9e3296ce951b210376715e9a`
- forecast_sha256　`aea4b080ef9dfeb487db671463ac6db0b61f4b1067a6d8b9686c3ff78aa78b31`
- labels_sha256　`1bbffdc544dc92feb391215d17e0ccbc0826e89e86553a9f9dd7e0b53fca6825`
- sources_sha256　`e243f4aacf44248372f9878f66be75ea9537f7cca5c23d03073d49f1ce8d072f`
