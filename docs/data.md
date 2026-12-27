# 数据、许可与复现

Parallel Planner 的原创代码及随附原创文档按 [MIT 许可证](../LICENSE) 发布。第三方数据、模型文件、依赖和商标的权利归原权利人。参见[来源与许可声明](../NOTICE.md)。

## 默认估算

从 v0.4 开始，源码发布和默认安装均不附带 ScalePlan 性能表。默认的 `hardware.use_curves` 为 `false`。使用内置示例或本地配置做估算无需联网，也不需要下载微基准。历史报告中引用的算子查表结果可能与当前默认估算不同。复现实验时请先核对版本和配置。

## 可选的 ScalePlan 微基准

[ScalePlan 固定提交 7ef065f](https://github.com/dmlc/ScalePlan/tree/7ef065f3466e1339421b4175f54da11a71153d4d/benchmarks/results) © 2026 Yuxin Tang，采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。项目保留[上游许可声明](../parallel_planner/data/ScalePlan-LICENSE.txt)。本地派生表沿用该许可标识。下载前请确认用途符合条款。涉及需授权的商业使用时，请先取得许可，或保留默认分析模式。分享受许可约束的材料时请保留署名、许可链接和修改说明。

确认适用条款后，在源码根目录执行以下命令，用可编辑安装让规划器读取本地生成的表。

```shell
python -m pip install -e ".[refresh]"
python tools/refresh_kernels.py
```

[生成脚本](../tools/refresh_kernels.py)下载指定版本的 Parquet 文件，在本地写入 `parallel_planner/data/kernels.json`。已经有本地表时会覆盖它。只有在完整规划配置的 `hardware` 节点下设置 `use_curves: true` 才会启用。请勿将生成表提交到公开仓库。若要打包或分发自行修改的版本，请检查实际文件清单和相应许可。

脚本将各输入文件的 SHA-256 记入表的 `inputs` 字段，仅使用算子级观测。各项统计口径如下。

| 算子 | 处理方式 |
| --- | --- |
| GEMM | 按有效状态、矩阵形状与精度筛选，保存 TFLOP/s |
| H200、B200 注意力 | 按序列长度和头维度分别取前向、反向吞吐中位数 |
| B200 分组 GEMM | 仅选均衡路由，按每专家 token 数取前向吞吐中位数 |
| B200 本地集合通信 | 排除跨节点场景，按通信组大小取 all-to-all 和 all-reduce 各自的最高观测速率 |

查表时可能使用邻近形状、截断边界或回退到分析参数。均衡路由的中位数无法直接代表偏斜路由，机内峰值也无法直接代表跨节点带宽。估算结果应与同形状、同拓扑、同调度的实测分开记录。

## 公开训练实验

[离线样本](../parallel_planner/data/nanotron_sample.json)记录了 Nanotron [Ultra-Scale Playbook 数据集固定修订版](https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/tree/d58841ceda472c103c127a49a83526ec111f55d4)中的 29 组配置与数值，含原始 CSV 的来源和 SHA-256。该修订版未找到明确的独立数据许可。复用或转发前请向上游核实授权。完整 CSV 需另行获取，清洗规则和校验方法见[公开实验复现说明](validation.md)。

[厂商场景](../parallel_planner/data/published.json)及各轮独立验证材料记录来源、观测口径和假设。厂商与社区数据归原作者，模拟输出与误差分析由本项目计算。发布包不附原始训练日志或模型权重。

## 历史复现环境

早期实验使用 Windows x64、Python 3.13.12、SciPy 1.17.1、NumPy 2.4.4、PyYAML 6.0.3、PyTorch 2.11.0 和 OR-Tools 9.15.6755。当前安装依赖见 [pyproject.toml](../pyproject.toml)。复现时请记录代码版本、配置、输入数据摘要、是否启用查表和搜索预算。按时间截断的搜索可能因主机性能不同而返回不同候选。
