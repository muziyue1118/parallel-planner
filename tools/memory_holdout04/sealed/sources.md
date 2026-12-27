# 实机来源与评分边界

**本页包含观测结果，只在预测文件写入后查阅。** 原始 JSON 的下载地址和文件摘要见 [evidence.json](evidence.json)。多数是 GitHub 固定提交。Hugging Face 配置按上游 main 取得，如后续更新需比对字段与摘要。模型只取架构事实，所有训练数据留在上游。

## GPT-2 124M 单卡对照

- [RTX 4090 原始记录](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/0efe7d6f133a4b155d7b1860652c8dbf2c997ba4/results/benchmarks-cuda.json) 和 [H100 原始记录](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/0efe7d6f133a4b155d7b1860652c8dbf2c997ba4/results/benchmarks.json) 分别指明 PyTorch 2.4.1、RTX 4090 23.5 GiB 和 H100 79.2 GiB。只取 suite=training。保留全部 12 条，两个设备各有四个不同配置和两个同输入编译对照。16 样本微批优先未编译运行，32 和 64 仅有编译数据。没有把编译带来的额外内核融合当作已知。
- [4090 运行时源码](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/42ed0a66ed7e90712750e4871b7d6efc96fe6ae1/src/llmfs/bench/throughput.py#L43-L176) 与 [H100 运行时源码](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/fb1b6151257cb249ea685f3db6ef7d07fb5ac56a/src/llmfs/bench/throughput.py#L43-L176) 均执行模型前向、交叉熵、反向和优化器更新。直接读取 max_memory_allocated 并除以 2³⁰。RTX 4090 上微批 32 无重算、微批 64 有重算均有 CUDA OOM，失败行的零峰值不计入误差。H100 同组全部通过。各成功运行的峰值以原记录换算成字节。
- [架构](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/42ed0a66ed7e90712750e4871b7d6efc96fe6ae1/configs/gpt2-124m.yaml) 按 12 层 768 维、GELU、12 个头、词表 50,304、共享嵌入、学习式位置和偏置。使用 FP32 参数加 BF16 autocast、[融合 AdamW](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/42ed0a66ed7e90712750e4871b7d6efc96fe6ae1/src/llmfs/train/optim.py#L13-L28) 和全词表交叉熵。基准每微批都更新，未套用正式预训练的累积步数。不同 dtype 转换与 CE 临时张量的生存期仍是近似。
- [RTX 5090 扩展测试](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/0efe7d6f133a4b155d7b1860652c8dbf2c997ba4/docs/scaling.md) 和 [运行结果](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/0efe7d6f133a4b155d7b1860652c8dbf2c997ba4/results/scaling-5090x8.json) 明确每卡 32 GiB、PyTorch 2.8、50 步、每步 524,288 token、1/2/4/8 张卡。按序长 1024 和每卡微批 16，与公布的累积 32/16/8/4 一致。[训练循环](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/0efe7d6f133a4b155d7b1860652c8dbf2c997ba4/src/llmfs/train/trainer.py#L159-L174) 启用编译和普通 DDP，未显式开启 gradient_as_bucket_view。按额外桶副本建模。仅有训练成功证据，未提供显存峰值。

## 全参 BF16 SFT

[Can I Fine-Tune This 基准](https://github.com/daoyuanli2816/can-i-finetune-this/tree/5f697fb3db26a0aef74239b35b67d36ba356942d/benchmarks/multigpu-0.5.0) 的 L4 与 A100 子目录共六条 full 训练结果，全数纳入。每次使用一张卡。取有效配置、硬件、完成步数、OOM 报错和 measured.peak_allocated_gb。**没有使用同一 JSON 中附带的估算器预测、内存预算或建议。**

| GPU | 模型规模 | 结果 |
|---|---|---|
| [L4](https://github.com/daoyuanli2816/can-i-finetune-this/tree/5f697fb3db26a0aef74239b35b67d36ba356942d/benchmarks/multigpu-0.5.0/l4) | Qwen2.5 0.5B、1.5B、7B Instruct | 小两项各完成 3 步，7B 明确报 CUDA OOM |
| [A100](https://github.com/daoyuanli2816/can-i-finetune-this/tree/5f697fb3db26a0aef74239b35b67d36ba356942d/benchmarks/multigpu-0.5.0/a100) | Qwen2.5 3B、7B、14B Instruct | 3B 与 7B 分别完成 3 步和 2 步，14B 明确报 CUDA OOM |

- L4 7B 用序长 512，其余 1024。微批和累积均为 1。按 stock loss、SDPA、BF16 参数、原生 AdamW、激活重算与 QKV 偏置输入。存储布局从参数类型和 [优化器程序](https://github.com/daoyuanli2816/can-i-finetune-this/blob/5f697fb3db26a0aef74239b35b67d36ba356942d/src/canifinetune/bench/runner.py#L102-L117) 推定。adamw_torch_fused 用 fused，其余 CUDA AdamW 用默认 foreach 情景，后者存在版本差异。[运行循环](https://github.com/daoyuanli2816/can-i-finetune-this/blob/5f697fb3db26a0aef74239b35b67d36ba356942d/src/canifinetune/bench/runner.py#L321-L374) 以初始 step 的统一异常处理捕捉 OOM，因此不能根据 stage=forward 断言一定在前向触发。
- [统计实现](https://github.com/daoyuanli2816/can-i-finetune-this/blob/5f697fb3db26a0aef74239b35b67d36ba356942d/src/canifinetune/bench/memory_trace.py#L50-L70) 的单位为 GiB，GPU 总容量与分配峰值都按二进制换算。总容量取设备报告值，未使用扣除其他进程后的空闲量。原记录取整影响保留。
- [OLMoE 1B-7B-0125-Instruct](https://github.com/daoyuanli2816/can-i-finetune-this/blob/5f697fb3db26a0aef74239b35b67d36ba356942d/benchmarks/v0.6.0-blackwell/moe/a100__olmoe-1b-7b_full_s1024.json) 文件名有 a100 前缀，记录中的实际设备为 **RTX PRO 6000 Blackwell Server Edition**，容量 94.9708 GiB。按 [基准代码](https://github.com/daoyuanli2816/can-i-finetune-this/blob/5f697fb3db26a0aef74239b35b67d36ba356942d/scripts/run_colab_v060_a100_bench.py) 取 2 步全参数训练、显存统计和 stock AdamW。该运行有更新后快照，最大分配量 51.7142 GiB。架构使用源文件中 16 层、64 专家、Top‑8、隐藏维 2048 和官方模型配置。仅用常规 MoE 路径与 BF16 优化器存储，真实路由未公布。
- 没有纳入同目录中需要额外参考模型的 DPO 多网络目标，未将 LoRA、QLoRA、加载、推理或无明确设备容量的报告混入训练结果。torchtune 的部分公开表格未明确单卡容量与优化器路径，因此未纳入。这里没有用文献拟合的吞吐或估算峰值作标签。

## 可迁移性限制

独立性只指新实机记录与预测操作隔离。新设备可能与旧设备共享架构，重复案例也不代表独立训练。GPT-2 的 124M 实例与旧集较大 GPT-2 共享模型家族，Qwen2.5 与既有 Qwen 和 Qwen3 也有相近实现。样本集中仅四个不同 OOM 正例。即使零漏报并假设独立伯努利试验，95% 单侧精确上限仍为 1−0.05^(1/4)≈52.7%，不能据此证明漏报率达标。

本集只验容量。硬件的非容量字段用于固定格式，按 [Ada 规格](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)、[L4](https://lenovopress.lenovo.com/lp1717-thinksystem-nvidia-l4-24gb-pcie-gen4-passive-gpu) 和 [Blackwell 规格](https://www.cse.iitk.ac.in/users/cs623/2026Autumn/lec623/part1/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47) 的数量级输入。没有 NVLink 的卡按单卡互连域，跨设备 PCIe 用链路带宽近似，未建模具体 PCIe 根复合体。输入封存后核对发现 RTX PRO 6000 的带宽栏使用了工作站的 1.792 TB/s，[Server Edition 规格](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) 为 1.597 TB/s。正式预测前仅更正这一项，未改动容量和标签。该记录为单卡单微批，禁止直接把本容量组配置用于吞吐或物理界计分。
