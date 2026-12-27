# 来源与标签边界

此文件含真实观测。请先封存预测。表中的 OOM 表示实际训练触发设备显存耗尽。主集每种规划器可表达的配置计一次。对于仅改变编译或启动环境的重复测点，采用最先报告的原始流程作为主集，另一流程单列。两条运行时对照都共享对应主样本的模型与并行配置，不能当成新硬件或独立架构。

## 1. Qwen 团队全参数微调，单张 A800 80 GB

[官方表格](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/recipes/finetune/deepspeed/readme.md#L177-L184) 明确说明在同一卡上按相同超参数测量。取完整的 Full Parameter 行，排除推荐表和低秩训练行。[单卡 notebook](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/recipes/finetune/deepspeed/finetune_fullparameter_single_gpu.ipynb) 使用 BF16、微批 1、累积 16、最大长度 512、梯度检查点。[训练脚本](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/finetune.py) 默认 adamw_torch。虽然目录名称含 deepspeed，单卡命令未启用 ZeRO。

| 样本 | 架构配置 | GPU 用量或结果 |
|---|---|---|
| qw1_8 | [1.8B-Chat](https://www.modelscope.cn/models/qwen/Qwen-1_8B-Chat/resolve/master/config.json) | 19.6 GB |
| qw7 | [7B-Chat](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/main/config.json) | 76.8 GB |
| qw14 | [14B-Chat](https://huggingface.co/Qwen/Qwen-14B-Chat/blob/main/config.json) | OOM |
| qw72 | [72B-Chat](https://huggingface.co/Qwen/Qwen-72B-Chat/blob/main/config.json) | OOM |

[Qwen 实现](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/main/modeling_qwen.py#L559-L571) 将 intermediate_size 对半分给两路 SwiGLU，输入中已换算。训练原生的参数和 Adam 状态精度可能与一般混合精度策略有区别。假设融合注意力，优化器、梯度缓存用通用 AdamW 配置近似。表格未说明峰值定义，原始 GB 数字仅作旁证。OOM 的具体失败阶段未披露。

## 2. 双卡 A30 上的 nanoGPT-Seis

[训练工程 §7.4](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/README.md#L1135-L1149) 给出一次前向、反向和更新后的 PyTorch 最大分配量，除数为十进制 10⁹。S4096、微批 4 时为 15.2 GB，微批 8 报 OOM。只把前者换算成 15,200,000,000 字节供连续误差比较，原数已舍入。文中另报训练时约 12 GB，监测时点不同，不作峰值。

[模型](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/model/gqa_gpt.py) 为 16 层 GQA，词嵌入与输出头共享，SwiGLU 宽度 2048。[训练配置](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/configs/gpt120m_ctx4k.yaml) 和 [训练循环](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/train.py) 对应双卡 BF16 autocast、FP32 主参数、SDPA 和 DDP。探针单次更新按累积 1，正式训练则累积 12。作者未单独披露探针 DDP 包装和编译状态，沿用项目双卡环境。该记录的证据是维护者明确给出的读数和命令，缺少完整逐秩轨迹。

## 3. T4 双卡 DeepSpeed ZeRO-3

[问题 7434 原始训练输出](https://github.com/deepspeedai/DeepSpeed/issues/7434) 给出的设备为两张 15,360 MiB Tesla T4。采用 [Llama-3.2-1B-Instruct 的公开结构](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/blob/main/config.json)，主输入每卡微批 1，S512，累积 1，开启检查点。常规 ZeRO-3 在第 30 步的主进程峰值为 14,176,305,664 字节。DeepCompile 加 prefetch 在后续更新中触发 rank 1 CUDA OOM，此前已有一次迭代记录。中断前的读数不代表完成整段训练的峰值。

[基准脚本](https://github.com/deepspeedai/DeepSpeedExamples/blob/65bc5364e79938a9ef270d1e7c7d07b33c6edf02/benchmarks/deepcompile/run_bench_lm.py#L128-L142) 配置 AdamW，[输出代码](https://github.com/deepspeedai/DeepSpeedExamples/blob/65bc5364e79938a9ef270d1e7c7d07b33c6edf02/benchmarks/deepcompile/run_bench_lm.py#L207-L242) 明确使用 max_memory_allocated。依据 [生成配置的脚本](https://github.com/deepspeedai/DeepSpeedExamples/blob/65bc5364e79938a9ef270d1e7c7d07b33c6edf02/benchmarks/deepcompile/run.sh#L172-L216) 和 [模板](https://github.com/deepspeedai/DeepSpeedExamples/blob/65bc5364e79938a9ef270d1e7c7d07b33c6edf02/benchmarks/deepcompile/configs/ds_config.json.template)，采用默认 BF16 存储假设。问题报告未附最终配置，T4 也没有原生 BF16 Tensor Core，故仅按 16 位存储评估容量。按显式注意力近似。编译预取可能额外持有规约桶，运行时对照只变观察条件，估算器没有对应开关。

## 4. AMD MaxText 训练

[AMD 实验报告](https://rocm.blogs.amd.com/software-tools-optimization/openxla-group-gemm/README.html) 的表 4、5、8、9、10、11 描述整步训练和设备日志。选择同一个有一致架构记录的完整 Qwen3-30B-A3B，在两种八卡平台各选标准后端 default 作为基线，避免为同一输入重复计数。排除合成算子回放、删层模型、混合架构和不同表间结构不一致的配置。表中 MI350 只注明 gfx950、288 GB 和 MI350 级别，未断言具体子型号。

两台机器均使用 1024 序长、累积 4、自动 FSDP、EP1、TP1。按每步时长乘每设备每秒 token 数，再除以序长及累积次数，可唯一恢复微批 1。MI300X 取 20.676 × 198.105 / 4096，MI350 级取 9.696 × 422.434 / 4096，两项误差均在公开数字的舍入范围内。吞吐只用于确认输入，不作拟合或评分。两次均有多步训练记录，MaxText total 峰值均为 57.7 GB，其中暂存 36.4 GB。它与 PyTorch 分配器定义不同，只纳入容量分类。其他后端的数字未替换基线。

采用文章给定的 [MaxText 版本及模型文件](https://github.com/ROCm/maxtext/blob/fb25ae8c850fa2b57dd5eb7ebfbe399f08534e69/src/maxtext/configs/models/qwen3-30b-a3b.yml)。[默认配置](https://github.com/ROCm/maxtext/blob/fb25ae8c850fa2b57dd5eb7ebfbe399f08534e69/src/maxtext/configs/base.yml) 将未分配的并行度归给 FSDP，默认 BF16、AdamW、full remat。假定未覆盖这些选项，近似为 ZeRO-3 和全层重算。dot 注意力采用显式矩阵。JAX 编译器的缓冲复用和分片不一定等同于通用模型。

## 5. 八卡 B300 上的 Megatron Bridge

[问题 4587](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/4587) 附有 [完整配置和失败轨迹](https://github.com/user-attachments/files/29489516/mxfp8_pretrain_fail.log)，日志 SHA-256 为 `c8c2e9fa257cb0599a9579313ddfd2c7274fddc7faf1f83712f676e2e0abfdb4`。Qwen3-30B-A3B 使用合成 token 进行实际训练，S4096、微批 8、全局批量 512、TP1、PP1、EP8、ETP1、分布式优化器、MXFP8 与专家通信重叠。混合专家采用真实的 48 层、128 个专家、top-8、每头 128 维。按 combined 调度、ZeRO-1 近似。日志只列出可重算模块清单，没有显式开启层重算的粒度，按不另加重算处理。

直接启动在第 1 步后触发 CUDA OOM，日志可见多个 rank 在输出层申请 9.27 GiB 失败。失败之前的局部最大分配量、预留量和日志的理论权重估值均不作为完整峰值。[维护者回复](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/4587#issuecomment-4849000455) 核对了形状与启动器差异。[报告者的后续运行](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/4587#issuecomment-4921276489) 补足性能环境变量后成功。该流程同时改变若干变量，无法归因到单一设置。只纳入最初直接运行和最后的相同配方重跑，省去中间调试尝试。其他精度缺乏同样完整的配置，未纳入。

## 设备与比较口径

除明确提供 MiB 的 T4 外，采用公开标称容量和项目的十进制 GB 约定。设备资料包括 [A30](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)、[T4](https://www.nvidia.com/en-us/data-center/tesla-t4/)、[MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)、[MI350 系列参考](https://www.amd.com/en/products/accelerators/instinct/mi350/mi350x.html) 和 [DGX B300](https://www.nvidia.com/en-us/data-center/dgx-b300/)。容量标签均来自对应训练记录。峰值算力、带宽和主机字段为通用仿真所需的近似输入，未揭示的拓扑使用占位值。AMD 的节点内带宽通过通用 nvlink_gbps 字段传递。T4 在 bf16_tflops 字段借用 FP16 峰值，旧设备的 FP8 字段也只是接口占位。没有验证这些设备的吞吐或确认所有训练内核在不同后端可执行。
