# Megatron-DeepSpeed BF16 显存估算

当 `training.framework="megatron_deepspeed"` 时，按旧版 `GPTModelPipe + BF16_Optimizer` 的实现计算每个 PP 阶段一个 TP rank 的显存。模块不读取日志、任务名或模型名。它可用于结构同类的模型。不同版本中梯度写回、算子融合或优化器切分的改变都可能影响峰值。

## 输入约定

| 配置 | 所模拟的行为 |
|---|---|
| `model.ffn_kind="gelu"`，等宽 dense MHA | 有线性层偏置、LayerNorm 仿射参数、输入词嵌入和输出投影。词表用补齐后的尺寸。单阶段且 `tied=true` 时共享参数 |
| `training.precision="bf16"`、`grad_bytes=4`、`attention_kernel="materialized"` | BF16 激活和权重、FP32 梯度累积，显式保存注意力矩阵。按融合 softmax 和 GELU 路径计数 |
| `training.pp_partition_method` | 默认 `type:transformer\|embedding`，两端各占一份权重。也可用 `type:transformer`。策略中显式的 `lengths` 优先，每段至少一个块 |
| `training.embed_layernorm`、`position_embedding_type` | 分别默认 `true` 和 `"alibi"`。可关闭输入归一化或改为 `"none"` |
| `training.hidden_dropout`、`attention_dropout` | 分别默认 0.1。设为 0 释放对应掩码和不再保存的中间量 |
| `training.ds_allgather_bucket_elements`、`ds_communication_dtype` | 显存估算中的 AllGather 目标长度默认 500,000,000 个元素，梯度 AllReduce 临时类型默认 `"bf16"`，可改为 `"fp32"`。它们只描述该路径的分配行为 |
| 策略 | `zero=1`、`sp=false`、`schedule="1f1b"`、`recompute="full"` 或 `"none"`。不使用 VP、CP、EP、卸载、打包或额外跨层边 |

这里的 `zero=1` 描述主权重和 Adam 状态按 DP 切分的**实际存储布局**。参考版本的 DeepSpeed 配置日志记作 `zero_config.stage=0`，该组合仍会走专用 BF16 优化器。[分支选择](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/engine.py#L252-L269) 与 [参数分片实现](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/bf16_optimizer.py#L78-L175) 可直接核对。规划器的数字不能直接抄作该历史版本的 DeepSpeed 配置参数。

## 按阶段计算

令模型宽度为 H，FFN 宽度为 F，头数为 A，词表大小为 V，TP 度数为 t，DP 度数为 d。阶段内含 n 个块。S 是序列长度，B 是微批大小，T=BS。

**模型状态**　单个块的矩阵参数量为 `(4H²+2HF)/t`，向量参数量为 `6H+(3H+F)/t`。前者依次为 QKV、注意力输出、上投影和下投影。后者含两个 LayerNorm 的四个向量、两条行并行路径各自复制的输出偏置以及两条列并行路径的分片偏置。词嵌入和输出矩阵各为 `VH/t`，首尾两段分别另计可选输入 LayerNorm 和最终 LayerNorm。依据见 [TP 层](https://github.com/bigscience-workshop/Megatron-DeepSpeed/blob/497aa1bfd3b817ff63e985bd15abe65d1cef45d9/megatron/mpu/layers.py#L156-L252) 和 [GPTModelPipe](https://github.com/bigscience-workshop/Megatron-DeepSpeed/blob/497aa1bfd3b817ff63e985bd15abe65d1cef45d9/megatron/model/gpt_model.py#L224-L320)。

[优化器分组](https://github.com/bigscience-workshop/Megatron-DeepSpeed/blob/497aa1bfd3b817ff63e985bd15abe65d1cef45d9/megatron/optimizer/__init__.py#L26-L58) 按矩阵**个数**平分为两组，向量另成一组。每组补齐至 `2d` 的倍数。实际参数为 P，补齐后的总参数为 Q。

| 存储项 | 字节 | 生命周期 |
|---|---:|---|
| 扁平 BF16 权重 | 2Q | 常驻 |
| FP32 累积梯度 | 4Q | 常驻，分区视图共享存储 |
| FP32 主权重及两份 Adam 矩 | 12Q/d | 启动时由第一次零梯度更新建好 |
| BF16 原生梯度 | 2P | 每次反向逐层生成，跨下一次前向保留，在下次反向入口或更新完成后释放 |
| 临时转换 | 4 × 最大单张权重元素数 | 当前反向结束后逐个参数累加到 FP32 梯度时 |
| DP 归约临时区 | 见下文 | 排空流水线后与原生梯度同时存在 |

启动阶段另检查初始 FP32 三角掩码、原始权重与扁平副本、分片 clone 和 FP32 转型的共存峰值。训练期间先区分 [中间阶段反向](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/engine.py#L704-L767) 与 [最后阶段反向和梯度转型](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/bf16_optimizer.py#L226-L262)。两条路径都没有在每个参数反向时立即释放该参数的 BF16 梯度。首次反向前没有前一份原生梯度。

**桶与副本**　[归约代码](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/engine.py#L2049-L2092) 先追加完整的扁平组，再判断元素数是否严格大于 500,000,000。单组可以超过阈值。单个连续张量 [flatten 直接返回视图](https://github.com/pytorch/pytorch/blob/v1.11.0/aten/src/ATen/native/TensorShape.cpp#L2615-L2620)，多个张量拼接为新 FP32 缓冲。对实际桶 N，默认转换再分配 2N 字节。对选用 FP32 通信的情形则无该转换。取各桶同时分配字节数的最大值。[AllGather](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/utils.py#L981-L1019) 逐组取整计算分块数，按 `2d` 对齐后尾块补余。这里按 PyTorch 等长收集路径计一份最大输出块大小的临时空间。

**流水线**　[1F1B 调度](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/schedule.py#L192-L248) 下，编号 r 从 0 起算，最多有 `min(微批数, PP-r)` 份在途激活。分配过的插槽数还可能多一份。令 X=2TH 字节，L=BS²A/t 为局部注意力矩阵元素数。逐块重算只保留每块输入 X，[检查点只覆盖 Transformer 块](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/module.py#L609-L618)。非末段还保留向前传送的 X/t 字节分片。TP>1 时从接收分片恢复的输入与该段第一块的检查点共享存储。反向前还要恢复输出及其梯度。

不重算且两个 dropout 都开启时，单块保存 `10TH+(8TH+4TF)/t+5L+16T` 字节。它包括两次归一化的输入输出、两份残差掩码、QKV 和局部上下文、GELU 两侧、softmax 与 dropout 结果及掩码、归一化统计量。注意力前向执行 dropout 的瞬间，原始分数、概率、掩码和 dropout 后的概率可以同时存在，共 7L 字节，另有当前归一化输出和 QKV。该工作区按 [算子顺序](https://github.com/bigscience-workshop/Megatron-DeepSpeed/blob/497aa1bfd3b817ff63e985bd15abe65d1cef45d9/megatron/model/transformer.py#L305-L399) 计入当前前向，不能为每个已在途的检查点重复计入。反向跨过每个块时同步释放激活并增加梯度，等宽块的这部分内存关于已完成块数呈线性关系，分开检查首尾即可。

**末段**　[词表并行交叉熵](https://github.com/bigscience-workshop/Megatron-DeepSpeed/blob/497aa1bfd3b817ff63e985bd15abe65d1cef45d9/megatron/mpu/cross_entropy.py#L28-L105) 在 FP32 logits 上原地写回指数与梯度。转换瞬间新 BF16 和 FP32 输出共存。末段 [保存输出](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/engine.py#L676-L712) 后直接返回，直到该插槽再次写入。即使发送梯度后输入槽被清空，输出的计算图仍可经 [AccumulateGrad](https://github.com/pytorch/pytorch/blob/v1.11.0/torch/csrc/autograd/functions/accumulate_grad.cpp#L17-L60) 引用作为叶子的流水线输入和该输入的梯度。每个已完成的末段输出槽因此保留 `4TV/t + 2X` 字节。单阶段模型没有跨阶段输入这部分。

可在 CPU PyTorch 上用弱引用复核这个生命周期。以下小例子只测试图的持有关系。

```python
import gc
import weakref
import torch
from torch.utils.checkpoint import checkpoint

for remat in (False, True):
    x = torch.randn(4, 8, requires_grad=True)
    y = checkpoint(torch.square, x, use_reentrant=True) if remat else x.square()
    outputs = [y.double()]
    outputs[0].sum().backward()
    refs = (weakref.ref(x), weakref.ref(x.grad))
    del x, y
    gc.collect()
    assert all(ref() is not None for ref in refs)
    outputs.clear()
    gc.collect()
    assert all(ref() is None for ref in refs)
```

## 冻结旧日志的事后诊断

依据 [训练配方](https://github.com/bigscience-workshop/bigscience/tree/master/train/tr11-176B-ml)、[固定版日志](https://huggingface.co/bigscience/tr11-176B-logs/blob/67ef5a3a19e97dd114efe55be55ffaca37683638/logs/main/main_log.txt)、[第一次的 Megatron 版本](https://github.com/bigscience-workshop/Megatron-DeepSpeed/tree/497aa1bfd3b817ff63e985bd15abe65d1cef45d9) 和 [第二次的版本](https://github.com/bigscience-workshop/Megatron-DeepSpeed/tree/fbd47eed09ae653e5e0f31b4db39e6428fb4c915) 检查两次既有记录。两段的硬件拓扑都是 TP4、PP12、DP8。词表从 250,680 补齐到 250,880。按类型计权后，70 个块加两个端点平均分为 12 份，即 5 个块、十段各 6 个块、5 个块。首尾每 rank 参数量均为 3,982,551,552，中间为 3,700,042,752，与启动打印值相符。首段优化器初始化完成估算 27.822 GiB，日志四舍五入为 27.82 GiB。

首个迭代的目标全局批量是 2048，实际爬坡阶段为 192。后一次恢复训练时实际批量为 2048。两次均启用逐块重算，日志中引擎通用的 `activation_checkpoint_interval=0` 没有覆盖模型构造时已经传入的正值，见 [仅对正值进行覆盖的逻辑](https://github.com/microsoft/DeepSpeed/blob/b7d64fd78610a0d6b8464f63bf87c7300453e007/deepspeed/runtime/pipe/engine.py#L187-L189)。

| 迭代 | 微批大小 | PP 阶段 | 决定峰值的阶段 | 估算 MiB | 日志 max allocated MiB |
|---:|---:|---:|---|---:|---:|
| 1 | 1 | 0 | FP32 梯度转型 | 43,866.86 | 43,869.26 |
| 1 | 1 | 1 | 注意力前向 | 38,272.70 | 38,272.70 |
| 1 | 1 | 11 | 梯度归约 | 41,665.14 | 41,668.54 |
| 21,681 | 2 | 0 | FP32 梯度转型 | 48,166.18 | 48,169.20 |
| 21,681 | 2 | 1 | 注意力前向 | 43,019.35 | 43,019.36 |
| 21,681 | 2 | 11 | 梯度归约 | 42,883.73 | 42,887.18 |

表中取每个 PP 阶段 DP=0、TP=0 的日志记录。两次各 12 个阶段的张量峰值估算相对误差均小于 0.01%。这是已知实现与既有日志的回溯核查，两次都来自同一条训练任务，不能据此推断其他实现、无重算配置或其他硬件的泛化误差。

## 输出与限制

- `stages[r].phases` 逐项给出名义峰值，`binding` 给出最大项。各窗口分开取最大值，不能相加。`optimizer_layout` 给出每组元素、对齐、归约桶和 AllGather 分块信息。
- `reported_alloc_bytes` 为各阶段中估算的最大张量分配量。`peak_bytes` 另加 `hardware.reserve_gb × 10⁹`，用于容量检查。日志虽标 MB，换算采用 2²⁰ 字节。
- `optimistic_bytes` 按缓冲复用、仅保留一份 logits 估算。`conservative_bytes` 允许临时区释放延迟，仍区分流水线与后续 DP 更新。两者都是生命周期情景，不能当作进程显存的数学保证。
- 实际非融合 softmax 回退、不同精度、CUDA 分配器碎片、NCCL 内部空间、驱动及内核工作区、异步拷贝或恢复检查点的加载瞬时内存均可能改变峰值。无重算反向和算子临时区按形状近似，尚未用独立日志验证。测试可在项目目录运行 `python -m unittest discover -s tests -p test_ds_memory.py`。

