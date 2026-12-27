# v0.4 稠密模型显存与 OOM 排查

[预测模块](../parallel_planner/memory04.py)　·　[旧记录逐项重放](../reports/memory_study04.json)　·　[旧记录及源码清单](../tools/memory_holdout03/sealed/sources.md)

**只在知道实现细节时指定布局。** 同一组模型参数，PyTorch autocast、原生 BF16 AdamW、分片主权重的内存需求差异很大。使用 `training.storage` 明确布局。省略它保留通用路径，不会根据模型名、设备名或以前的分数选择参数。时间模型仍按并行方案模拟，以下配置主要影响显存。显式梯度和优化器位宽也改变对应的通信或更新成本。

## 新模型快速示例

将以下文字保存成 `case.yaml`。这是双卡同步数据并行，常驻 FP32 参数，autocast 计算，显式展开 K/V，在第一次更新中观察峰值。GB 是 10⁹ 字节，GiB 是 2³⁰ 字节。

```yaml
model: {hidden: 768, heads: 12, kv_heads: 4, layers: 16, ffn: 2048, tied: true, vocab: 16384}
hardware: {gpu: H100, gpus: 2, reserve_gb: 3}
training:
  seq: 4096
  global_batch: 8
  precision: bf16
  storage:
    layout: autocast
    activation: eager
    expand_kv: true
    ddp_bucket_copy: true
    ce: eager
    cold: true
strategy: {mbs: 4, zero: 0, recompute: none}
```

```bash
python -m parallel_planner replay case.yaml -o runs/storage
python -c "from parallel_planner.api import replay; print(replay('case.yaml')['storage_windows'])"
```

检查 `binding` 决定的峰值阶段，再看 `phases` 中哪些阶段接近它。各时点不能直接相加。若想检验风险，可比较冷启动、稳态、显式图中间物和融合路径。演示输入的设备名称没有参与计算选择。

## 字段与适用范围

适用于 generic、BF16/FP16 计算、AdamW、稠密 MHA/GQA、保持 H 的一维 DP，ZeRO 0 至 3。支持 1F1B/GPipe 和无重算或逐层全重算。单段多副本时 DP 顺序执行微批。混合维度切分、TP、PP、CP、EP、MoE、跨层边、打包、主机卸载、MTP、局部重算、专用框架请使用相应的其他路径。含这些选项的显式存储配方会拒绝不匹配的布局。

| `training.storage` 字段 | 含义 |
|---|---|
| layout | mixed 默认 2B 权重，使用 training 中的 grad_bytes、master_bytes、moment_bytes。native 表示权重、梯度和两份矩分别是 2B，autocast 分别是 4B。后两者没有额外主副本，会同步设置 training 的三个字段 |
| activation | eager 分别保存分支张量，fused 近似合并同源输入，SwiGLU 少存一条中间支路。默认 eager |
| norm / residual_fp32 | 默认 rmsnorm，也支持 layernorm。默认只有 autocast 用 FP32 残差 |
| linear_bias / qkv_bias / position_embeddings | 默认关闭。linear_bias 包含 QKV、输出投影和 FFN 偏置。qkv_bias 仅加 QKV 偏置。position_embeddings 为学习位置表的行数 |
| fused_qkv / fused_gate_up / expand_kv | 仅在给定实现使用融合投影或显式扩成查询头数时打开。默认均为 false |
| cold / ddp_bucket_copy | cold 表示首个 Adam 更新前没有矩，更新时仍须分配。非视图 DDP 梯度桶另占一份梯度。默认均为 false |
| update / optimizer_group_elements | fused 不增工作区，single 近似单个最大张量，foreach 按一组第二矩的平方根列表计算。组上限为元素数，0 表示不另限制。默认 fused |
| ce / ce_bytes / retain_logits | 默认 eager、4、true。ce_bytes 取 2 或 4。fused 按逐行统计和一个半精度输出梯度近似。chunked 还要给正整数 ce_chunk_rows，假设投影和损失一起分块，且不保留别的块 |
| reduce_bucket_elements / bucket_bytes / overlap_buckets | 单桶元素、每元素字节、同时存在的完整桶个数，默认 0、2、1。取值 6 对应两种 dtype 分桶。显式规约缓冲和 ddp_bucket_copy 不能重复计费 |
| prefetch_elements / subgroup_elements | ZeRO‑3 的预取元素数、优化器分组阈值。默认 0，分别表示关闭预取和不额外分组 |
| policy | nominal 默认按名义窗口加预留，conservative 检查额外存活的收集权重与规约临时区。该选项在 storage 之内，和专用框架的 training.memory_policy 分开 |

### 1　分片与存活

设参数按张量分成 pᵢ，P=Σpᵢ，d 为 DP，Q=Σ⌈pᵢ/d⌉。共享的词嵌入和输出投影只计一份参数。ZeRO‑1 分片主参数及两份矩，ZeRO‑2 还分片梯度，ZeRO‑3 再分片低精度权重。各类存储分别乘 P 或 Q 与实际字节数。把额外规约桶加入固定占用。有梯度累计或预建分片时，下一微批前向包含已有梯度，否则按反向遍历的完成量逐层增长。冷启动与稳态分别处理。

前向第 j 层的存活量包括较早层保存的反向信息、当前层展开的中间值、输出激活和相应的临时权重。反向按相反顺序处理，取已完成部分的梯度与尚未释放的前缀，加当前块的最大矩阵梯度。全重算时较早块仅保留输入，当前块重建所需的中间值。ZeRO‑3 重组按一个解码块或整个输出头，不按全部模型同时展开。更新时另比较分片梯度转换窗口和优化器窗口。

以 [nanoGPT-Seis 的结构](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/model/gqa_gpt.py#L77-L243) 为例，N=B×S，X=NH，F=ND，A 为查询头数。未融合 FP32 残差、双 RMSNorm、独立 QKV 和门控投影、显式展开 KV 时，每层保存的主要部分为

**16X + 10X + 8X + 8F + 8N + 4NA 字节**，另计 BF16 矩阵副本。

各项依次为两个残差和预增益值、五份半精度投影输入、Q/K/V/O、四份半精度 SwiGLU 中间量、两个归一化统计量和注意力 LSE。相对于旧通用实现，A30、微批 4 时，仅前四项就多出 5.625 GiB。实际融合、编译器重算与存储别名都可能减少保存量。

### 2　损失的反向峰值

监督目标为类别 ID 时，[PyTorch 的未融合交叉熵](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/LossNLL.cpp#L580-L609)包含 log_softmax 和 NLL。[反向定义](https://github.com/pytorch/pytorch/blob/v2.6.0/tools/autograd/derivatives.yaml#L1927-L1928)需要保存的 log 概率和上游梯度。非原地算子输出与它们同时存在。令 Y=N×词表宽度。当 CE 在 FP32 执行，且模型输出仍持有 BF16 logits，前向临时窗口为 (2+4+4)Y，反向为 (2+4+4+4)Y。没有把已释放的前向转换副本再次算进反向。

以下 CPU 小检查在 PyTorch 2.11 上得到 4 个独立存储、每个 logit 共 14 字节。这里只检查该实现的张量形状与别名，不把 CPU 执行时间或内存数字当作 GPU 测量。不同版本、CUDA 融合算子或编译器可走其他路径。

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode

class Live(TorchDispatchMode):
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        out = op(*args, **(kwargs or {}))
        if "_log_softmax_backward_data" in str(op):
            blocks = [args[0], args[1], out, logits]
            sizes = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in blocks}
            print(len(sizes), sum(sizes.values()) / logits.numel())
        return out

with Live():
    logits = torch.randn(128, 512, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", torch.bfloat16):
        loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 512, (128,)))
    loss.backward()
```

### 3　优化器与编译缓冲

[Qwen 的低精度转换](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/main/modeling_qwen.py#L939-L985)、[AdamW 的两份矩](https://github.com/pytorch/pytorch/blob/v2.1.2/torch/optim/adamw.py#L115-L128)和 [foreach 实现](https://github.com/pytorch/pytorch/blob/v2.1.2/torch/optim/adamw.py#L590-L606)支持一个原生 BF16 情景。常驻权重、梯度、两矩共 8P 字节。若整个参数组同时生成第二矩平方根，则更新阶段 10P。模型保留原有预留要求，不能因为风险项与开发集观测不符而把它删去。

[DeepSpeed 0.17.2](https://github.com/deepspeedai/DeepSpeed/blob/v0.17.2/deepspeed/runtime/engine.py#L969-L983) 在 ZeRO 模式下未覆写时按模型 dtype 累积梯度。[ZeRO‑3 实现](https://github.com/deepspeedai/DeepSpeed/blob/v0.17.2/deepspeed/runtime/zero/stage3.py#L510-L530)同时分配规约桶和分片梯度。将完整张量追加到优化器组再判断阈值。规约则在追加前检查是否超限，[多张量 reduce-scatter](https://github.com/deepspeedai/DeepSpeed/blob/v0.17.2/deepspeed/runtime/comm/coalesced_collectives.py#L147-L195)按每个张量分别补齐并拼接。单张量且可均分时不重复分配。重排后的底层缓冲按拼接时点计入窗口。

[报告中的 DeepCompile 版本](https://github.com/deepspeedai/DeepSpeed/issues/7434#issuecomment-3157922910)保留原规约桶，又分配双缓冲。[模板](https://github.com/deepspeedai/DeepSpeedExamples/blob/65bc5364e79938a9ef270d1e7c7d07b33c6edf02/benchmarks/deepcompile/configs/ds_config.json.template)和该版本默认值给出单桶 5 亿个 16 位元素。因此把 overlap_buckets 从 1 改成 3 产生 2,000,000,000 字节额外存储。未从 OOM 报错的内存差额估算。其他版本可能释放或复用原桶。

## 复核旧数据

```bash
python -B tools/memory_study04.py runs/memory-study.json
python -m pytest tests/test_memory04.py -q
```

[原始证据](../tools/memory_holdout03/sealed/sources.md)已在上轮公开。以下是事后补全实现配置的开发回放。没有调整 3 GB 人工预留，没有用测量值拟合公式。A30 的探针是否完全启用 DDP 与编译未披露，这里选择有 DDP 独立梯度桶的冷启动 eager 假设。Qwen 的实际优化器分组未知，按一组估算。T4 没有原生 BF16 Tensor Core，只在此核对 16 位存储。

| 旧记录 | 原通用分配 GiB | 细分后 GiB | 实测分配或状态 | 含预留的结论 |
|---|---:|---:|---|---|
| A30 微批 4 | 7.809 | 15.014 | 14.156 GiB | 通过 |
| A30 微批 8 | 13.719 | 28.973 | OOM | 已识别 |
| A800 Qwen 7B | 129.927 | 71.910 | 成功，非峰值口径 | 仍被安全预算拒绝 |
| T4 常规 | 11.200 | 11.490 | 13.203 GiB | 通过 |
| T4 DeepCompile 对照 | 11.200 | 13.353 | OOM | 含预留时拒绝 |

10 个主配置中仍有 1/6 可运行被拒，漏报由 1/4 降至 0/4。只有两条定义一致的分配峰值，中位绝对相对误差由 30.00% 降为 9.51%。没有补充 storage 配方时这两项旧误差保持不变。2 个运行时对照里 T4 进入风险区，而 B300 改环境后成功的 MoE 仍被拒。分配器碎片、通信库私有缓冲、内核工作区、初始化及恢复峰值和实际跨流生命周期没有完整模拟。

**请区分预算与 OOM。** Qwen 7B 预测分配 77.213 GB，容量标称 80 GB，增加 3 GB 预留后超出约 0.213 GB。此时 `reserve_only_rejection=true`。T4 编译对照同样依赖预留才被拒绝。`over_allocated_capacity` 单独说明仅分配量是否已超容。`policy_only_rejection` 说明是否只在保守窗口下才超限。风险区间由去掉预取与额外保存权重或规约缓冲的窗口构成，没有统计覆盖概率。
