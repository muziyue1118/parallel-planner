# 从张量生存期复查两类显存误差

**这是揭盲后的诊断，不计入盲测。** 两组假设分别考察优化器状态的数据类型和未融合前向保存的张量。计算只依赖结构、批量和显式选项，未读取观测、修改冻结预测器或用误差反推系数。这里只检查损失计算和参数更新两个时点。若某一时点超过容量，该分支无法运行。两个时点都放得下，也不能证明反向、重算、通信或分配器一定有足够空间。

## 如何复查

在项目根目录运行下列命令。脚本仅使用 Python 标准库。

```shell
python -B tools/storage_windows.py --out reports/storage_windows.json
python -B -m pytest -q tests/test_storage_windows.py
```

[脚本](../tools/storage_windows.py) 默认从[冻结输入](../tools/memory_holdout03/inputs.json) 按样本号选取演示配置，逐项显式指定布局。[结果](../reports/storage_windows.json) 的 windows_bytes 列出每个时点的各项字节数。比较容量时取两个时点的最大值。free_after_window_bytes 按设备输入的十进制容量计算，free_with_reserve_bytes 另扣默认 3 GB 预留。1 GiB = 2³⁰ 字节。

也可使用 `--input cases.json`，文件是由 id、config、options 组成的对象列表。config 沿用冻结输入的原始结构。也可直接调用 Python 函数，模型和设备名称不参与布局选择。

```python
from tools.storage_windows import windows

# cfg 采用单段稠密模型配置。全层重算与不重算分别对应以下两种假设。
native = windows(cfg_checkpointed, layout="native_adamw",
                 qkv_bias=True, foreach=True, reserve_gb=3)
eager = windows(cfg_uncheckpointed, layout="eager_autocast",
                foreach=False, cold=True, retain_logits=True,
                logsoftmax_bytes=2, nll_copy_bytes=4)
```

适用范围为不切分参数的 BF16、等宽 MHA/GQA、SwiGLU、两次 RMSNorm、融合注意力和 AdamW。允许完整数据副本，不含额外 DDP 桶。设每卡微批乘序长为 N，隐藏宽度 H，FFN 单路宽度 D，层数 L，词表 V，查询头 A，单路 KV 总宽度 K。记 X = NH，F = ND，Y = NV。每层矩阵量 M = 2H² + 2HK + 3HD。参数量 P = LM + (2L+1)H + eVH + bL(H+2K)，共享嵌入时 e=1，否则 e=2；仅启用 QKV 偏置时 b=1。

## 情景一　原生低精度权重与 AdamW

[Qwen 代码](https://huggingface.co/Qwen/Qwen-7B-Chat/blob/main/modeling_qwen.py#L935-L985) 在支持 BF16 且未另指定精度时，会把主干和输出头转换为 BF16。[微调脚本](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/finetune.py#L35-L47) 使用 PyTorch AdamW。[AdamW 的矩初始化](https://github.com/pytorch/pytorch/blob/v2.1.2/torch/optim/adamw.py#L115-L128) 继承参数类型，[foreach 路径](https://github.com/pytorch/pytorch/blob/v2.1.2/torch/optim/adamw.py#L590-L606) 对第二矩求平方根时可产生同型张量列表。由此构造以下具体条件。

- 权重、梯度、两份矩各 2P 字节，没有独立 FP32 主权重。以已累积梯度且状态存在的训练步为例，损失窗口为 8P + 2LX + 8Y。第二项保存逐层 BF16 检查点，最后一项取 BF16 logits、BF16 log_softmax、FP32 损失输入同时存在的情形。
- 更新窗口为 8P。若 foreach 同时创建全量 BF16 平方根中间结果，则为 10P。这时损失中间量已释放。实际库可能分组处理或使用融合更新。关闭 foreach 只移除这批临时量，并未模拟逐张量更新使用的最大临时量。

| A800 单卡模型 | 参数量 | 损失窗口 GB | 更新窗口 GB，含 foreach | 最大窗口扣预留后剩余 GB |
|---|---:|---:|---:|---:|
| 1.8B | 1,836,828,672 | 15.37 | 18.37 | 58.63 |
| 7B | 7,721,324,544 | 62.53 | 77.21 | −0.21 |
| 14B | 14,167,290,880 | 114.17 | 141.67 | −64.67 |
| 72B | 72,287,920,128 | 579.60 | 722.88 | −645.88 |

7B 的通用混合精度假设为 2 字节权重、4 字节梯度、4 字节主权重和两个 FP32 矩，共 18P = 138.98 GB。原生 BF16 假设使更新窗口降到 77.21 GB，离标称 80 GB 尚有 2.79 GB，低于预留目标。[官方观测](https://github.com/QwenLM/Qwen/blob/2df8e8ac450fa185c421a08b0090ef81826caa6e/recipes/finetune/deepspeed/readme.md#L177-L184) 为 76.8 GB，未注明分配器口径。数值接近无法证明实际用了 foreach，或证明 3 GB 预留可以普遍缩减。

## 情景二　FP32 残差与 BF16 autocast

[A30 训练代码](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/train.py#L104-L157) 有编译选项。以下考察不进行跨算子消除、且不重算的 eager 路径。对应[模型前向](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/model/gqa_gpt.py#L77-L243)，共享底层存储只计一次。

| 单层反向需要保留的内容 | 字节数 | 条件 |
|---|---:|---|
| 两次 RMSNorm 的 FP32 残差输入和归一化后乘增益前的值 | 16X | 每次两份，每份 4X |
| 三个 QKV einsum 和两条 FFN 上投影的输入副本 | 10X | 五次独立 BF16 转换 |
| SDPA 的 Q、展开后的 K 和 V、输出 O | 8X | 显式 repeat_interleave，输出投影复用 O |
| SiLU 输入、输出、并行支路输出、乘积 | 8F | 各占 2F |
| 两个逆均方根和注意力 logsumexp | 8N + 4NA | FP32 统计量 |

微批 4、S4096、H768、D2048 时，前四行每层共 664 MiB。原通用公式去除统计量后为 8X + 4NK + 6F，每层 304 MiB。按 16 层计算，这些假设独立给出了 5.625 GiB 差异。增加两个 RMSNorm 统计量会再增 2 MiB。这里只说明误差的可能来源。编译器可能合并输入转换、融合归一化或重新生成中间值。

按[单步探针](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/README.md#L1135-L1149) 构造冷启动情景，损失时点有 4P 字节的 FP32 权重和 2(LM+VH) 字节的 BF16 矩阵副本，尚未创建 Adam 状态或参数梯度。非冷启动可另计 12P。融合更新窗口为 16P。按[输出头和交叉熵代码](https://github.com/jiazhe868/nanogpt-seis/blob/6b7cbc7b12d1a3805cfd73667e3f73e6ee52a330/src/model/gqa_gpt.py#L313-L326)，保留 logits 与 log_softmax 各 2Y，另考察 NLL 是否需要 4Y 临时转换。[CUDA autocast](https://github.com/pytorch/pytorch/blob/v2.1.2/aten/src/ATen/autocast_mode.cpp#L312-L345) 及[交叉熵实现](https://github.com/pytorch/pytorch/blob/v2.1.2/aten/src/ATen/native/LossNLL.cpp#L638-L650) 说明精度取决于具体路径。两种设定不代表所有实现的上下界。

| 每卡微批 | 分层保存 GiB | 无额外 NLL 副本 GiB | 有 FP32 NLL 副本 GiB |
|---|---:|---:|---:|
| 4 | 10.389 | 12.022 | 13.022 |
| 8 | 20.777 | 23.410 | 25.410 |

微批 4 的公开峰值为 15.2 GB，约 14.16 GiB。两个情景仍低于记录。微批 8 的较大窗口已超过 24 GiB，能解释一条可能的 OOM 路径。冻结输入以 24 GB 十进制容量计算，约 22.35 GiB，因此两个窗口都超出该输入。无法据此区分真实卡上的编译缓存、反向临时量、分配碎片和通信工作区。若要确认原因，需要在相同软件栈核对保存张量的底层存储、精度与分配时序。
