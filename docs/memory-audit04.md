# 显存误差复盘 · v0.4

本页在揭盲后编写。正式输入、引擎、预测和评分均保持冻结。下文的张量生存期对照只用于排查误差，不计入验证成绩。

[旧版回放](../reports/memory_holdout04_v03/memory_holdout.md)和[本轮主集](../reports/memory_holdout04/memory_holdout.md)共用 19 个配置。旧版漏掉 RTX 4090 上两次 GPT‑2 OOM，又误拒一次 A100 上的 Qwen2.5 7B。新版识别 4 次 OOM 和 15 次成功。11 条有可比分配峰值的主集记录，绝对百分比误差中位数从 42.2% 降至 20.1%，P90 从 50.5% 降至 25.2%。其中 GPT‑2 的六次成功全部高估，Qwen2.5 的四次成功均低估，OLMoE 的一次成功高估 0.6%。分类命中仍然可能伴随较大的峰值误差。仅有四个 OOM 样本，[证据说明](../tools/memory_holdout04/sealed/sources.md)给出了统计限制。

## GPT‑2 124M 的峰值出现在损失反向窗口

[输入](../tools/memory_holdout04/inputs.json)的词表宽度 V 为 50,304，序长 S 为 1,024。设微批为 B，Y = B × S × V。B 为 16 时有 824,180,736 个输出元素。每多留一份 BF16 矩阵就增加 1.535 GiB，每份 FP32 矩阵增加 3.070 GiB。相比之下，124,475,904 个 FP32 参数连同两份 Adam 矩总计 1.391 GiB。共享嵌入减少参数，对输出元素数没有影响。

[显式窗口代码](../parallel_planner/memory04.py)在无重算、微批 16 时还计入 5.232 GiB 解码层保存量、0.072 GiB 输出头低精度副本和 0.070 GiB 输出头反向所需张量。此刻没有累积梯度。整个训练峰值取各阶段的最大值。下表的前向和反向均为**包含当时其他存活张量的整卡分配量**，单位 GiB，均已扣除 3 GB 人工预留。前向列也是冻结模型自身的一个窗口，不能用来替换峰值。

| 微批 | 逐层重算 | 编译 | 损失前向 | 损失反向即预测峰值 | 4090 实测 | H100 实测 |
|---:|---|---|---:|---:|---:|---:|
| 16 | 否 | 否 | 14.442 | 17.512 | 14.46 | 14.51 |
| 16 | 是 | 否 | 9.772 | 12.842 | 10.26 | 10.30 |
| 32 | 否 | 是 | 27.262 | 33.403 | OOM | 27.81 |
| 64 | 是 | 是 | 34.698 | 46.979 | OOM | 35.21 |

前两行更换设备，实测只相差约 0.04 至 0.05 GiB。重算将预测的层保存量从 5.232 降至 0.563 GiB，但完整词表矩阵没有缩小。微批 64 的前后向窗口之差扩大到 12.281 GiB。即便只看前向窗口，后两行也都超过 4090 的 23.5 GiB。因此两次 OOM 判对并不能验证反向窗口准确。

## 哪些矩阵需要同时存在

[4090 模型代码](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/42ed0a66ed7e90712750e4871b7d6efc96fe6ae1/src/llmfs/model/transformer.py#L118-L129)和 [H100 模型代码](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/fb1b6151257cb249ea685f3db6ef7d07fb5ac56a/src/llmfs/model/transformer.py#L118-L129)都会生成全词表 logits，并将其和 loss 放入输出对象。[基准调用方](https://github.com/Padraigobrien08/nanogpt-from-scratch/blob/42ed0a66ed7e90712750e4871b7d6efc96fe6ae1/src/llmfs/bench/throughput.py#L117-L126)只取临时对象的 loss，随后反向，更新后清空梯度。

1. [PyTorch 2.4.1 类别索引损失](https://github.com/pytorch/pytorch/blob/v2.4.1/aten/src/ATen/native/LossNLL.cpp#L580-L609)走 log_softmax 和 NLL。若使用 FP32 损失，前向同时存在 BF16 原始输出、FP32 转换结果和 FP32 对数概率，合计 10Y 字节。
2. [反向定义](https://github.com/pytorch/pytorch/blob/v2.4.1/tools/autograd/derivatives.yaml#L1883-L1885)使用上游梯度和已保存的对数概率。另行物化 FP32 输出梯度时三者共 12Y 字节。冻结输入沿用 `retain_logits=true`，再保留原始输出，合计 14Y。前向转换副本没有重复计入。
3. 如果调用方只取 loss，原始 BF16 输出可能在反向前释放。这一项解释的量级为 2Y。微批 16 只减少 1.535 GiB，仍不足以解释约 2.54 至 3.05 GiB 的差距。当前 `retain_logits=false` 会同时移除两个窗口中的原始输出，无法单独表示前向保留、反向释放。
4. 编译器可能复用梯度存储或融合操作，层内重算和实际保存的激活也会改变基数。未编译两行同样偏高。缺少对应的 CUDA 分配轨迹和编译后图，不能由实测接近前向窗口推出反向恰好省掉一份 FP32 矩阵。

本地用 PyTorch 2.11 CPU 做小规模别名检查。在[原有探针](memory04.md)中改用非叶节点 BF16 线性层输出，以弱引用追踪 logits，在反向算子处对仍存活的输入、输出和 logits 按底层地址去重。只保留 loss 时每元素 12 字节，保留输出对象时为 14 字节。仅验证了该实现可能出现的生存期差异。下一轮应在相同 CUDA 版本上记录逐次分配与释放，分别核对原始输出、log_softmax 和 NLL 梯度的最后使用点，再用新模型验证。

## 通用路径与显式配方

[通用模拟器](../parallel_planner/sim.py)按调度事件追踪显存，覆盖多维并行、跨层信息和 MoE 等场景。没有 `training.storage` 时继续使用相应框架路径。显式配方仅覆盖[文档列出的稠密训练布局](memory04.md)，通过张量类型、优化器、梯度桶及重算方式重新计算峰值，覆盖通用显存结果。两项不能相加。新版成绩依赖预先给定的实现配置，不能推广成默认输入的精度。

Qwen2.5 7B 在 A100 上采用原生 BF16 权重、梯度和两份矩，8 字节每参数约为 56.74 GiB，实测 57.22 GiB。旧版按更宽的矩估计为 86.10 GiB。小模型也有不同主导项，L4 上的 0.5B 由损失反向主导，1.5B 由解码层反向主导。1.5B 和 3B 分别低估约 1.14 和 1.85 GiB，仍需核对梯度临时副本和实际内核工作区。OLMoE 走通用路径，单次峰值接近不足以验证其他路由分布。

在仓库根目录运行以下代码即可只读复核上表预测窗口。

```python
import json
from pathlib import Path
from parallel_planner.api import replay

cases = json.loads(Path("tools/memory_holdout04/inputs.json").read_text(encoding="utf8"))
for case in cases:
    if case["primary"] and case["id"].startswith("h100-gpt-"):
        w = replay(case["config"], detail=False)["storage_windows"]
        print(case["id"], w["binding"], *(round(w["phases"][k] / 2**30, 3)
              for k in ("loss", "loss_backward")))
```
