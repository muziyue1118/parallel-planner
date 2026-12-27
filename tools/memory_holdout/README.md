# 外部显存对照

从项目根目录运行。以下假设本目录按原样放在项目的 `memory_holdout/` 下。若在其他目录运行，请用 `--project` 指向包含 `parallel_planner/api.py` 的项目，并显式给出独立输出目录。

```shell
python -B memory_holdout/score.py --project . --out reports/memory_holdout --predict-only
python -B memory_holdout/score.py --project . --out reports/memory_holdout --score-only
```

第一步仅加载输入，保存全量预测和代码指纹，第二步核对代码与清单后打开标签。去掉两个模式开关即可连续运行两个步骤。脚本不读取厂商吞吐数据，不使用经验吞吐校正。复核时务必保留原始盲测输出。查阅标签后主动修改估算器并重算属于回放。

| 内容 | SHA-256 |
|---|---|
| 输入 | 038463928007929e41b0eee7331f278941b642545b53beef748d4afb9ab0f604 |
| 观测 | 1d4b8c1ee6486679351f68520e19bc8ca2460224b5e2c106ab0c31e5721aac45 |
| 评分脚本 | b7dff348605983679019eb170ab85128c2a85e22fdc32a6110f613e2755ca979 |

## 测点

- [BigScience 训练配置](https://github.com/bigscience-workshop/bigscience/tree/master/train/tr11-176B-ml) 与[固定的主日志](https://huggingface.co/bigscience/tr11-176B-logs/blob/67ef5a3a19e97dd114efe55be55ffaca37683638/logs/main/main_log.txt) 。第 1 次迭代使用 GBS192、MBS1，第 21681 次使用 GBS2048、MBS2，均为 TP4、PP12、DP8。首尾各 5 个 Transformer 块，中间每段 6 个，使用分层检查点。BF16 DeepSpeed 优化器配置标为 stage 0，但项目启动脚本说明这一实现自行分片优化器，按 ZeRO-1 近似。原始日志只列出一组数据副本的 48 个 rank，每个 PP 段取相应四个 rank 最大值，单位依照 Megatron 记为 MiB。只比较 max allocated，不采用 max reserved。使用 `python read_bloom.py` 可按字节区间校对原始标签，无须下载完整日志。
- [DeepSpeed ZeRO 教程](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/zero.md) 的 1.5B 和 10B GPT-2。V100 32 GiB，前者每卡批次 1，后者额外使用激活检查点。没有峰值实测数字，仅评价可行性。1.5B 采用正文中 8 卡，原说明另有一处引用 2 卡的截图。以 S1024、FP16、填充后词表 50304 近似。该组不是物理等价重现，不能用于区分设备碎片、CUDA 工作区与优化器开销。
- [IJCAI 2024 LLMem 图 7](https://www.ijcai.org/proceedings/2024/0699.pdf#page=6) 报告了单卡模型批次 1、最大序长 512、使用梯度检查点时遇到的 OOM。采用 [OPT](https://huggingface.co/facebook/opt-1.3b/blob/main/config.json)、[BLOOM](https://huggingface.co/bigscience/bloom-1b1/blob/main/config.json)、[BioGPT](https://huggingface.co/microsoft/biogpt-large/blob/main/config.json) 和 [GPT-Neo](https://huggingface.co/EleutherAI/gpt-neo-1.3B/blob/main/config.json) 的公开配置。GPTBigCode 未明确版本，排除。论文表 2 的实测峰值没有给出对应的最大批次，未纳入。采用 FP16 混合精度 AdamW 假设。OPT 的 ReLU 用与其相同线性层形状的非门控 GELU 近似。没有使用论文预测柱值。
- [V100 数据表](https://images.nvidia.com/content/technologies/volta/pdf/volta-v100-datasheet.pdf) 中的 FP16 峰值填入工具的 16 位峰值字段。FP8 字段仅为接口占位，这些设备不运行 FP8。V100 的带宽和时延只作近似，未报告其吞吐误差。

## 局限

容量判定用完整峰值，已分配量比较才减去人工预留。不同快照共享模型、同一快照各段共享训练过程，逐段误差不能作为独立样本推导置信区间。LLMem 图 7 特意展示 OOM，案例选择带有类别偏差。其结果仅表示能否识别这些已发表的失败条件。缺乏足够参数的其他公开记录不作为标签。
