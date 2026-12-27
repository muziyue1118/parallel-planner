# 输入模型、硬件与跨层依赖

`parallel_planner.config.load` 接收场景字典或本地 JSON、YAML 路径。`normalize` 返回一份展开后的新字典，可序列化后重放。修改模型的公共维度时请重读原始配置，展开后的逐层字段会覆盖公共默认值。

新增的主机、精度、FFN、激活、NVLink 域与 Nanotron 字段见 [v0.2 说明](v02.md)。

## 从一个场景开始

```yaml
name: historical-attention
model:
  name: demo
  hidden: 4096
  heads: 32
  kv_heads: 8
  layers: 24
  ffn: 11008
  vocab: 128256
  tied: false
training:
  seq: 4096
  global_batch: 128
  precision: bf16
hardware:
  gpu: H200
  gpus: 16
  per_node: 8
  nics: 8
  nic_gbps: 50
  reserve_gb: 5
strategy:
  tp: 4
  pp: 2
  mbs: 1
  schedule: 1f1b
  cross: direct
cross_layer_dependencies:
  - name: historical_attention_indexer
    start: 2
    consumer: {layer: i, operator: indexer}
    sources:
      - {layer: i-2, output: attention_probability}
      - {layer: i-1, output: attention_probability}
    aggregation: {type: weighted_sum, weights: [0.5, 0.5]}
    selection: {type: topk, k: 2048}
    gradient: {scores: detached, indices: discrete}
    allowed_implementations: [materialize, recompute, streaming_fusion, distributed_topk]
```

这里层号从 0 开始。第 2 层的 indexer 读取第 0 层和第 1 层的注意力概率，先逐位置加权，再取一次 top-k。第 3 层复用第 1 层的结果，并读取第 2 层的结果。前两层不运行这个 indexer。模型本身需要实现该逻辑。加入依赖只描述额外的数据和选择成本。若后续注意力只访问选中位置，还要在对应层声明 `index_k`，并确认索引计算没有在自定义成本中重复计入。

**为什么分数和索引必须分开。** 假设两个来源在三个位置给出的概率分别为 `[0.55, 0, 0.45]` 和 `[0, 0.55, 0.45]`。平均后第一名是第三个位置。各来源先取第一名会丢掉它。上例在单样本、未分片、BF16、全部位置物化时，一层来源需要 `32 × 4096² × 2 = 1 GiB`，而 2048 个 int32 索引每行也有 8 KiB。请只在算法真的返回索引时填写 `indices`。`distributed_topk` 可列为模型允许的实现，本版本不会自动用局部 top-k 替代联合选择。

### 跨层规则

- 单条边可写 `{src: 0, dst: 3, kind: hidden, grad: true}`。多来源可用 `sources: [0, 1]` 或示例中的对象。随目标移动的规则可写 `{start: 2, offsets: [-2, -1], kind: score, aggregation: mean}`。`stop` 不含终点，`stride` 默认为 1。表达式只接受 `i-N`，无需运行任何代码。
- 缺少历史默认报错。显式设置 `start`，或用 `history: skip` 跳过历史不足的目标。`history: available` 只采用现有层，没有来源时跳过。`mean` 据实际来源数求平均，`weighted_sum` 保持输入权重，不重归一化。
- 每个目标的 `group` 表示一次聚合，`source_group` 标记可在多个消费者间复用的同一张量。默认用源层、种类、形状和元素宽度推断共享关系。同一层有两个形状相同但内容不同的结果时，分别指定不同的 `source_group`。相同存储的反向梯度仍应按消费者分别传输。
- `kind` 可为 `score`、`probability`、`indices`、`kv`、`hidden`、`index_k`、`candidates` 或 `custom`。`heads` 可指定实际返回的头数，已跨头归约时填 1。`indices` 和 `candidates` 需要 `k`。`custom` 需给每个样本的 `elements` 或不含 batch 的 `shape`，如 `[S, H]`。符号 S、H、A、K 分别指序列长度、隐藏维、源层头数和 k。
- 默认按每元素 2 字节，整数索引按 4 字节。可指定 `dtype: fp32` 等或 `bytes_per_element`。`hidden`、`kv` 和 `custom` 默认回传梯度，其他类型默认断梯度。可用 `grad: true` 或 `gradient: {scores: full}` 开启。离散索引不传梯度。声明断梯度是模型语义的决定，求解器不能擅自改变。
- `strategy.cross` 可选 `direct`、`relay`、`local`、`offload`、`recompute`、`stream`。前 3 种遵循 `materialize` 许可。重算、流式融合仅建模支持的无梯度普通注意力分数或概率。`allowed_implementations` 留空时不额外约束。所有边共用一种策略，筛选后无兼容实现时应调整配置。
- [Megatron-Core 0.21 的 DSA](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/transformer/experimental_attention_variant/dsa.py#L3404-L3420) 只复用来源层已算好的 top-k，禁止跨 PP 共享该缓存。标准 [GPT 输入](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/models/gpt/gpt_model.py#L389-L401) 也有单张量限制。一般跳连跨阶段需要单独实现收发、显存生命周期和反传。内置 [MTP](https://docs.nvidia.com/megatron/0.21.0/moe/multi-token-prediction) 有专用布局约束。

## 模型与训练

`layers` 为层数时，所有层继承公共结构。也可逐层给出映射列表，如 `[{type: dense}, {type: moe}, {type: dense, window: 1024}]`。MoE 使用 `experts`、`topk`、`moe_ffn`、`shared_experts`、`moe_start`。`moe_start` 表示第一层允许使用 MoE 的零起始层号，`moe_layer_freq` 是按绝对层号取模的间隔。`attention` 支持 `mha`、`gqa`、`mla`、`sparse`。MLA 的 `head_dim` 不含 `rope_dim`，默认非位置头宽 128、RoPE 宽 64、值宽 128、Q 压缩秩 1536、KV 压缩秩 512。`mtp` 是额外预测深度，估算时计入末层成本。

`training.seq` 和 `global_batch` 必填，后者为一次优化器更新的全局样本数。`precision` 可用 `bf16`、`fp16`、`fp8`、`fp8_mx`。`valid_fraction` 表示非填充 token 占比，`skew` 为 MoE 最忙工作量相对均值的倍率，均默认为 1。`optimizer` 使用 AdamW。不同计划间固定有效 token、上下文和精度，切勿依据不同全局工作量的步时直接排名。

### 本地 Hugging Face 配置

```python
from parallel_planner.config import import_model, normalize

model = import_model("./checkpoint/config.json")  # 也可传含 config.json 的目录
cfg = normalize(dict(model=model,
                     training=dict(seq=4096, global_batch=128),
                     hardware=dict(gpu="B200", gpus=64)))
print(cfg["model"].get("import_warnings", []))
```

也可在场景中写 `model: {hf_config: ./config.json, mtp: 0}`，相对路径以场景文件为基准。只读取架构元数据，不执行仓库代码、不下载权重。覆盖常见 Llama、Mixtral、DeepSeek 风格字段。检查自定义算子、特殊注意力、共享参数、激活函数和 FFN 类型。嵌套模型只读 `text_config`，其他模态须补充。仅凭配置无法自动还原运行时跨层数据。

### 任意静态有向无环图

`model.graph` 取代 `model.layers`，节点以唯一 `id` 标记，边必须显式声明。按输入顺序稳定地进行拓扑排序，遇到环或丢失节点会报错。下例中的边覆盖所有数据流，系统不会额外添加相邻层的隐藏状态传输。透明的 Transformer 序列可继续使用 `layers` 和附加的 `cross_layer_dependencies`。

```yaml
model:
  name: branched
  graph:
    nodes:
      - {id: x, params: 512, fwd_flops: 8192, activation_bytes: 256, output_bytes: 128}
      - {id: a, params: 128, fwd_flops: 2048, activation_bytes: 128, output_bytes: 64}
      - {id: b, params: 128, fwd_flops: 2048, activation_bytes: 128, output_bytes: 64}
      - {id: y, params: 0, fwd_flops: 32, activation_bytes: 64, output_bytes: 64}
    edges:
      - {src: x, dst: a}
      - {src: x, dst: b}
      - {src: a, dst: y}
      - {src: b, dst: y}
training: {seq: 8, global_batch: 16}
hardware: {gpu: H100, gpus: 2}
strategy: {pp: 2}
```

自定义节点的 `params` 按整层参数个数计。`fwd_flops`、`bwd_flops`、`activation_bytes`、`workspace_bytes`、`output_bytes` 按单样本计。边不写形状时沿用来源的 `output_bytes`。多输出时逐边填写形状和独立的 `source_group`。反传计算量默认为前传的两倍，`required_flops` 为有依据的单样本训练必需操作下界，默认零。图内保存的额外激活应排除已由显式边追踪的内存。自定义节点只支持 DP、PP，估算采用一个拓扑顺序，未枚举全部分支并行方式。

### 可信本地 PyTorch

安装可选 `torch` 依赖。`.py` 会执行本地代码，`.pt2` 会反序列化导出包，均须在调用处显式指定 `trusted=True`。场景文件无法替用户授权。元设备只避免正常构造时分配真实权重，不提供沙箱。已有导出包可能含实际张量，加载前检查主机内存。

```python
# toy.py
import torch

def build_model():
    net = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, 16))
    return net, (torch.empty(1, 128, 16),)
```

```python
from parallel_planner.config import import_model, normalize

model = import_model("toy.py", trusted=True)
# 也可使用 import_model("toy.pt2", trusted=True)
cfg = normalize(dict(model=model, training=dict(seq=128, global_batch=8),
                     hardware=dict(gpu="H100", gpus=2)))
```

默认调用 `build_model(**args)`。若工厂只返回模块，用 `example_inputs=[{"shape":[1,128,16],"dtype":"float32"}]` 传位置参数，或传以参数名为键的字典。导出使用固定形状、batch 在第一维，推荐样本数 1。训练序列长度须与导出样例一致，变长需重新导出。适配器读取前向图，按张量形状计算常见矩阵乘、卷积和注意力的工作量。其他算子为筛选近似。核查 `import_warnings`、反向、激活保存、视图别名、融合和共享参数。含自定义控制流的模型可改用显式图。

## 硬件口径与假设

以下为单卡预设，带宽使用十进制单位，Tensor Core 数值采用稠密计算口径。配置键 `*_gbps` 统一表示单向 **GB/s**。例如 400 Gb/s 网卡填 50。`nics` 是每节点网卡数，`nic_gbps` 是每张的带宽。不要把节点总带宽再乘网卡数。

| 预设 | HBM GB | HBM TB/s | BF16 TFLOP/s | FP8 TFLOP/s | NVLink GB/s 单向 |
|---|---:|---:|---:|---:|---:|
| H100 | 80 | 3.35 | 989 | 1979 | 450 |
| H800 | 80 | 3.35 | 989 | 1979 | 200 |
| H200 | 141 | 4.8 | 989 | 1979 | 450 |
| B200 | 180 | 8.0 | 2250 | 4500 | 900 |

参考 [NVIDIA H100 SXM](https://www.nvidia.com/en-us/data-center/h100/)、[H200 SXM](https://www.nvidia.com/en-us/data-center/h200/)、[HGX B200](https://www.nvidia.com/en-us/data-center/hgx/) 和 [HGX 架构说明](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)。H800 为按 H100 SXM 算力及减配互连建立的假设模板。[DeepSeek-V3 `3.2.2](https://arxiv.org/html/2412.19437v1) 给出其平台 NVLink 160 GB/s、IB 50 GB/s 的实际建模口径。复算时需区分可用带宽与物理峰值，避免把同一折扣扣两次。所有上界依赖输入峰值和操作约束，标称值取整后不能用作具体板卡的硬件证明。

- 默认节点含 8 卡、每卡对应一张 50 GB/s 网卡、PCIe 每方向 64 GB/s。节点内外启动时间 `intra_us=2`、`inter_us=6`，`oversubscription=1` 表示不额外超售。按实际网络更改，非阻塞网络假设可能高估繁忙集群。
- 默认每节点 `cpu_gb=1024`、`cpu_gbps=300`，`numa_nodes=2` 仅记录拓扑。默认每卡预留 `reserve_gb=3`。`efficiency=0.62`、`bw_efficiency=0.75` 为缺少测量时的估计，`mode` 可选 `calibrated`、`ideal` 或 `robust`。模式名称本身不保证已有对应算子实测。
- 自定义 GPU 需提供 `hbm_gb`、`hbm_tbps`、`bf16_tflops`、`fp8_tflops`、`nvlink_gbps`。也可以覆盖预设的部分字段。输入应描述同构集群。PCIe 机型、NVL72 或跨机架拥塞需要按拓扑修订带宽和延迟。


## 导入与导出检查

```powershell
parallel-planner import-model ./checkpoint/config.json -o ./model.json
parallel-planner import-model ./toy.py --trusted -o ./toy-graph.json
parallel-planner replay ./examples/moe.yaml -o ./results/moe
```

将导出的模型 JSON 放在场景文件旁，写 `model: ./model.json` 后再指定硬件和训练负载。直接把单独的模型文件交给 `replay` 会缺少训练信息。

`megatron.json` 记录目标版本、兼容性、环境建议、注意事项和逐项参数。`Native` 表示当前检查能用 Megatron 0.21.0 的参数表达映射，`megatron.args.txt` 提供 POSIX shell 语法的参数片段。请保留原配方的位置编码、分词器、学习率及输入数据，并核对词表填充和 FFN 类型。Windows 上推荐从 JSON 的 `args` 列表取值。`Adapter` 表示需适配模型或训练配置，`Custom Runtime` 表示需要定制运行时，`Research` 表示需另行实现调度器。这三类都只写诊断信息，防止误启动与计划不一致的训练。

参数映射参考固定版本的 [Megatron-LM 训练参数检查](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/training/arguments.py)、[Transformer 配置约束](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/transformer/transformer_config.py) 与 [自定义 PP 布局](https://docs.nvidia.com/megatron/0.21.0/parallelism-guide/pipeline-parallel-layout)。
