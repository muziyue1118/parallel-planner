# 用本地 trace 核对一步耗时

在仓库根目录运行以下命令。工具仅使用 Python 标准库，离线读取本地文件，不会上传数据或修改规划参数。原始 trace 可能包含绝对路径、输入内容和函数名，请保留在本地。报告含设备标识、时间戳和活动统计，分享前请检查。

```bash
python tools/trace_audit.py step.json.gz --gpu 0 --step 30 --model-ms 1061.4 -o runs/audit.json
python tools/trace_audit.py step.json --gpu 0 --host-pid 42 --start-us 1234000 --end-us 2912000
```

数字仅演示参数用法。`--model-ms` 接受相同工作量的一步预测毫秒数。省略 `-o` 直接打印 JSON。输入可以是 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) 的 `export_chrome_trace` 文件，或用 [Perfetto 转换](https://perfetto.dev/docs/concepts/converting-traces) 后保留 GPU 类别的 [Chrome JSON](https://perfetto.dev/docs/getting-started/other-formats)。支持数组或带 `traceEvents` 的对象，包括 gzip 压缩的 `.gz`。时间单位为微秒。原生 Perfetto protobuf、SQLite 和时间单位不同的导出需要先转换。程序将整个文件读入内存，建议截取预热后的几个更新步。

## 对齐测量范围

- 采集 CPU 和 CUDA 活动。每个 rank 单独保存，保留相邻步以检查跨步执行。用 `torch.profiler.record_function("data_prep")` 标注取数和预处理，外层可用自定义标记包围一次完整更新，含梯度累积、优化器和数据加载。检查采集是否显著拖慢了训练，避免为审计在每个内核后插入同步。
- `--step 30` 选择 `ProfilerStep#30`，也可以传唯一自定义标记名。多个同名范围会报错。主机标记可能截断异步设备操作，应检查前后边界，必要时用绝对时间 `--start-us` 和 `--end-us` 手动指定半开窗口。无标记且未指定窗口时使用可识别活动的总范围，可能包含多步。
- 多卡必须指定 `--gpu`。优先读取事件的设备字段，再读取 GPU 进程元数据，缺失时可用 `--gpu pid:42`。同一 PID 内缺少设备编号的多卡无法区分。主机事件默认包含所有进程，建议用 `--host-pid` 指定对应 rank。该选项只过滤主机事件和步标记。同一进程管理多卡时无法分配每条主机调用的设备。避免直接合并多机重复设备编号或未校时的 trace。

## 解释结果

将窗口内所有区间按端点切分，分别统计各类活动的并集和交集。只有下列三项构成互斥分区，运行时会检查其总和等于 `duration_us`。

| `partition_us` 字段 | 含义 |
|---|---|
| `gpu_busy` | 所选设备存在内核、拷贝或填充事件，可能同时有主机活动 |
| `host_only` | 没有上述 GPU 事件，存在已识别的主机调用或数据标注 |
| `unattributed` | 两类活动均未观测到，可能来自未标注的调度、I/O 或采集缺口 |

`union_us` 按类别去重。非通信内核归入 `compute`，NCCL、DeepEP、AllReduce 等关键字识别的内核归入 `communication`。`copy` 和 `memset` 为设备传输和填充。`communication_alone_on_gpu` 是没有其他设备类别同时运行的通信区间，无法直接推断可节省时间。设备活动无法证明 SM 饱和。融合内核、重命名或缺少类别可能影响分类。`device_subsets_us` 给出名称可辨识的 GEMM、H2D、D2H 并集，已包含在相应大类中。

主机端 `sync_api` 记录同步 API 的整个调用跨度。`dispatch_api` 包括 launch、拷贝提交和流事件等待等调用。`other_api` 包括其他可识别的运行时或驱动调用。`scalar_read` 识别 `aten::item` 等潜在同步点，`data` 识别 DataLoader、tokenize、data_prep 等标注。调用持续时间可包含等待，无法直接推断 CPU 核心利用率。

- `intervals` 统计与窗口相交的事件次数。`pair_overlap_us` 只列非零交集，多类同时出现时不可直接累加。`host_during_gpu_gaps_us` 给出 GPU 无已识别事件期间各主机类别的覆盖，类别之间仍可能重叠。
- `longest_unattributed` 列出最长十段未归因区间的相对起点和时长，可回到 trace 查看线程状态。`trace_diagnostics` 是文件级计数，包含未分类的普通 CPU 操作。解析完整时段 X 和同一线程按输入顺序嵌套的 B/E，忽略异步配对和瞬时事件。
- `window_minus_model_us` 是窗口时长减预测时长，可为负。以 0.617 秒差额为例，若同步调用总长 0.62 秒，其中 0.60 秒和设备活动重合，只有 0.02 秒落在设备空隙。其余差额仍须结合内核速度、跨 rank 等待和未覆盖区间检查。此例为假设，未使用真实 B200 或 B300 轨迹。不要直接把差额或 API 时长作为拟合常数。

可用 `python -m unittest discover -s tests -p test_trace_audit.py` 复核合成样例。100 微秒窗口中，两条重叠 GEMM 共覆盖 40 微秒，通信覆盖 30 微秒，传输覆盖 15 微秒。扣除交叠后设备联合覆盖为 65 微秒，仅主机活动为 20 微秒，剩余 15 微秒未归因。
