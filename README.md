# Parallel Planner

[简体中文](README.zh-CN.md) · [Download v0.4.1](https://github.com/muziyue1118/parallel-planner/releases/tag/v0.4.1) · [Validation](reports/analysis04.md) · [MIT](LICENSE)

Plan distributed Transformer pretraining on a CPU before reserving GPUs. Start with a model configuration and a target cluster to estimate step time, tokens per second and peak memory per GPU. No training weights or CUDA installation are needed for the built-in examples.

Use the planner to compare data, tensor, pipeline, context and expert parallelism. Inspect where communication stalls the pipeline, which experts carry the most work, and which tensors remain live at peak memory. Explicit scenarios can also describe a layer that selects tokens using attention scores from earlier layers.

![Offline command builder and validation overview in Chinese](docs/overview.png)

## Quick start

Install from the public release with Python 3.10 or newer.

```bash
python -m pip install https://github.com/muziyue1118/parallel-planner/releases/download/v0.4.1/parallel_planner-0.4.1-py3-none-any.whl
parallel-planner estimate demo-moe --gpu B300 --gpus 8 --seq 4096 --batch 64 -o results/demo
```

Or clone the repository to get editable examples, tests and the offline command builder.

From a terminal, run

```bash
git clone https://github.com/muziyue1118/parallel-planner.git
cd parallel-planner
python -m pip install .
parallel-planner estimate demo-moe --gpu B300 --gpus 8 --seq 4096 --batch 64 -o results/demo
```

Open `overview.html` in the checkout for a command builder and validation dashboard. The CLI is in English. Reports and detailed analysis are primarily in Chinese. Open `results/demo/report.html` locally to inspect the selected layout and timeline. If no layout fits, read `results/demo/report.md` for rejection reasons. Use `demo-dense` for a dense Transformer. If the console command is missing from your PATH, replace `parallel-planner` with `python -m parallel_planner`.

## Estimate a new model

Pass a local Hugging Face `config.json` or model YAML. To fetch a public model configuration by ID, use `--hf`. The remote example needs network access.

```bash
parallel-planner estimate ./config.json --gpu H100 --gpus 8 --seq 4096 --batch 64 -o results/local
parallel-planner estimate --hf Qwen/Qwen2.5-1.5B --gpu H100 --gpus 8 --seq 4096 --batch 64 -o results/hf
```

Here, `--seq` is tokens per sequence and `--batch` is sequences per optimizer update across all replicas. The example processes 262,144 tokens per update at full length. Check the imported layer types and widths, precision, checkpointing policy, GPU memory and network topology before comparing layouts. A model config alone cannot establish the training runtime or the expert load distribution.

An estimate saves `case.json` and `summary.json` with the search domain and up to three candidates. Use `--revision` to pin a public model. For more accurate memory modeling of dense data-parallel training, specify `--storage-layout autocast`, `native` or `mixed` according to the actual optimizer. See [memory example](examples/memory04.yaml) and [host-dependent MoE execution](examples/runtime04.yaml). The analytic path is the default. A fast estimate explores a limited grid. Supply a scenario with `search.grid` to define your own.

## Compare layouts at fixed work

Use `replay` for the strategy specified in a case. Use `solve` to search the declared candidate grid. This example holds the token workload fixed while varying expert placement and scheduling.

```bash
parallel-planner replay examples/route_trace.yaml -o results/baseline
parallel-planner solve examples/route_trace.yaml --backend both --budget 60 -o results/search
```

Compare the two reports. Look at the busiest expert rank, the exposed communication time and the memory cost of overlap. See [the routing example](examples/route_trace.yaml) and [the cross-layer example](examples/indexer.yaml) for editable inputs.

## Interpret the result

A throughput ceiling is conditional on the required operations and hardware peaks. A simulated speed depends on kernel, communication and runtime assumptions. `PROVEN_OPTIMAL` only certifies the best candidate in the declared finite grid under that simulator. Benchmark a shortlist on the target system, especially for MoE and configurations near the memory limit.

## Accuracy and limits

The v0.4 engine and forecasts were frozen before scoring the main evaluation. No end-to-end measurements were fitted. Local tests use CPU simulation. GPU evidence comes from published experiments.

| Check | v0.3 | v0.4 |
|---|---:|---:|
| [15 MoE cases](reports/holdout04/holdout.md), median absolute throughput error | 28.4% | 28.4% |
| Median absolute step-time error | 30.0% | 30.5% |
| [11 measured allocation peaks](reports/memory_holdout04/memory_holdout.md), median absolute error | 42.2% | 20.1% |
| Missed OOM / actual OOM | 2/4 | 0/4 |
| False rejections / successful runs | 1/15 | 0/15 |

The targets of 15% for MoE speed and 10% for memory were missed. Four failures do not establish a population miss rate. The [supplemental dense GPT check](reports/dense04.md) had 26.74% median throughput error. Expert-parallel rankings on B300 remain unreliable. Keep a shortlist. See [the Blackwell investigation](reports/analysis04.md) and [the profiler trace audit](docs/trace_audit.md). From a checkout, `python tools/reproduce04.py results/replay` reruns all three main forecast files before scoring them.

## Use the local Codex skill

The [skill instructions](skills/parallel-planner/SKILL.md) and launcher are in the checkout. To run the same planner directly through the local skill, install the package as shown above.

```bash
python skills/parallel-planner/scripts/planner.py replay examples/indexer.yaml -o results/indexer
```

With the skill installed in Codex, try this prompt.

> Use $parallel-planner to compare the baseline and best feasible layouts for examples/indexer.yaml. Keep the batch and precision fixed, explain the cross-layer transfers, and identify assumptions I should check on real hardware.

For a self-contained skill directory, extract the skill ZIP from [Releases](https://github.com/muziyue1118/parallel-planner/releases/tag/v0.4.1) under `.agents/skills/` in your project. Install PyYAML and SciPy in the Python environment used by the launcher.

Original code is MIT licensed. [Third-party notices](NOTICE.md) cover data and optional benchmarks. The optional noncommercial ScalePlan table is excluded from this release.

See [Contributing](CONTRIBUTING.md) to share a reproducible case or propose a model change.
