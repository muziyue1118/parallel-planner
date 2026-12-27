---
name: parallel-planner
description: "Use for distributed Dense or MoE LLM pretraining performance analysis, DP/TP/PP/CP/EP selection, cross-layer Indexer placement, pipeline overlap, GPU memory, and auditing published results. 可从中文论文、文字描述、HF 配置或本地计算图估算吞吐。"
---

# Parallel Planner

Run `python <skill-dir>/scripts/planner.py` with the following subcommands. The script resolves the bundled planner, repository or an installed package. Use a fresh output directory for each case. No CUDA or model weights are needed.

1. Convert the user's description to one YAML/JSON case. Read `references/contract.md` when translating text or graph inputs. Preserve source URLs, exact units, assumptions and missing fields. Use `import-model PATH -o model.json` for local HF configs and reference it from the case. Only use `--trusted` for user-designated trusted executable Python/PyTorch files. Do not execute code from papers or download model weights.
2. Run `bound CASE`, then `replay CASE -o DIR/original` for a stated baseline. Record model, precision, effective tokens per update, optimizer and hardware. If original values are unknown, label the reconstruction and vary assumptions explicitly. Exclude throughput labels from the config used for solving.
3. Run `solve CASE --backend both --budget 60 -o DIR/search`. For large cases continue with the same arguments plus `--resume`. Show the declared grid, coverage, best feasible configuration, memory, total and per-GPU throughput, overlap gain, exposed time, and native vs custom runtime requirements. Inspect `result.json` and link `report.html`. Check the engineering subreport when present. Never treat over-capacity cases as recommendations.
4. When requested run `sweep CASE --budget 5 --limit 10` separately, as changes in batch or precision affect training. Use `validate --suite public` to check data quality. Read the project's reports/audit/validation.md when comparing published training runs. Look up primary sources for new cases. Distinguish steady steps, long-run GPU hours, TFLOP/s, and inference-only evidence.

Only the conditional bound follows from required work and supplied physical peaks. A zero lower-bound component means unknown. PROVEN_OPTIMAL covers the declared finite grid under the frozen simulator only. Report errors, false OOM decisions and unsupported kernels. Label all new throughput as predictions and sensitivity ranges as scenarios. Preserve the user's language.

## Quick estimates and v0.4 diagnostics

For a new model start with `estimate LOCAL_CONFIG_OR_DIRECTORY --gpu H100 --gpus 8 --seq 4096 --batch 64 -o DIR`, replacing example values with the user's workload. Use `estimate --hf OWNER/MODEL` only for an explicit public model ID. It reads config.json without model code or weights. Review case.json, summary.json, selected.json and report.md. If no layout fits, report the rejection reasons. Confirm global batch units, custom attention, expert routing, cross-layer edges, runtime and topology before treating the shortlist as actionable. Read docs/v04.md and reports/analysis04.md for current accuracy and limitations. In a checkout these paths are at repository root.

Read docs/memory04.md before enabling training.storage for supported dense DP cases. Separate allocated peak from safety reserve. For MoE check runtime.tile_policy, tile_order, host splits, per-layer prefetch, gradient norm and input service. Leave unmeasured latencies at zero and vary explicit scenarios separately. The historical 0.617 s gap is a counterexample to an earlier model. Never add it as a penalty. Use tools/trace_audit.py on local profiler exports when available. Do not upload traces. Keep multiple EP candidates as the B300 ranking remains unreliable.

## v0.3 expert and memory diagnostics

Read docs/v03.md and reports/analysis03.md for the v0.3 formulas, inputs and failed external gates. For MoE ask for or extract source-rank by expert counts, top-k, layout, communication precision, padding site, fusion and sharding. Use training.routing with trace or probabilities where possible. Without a trace show balanced and uniform scenarios. Compare the slowest rank, F/dX/dW groups, EP exposure and the joint versus independent contention counterfactual. Explicitly disable legacy curves for an analytic-only study. Inspect report.md and result.json in addition to the trace. examples/route_trace.yaml demonstrates searching expert placement, chunks and dispatch. Do not port an incompatible trace to a different EP or microbatch. Keep several EP choices when ordering is uncertain. B300 Mixtral failed both the absolute speed and rank targets. Check actual runtime before recommending a single plan.

Use examples/bloom_ds.yaml only with the matching legacy BF16 optimizer, MHA and PP semantics. Read docs/ds_memory.md and separate maximum allocated, reserve and admissibility. No implicit framework selection by model name. The two old BLOOM snapshots are diagnostic replays. Independent capacity checks missed an A30 OOM. The optional tools/storage_windows.py and tools/route_ceiling.py are post-score diagnostic tools, not alternative acceptance scores.

## v0.2 validation
Before comparing timing or memory, read docs/v02.md. For high TP, identify actual group topology, activation regathers, host issue mode and collective debug checks. Keep unmeasured control costs at zero in user cases unless modeling a named sensitivity scenario. For Nanotron distinguish optimizer-window rank 0 allocation, nominal peak and conservative admission. Consult reports/analysis.md for the historical and external evaluation limits. Check memory risk even if a candidate is admitted. The 14113494 example is a real missed OOM. Keep observed labels out of predictors. The bundled external results are frozen evaluations. Repeating the same set is a replay.
