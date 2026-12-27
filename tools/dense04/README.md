# Independent dense GPT check on Blackwell

This supplemental evaluation followed the v0.4 engine freeze. It was not preregistered. MIT ORCD supplied independent experiments on two previously evaluated GPU families. Results remain separate from the primary holdout. No parameters were fitted to these logs.

Run `python tools/dense04/score.py` from the repository root with the normal project dependencies. It reads pinned GitHub text logs over HTTPS, executes no external code and writes [the report](../../reports/dense04.md). Raw logs stay in memory.

## Sources and eligibility

[MIT ORCD comparison, §7 and §8](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/COMPARISON-b200-vs-b300.md) at revision `ca385d2ec5d4468464bcfeb201b62a1dd770fa1e`.

- §7 uses [B200 logs](https://github.com/mit-orcd/orcd-benchmarks/tree/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b200-nodes/output-megatron) and [B300 logs](https://github.com/mit-orcd/orcd-benchmarks/tree/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/output-megatron). See the [B200 launcher](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b200-nodes/run-1node-b200.sh) and [B300 launcher](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/run-1node-b300.sh).
- §8 contains a [5B and 13B sweep](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/job-megatron-max-sweep.sh) and [training arguments](https://github.com/mit-orcd/orcd-benchmarks/blob/ca385d2ec5d4468464bcfeb201b62a1dd770fa1e/b300-nodes/run-1node-max-tuned.sh). This revision lacks the referenced `output-max-sweep/` logs. The summary gives model TFLOP/s, rank-0 memory and OOM labels. Those cells are excluded because step times, completion and reported OOM causes cannot be verified individually.

The script inventories every single-node reference job, retains repeats, checks the logged arguments and requires completed training with nine consecutive ten-step windows after the first ten iterations. It rejects failed jobs and skipped or nonfinite steps. Job 24550236 reported a filesystem space error and worker failure. Its timings are excluded. Some successful jobs have temporary-file cleanup warnings after training.

## Interpretation

The 27 successful jobs cover 16 hardware and DP combinations for one 6,860,587,008-parameter dense GPT. Each uses BF16, mock data, 36 layers, width 4096, 32 attention heads, GELU FFN width 14336, learned positions, tied embeddings, and padded vocabulary 50432 as logged. TP, PP, CP and EP are 1. The optimizer is replicated, gradient reduction uses FP32 and communication overlap is off. Each GPU processes 32 microbatches of four sequences of length 2048 per step.

Cluster tokens/s equals global batch times sequence length divided by mean elapsed seconds per step over iterations 11–100. Signed error equals predicted throughput divided by observed throughput minus one. Aggregate metrics give each valid job equal weight. These repeated weak-scaling runs do not provide 27 independent model tests.

The public replay API uses hardware defaults with `use_curves=false`, mixed-precision Adam storage, fused QKV and activation, eager cross-entropy and gradient norm clipping. Flash attention approximates the automatic backend. The exact kernel choices, clocks, contention and host stalls are unmeasured. Single-device timers use the last nine rank-0 reports for each phase. Timers can nest and must not be summed. A forward-backward timer longer than the entire predicted step localizes part of the error to this phase, which also includes host work. These logs cannot separate GPU kernel efficiency from dispatch gaps within that phase.
