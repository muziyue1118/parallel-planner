# 结构提取约定

对一份论文记录原表、版本、可比指标、缺失值。先用一组条件进行模拟，不能通过实测吞吐反推效率再拿该组验证。下列 YAML 是最小双来源示例。层从 0 编号，0 和 1 不读取历史。

```yaml
name: 双来源 Indexer
training: {seq: 4096, global_batch: 64, precision: bf16}
hardware: {gpu: H200, gpus: 16, per_node: 8, nic_gbps: 50, nics: 8}
model: {hidden: 4096, layers: 12, heads: 32, kv_heads: 8, ffn: 11008, vocab: 65536}
strategy: {tp: 2, pp: 4, cp: 1, mbs: 1, schedule: 1f1b}
cross_layer_dependencies:
  - start: 2
    offsets: [-2, -1]
    kind: probability
    aggregation: {type: weighted_sum, weights: [0.5, 0.5]}
    selection: {type: topk, k: 512}
    grad: false
search:
  grid:
    tp: [1, 2, 4]
    pp: [1, 2, 4]
    mbs: [1, 2]
    cross: [direct, local, recompute, stream]
```

- Use `model: ./model.json` to load a converted model relative to the scenario. To model MoE add experts, topk, moe_ffn, moe_start and shared_experts. Add index_k on consuming layers only for actual sparse attention. The selection node alone has no effect on the base attention math.
- score = pre-softmax, probability = normalized attention, indices = integer Top-K. Never replace TopK(sum(scores)) with a union of per-layer Top-K. Track each producer, consumers, gradient flag and sharing. A discrete selection may still have a separate distillation loss requiring a custom operation.
- Hardware rates are decimal GB/s per direction for NIC/NVLink, TB/s for HBM, TFLOP/s for dense compute. Record explicit precision, sequence length, global samples, effective fraction, rank layout and routing skew. Avoid interpreting a bidirectional per-node rate as a single GPU's transmit rate.
- Use explicit `search.grid` for a short reproducible audit. A grid replaces search defaults. Set `pipeline: [[1f1b,1],[interleaved,2]]` for linked schedule/VP choices. The program never automatically runs training.
