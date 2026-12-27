"""Reference storage model of the BF16 Nanotron 1F1B Llama benchmark.

All inputs are model/configuration fields. No benchmark data, fitted coefficients,
or hardware-specific observed values are accessed here. Counts are bytes.
"""


def nano_lengths(c, s):
    """Decoder counts for the benchmark's contiguous greedy PP layout.

    Endpoints can contain no decoder at all. The load target uses the full
    MHA proxy even for GQA, following LlamaModel.get_block_compute_costs.
    """
    model, pp = c["model"], s["pp"]
    left = len(model["layers"])
    if pp < 1 or pp > left + 4:
        raise ValueError("Nanotron PP needs 1..layers+4 ranks")
    if pp > left + 1:
        # Standalone embedding, then the stack and one or more output modules.
        return [0] + [1] * left + [0] * (pp - left - 1)
    h, f = model["hidden"], model["ffn"]
    block = 4 * h * h + 3 * h * f
    head = model["vocab"] * h if model.get("include_head", True) else 0
    target = (left * block + head + pp * block - 1) // (pp * block)
    result = []
    for rank in range(pp - 1):
        # Reserve one decoder per remaining nonterminal stage. The terminal
        # stage can run only the normalizer, vocabulary projection and loss.
        n = min(target, left - (pp - rank - 2))
        result.append(n)
        left -= n
    return result + [left]


def _validate(c, s):
    m, t = c["model"], c["training"]
    if (
        s["zero"] not in (0, 1)
        or s.get("offload")
        or s.get("recompute", "none") != "none"
        or s.get("schedule", "1f1b") != "1f1b"
        or s.get("vp", 1) != 1
        or s.get("cp", 1) != 1
        or s.get("ep", 1) != 1
        or not s.get("sp", True)
        or t.get("precision", "bf16") != "bf16"
        or t.get("packed")
        or c.get("cross_layer_dependencies")
        or m.get("mtp")
        or not m.get("include_embeddings", True)
        or not m.get("include_head", True)
    ):
        raise ValueError("Nanotron memory requires BF16 SP 1F1B, ZeRO-0/1 and no recomputation")
    if any(
        l.get("type", "dense") != "dense"
        or l.get("attention", "mha") not in ("mha", "gqa")
        or any(l.get(k, m[k]) != m[k] for k in ("hidden", "heads", "kv_heads", "ffn"))
        or l.get("window")
        or l.get("index_k")
        or l.get("ffn_kind", "swiglu") != "swiglu"
        or l.get("head_dim", m["hidden"] // m["heads"]) != m["hidden"] // m["heads"]
        or l.get("value_dim", m["hidden"] // m["heads"]) != m["hidden"] // m["heads"]
        for l in m["layers"]
    ):
        raise ValueError("Expected homogeneous dense Nanotron MHA or GQA")
    if (
        m["heads"] % s["tp"]
        or m["kv_heads"] % s["tp"]
        or m["vocab"] % s["tp"]
        or m["ffn"] % s["tp"]
        or m["hidden"] % m["heads"]
    ):
        raise ValueError("Nanotron requires evenly sharded heads, KV, vocabulary and FFN")


def _phase_peaks(
    n,
    inflight,
    state,
    act,
    hidden,
    width,
    full_hidden,
    per_block,
    params,
    output_weight,
    final_norm,
    logits,
    update,
    seq_rows,
):
    """Walk the reverse frontier, freeing tape before the next layer's dW.

    The peak over the decoder frontier is affine in the number already
    differentiated. Checking its two endpoints therefore suffices.
    """
    tape = n * inflight * act
    final_tape = 2 * hidden + 4 * seq_rows if final_norm else 0
    # A full row-parallel local GEMM result coexists with its reduce-scattered shard.
    fwd = state + tape + (full_hidden + hidden if n else 0)
    # Float logits and a distinct max-subtracted output. The exponential and
    # softmax backward subsequently reuse the latter's storage in-place.
    ce = state + tape + final_tape + 8 * logits
    head = state + tape + final_tape + 2 * logits + 2 * output_weight
    if output_weight:
        head += full_hidden + hidden
    wgrad = 2 * (output_weight + final_norm)
    reverse = state + tape + wgrad
    for done in {0, n - 1} if n else ():
        # At the down projection, dMLP, the residual and the output
        # gradient coexist before activation ownership is released.
        before = state + tape - done * act + wgrad + 2 * done * per_block
        reverse = max(reverse, before + 2 * hidden + width)
    final_grads = state + (inflight - 1) * n * act + 2 * params
    return dict(
        forward=fwd,
        loss=ce,
        head_backward=head,
        decoder_backward=reverse,
        accumulated_grad=final_grads,
        optimizer=state + update,
    )


def nano_memory(c, s):
    """Predict modeled HBM peaks and, separately, rank zero's reset-window metric.

    Returned optimistic/conservative values are alternative lifetime scenarios
    for modeled tensors only. Neither bounds CUDA allocator or process memory.
    Explicit validated lengths take precedence over the benchmark's defaults.
    """
    _validate(c, s)
    m, t, hw = c["model"], c["training"], c["hardware"]
    pp, tp, dp, zero = s["pp"], s["tp"], s["dp"], s["zero"]
    lengths = list(s.get("lengths") or nano_lengths(c, s))
    if (
        len(lengths) != pp
        or any(type(n) is not int or n < 0 for n in lengths)
        or sum(lengths) != len(m["layers"])
    ):
        raise ValueError("Nanotron decoder counts must cover the model")
    h, a, kv, f, v = (m[k] for k in ("hidden", "heads", "kv_heads", "ffn", "vocab"))
    batch, seq = s["mbs"], t["seq"]
    rows, d = batch * seq, h // a
    reserve = int(hw.get("reserve_gb", 0) * 10**9)
    # The reference benchmark used Hopper + CUDA 12.1. PyTorch's pre-12.2
    # allocator reserves 32 MiB per SM90 handle/stream. Model one forward
    # and one autograd worker. Set the total to zero for a different runtime.
    hopper = hw.get("gpu") in {"H100", "H200", "H800"}
    workspace = hw.get("nanotron_cublas_workspace_bytes", 2 * 32 * 2**20 if hopper else 0)
    if type(workspace) is not int or workspace < 0:
        raise ValueError("nanotron_cublas_workspace_bytes must be a nonnegative integer")
    width, hidden, full = 2 * rows * f // tp, 2 * rows * h // tp, 2 * rows * h
    key = 2 * rows * d * kv // tp
    # Two sharded RMSNorm inputs and both subsequent column projections.
    # In the MHA implementation the unbound Q view keeps the packed QKV
    # allocation alive even after K,V were copied to a separate rotary buffer.
    tape = dict(
        norm_inputs_and_outputs=4 * hidden,
        query_and_kv=hidden + 2 * key,
        mha_view_retention=2 * key if kv == a else 0,
        attention_out=hidden,
        swiglu=4 * width,
        rms_statistics=8 * rows // tp,
        attention_lse=4 * rows * a // tp,
        cu_seqlens=8 * (batch + 1),
    )
    act = sum(tape.values())
    vocab = h * v // tp
    # RMSNorm weights are replicated across TP. The other projections shard.
    block = (h, h, h * (h + 2 * d * kv) // tp, h * h // tp, 2 * h * f // tp, h * f // tp)
    per_block = sum(block)
    nr_tail = max(1, pp - len(m["layers"]) - 1)
    norm_rank = pp - nr_tail
    head_rank = min(pp - 1, norm_rank + 1)
    stages = []
    for rank, n in enumerate(lengths):
        inflight = min(s["microbatches"], pp - rank)
        # Distinct across stages even if tied, shared within a single process.
        emb = vocab if rank == 0 else 0
        head = vocab if rank == head_rank and not (rank == 0 and m["tied"]) else 0
        norm = h if rank == norm_rank else 0
        params = n * per_block + emb + head + norm
        parts = dp if zero else 1
        # Nanotron partitions each tensor separately, largest shard on DP 0.
        owned = n * sum((p + parts - 1) // parts for p in block)
        owned += sum((p + parts - 1) // parts for p in (emb, head, norm))
        ddp = 2 * params if dp > 1 and not zero else 0
        ag = (2 if n else int(rank == head_rank)) * full if tp > 1 else 0
        # FlashRotary caches one cosine and sine pair of half-head width.
        rope = 2 * n * seq * d
        resident = dict(
            bf16_params=2 * params,
            fp32_grad=4 * params,
            master=4 * owned,
            adam_moments=8 * owned,
            ddp_bucket=ddp,
            tp_buffers=ag,
            rotary=rope,
            cublas=workspace if n or rank == head_rank else 0,
        )
        state = sum(resident.values())
        # BF16: one flat local input, flattened outputs, and ProcessGroupNCCL's
        # extra newLikeFlat output for the equal-size all-gather path.
        update = 2 * owned + 4 * params if zero and dp > 1 else 0
        logits = rows * v // tp if rank == pp - 1 else 0
        phases = _phase_peaks(
            n,
            inflight,
            state,
            act,
            hidden,
            width,
            full,
            per_block,
            params,
            vocab if rank == head_rank else 0,
            norm,
            logits,
            update,
            rows // tp,
        )
        high = max(phases.values())
        # Optimistic buffer recycling vs. simultaneous retention by outstanding
        # streams. Both scenarios keep mandatory tensors and distinct FP32 logits.
        tape_total = act * n * inflight
        light = max(
            state + tape_total + 8 * logits,
            state + (inflight - 1) * n * act + 2 * params,
            state + max(0, update - 2 * params),
        )
        heavy = max(
            high,
            state
            + tape_total
            + 2 * params
            + max(10 * logits + 2 * hidden + 4 * rows // tp, 2 * full + 2 * hidden + 2 * width if n else 0),
        )
        stages.append(
            dict(
                stage=rank,
                layers=n,
                inflight=inflight,
                params=params,
                owned_params=owned,
                resident=resident,
                state_bytes=state,
                live_tape_bytes=tape_total,
                phases=phases,
                binding=max(phases, key=phases.get),
                peak_allocated_bytes=high,
                peak_bytes=high + reserve,
                optimistic_bytes=light + reserve,
                conservative_bytes=heavy + reserve,
            )
        )
    peaks = [r["peak_bytes"] for r in stages]
    # The optional startup throughput probe runs before the model exists.
    # It uses four full FP32 buffers, one transient clone and two local
    # as well as two global rank-sized shards. Not part of step memory.
    gpus = hw.get("gpus", tp * pp * dp)
    local = min(hw.get("per_node", gpus), gpus)
    probe = 5 * 2**30 + 8 * (2**28 // gpus + 2**28 // local)
    return dict(
        stage_peaks=peaks,
        peak_bytes=max(peaks),
        stages=stages,
        lengths=lengths,
        bandwidth_probe_bytes=probe,
        reserve_bytes=reserve,
        reported_alloc_bytes=stages[0]["phases"]["optimizer"],
        optimistic_bytes=max(r["optimistic_bytes"] for r in stages),
        conservative_bytes=max(r["conservative_bytes"] for r in stages),
        activation_per_layer=tape,
        activation_bytes=act,
    )
