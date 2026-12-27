"""Dense, data-parallel training memory from explicit storage and tensor lifetimes.

This model complements the generic event simulation. It has no knowledge of model
or device names, training reports, allocator high-watermarks, or measured timings.
"""

from math import ceil


def _check(test, reason):
    if not test:
        raise ValueError("training.storage: " + reason)


def configure(t, hw):
    """Normalize an opt-in recipe. Leave legacy scenarios unchanged."""
    if "storage" not in t:
        return
    o = t["storage"]
    _check(isinstance(o, dict), "expected a mapping")
    _check(
        t["framework"] == "generic" and t["precision"] in ("bf16", "fp16"),
        "requires generic framework and 16-bit compute",
    )
    layout = o.setdefault("layout", "mixed")
    ac = layout == "autocast"
    if layout in ("autocast", "native"):
        t.update(grad_bytes=4 if ac else 2, master_bytes=0, moment_bytes=4 if ac else 2)
    _check(not t.get("foreach_workspace"), "select storage.update=foreach instead of foreach_workspace")
    modes = dict(
        layout=("mixed", "autocast", "native"),
        policy=("nominal", "conservative"),
        update=("fused", "foreach", "single"),
        activation=("eager", "fused"),
        ce=("eager", "chunked", "fused"),
    )
    modes["norm"] = ("rmsnorm", "layernorm")
    flags = dict(
        qkv_bias=False,
        linear_bias=False,
        expand_kv=False,
        cold=False,
        ddp_bucket_copy=False,
        fused_qkv=False,
        fused_gate_up=False,
        residual_fp32=ac,
        retain_logits=True,
    )
    quantities = dict(
        prefetch_elements=0,
        reduce_bucket_elements=0,
        overlap_buckets=1,
        ce_chunk_rows=0,
        ce_bytes=4,
        optimizer_group_elements=0,
        bucket_bytes=2,
        subgroup_elements=0,
        position_embeddings=0,
    )
    unknown = set(o) - set(modes) - set(flags) - set(quantities)
    _check(not unknown, "unknown field(s) " + ", ".join(sorted(map(str, unknown))))
    for name, choices in modes.items():
        _check(o.setdefault(name, choices[0]) in choices, "unsupported " + name)
    for name, default in flags.items():
        _check(type(o.setdefault(name, default)) is bool, name + " must be boolean")
    for name, default in quantities.items():
        value = o.setdefault(name, default)
        _check(type(value) is int and value >= 0, name + " must be a nonnegative integer")
    _check(o["ce_bytes"] in (2, 4), "ce_bytes must be 2 or 4")
    _check(o["bucket_bytes"] in (2, 4, 6), "bucket_bytes must be 2, 4 or 6")
    _check(o["overlap_buckets"] >= 1, "overlap_buckets must be positive")
    _check(
        (o["ce"] == "chunked") == (o["ce_chunk_rows"] > 0),
        "ce_chunk_rows must be positive only for chunked CE",
    )


def validate(c, s):
    t, m = c["training"], c["model"]
    if "storage" not in t:
        return
    o = t["storage"]
    _check(
        all(s[k] == 1 for k in ("tp", "pp", "cp", "ep", "etp", "vp"))
        and not s["offload"]
        and s["schedule"] in ("1f1b", "gpipe")
        and s["recompute"] in ("none", "full")
        and not t.get("packed")
        and not c.get("cross_layer_dependencies")
        and not m["mtp"]
        and s.get("dense_shard_size", s["dp"]) == s["dp"],
        "only DP, no packing, offload, MTP or side edges, none/full checkpointing",
    )
    _check(
        all(
            l["type"] == "dense"
            and l["attention"] in ("mha", "gqa")
            and l["hidden"] == m["hidden"]
            and not l["index_k"]
            for l in m["layers"]
        ),
        "requires regular dense MHA/GQA layers",
    )
    _check(
        not (o["prefetch_elements"] or o["subgroup_elements"]) or s["zero"] == 3,
        "prefetch and subgroup options require ZeRO-3",
    )
    _check(not o["ddp_bucket_copy"] or not s["zero"], "ddp_bucket_copy requires unsharded parameters")
    _check(
        not (o["ddp_bucket_copy"] and o["reduce_bucket_elements"]), "choose DDP or explicit reduce buffers"
    )
    _check(
        o["overlap_buckets"] == 1 or o["reduce_bucket_elements"] > 0,
        "overlap_buckets needs reduce_bucket_elements",
    )


def _decoder(l, o, n, t):
    """Return parameter tensors and retained storage of one non-checkpointed block."""
    h, a, d, v = l["hidden"], l["heads"], l["head_dim"], l["value_dim"]
    q, k, u = a * d, l["kv_heads"] * d, l["kv_heads"] * v
    w = l["ffn"]
    sw = l["ffn_kind"] == "swiglu"
    ac = o["layout"] == "autocast"
    mult = 2 if sw else 1
    projections = [q + k + u] if o["fused_qkv"] else [q, k, u]
    up = [w * mult] if o["fused_gate_up"] else [w] * mult
    matrices = [h * x for x in projections + up + [w, a * v]]
    layernorm = o["norm"] == "layernorm"
    tensors = matrices + [h] * (4 if layernorm else 2)
    if o["qkv_bias"] or o["linear_bias"]:
        tensors += projections
    if o["linear_bias"]:
        tensors += up + [h, h]
    # Q, K, V, O are saved by attention. Explicit KV expansion removes GQA savings.
    kv = a * (d + v) if o["expand_kv"] else k + u
    eager = o["activation"] == "eager"
    fp = o["residual_fp32"]
    residual_width = 4 if fp else 2
    norm = 2 * residual_width * n * h
    if eager and not layernorm:
        # pre-gain normalized operands at each of two norm boundaries
        norm += 2 * residual_width * n * h
    # Distinct casts only with a high-precision source and separate operators.
    casts = (len(projections) + len(up)) if eager and fp else 2
    tape = dict(
        norm=norm,
        norm_statistics=(16 if layernorm else 8) * n,
        linear_inputs=2 * n * h * casts,
        attention=2 * n * (q + kv + a * v),
        ffn=2 * n * w * ((4 if eager else 3) if sw else 2),
    )
    if t["attention_kernel"] == "materialized":
        tape["attention_scores"] = 5 * n * t["seq"] * a
    else:
        tape["logsumexp"] = 4 * n * a
    if ac:
        tape["matrix_casts"] = 2 * sum(matrices)
    return tensors, tape


def _maxgroup(parts, target):
    """Append a complete tensor, then test the subgroup threshold."""
    running = largest = 0
    for part in parts:
        running += part
        if running >= target:
            largest = max(largest, running)
            running = 0
    return max(largest, running)


def _coalesce(parts, limit, dp):
    """Live concatenation of a padded gradient bucket during reduce-scatter.

    A full bucket flushes *before* appending a tensor that would exceed its
    capacity. Single evenly divisible tensors reuse storage.
    """
    if not limit or dp <= 1:
        return 0
    running = padded = count = largest = 0
    for n in reversed(parts):
        if running and running + n > limit:
            if count > 1 or padded > running:
                largest = max(largest, padded)
            running = padded = count = 0
        running += n
        count += 1
        padded += ceil(n / dp) * dp
    return max(largest, padded if count > 1 or padded > running else 0)


def evaluate(c, s, generic_out):
    """Return one independent allocation estimate, plus a policy-dependent admission."""
    t, m, h = c["training"], c["model"], c["hardware"]
    if "storage" not in t:
        return None
    validate(c, s)
    o = t["storage"]
    ac = o["layout"] == "autocast"
    weight = 4 if ac else 2
    grad = t["grad_bytes"]
    master = t["master_bytes"]
    moment = t.get("moment_bytes", 4)
    dp, z = s["dp"], s["zero"]
    n = s["mbs"] * t["seq"]
    H, V = m["hidden"], m["vocab"]
    emb = V * H if m["include_embeddings"] else 0
    head = V * H if m["include_head"] else 0
    blocks = [_decoder(l, o, n, t) for l in m["layers"]]
    position = o["position_embeddings"] * H
    tensor_sizes = [p for p in (emb, position) if p] + [p for parts, _ in blocks for p in parts]
    final_norm = H * (1 + int(o["norm"] == "layernorm"))
    if head:
        tensor_sizes += [H] * (final_norm // H)
        if not (m["tied"] and emb):
            tensor_sizes.append(head)
    total = sum(tensor_sizes)
    shards = [ceil(p / dp) for p in tensor_sizes]
    shard = sum(shards)
    opt = shard if z else total
    weights = weight * (shard if z == 3 else total)
    grads = grad * (shard if z >= 2 else total)
    moments = 2 * moment * opt
    buckets = o["bucket_bytes"] * o["reduce_bucket_elements"] * o["overlap_buckets"]
    packing = o["bucket_bytes"] * _coalesce(tensor_sizes, o["reduce_bucket_elements"], dp) if z >= 2 else 0
    if o["ddp_bucket_copy"] and dp > 1:
        buckets += grad * total
    fixed = weights + master * opt + buckets
    base = fixed + (0 if o["cold"] else moments)
    # Gradients from a preceding microbatch stay live. With ZeRO a contiguous
    # gradient partition is allocated before the forward pass.
    has_grad = bool(z or s["microbatches"] > 1)
    state = base + grads * has_grad
    training_state = fixed + grads + moments
    checkpoint = s["recompute"] == "full"
    input_bytes = n * H * (4 if o["residual_fp32"] else 2)
    tapes = [sum(tape.values()) for _, tape in blocks]
    saved = [input_bytes if checkpoint else b for b in tapes]
    prefix = [0]
    for b in saved:
        prefix.append(prefix[-1] + b)
    all_tapes = prefix[-1]
    gather = z == 3 and dp > 1
    prefetch = min(o["prefetch_elements"], total) * weight if gather else 0
    gather_head = head * weight if gather else 0
    head_cast = 2 * head if ac else 0
    head_tape = 0 if not head else (input_bytes + 2 * n * H + 4 * n)
    rows = min(n, o["ce_chunk_rows"]) if o["ce"] == "chunked" else n
    y = rows * V if head else 0
    logits = 2 * y if o["retain_logits"] else 0
    # Eager loss forward holds cast logits with log_softmax. Backward holds
    # saved log probabilities, the NLL adjoint, and log_softmax's output gradient.
    ce_f = ce_b = 0
    if o["ce"] == "fused":
        ce_f = 4 * rows if head else 0
        ce_b = ce_f + 2 * y
    else:
        ce_f = (2 if o["ce_bytes"] == 4 else 1) * o["ce_bytes"] * y
        ce_b = 3 * o["ce_bytes"] * y
    head_live = all_tapes + head_cast + head_tape
    group = opt
    if o["subgroup_elements"]:
        group = _maxgroup(shards, o["subgroup_elements"])
    if o["optimizer_group_elements"]:
        group = min(group, o["optimizer_group_elements"])
    single = max(shards if z else tensor_sizes)
    update_work = {"fused": 0, "single": moment * min(group, single), "foreach": moment * group}[
        o["update"]
    ]
    # In ZeRO-3 with mixed-precision owner state, flatten and convert gradients
    # for one update subgroup. Only the converted subgroup survives into Adam.
    convert = master * group if z == 3 and master and master != grad else 0
    flatten = grad * group if convert else 0

    def windows(hold, extra_prefetch):
        # hold represents distinct persistent live storage, not an additive
        # penalty on the old generic peak.
        losses = state + head_live + logits
        phases = dict(
            embedding=state + (weight * emb if gather else 0) + extra_prefetch + input_bytes,
            loss=losses + ce_f + hold,
            loss_backward=losses + ce_b + hold,
            output_projection=losses + gather_head + extra_prefetch + 2 * y + 2 * head,
            gradient_conversion=training_state + convert + flatten,
            update=training_state + convert + update_work,
        )
        completed = head + (final_norm if head else 0)
        fs = []
        bs = []
        for j in reversed(range(len(blocks))):
            params = sum(blocks[j][0])
            gather_block = weight * params if gather else 0
            props = prefix[j] + tapes[j] + extra_prefetch + gather_block + input_bytes
            fs.append(state + props)
            livegrad = 0 if has_grad else grad * min(total, completed)
            # Before releasing the tape, materialize an output gradient and
            # the largest individual weight gradient of the block.
            bw = state + livegrad + props + 2 * max(blocks[j][0])
            bs.append(bw)
            completed += params
        phases["decoder_forward"] = max(fs)
        phases["decoder_backward"] = max(bs)
        phases["gradients_ready"] = base + grads + (weight * emb if gather else 0)
        if packing:
            # Reduction starts once this bucket is full, before the update.
            # The concurrent decoder workspace is a conservative variant.
            phases["reduce_scatter"] = base + grads + packing
        return phases

    phases = windows(0, prefetch)
    lean = max(windows(0, 0).values())
    held = max(windows(gather_head + prefetch, prefetch).values())
    if s["overlap"] and packing:
        held = max(held, phases["decoder_backward"] + packing, phases["output_projection"] + packing)
    peak = max(phases.values())
    reserve = round(h["reserve_gb"] * 1e9)
    capacity = round(h["hbm_gb"] * 1e9)
    admission = (held if o["policy"] == "conservative" else peak) + reserve
    summary = dict(
        layout=o["layout"],
        policy=o["policy"],
        parameters=total,
        sharded_parameters=shard,
        components=dict(
            weights=weights,
            master=master * opt,
            grads=grads,
            moments=moments,
            buckets=buckets,
            reduce_temporary=packing,
            all_tapes=all_tapes,
            head_cast=head_cast,
            head_tape=head_tape,
            logits=logits,
            ce_forward=ce_f,
            ce_backward=ce_b,
            head_gather=gather_head,
            prefetch=prefetch,
            optimizer_temporary=update_work,
            gradient_convert=convert,
        ),
        first_layer_tape=blocks[0][1],
        rows=n,
        loss_rows=rows,
        phases=phases,
        binding=max(phases, key=phases.get),
        resident_bytes=fixed + (0 if o["cold"] else moments),
        steady_state_bytes=training_state,
        peak_allocated_bytes=peak,
        reserve_bytes=reserve,
        optimistic_bytes=lean + reserve,
        conservative_bytes=held + reserve,
        generic_peak_bytes=generic_out["peak_bytes"],
        over_allocated_capacity=peak > capacity,
        reserve_only_rejection=peak <= capacity < peak + reserve,
        policy_only_rejection=peak + reserve <= capacity < admission,
    )
    return dict(
        peak_bytes=peak + reserve,
        stage_peaks=[peak + reserve],
        admission_bytes=admission,
        memory_risk=lean <= capacity < held + reserve,
        storage_windows=summary,
    )


def screen(c, s, generic_out):
    """Optional sensitivity comparison. Does not replace the configured strategy."""
    rows = []
    for layout in ("mixed", "native", "autocast"):
        t = dict(c["training"], storage=dict(layout=layout))
        try:
            configure(t, c["hardware"])
            result = evaluate(dict(c, training=t), s, generic_out)
        except ValueError:
            continue
        rows.append(
            dict(
                layout=layout,
                peak_bytes=result["peak_bytes"],
                admission_bytes=result["admission_bytes"],
                binding=result["storage_windows"]["binding"],
                feasible=result["admission_bytes"] <= c["hardware"]["hbm_gb"] * 1e9,
            )
        )
    return rows
