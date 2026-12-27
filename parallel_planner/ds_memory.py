"""Tensor lifetimes for the Megatron-DeepSpeed GPTModelPipe BF16 path.

This profile describes an implementation, not a model family. All sizes are
computed from geometry, pipeline order and allocation semantics in docs/ds_memory.md.
"""

_REDUCE_ELEMENTS = 500_000_000  # engine.MEMORY_OPT_ALLREDUCE_SIZE, not a byte limit


def ds_lengths(c, s):
    """Fill each DeepSpeed type partition up to its integer bottleneck.

    Empty transformer stages are invalid for this version of GPTModelPipe.
    Callers can provide explicit alternative contiguous cuts in s['lengths'].
    """
    n, pp = len(c["model"]["layers"]), s["pp"]
    if not 1 <= pp <= n:
        raise ValueError("GPTModelPipe needs at least one transformer per stage")
    method = c["training"].get("pp_partition_method", "type:transformer|embedding")
    if method not in ("type:transformer", "type:transformer|embedding"):
        raise ValueError("Expected type:transformer or type:transformer|embedding")
    endpoint = int(method == "type:transformer|embedding")
    width = (n + 2 * endpoint + pp - 1) // pp
    lengths = [width] * (pp - 1) + [n + 2 * endpoint - width * (pp - 1)]
    lengths[0] -= endpoint
    lengths[-1] -= endpoint
    if min(lengths) < 1:
        raise ValueError("DeepSpeed type partition leaves an empty transformer stage, supply lengths")
    return lengths


def _validate(c, s):
    m, t = c["model"], c["training"]
    if (
        s["zero"] != 1
        or s.get("offload")
        or s.get("recompute", "full") not in ("full", "none")
        or s.get("schedule", "1f1b") != "1f1b"
        or s.get("vp", 1) != 1
        or s.get("cp", 1) != 1
        or s.get("ep", 1) != 1
        or s.get("sp", False)
        or t.get("precision", "bf16") != "bf16"
        or t.get("grad_bytes", 4) != 4
        or t.get("attention_kernel", "materialized") != "materialized"
        or t.get("optimizer", "adamw") not in ("adam", "adamw")
        or t.get("position_embedding_type", "alibi") not in ("alibi", "none")
        or t.get("checkpoint_num_layers", 1) != 1
        or t.get("partition_activations")
        or t.get("packed")
        or c.get("cross_layer_dependencies")
        or m.get("explicit_graph")
        or m.get("mtp")
        or not m.get("include_embeddings", True)
        or not m.get("include_head", True)
    ):
        raise ValueError(
            "Megatron-DeepSpeed requires BF16, FP32 grads, sharded Adam, materialized MHA, 1F1B without SP and full or no recompute"
        )
    for key in ("attention_dropout", "hidden_dropout"):
        value = t.get(key, 0.1)
        if type(value) not in (int, float) or not 0 <= value < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if type(t.get("embed_layernorm", True)) is not bool:
        raise ValueError("embed_layernorm must be boolean")
    limit = t.get("ds_allgather_bucket_elements", _REDUCE_ELEMENTS)
    if type(limit) is not int or limit < 1:
        raise ValueError("ds_allgather_bucket_elements must be a positive integer")
    if t.get("ds_communication_dtype", "bf16") not in ("bf16", "fp32"):
        raise ValueError("ds_communication_dtype must be bf16 or fp32")
    h, a, tp = m["hidden"], m["heads"], s["tp"]
    if (
        h % a
        or a % tp
        or m["ffn"] % tp
        or m["vocab"] % tp
        or m.get("kv_heads", a) != a
        or any(
            l.get("type", "dense") != "dense"
            or l.get("attention", m.get("attention", "mha")) != "mha"
            or l.get("ffn_kind", m.get("ffn_kind", "gelu")) != "gelu"
            or any(l.get(k, m[k]) != m[k] for k in ("hidden", "heads", "ffn"))
            or l.get("kv_heads", a) != a
            or l.get("window")
            or l.get("index_k")
            or l.get("head_dim", h // a) != h // a
            or l.get("value_dim", h // a) != h // a
            for l in m["layers"]
        )
    ):
        raise ValueError(
            "Expected homogeneous dense GELU MHA with evenly sharded heads, FFN and vocabulary"
        )


def _optimizer_layout(groups, dp, gather_limit, reduce_fp32):
    """Compute exact group padding, whole-tensor reduction and aligned all-gather chunks."""
    align = 2 * dp
    padded = [(n + align - 1) // align * align for n in groups]
    reductions = []
    flatten = cast = gather = gather_calls = used = count = 0
    for index, size in enumerate(padded):
        used += size
        count += 1
        # allreduce_no_retain flushes AFTER append. flatten_dense_tensors
        # aliases a single contiguous tensor, but concatenates multiple inputs.
        if used > _REDUCE_ELEMENTS or index + 1 == len(padded):
            extra = 4 * used if count > 1 else 0
            reductions.append(
                dict(
                    elements=used,
                    flat_bytes=extra,
                    cast_bytes=0 if reduce_fp32 else 2 * used,
                )
            )
            flatten = max(flatten, extra)
            cast = max(cast, reductions[-1]["cast_bytes"])
            count = used = 0

        calls = max(1, size // gather_limit)
        regular = (size // calls // align) * align
        # Last shard also takes the remainder from rounding the other ones.
        gather = max(gather, size - (calls - 1) * regular)
        gather_calls += calls
    return dict(
        groups=groups,
        aligned_groups=padded,
        reduce_buckets=reductions,
        largest_flat_bytes=flatten,
        largest_reduce_cast_bytes=cast,
        reduce_workspace_bytes=max(b["flat_bytes"] + b["cast_bytes"] for b in reductions),
        allgather_calls=gather_calls,
        allgather_workspace_bytes=2 * gather,
    )


def _init_peak(groups, padded, dp):
    """When a group is flattened, its storage briefly overlaps the original weights."""
    live = peak = 2 * sum(groups)
    for n, size in zip(groups, padded):
        peak = max(peak, live + 2 * size + 2 * (size - n))
        live += 2 * (size - n)
        peak = max(peak, live + 6 * (size // dp))
        live += 4 * size + 4 * (size // dp)
    return max(peak, live + 8 * (sum(padded) // dp))


def _activations(t, rows, hidden, part, width, scores):
    """Storage shared by checkpointed and regular forward passes, in bytes."""
    attn_mask = bool(t.get("attention_dropout", 0.1))
    residual_mask = bool(t.get("hidden_dropout", 0.1))
    full = dict(
        norm_inputs_and_outputs=4 * hidden,
        norm_stats=16 * rows,
        packed_qkv=3 * part,
        attention_context=part,
        softmax=2 * scores,
        attention_dropout=3 * scores if attn_mask else 0,
        gelu=2 * width,
        residual_dropout=hidden if residual_mask else 0,
    )
    # A checkpoint saves only its input. At the dropout call in forward, QKV,
    # norm output, scores, probabilities, mask and dropped probabilities overlap.
    attention = hidden + 3 * part + (7 if attn_mask else 4) * scores
    projection = 2 * hidden + 5 * part + 4 * scores
    mlp = 3 * hidden + 2 * width
    return full, max(attention, projection, mlp)


def ds_memory(c, s):
    """Return per-stage allocated tensor peaks and alternative lifetime scenarios.

    The planner's zero=1 denotes the effective state layout. The historical
    BF16_Optimizer selected this layout even with zero_config.stage=0.
    """
    _validate(c, s)
    m, t = c["model"], c["training"]
    lengths = list(s.get("lengths") or ds_lengths(c, s))
    pp, tp, dp, batches = (s[k] for k in ("pp", "tp", "dp", "microbatches"))
    if (
        len(lengths) != pp
        or any(type(n) is not int or n <= 0 for n in lengths)
        or sum(lengths) != len(m["layers"])
    ):
        raise ValueError("GPTModelPipe requires positive decoder counts covering the model")
    h, a, f, v = (m[k] for k in ("hidden", "heads", "ffn", "vocab"))
    seq, rows = t["seq"], s["mbs"] * t["seq"]
    hidden, part = 2 * rows * h, 2 * rows * h // tp
    width, scores = 2 * rows * f // tp, rows * seq * a // tp
    reserve = int(c.get("hardware", {}).get("reserve_gb", 0) * 10**9)
    checkpoint = s.get("recompute", "full") == "full"
    embedding_norm = t.get("embed_layernorm", True)
    tape, scratch = _activations(t, rows, hidden, part, width, scores)
    full = sum(tape.values())
    saved = hidden if checkpoint else full
    matrices = (3 * h * h // tp, h * h // tp, h * f // tp, h * f // tp)
    vectors = 6 * h + (3 * h + f) // tp  # two norms and four linear biases
    block = sum(matrices) + vectors
    vocab = h * v // tp
    stages = []
    for rank, n in enumerate(lengths):
        first, last = rank == 0, rank + 1 == pp
        inflight = min(batches, pp - rank)
        slots = min(batches, max(2, pp - rank + 1))
        # The module registry traverses tied_modules first, including at the
        # output rank. A shared vocabulary appears once when PP=1.
        tied = m.get("tied", True)
        endpoint = [vocab] if first or (last and tied) else []
        weights = endpoint + list(matrices) * n + ([vocab] if last and not tied else [])
        midpoint = len(weights) // 2
        emb_norm = 2 * h if first and embedding_norm else 0
        final_norm = 2 * h if last else 0
        groups = [
            sum(weights[:midpoint]),
            sum(weights[midpoint:]),
            n * vectors + emb_norm + final_norm,
        ]
        layout = _optimizer_layout(
            groups,
            dp,
            t.get("ds_allgather_bucket_elements", _REDUCE_ELEMENTS),
            t.get("ds_communication_dtype", "bf16") == "fp32",
        )
        params = sum(groups)
        padded = sum(layout["aligned_groups"])
        owned = padded // dp
        alibi = 2 * rows * a // tp * n if t.get("position_embedding_type", "alibi") == "alibi" else 0
        static = dict(
            bf16_params=2 * padded,
            fp32_grad=4 * padded,
            master=4 * owned,
            adam_moments=8 * owned,
            alibi=alibi,
            attention_mask=seq * seq,
        )
        # Static activation/gradient receive buffers and first/last dataloader
        # slots survive backward. Last-stage logits also survive in outputs[].
        resident = dict(
            **static,
            pp_receive=part * (int(not first) + int(not last)),
            inputs=slots * (16 * rows + seq * seq) if first else 0,
            labels=slots * 12 * rows if last else 0,
        )
        state = sum(resident.values())
        emb_tape = 0
        if first:
            emb_tape = (8 + int(tp > 1)) * rows
            if embedding_norm:
                emb_tape += hidden + 8 * rows
            if t.get("hidden_dropout", 0.1):
                emb_tape += hidden // 2
        # TP>1 reconstructs the full input in place in the pipeline slot, so
        # checkpoint 0 aliases the slot. TP=1 forwards a separate clone.
        original = hidden if not first and tp == 1 else 0
        send = part if not last else 0
        micro = n * saved + emb_tape + original + send
        live = inflight * micro
        older = (inflight - 1) * micro
        # Loss reuses the FP32 logits in place. During projection the old
        # output slot has not yet been replaced by the newly converted logits.
        logit_elements = rows * v // tp if last else 0
        logits = 4 * logit_elements
        # Output slots still point to autograd graphs after send_grad releases
        # its input slot. AccumulateGrad holds the leaf and its gradient. Only
        # the older slots add a separate pair while backward is in progress.
        input_pair = 2 * hidden if last and not first else 0
        old_logits = min(slots, batches - 1) * (logits + input_pair)
        cached = slots * logits + (slots - 1) * input_pair
        grads = 2 * params
        previous_grads = grads if batches > inflight else 0
        # Before the next backward, clear_lp_grads has NOT run yet.
        prefix = state + previous_grads + old_logits
        if checkpoint:
            fwd = prefix + live - send + scratch
        else:
            # The last attention call has not yet saved its MLP tape.
            fwd = prefix + live - send + max(scratch - (full - hidden), 2 * hidden)
        if first:
            fwd += 16 * rows + seq * seq  # cloned batch in _exec_forward_pass
        terminal = 2 * hidden + 8 * rows if last else 0
        head = prefix + live + terminal + 6 * logit_elements
        # At loss = log(sum_exp) - predicted, one bool target mask, two
        # int64 indices and five FP32 rows (max, predicted, sum, log, loss).
        ce_temporary = (1 + 2 * 8 + 5 * 4) * rows if last else 0
        loss = state + previous_grads + live + cached + terminal + ce_temporary
        # While reconstructing output and gradient, full() transiently keeps
        # the flat buffer and its clone. Earlier BF16 gradients are still live.
        restore = (3 * hidden if tp > 1 else 0) if not last else 0
        pre_backward = state + live + cached + previous_grads + restore
        # At .to(float) the low precision gradients all coexist with the
        # largest single converted parameter. Saved tensors from this backward
        # are gone. Full input, its gradient, restored output and incoming grad
        # remain until update_hp_grads() returns and the send completes.
        buffer_io = 2 * hidden * int(not first)
        if not last:
            buffer_io += send + (2 * hidden if tp > 1 else 0)
        cast = 4 * max(weights)
        accumulation = state + older + cached + grads + cast + buffer_io

        # Reverse-frontier storage is affine in the number of finished
        # transformer blocks. Evaluate its two endpoints. A checkpointed
        # block reconstructs one regular tape including the saved input.
        head_grad = 2 * (vocab + final_norm) if last else 0
        reverse = 0
        for done in (0, n - 1):
            pending = (n - done - 1) * saved + full
            reverse = max(
                reverse,
                state
                + older
                + cached
                + emb_tape
                + pending
                + original
                + send
                + head_grad
                + 2 * done * block
                + 2 * hidden
                + max(width, 2 * scores, 2 * max(matrices)),
            )
        # Global gradient reduction and optimizer both precede engine.zero_grad().
        drained = state + grads + cached + input_pair
        phases = dict(
            # Before building the model, tril creates a second FP32 tensor.
            startup=max(
                2 * 4 * seq * seq,
                _init_peak(groups, layout["aligned_groups"], dp) + alibi + seq * seq,
            ),
            forward=fwd,
            logits=head,
            loss=loss,
            restore=pre_backward,
            decoder_backward=reverse,
            accumulated_grad=accumulation,
            gradient_reduction=drained + layout["reduce_workspace_bytes"],
            optimizer=drained + layout["allgather_workspace_bytes"],
        )
        peak = max(phases.values())
        optimistic = max(
            state + live + logits,
            state + older + grads + cast + logits,
            state + grads + layout["reduce_workspace_bytes"] + logits,
        )
        # Alternative lifetimes without assuming that all stages share a clock
        # or that DP reduction runs while forward activations are still live.
        conservative = max(
            peak,
            state + live + cached + grads + cast + buffer_io,
            state + live + cached + grads + max(full + scratch, terminal + 6 * logit_elements),
        )
        stages.append(
            dict(
                stage=rank,
                layers=n,
                inflight=inflight,
                slots=slots,
                params=params,
                padded_params=padded,
                owned_params=owned,
                resident=resident,
                state_bytes=state,
                live_tape_bytes=live,
                saved_per_microbatch=micro,
                embedding_tape_bytes=emb_tape,
                bf16_grad_bytes=grads,
                fp32_cast_bytes=cast,
                output_slots_bytes=slots * logits,
                ce_temporary_bytes=ce_temporary,
                retained_input_bytes=slots * input_pair,
                backward_io_bytes=buffer_io,
                optimizer_layout=layout,
                phases=phases,
                binding=max(phases, key=phases.get),
                peak_allocated_bytes=peak,
                peak_bytes=peak + reserve,
                optimistic_bytes=optimistic + reserve,
                conservative_bytes=conservative + reserve,
            )
        )
    peaks = [r["peak_bytes"] for r in stages]
    return dict(
        lengths=lengths,
        stages=stages,
        stage_peaks=peaks,
        peak_bytes=max(peaks),
        startup_bytes=max(r["phases"]["startup"] for r in stages),
        reserve_bytes=reserve,
        reported_alloc_bytes=max(peaks) - reserve,
        optimistic_bytes=max(r["optimistic_bytes"] for r in stages),
        conservative_bytes=max(r["conservative_bytes"] for r in stages),
        activation_per_layer=dict(checkpoint_input=hidden) if checkpoint else tape,
        activation_bytes=saved,
        materialized_activation_per_layer=tape,
    )
