"""Operator-local service demands. Times in seconds, widths in elements."""

from math import ceil


def waves(m, n, k, sms, groups=1):
    """Tile & wave occupancy. Pick a tile by padded work and operand reuse."""
    scores = []
    for a, b in ((128, 128), (128, 64), (64, 128), (64, 64), (32, 64), (64, 32)):
        tiles = ceil(m / a) * ceil(n / b) * groups
        issued = ceil(tiles / sms) * sms * a * b * ceil(k / 16) * 16
        # Geometric mean of relative arithmetic intensity and packed work.
        reuse = (2 * a * b / (a + b) / 128) ** 0.5
        scores.append((groups * m * n * k / issued) * reuse)
    return max(scores)


def service(c, s, l, x, rows, att_time, skew, first, last, *, only_head=False, sdpa=None, routing=None):
    from .cost import _bw, efficiency, peak

    hw, model, t = c["hardware"], c["model"], c["training"]
    ideal = hw["mode"] == "ideal"
    tp, etp = s["tp"], s["etp"]
    bw = hw["hbm_tbps"] * 1e12 * _bw(hw)
    rate = peak(c)
    nano = t["framework"] == "nanotron"
    h = l["hidden"]
    sp = s["sp"]
    prec = 1 if t["precision"].startswith("fp8") else 2
    rt = t.get("runtime", {})
    graph = rt.get("execution") == "graphed"
    launch = 0 if ideal or graph else hw["launch_us"] * 1e-6
    enqueue = 0 if ideal or graph else rt.get("host_enqueue_us", 0) * 1e-6
    ops = []
    src = set()
    col = [0.0, 0.0, 0.0]
    row = [0.0, 0.0, 0.0]
    ft = [0.0, 0.0, 0.0]

    def add(name, times, kernels, bytes_total, kind=None):
        if kind:
            for j in range(3):
                kind[j] += times[j]
        phases = [max(x + y * launch, y * enqueue) for x, y in zip(times, kernels)]
        for j in range(3):
            ft[j] += phases[j]
        ops.append(
            dict(
                name=name,
                seconds=sum(phases),
                phase_seconds=phases,
                issue_excess_s=max(0, sum(phases) - sum(times) - launch * sum(kernels)),
                kernels=sum(kernels),
                hbm_bytes=bytes_total,
            )
        )

    def matrix(a, b, d, groups, expert, write):
        eta, source = efficiency(c, groups * a, b, d, expert=expert)
        if not ideal and source == "analytic":
            eta = (
                hw["efficiency"]
                * waves(a, b, d, hw["sms"], groups)
                * (0.86 if hw["mode"] == "robust" else 1)
            )
            source = "analytic tiles"
        src.add(source)
        size = groups * (prec * d * (a + b) + write * a * b)
        measured = hw.get("sustained_bf16_tflops" if prec == 2 else "sustained_fp8_tflops", 0) * 1e12
        cap = min(measured, rate * eta) if measured and not ideal else rate * eta
        return max(2 * groups * a * b * d / cap, size / bw), size

    def gemm(name, m, n, k, kind=None, groups=1):
        # C = X W^T, dX = dC W, dW = dC^T X. dW accumulates into FP32.
        times = []
        kernels = []
        traffic = 0
        for j, (a, b, d) in enumerate(((m, n, k), (m, k, n), (n, k, m))):
            sliced = nano and tp > 1 and ((kind is col and j == 0) or (kind is row and j == 1))
            if sliced:
                # Each rank executes its own slice then the nonempty ranges
                # on either side. Model a representative interior rank.
                rank = (tp - 1) // 2
                parts = [a * q / tp for q in (1, rank, tp - rank - 1) if q]
            else:
                parts = [a]
            kernels.append(len(parts))
            tm = 0
            for part in parts:
                dt, size = matrix(part, b, d, groups, m if groups > 1 else 0, 8 if j == 2 else 2)
                tm += dt
                traffic += size
            times.append(tm)
        add(name, times, kernels, traffic, kind)

    def point(name, f, b, nf, nb, extra=(0, 0)):
        add(name, [max(f / bw, extra[0]), max(b / bw, extra[1]), 0], [nf, nb, 0], f + b)

    hidden = rows * h / (tp if sp else 1)
    copies = 1 + (model["mtp"] if last else 0)
    if first and model["include_embeddings"] and not only_head:
        point("embedding", 4 * hidden, 10 * hidden, 2, 2)
    if not only_head:
        a, d, v = l["heads"], l["head_dim"], l["value_dim"]
        if l["attention"] == "mla":
            q, p, r = l["q_rank"], l["kv_rank"], l["rope_dim"]
            if q:
                gemm("q_down", rows, q / tp, h)
            gemm("q_up", rows, a * (d + r) / tp, q or h, col)
            gemm("kv_down", rows, (p + r) / tp, h)
            gemm("kv_up", rows, a * (d + v) / tp, p)
            d += r
        else:
            kv = max(1, l["kv_heads"] / tp) * (d + v)
            gemm("qkv", rows, a * d / tp + kv, h, col)
        gemm("out", rows, h, a * v / tp, row)
        # Flash backward forms QK again instead of reading the attention matrix.
        qkv = rows * (a * (d + v) / tp + x["kv_width"] / tp)
        attn_f = att_time / 3 / copies
        attn_b = attn_f * (2 + d / (d + v))
        if sdpa:
            attn_f, attn_b = (dt / copies for dt in sdpa)
        if t.get("attention_kernel") == "materialized":
            # Early GPT pretraining used dense square attention + masked softmax.
            scores = rows * t["seq"] * a / tp
            attn_f *= 2 * t["seq"] / (t["seq"] + 1)
            attn_b = 2 * attn_f
            point("attention", 2 * qkv + 8 * scores, 4 * qkv + 14 * scores, 4, 6, (attn_f, attn_b))
        else:
            point("attention", 2 * qkv, 6 * qkv, 1, 3, (attn_f, attn_b))
        gated = l["ffn_kind"] == "swiglu"
        mult = 2 if gated else 1
        if l["type"] == "moe":
            from .grouped import grouped

            opt = t["routing"]
            q = opt["chunks"]
            w = l["moe_ffn"] / etp
            gemm("router", rows / tp, l["experts"], h)
            for name, n, k in [("experts_in", mult * w, h), ("experts_out", h, w)]:
                phases = [
                    grouped(c, routing, n, k, j, 2 if opt["expert_precision"] == "bf16" else prec)
                    for j in range(3)
                ]
                add(name, [p["seconds"] for p in phases], [q] * 3, sum(p["hbm_bytes"] for p in phases))
                ops[-1]["grouped"] = phases
                src.add("per-expert " + phases[0]["source"])
            shared = l["moe_ffn"] * l["shared_experts"] / tp
            if shared:
                gemm("shared_in", rows, mult * shared, h, col)
                gemm("shared_out", rows, h, shared, row)
            padded = max(map(sum, routing["padded"]))
            ff = padded * w + rows * shared
            if prec == 1 and opt["expert_precision"] != "bf16":
                # F, dX, dW consume row- and columnwise forms. MX block
                # scaling requires both orientations quantized from BF16.
                weights = (mult + 1) * h * w * routing["group"]
                inputs = padded * (h + (0 if opt["fused_mlp"] else w))
                gradients = padded * (h + (0 if opt["fused_mlp"] else mult * w))
                convert = 2 + 2 * (1 + 1 / 32) if t["precision"] == "fp8_mx" else 3
                point(
                    "expert conversions",
                    convert * (inputs + weights),
                    convert * gradients,
                    q * (2 - int(opt["fused_mlp"])) + 2,
                    q * (2 - int(opt["fused_mlp"])),
                )
            # Local permutation, source-major -> expert-major sort and reverse,
            # unpermutation with top-k weighted sum, router probability gradients.
            source = routing["send_max"] * h
            token = routing["tokens"] * h
            dest = padded * h
            reorder = 8 * dest if (routing["group"] > 1 and s["ep"] > 1) or rt.get("local_permute") else 0
            plain = opt["dispatcher"] == "alltoall"
            permutation = 6 * source + 2 * token
            if not plain:
                # Direct pack/scatter uses the communication read/write once.
                permutation = 2 * source + 2 * token
                reorder = 0
            # Each routing score is read/written for gate, top-k and backward.
            scores = routing["tokens"] * l["experts"]
            indices = 8 * routing["issued"]
            point("gate and selection", 12 * scores + indices, 8 * scores + indices, 3, 2)
            point(
                "route & permute",
                permutation + reorder + indices,
                permutation + reorder + indices + 4 * source,
                (4 if plain else 1) * q,
                (5 if plain else 2) * q,
            )
            if opt["recompute_activation"]:
                point("recompute moe activation", 0, (6 if gated else 4) * ff + 4 * hidden, 0, 2 * q)
        else:
            w = l["ffn"] / tp
            gemm("ffn_in", rows, mult * w, h, col)
            gemm("ffn_out", rows, h, w, row)
            ff = rows * w
        # Two residuals (3 streams each), two norms (2 streams each), rotary Q,K.
        rotary = rows * (a * d + x["kv_width"] / 2) / tp
        point("norm, residual & position", 20 * hidden + 4 * rotary, 32 * hidden + 4 * rotary, 6, 9)
        if routing and gated and rt.get("eager_glu"):
            # SiLU, multiply, scale. Two input reads and one output per
            # binary operation. Backward computes two partials and a reduction.
            point("swiglu", (4 + 6 + 4) * ff, (6 + 6 + 6 + 6 + 4) * ff, 3 * q, 5 * q)
        elif routing and t["routing"]["fused_mlp"]:
            point(l["ffn_kind"], 0, (4 if gated else 2) * ff, 0, q)
        else:
            point(l["ffn_kind"], (6 if gated else 4) * ff, (10 if gated else 6) * ff, 1, 1)
        if prec == 1:
            operands = rows * (h * 4 + a * (d + v) + x["kv_width"]) / tp + (0 if routing else ff)
            point("8-bit conversions", 3 * operands, 6 * operands, 4, 6)
        if nano:
            # Repack K,V and undo the permutation, build two cu_seqlens.
            point("KV layout and masks", 8 * rows * x["kv_width"] / tp, 8 * rows * x["kv_width"] / tp, 8, 2)
            # FP32 gradient accumulator reads bf16 grads and performs read/modify/write.
            p = x["linear"] / (6 * rows * s["cp"] / s["mbs"]) / tp / copies
            if last and model["include_head"]:
                p -= h * model["vocab"] / tp
            point("explicit gradient accumulation", 0, 10 * p, 0, 8)
            if sp and tp > 1:
                point("async slice copies", 8 * rows * h, 16 * rows * h, 6, 10)
        if copies > 1:
            ft = [v0 * copies for v0 in ft]
            ops = ops * copies
            for _ in range(copies - 1):
                gemm("mtp_projection", rows, h / tp, 2 * h)
    if last and model["include_head"]:
        for _ in range(copies):
            gemm("lm_head", rows, model["vocab"] / tp, h, col)
            logits = rows * model["vocab"] / tp
            # Unfused fp32 CE cast, max, subtract, exp, sum, normalize and gradient.
            # Fused path assumes two scans plus loss and gradient materialization.
            if nano:
                point("vocab_cross_entropy", 38 * logits, 18 * logits, 15, 8)
                point("head gradient accumulation", 0, 10 * h * model["vocab"] / tp, 0, 2)
            else:
                point("vocab_cross_entropy", 6 * logits, 6 * logits, 4, 2)
    return dict(
        f=ft[0], b=ft[1], w=ft[2], ops=ops, calibration=" + ".join(sorted(src)), column=col, row=row
    )
