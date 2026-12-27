"""Persistent grouped GEMM. Restrict reassignment to a whole output tile."""

from math import ceil
from functools import lru_cache


def makespan(problems, workers, sort=False):
    """Round-robin output tile traversal, with K-dependent service.
    (tile count, K steps) per expert. Range increments avoid enumerating tiles.
    """
    offset = base = 0
    extra = [0] * (workers + 1)
    if sort:
        problems = sorted(problems, key=lambda x: -x[1])
    for tiles, k in problems:
        full, tail = divmod(tiles, workers)
        base += full * k
        end = offset + tail
        if end > workers:
            extra[offset] += k
            extra[0] += k
            end -= workers
            extra[end] -= k
        else:
            extra[offset] += k
            extra[end] -= k
        offset = end % workers
    longest = active = base
    for step in extra[:-1]:
        active += step
        longest = max(longest, active)
    return longest


@lru_cache(maxsize=8192)
def tile_model(sizes, n, k, j, sms, precision, sort):
    dims = [((m, n, k), (m, k, n), (n, k, m))[j] for m in sizes if m]
    if not dims:
        return ()
    kk = 16 if precision == 2 else 32
    results = []
    for tm, tn in ((128, 128), (128, 64), (64, 128), (64, 64), (128, 256), (256, 128)):
        probs = [(ceil(a / tm) * ceil(b / tn), ceil(d / kk)) for a, b, d in dims]
        # The first K slice must be loaded and the last accumulator drained.
        # Interior K slices may pipeline. Treat the two boundaries as one stage.
        duration = makespan([(tiles, steps + 1) for tiles, steps in probs], sms, sort)
        volume = sum(t * ksteps for t, ksteps in probs)
        issued = duration * sms * tm * tn * kk * 2
        l2 = sum(precision * d * (a * ceil(b / tn) + b * ceil(a / tm)) for a, b, d in dims)
        results.append((issued, l2, volume / (sms * duration), tm, tn))
    return tuple(results)


def grouped(c, r, n, k, j, prec):
    """Slow rank of one grouped projection. Distinguish dW's ragged K."""
    from .cost import _bw, peak, curves

    h = c["hardware"]
    opt = c["training"]["routing"]
    q = r["chunks"]
    hwpeak = min(peak(c), h["bf16_tflops"] * 1e12) if prec == 2 else peak(c)
    ideal = h["mode"] == "ideal"
    eta = 1 if ideal else h["efficiency"] * (0.86 if h["mode"] == "robust" else 1)
    bw = h["hbm_tbps"] * 1e12 * _bw(h)
    l2 = h["l2_tbps"] * 1e12 * _bw(h)
    feed = h["operand_tbps"] * 1e12 * _bw(h)
    from .working_set import budget, family

    capacity, order = budget(c)
    rt = c["training"].get("runtime", {})
    policy = rt.get("tile_policy", "shape")
    sustained = h.get("sustained_bf16_tflops" if prec == 2 else "sustained_fp8_tflops", 0) * 1e12
    limit = min(hwpeak * eta, sustained) if sustained and not ideal else hwpeak * eta
    blackwell = h["gpu"] in ("B200", "B300", "GB200", "GB300")
    slowest = None
    for rank, padded in enumerate(r["padded"]):
        m = tuple(ceil(v / q - 1e-9) for v in padded if v > 1e-9)
        if not m:
            continue
        logical = 2 * sum(r["counts"][rank]) * n * k
        ops = 2 * sum(m) * n * k * q
        grad = c["training"]["grad_bytes"]
        output = (n, k)[j] if j < 2 else 0
        write = 2 * sum(m) * output if j < 2 else 2 * grad * len(m) * n * k
        reads = (
            prec * (sum(m) * (k if j == 0 else n) + n * k * len(m)) if j < 2 else prec * sum(m) * (k + n)
        )
        if prec == 1 and c["training"]["precision"] == "fp8_mx":
            reads += ceil(reads / 32)
        hbm = (reads + write) * q
        best = float("inf")
        target = None
        if not ideal and policy == "shape":
            # Approximate a shape heuristic that sees only group averages:
            # quantization, wave tail and geometric-mean operand reuse.
            avg = (ceil(sum(m) / len(m)),) * len(m)
            candidates = [
                x for x in tile_model(avg, n, k, j, h["sms"], prec, False) if not blackwell or x[3] <= 128
            ]
            target = min(candidates, key=lambda x: x[0] * ((1 / x[3] + 1 / x[4]) * 64) ** 0.5)[-2:]
        if policy == "fixed":
            target = tuple(rt["tile"])
        for issued, cache, occupancy, tm, tn in tile_model(
            m, n, k, j, h["sms"], prec, opt["sort_problems"]
        ):
            if target and (tm, tn) != target:
                continue
            if blackwell and tm == 256 and not ideal:
                # 256 rows need paired SMs in this family. Re-price the
                # schedule in two-SM clusters and account for both SMs.
                pair = next(
                    x
                    for x in tile_model(m, n, k, j, max(1, h["sms"] // 2), prec, opt["sort_problems"])
                    if x[-2:] == (tm, tn)
                )
                issued, cache, occupancy = pair[:3]
            # A shape-specific curve never also gets charged analytic wave losses.
            analytic = (ops if ideal else issued * q) / limit
            source = "analytic"
            if not ideal and h.get("use_curves", True) and h["gpu"] == "B200" and prec == 2 and len(m) > 1:
                table = curves()["grouped"]
                speed = table[str(min(map(int, table), key=lambda a: abs(a - sum(m) / len(m))))]
                analytic = ops / min(speed * 1e12, hwpeak) * (1 / 0.86 if h["mode"] == "robust" else 1)
                source = "grouped BF16 curve"
            extra = 0
            if order != "compulsory" and source == "analytic":
                operands = family(
                    m,
                    n,
                    k,
                    j,
                    max(1, h["sms"] // 2) if blackwell and tm == 256 else h["sms"],
                    prec,
                    tm,
                    tn,
                    capacity,
                    order,
                )
                once = prec * (
                    sum(m) * (k + n) if j == 2 else sum(m) * (k if j == 0 else n) + n * k * len(m)
                )
                extra = max(0, operands - once) * q
            traffic = hbm + extra
            times = dict(
                matrix=analytic,
                hbm=traffic / bw,
                l2=(cache + write) * q / l2 if l2 else 0,
                operand=cache * q / feed if feed and not ideal and source == "analytic" else 0,
            )
            cost = max(times.values())
            if cost < best:
                best = cost
                chosen = dict(
                    rank=rank,
                    seconds=cost,
                    component_seconds=times,
                    source=source,
                    bottleneck=max(times, key=times.get),
                    logical_flops=logical,
                    padded_flops=ops,
                    issued_equivalent=issued * q,
                    tile=[tm, tn],
                    occupancy=occupancy,
                    hbm_bytes=traffic,
                    reload_bytes=extra,
                    tile_order=order,
                    tile_policy=policy,
                    matrix_cap_tflops=limit / 1e12,
                    compulsory_hbm_bytes=hbm,
                    effective_tflops=logical / cost / 1e12,
                    l2_operand_bytes=(cache + write) * q,
                    active_experts=len(m),
                )
        if slowest is None or best > slowest["seconds"]:
            slowest = chosen
    return slowest
