"""Conditional, auditable lower bounds on update duration, independent of search."""

import math
from .cost import layer_math, peak, tokens


def allgather_cut(total_bytes, ranks, left, gbps_out, gbps_in=None):
    """Evenly disjoint unreplicated input shards, both sides have receivers."""
    if not (0 < left < ranks and total_bytes >= 0 and gbps_out > 0 and (gbps_in is None or gbps_in > 0)):
        raise ValueError("Invalid two-sided full-duplex cut")
    return max(
        total_bytes * left / ranks / (gbps_out * 1e9),
        total_bytes * (ranks - left) / ranks / ((gbps_in or gbps_out) * 1e9),
    )


def resource_lp(work, capacities):
    """Minimize time for a divisible load. One accelerator, one operation at a time.
    Rows of capacities = devices, columns = throughput for each work class.
    The returned certificate is a feasible dual, not a primal optimizer estimate.
    """
    from scipy.optimize import linprog
    import numpy as np

    speeds = np.asarray(capacities, dtype=float)
    counts = np.asarray(work, dtype=float)
    if (
        speeds.ndim != 2
        or not speeds.size
        or counts.ndim != 1
        or len(counts) != speeds.shape[1]
        or not np.isfinite(speeds).all()
        or not np.isfinite(counts).all()
        or speeds.min() < 0
        or counts.min() < 0
        or min(speeds.max(axis=0)) <= 0
    ):
        raise ValueError("Nonnegative work and finite, supported classes required")
    n, d = speeds.shape
    scale = speeds.max(axis=0)
    a = np.zeros((n * d + 1, d + n))
    a[-1, d:] = 1
    for i in range(n):
        for j in range(d):
            a[i * d + j, j] = speeds[i, j] / scale[j]
            a[i * d + j, d + i] = -1
    r = linprog(
        np.r_[-counts / scale, np.zeros(n)], A_ub=a, b_ub=np.r_[np.zeros(n * d), 1.0], method="highs"
    )
    if not r.success:
        raise ValueError("LP relaxation failed")
    from fractions import Fraction as Q

    prices = [Q(max(0, float(p))) / Q(float(v)) for p, v in zip(r.x[:d], scale)]
    divisor = max(1, sum(max(p * Q(float(v)) for p, v in zip(prices, row)) for row in speeds))
    value = sum(p * Q(float(w)) for p, w in zip(prices, counts)) / divisor
    return dict(seconds=math.nextafter(float(value), 0.0), dual=[str(p / divisor) for p in prices])


def physical(c):
    h, t = c["hardware"], c["training"]
    z = t["seq"]
    ls = [layer_math(c, i) for i in range(len(c["model"]["layers"]))]
    work = sum(x["flops"] for x in ls) * t["global_batch"]
    required = math.floor(
        sum(x["required"] for x in ls) * (t["global_batch"] if t.get("packed") else tokens(c) / z)
    )
    cap = peak(c) * h["gpus"]
    # Optional user-proved facts about *all* permitted implementations, never estimates.
    facts = c.get("assumptions", {})
    bw = h["hbm_tbps"] * 1e12 * h["gpus"]
    io = facts.get("mandatory_hbm_bytes", 0)
    # Only an explicitly committed state boundary justifies counting both
    # complete FP32 Adam moment reads and writes through HBM.
    if facts.get("adam_moments_roundtrip", False):
        io = max(io, 16 * sum(x["params"] for x in ls))
    path = facts.get("mandatory_path_us", 0)
    if min(io, path) < 0 or not all(math.isfinite(v) for v in (io, path)):
        raise ValueError("Bad bound facts")
    cuts = [allgather_cut(**p) for p in facts.get("mandatory_allgathers", [])]
    terms = {
        "compute": required / cap,
        "memory": io / bw,
        "network": max(cuts, default=0.0),
        "dependency": path * 1e-6,
    }
    lp = None
    if "exclusive_classes" in facts:
        lp = resource_lp(**facts["exclusive_classes"])
        terms["exclusive_classes"] = lp["seconds"]
    lower = max(terms.values())
    return dict(
        seconds=lower,
        ceiling=tokens(c) / lower if lower else None,
        terms=terms,
        tokens=tokens(c),
        peak_flops=cap,
        required_flops=required,
        model_flops=work,
        params=sum(x["params"] for x in ls),
        layer_required=[x["required"] for x in ls],
        per_sample_flops=[x["flops"] for x in ls],
        binding=max(terms, key=terms.get) if lower else None,
        lp=lp,
        additional_assumptions=facts,
        conditions=[
            "Fixed conventional dense products, causal attention and training gradients; FMA=2.",
            "All useful matrix work executes on the declared accelerators at no more than the specified dense peak.",
            "No algebraic replacement, altered sparsity, skipped gradients or convergence assumptions.",
            "Zero resource terms mean no universal positive certificate. Additional facts are conditional inputs.",
        ],
        omitted_custom=[
            i
            for i, l in enumerate(c["model"]["layers"])
            if l["type"] == "custom" and not l.get("required_flops")
        ],
    )
