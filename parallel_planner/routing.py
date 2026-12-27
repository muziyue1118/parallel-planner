"""Per-source routing, occupancy and domain budgets. No fitted throughput multipliers."""

from math import sqrt, ceil, isclose, isfinite, log2
from statistics import NormalDist
from functools import lru_cache
from collections import defaultdict


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def settings(t, hw):
    r = t.setdefault("routing", {})
    check(isinstance(r, dict), "training.routing needs a mapping")
    for k, v in dict(
        mode="uniform",
        quantile=0.5,
        correlated_tokens=1,
        pad_multiple=1,
        dispatcher="alltoall",
        chunks=1,
        sort_problems=False,
        dispatch_bytes=2,
        combine_bytes=2,
        count_exchange="allgather_int64",
        pad_before_dispatch=False,
        fused_mlp=False,
        metadata=True,
        recompute_activation=False,
    ).items():
        r.setdefault(k, v)
    check(r["mode"] in ("uniform", "balanced", "trace", "probabilities"), "Unknown routing mode")
    check(r["count_exchange"] in ("alltoall_int32", "allgather_int64"), "Unknown count exchange")
    check(r["dispatcher"] in ("alltoall", "fused"), "Unknown dispatcher")
    check(r.setdefault("expert_precision", "inherit") in ("inherit", "bf16"), "Unknown expert precision")
    for k in ("correlated_tokens", "pad_multiple", "chunks", "dispatch_bytes", "combine_bytes"):
        check(type(r[k]) is int and r[k] > 0, "Expected positive integer routing." + k)
    for k in ("pad_before_dispatch", "sort_problems", "fused_mlp", "metadata", "recompute_activation"):
        check(type(r[k]) is bool, "Expected boolean routing." + k)
    check(r["chunks"] <= 32, "Too many dispatch chunks (max 32)")
    check(
        type(r["quantile"]) in (float, int) and 0 < r["quantile"] < 1, "Expected 0 < routing.quantile < 1"
    )
    check(
        r["dispatch_bytes"] in (1, 2, 4) and r["combine_bytes"] in (1, 2, 4), "Check routing element sizes"
    )
    for k, v in dict(ep_channels=32, ep_sms=min(hw["sms"], 32), ep_window_kib=256).items():
        hw.setdefault(k, v)
        check(type(hw[k]) is int and hw[k] > 0, "Expected positive integer hardware." + k)
    check(hw["ep_sms"] <= hw["sms"], "EP SM reservation exceeds available SMs")
    # 32 shared banks x 4 B / SM-cycle. Only a single-copy ingress proxy
    # for the analytic grouped kernel, not a measured L2 bandwidth.
    tc = {
        "H100": 4096,
        "H200": 4096,
        "H800": 4096,
        "B200": 8192,
        "B300": 8192,
        "GB200": 8192,
        "GB300": 8192,
    }.get(hw["gpu"])
    feed = 128 * hw["bf16_tflops"] / tc if tc else 0
    for k, v in dict(ep_host_us=0, l2_tbps=0, operand_tbps=feed).items():
        hw.setdefault(k, v)
        check(type(hw[k]) in (float, int) and isfinite(hw[k]) and hw[k] >= 0, "Bad hardware." + k)
    hw.setdefault("sharing", "joint")
    check(hw["sharing"] in ("joint", "independent"), "Expected joint or independent sharing")


@lru_cache(maxsize=256)
def _placement(g, n, d, ep, etp, striped):
    # Distinct placements of the strided EP group. Renumber domains by first contact.
    nodes = ceil(g / n)
    ways = set()
    for start in range(0, g, ep * etp):
        for lane in range(etp):
            ids = {}
            ranks = []
            for j in range(ep):
                logical = start + lane + j * etp
                if striped:
                    base = logical // nodes
                    # Inverse of sorting physical ranks by (rank % per_node, node).
                    last = g - (nodes - 1) * n
                    if base >= last and nodes > 1:
                        pos = logical - last * nodes
                        pt = pos % (nodes - 1) * n + last + pos // (nodes - 1)
                    else:
                        pt = logical % nodes * n + base
                else:
                    pt = logical
                ranks.append(ids.setdefault(pt // d, len(ids)))
            ways.add(tuple(ranks))
        if not striped and d % (ep * etp) == 0:
            break
    return sorted(ways)


def _ranks(total, ep, topk, e, tokens, skew, opt):
    """Symmetric urn model, finite-population correction for distinct top-k."""
    mean = total / ep
    var = 0.0
    if ep == 1:
        return [total], var
    if opt["mode"] == "uniform":
        # Every token draws k distinct experts from E. Variance of one destination's count.
        var = mean * (1 - 1 / ep) * (e - topk) / (e - 1) * min(tokens, opt["correlated_tokens"])
    z = NormalDist().inv_cdf(min(1 - 1e-15, opt["quantile"] ** (1 / ep)))
    cap = ep * tokens * min(topk, e // ep)
    hot = min(cap, max(mean * skew, mean + z * sqrt(var)))
    return [hot] + [(total - hot) / (ep - 1)] * (ep - 1), var


def route(c, s, l, rows, skew):
    opt = c["training"]["routing"]
    e, k, p, etp = l["experts"], l["topk"], s["ep"], s["etp"]
    group = e // p
    tokens = rows / s["tp"]
    issued = tokens * k
    order = l.get("expert_order", opt.get("expert_order", list(range(e))))
    check(
        isinstance(order, list) and all(type(i) is int for i in order) and sorted(order) == list(range(e)),
        "expert_order must permute all expert IDs",
    )
    local = [order[i : i + group] for i in range(0, e, group)]
    mode = opt["mode"]
    var = 0
    if mode == "trace":
        a = l.get("assignment_counts", opt.get("assignment_counts"))
        check(isinstance(a, list) and len(a) == p, "Trace needs one source row per EP rank")
        for row in a:
            check(
                isinstance(row, list)
                and len(row) == e
                and all(type(v) is int and 0 <= v <= tokens for v in row)
                and sum(row) == issued,
                "Trace columns must be per-expert counts in [0,T] summing to T*topk",
            )
        X = [[sum(row[i] for i in experts) for experts in local] for row in a]
        batch = [[sum(row[i] for row in a) for i in experts] for experts in local]
    elif mode == "probabilities":
        w = l.get("expert_probabilities", opt.get("expert_probabilities"))
        check(
            isinstance(w, list)
            and len(w) == e
            and all(type(v) in (float, int) and 0 <= v <= 1 / k for v in w)
            and isclose(sum(w), 1, abs_tol=1e-9),
            "Expected expert assignment shares summing to 1, max 1/topk",
        )
        batch = [[p * issued * w[i] for i in experts] for experts in local]
        X = [[sum(b) / p for b in batch] for _ in range(p)]
    else:
        loads, var = _ranks(issued * p, p, k, e, tokens, skew, opt)
        X = [[v / p for v in loads] for _ in range(p)]
        batch = [[v / group] * group for v in loads]
        # Conditional profile around each destination mean. Paired normal quantiles
        # make deviations sum to zero. Clip by complementary top-k capacities.
        if mode == "uniform" and group > 1 and e > 1:
            factors = [NormalDist().inv_cdf((i + 0.5) / group) for i in range(group)]
            for b in batch:
                avg = b[0]
                sd = sqrt(avg * (1 - 1 / group) * (e - k) / (e - 1) * min(tokens, opt["correlated_tokens"]))
                delta = min(avg, p * tokens - avg, sd * factors[-1])
                for i in range(group):
                    b[i] = max(0, avg + delta * factors[i] / factors[-1])
    counts = [[etp * x for x in b] for b in batch]
    loads = [sum(b) for b in counts]
    check(isclose(sum(loads), issued * p * etp, rel_tol=1e-8), "Routed token mass changed")
    multiple = opt["pad_multiple"]
    chunks = opt["chunks"]
    padded = [[ceil(max(0, v - 1e-9) / (chunks * multiple)) * multiple * chunks for v in b] for b in counts]
    wire = X
    if opt["pad_before_dispatch"]:
        # Per-source records are padded *before* A2A. At a tile boundary
        # ceil(E[X]/b) is biased. Use E[ceil(X/b)] via the survival sum.
        def rounded(v):
            block = chunks * multiple
            if v <= 0:
                return 0
            if mode != "uniform" or k == e:
                return ceil(max(0, v - 1e-9) / block) * block
            if block == 1:
                return v
            std = sqrt(v * max(0, 1 - v / tokens) * min(tokens, opt["correlated_tokens"]))
            if not std:
                return ceil(v / block) * block
            dist = NormalDist(v, std)
            lo = max(0, int((v - 9 * std) // block))
            hi = min(ceil(tokens / block), ceil((v + 9 * std) / block))
            return block * (lo + sum(1 - dist.cdf(i * block + 0.5) for i in range(lo, hi)))

        if mode == "trace":
            a_p = [[rounded(i) for i in row] for row in a]
            wire = [[sum(row[i] for i in experts) for experts in local] for row in a_p]
            padded = [[etp * sum(row[i] for row in a_p) for i in experts] for experts in local]
        else:
            dest = [[p * rounded(v / p) for v in b] for b in batch]
            wire = [[sum(b) / p for b in dest] for _ in range(p)]
            padded = [[etp * v for v in b] for b in dest]
    return dict(
        mode=mode,
        wire_matrix=wire,
        send_max=max(map(sum, wire)),
        recv_max=max(map(sum, zip(*wire))),
        tokens=tokens,
        topk=k,
        issued=issued,
        group=group,
        matrix=X,
        counts=counts,
        loads=loads,
        expert_ids=local,
        padded=padded,
        max_rank=max(loads) / etp,
        rank_variance=var,
        peak_ratio=max(loads) / (issued * etp),
        padding=sum(map(sum, padded)) / sum(loads) - 1,
    )


def _loads(matrix, domains, local):
    p = len(matrix)
    inbound = [0.0] * p
    outbound = [0.0] * p
    degree = [0] * p
    senddegree = [0] * p
    domain_in = defaultdict(float)
    domain_out = defaultdict(float)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if i == j or not value or (domains[i] == domains[j]) != local:
                continue
            outbound[i] += value
            inbound[j] += value
            domain_out[domains[i]] += value
            domain_in[domains[j]] += value
            degree[j] += 1
            senddegree[i] += 1
    return (
        max(inbound + outbound),
        max(degree + senddegree),
        max([0] + list(domain_in.values()) + list(domain_out.values())),
    )


def ep_service(c, s, l, r):
    """Full-duplex rank injection and domain cuts. Four traffic directions per iteration."""
    from .cost import fabric, _bw, curves

    h = c["hardware"]
    o = c["training"]["routing"]
    p = s["ep"]
    n = h["per_node"]
    d = fabric(h)
    layouts = _placement(h["gpus"], n, d, p, s["etp"], s["placement"] == "striped")
    fused = o["dispatcher"] == "fused"
    q = o["chunks"]
    best = None
    for layout in layouts:
        legs = []
        for local in (True, False):
            records, deg, domain_records = _loads(r["wire_matrix"], layout, local)
            if not records and (
                not o["metadata"]
                or (local and len(set(layout)) == len(layout))
                or (not local and len(set(layout)) == 1)
            ):
                continue
            link = "nvlink" if local else "nic"
            bw = (
                h["nvlink_gbps"] if local else h["nic_gbps"] * min(1, h["nics"] / n) / h["oversubscription"]
            )
            bw *= _bw(h)
            if local and h["gpu"] == "B200" and h.get("use_curves", True) and h["mode"] != "ideal":
                bw = min(bw, curves()["ep_local"].get(str(p), bw))
            a = (h["intra_us"] if local else h["inter_us"]) * 1e-6 if h["mode"] != "ideal" else 0.0
            # Outstanding payload / round trip, also limited by full-duplex injection.
            if a:
                bw = min(bw, h["ep_channels"] * h["ep_window_kib"] * 1024 / (2 * a * 1e9))
            if not local and h.get("rack_uplink_gbps"):
                bw = min(bw, h["rack_uplink_gbps"] / (n * h.get("nodes_per_rack", 1)) * _bw(h))
            domain_bw = bw * d
            if not local and h.get("domain_uplink_gbps"):
                domain_bw = min(domain_bw, h["domain_uplink_gbps"] * _bw(h))
            waves = ceil(deg / h["ep_channels"])
            startup = waves * a

            def op(width, extra):
                row_bytes = l["hidden"] * width + extra
                # FP8 block scales use one byte per 32 values for MX, else float per 128.
                if width == 1:
                    row_bytes += ceil(l["hidden"] / 32)
                volume = records * row_bytes
                payload = max(volume / (bw * 1e9), domain_records * row_bytes / (domain_bw * 1e9))
                return dict(
                    bytes=volume,
                    seconds=payload + q * startup * (1 + int(extra > 0 and not fused)),
                    payload_seconds=payload,
                )

            extra = 4 if o["metadata"] else 0
            dispatch = op(o["dispatch_bytes"], extra)
            combine = op(o["combine_bytes"], 0)
            # AllGather split counts before the first dispatch. Reuse on the inverse path.
            metadata_peers = 0
            for i, dom in enumerate(layout):
                metadata_peers = max(
                    metadata_peers,
                    sum(i != j and (dom == other) == local for j, other in enumerate(layout)),
                )
            separate = o["count_exchange"] == "alltoall_int32"
            meta_bytes = (
                metadata_peers * (4 * r["group"] if separate else 8 * l["experts"]) if o["metadata"] else 0
            )
            setup = 0
            if meta_bytes:
                setup = (
                    meta_bytes / (bw * 1e9)
                    + (
                        ceil(metadata_peers / h["ep_channels"])
                        if separate
                        else ceil(log2(metadata_peers + 1))
                    )
                    * a
                )
                if not fused and not legs and a:
                    setup += 1e-6 * h["ep_host_us"]
            legs.append(
                dict(
                    link=link,
                    records=records,
                    peers=deg,
                    domain_records=domain_records,
                    gbps=bw,
                    waves=waves,
                    setup=setup,
                    meta_bytes=meta_bytes,
                    dispatch=dispatch,
                    combine=combine,
                )
            )
        total = sum(
            max([0] + [x["setup"] if role == "setup" else 2 * x[role]["seconds"] for x in legs])
            for role in ("dispatch", "combine", "setup")
        )
        if best is None or total > best[0]:
            best = (total, legs, layout)
    r.update(legs=best[1], domains=best[2], wire_seconds=best[0], chunks=q)
    return r
