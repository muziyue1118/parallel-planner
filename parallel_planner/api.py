"""Stable Python API. Input dictionaries are never modified."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import time
from .config import load
from .cost import describe, cross_cost
from .bounds import physical
from .search import grid, prepare
from .sim import simulate


def bound(config):
    return physical(load(config))


def _eval(c, s, b, detail):
    r = simulate(c, s, detail=detail)
    if r["time"] <= 0:
        raise ValueError("Zero-duration model. Supply nonzero compute or communication costs.")
    gpu = c["hardware"]
    q = b["tokens"] / r["time"]
    host = max(r.get("host_peaks", [0])) * min(gpu["per_node"], gpu["gpus"])
    r.update(
        strategy=s,
        time_ms=r["time"] * 1000,
        tokens_per_second=q,
        tps_gpu=q / gpu["gpus"],
        mfu=b["model_flops"] / b["peak_flops"] / r["time"],
        bound=b,
        host_upper_bytes=host,
        peak_gb=r["peak_bytes"] / 1e9,
        **{"physical_utilization": b["seconds"] / r["time"] if b["seconds"] else None}
    )
    r["rejection"] = (
        ("" if r["feasible"] else "HBM capacity") if host <= gpu["cpu_gb"] * 1e9 else "Host memory reserve"
    )
    r["feasible"] = not r["rejection"]
    r["bound_violation"] = b["seconds"] > r["time"] * (1 + 1e-10)
    if detail:
        r["config"] = {**c, "strategy": s}
        layers = describe(c, s)
        r["calibration"] = sorted(set(x["calibration"] for x in layers))
        if any(x.get("routing") for x in layers):
            # Repeated decoder layers share a cost calculation and a routing profile.
            profiles = {}
            for i, l in enumerate(layers):
                if l.get("routing"):
                    profiles.setdefault(id(l["routing"]), dict(layers=[], **l["routing"]))["layers"].append(
                        i
                    )
            r["expert_routing"] = list(profiles.values())
        r["operator_costs"] = [
            dict(
                layer=i, operators=x["operators"], forward_wire=x["tp_bytes"], backward_wire=x["tp_b_bytes"]
            )
            for i, x in enumerate(layers)
        ]
        r["edges"] = [{**e, **cross_cost(c, s, e)} for e in c["cross_layer_dependencies"]]
        delta = r["serial_time"] - r["zero_time"]
        r["hidden_fraction"] = (r["serial_time"] - r["time"]) / delta if delta > 1e-12 else None
        r["stage_idle"] = [1 - x / r["time"] for x in r["compute_busy"]]
        r["evidence"] = "simulation"
    return r


def replay(config, detail=True):
    c = load(config)
    return _eval(c, prepare(c), physical(c), detail)


def scenarios(config):
    """Sensitivity scenarios, not statistical confidence intervals."""
    c = load(config)
    out = {}
    for mode in ("ideal", "calibrated", "robust"):
        cc = {**c, "hardware": {**c["hardware"], "mode": mode}}
        r = _eval(cc, prepare(cc), physical(cc), False)
        out[mode] = dict(tps_gpu=r["tps_gpu"], peak_gb=r["peak_gb"], feasible=r["feasible"])
    if c["hardware"]["collective_check_us"] or c["hardware"]["dp_check_us"]:
        for k, changes in (
            ("no_debug_checks", dict(collective_check_us=0, dp_check_us=0)),
            ("serialized_issue", dict(issue_mode="serialized")),
        ):
            cc = dict(c, hardware={**c["hardware"], **changes})
            r = _eval(cc, prepare(cc), physical(cc), False)
            out[k] = dict(tps_gpu=r["tps_gpu"], peak_gb=r["peak_gb"], feasible=r["feasible"])
    return out


def _brief(r):
    return {
        k: r[k] for k in ("time", "tokens_per_second", "tps_gpu", "mfu", "peak_gb", "strategy", "feasible")
    }


def _save(path, state):
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _lower(c, s):
    # Positive, exclusive compute lane work per stage. Ignores all communication.
    ls = describe(c, s)
    p = s["pp"]
    loads = [0.0] * p
    offset = 0
    mem = [0.0] * p
    for j, n in enumerate(s["lengths"]):
        part = ls[offset : offset + n]
        offset += n
        loads[j % p] += sum(x["f"] + x["b"] + x["w"] for x in part)
        mem[j % p] += sum(x["state"] for x in part)
    if s["schedule"] == "dualpipe":
        loads = [(x + y) * 0.5 for x, y in zip(loads, reversed(loads))]
        mem = [x + y for x, y in zip(mem, reversed(mem))]
    return max(loads) * s["microbatches"] * (1 - 1e-10), max(mem)


def solve(config, budget=60, limit=None, backend="megatron", checkpoint=None, resume=False, detail=True):
    """Anytime finite grid search. Bounds never extrapolate from a shortlist."""
    c = load(config)
    b = physical(c)
    domain, count, item = grid(c)
    start = time.monotonic()
    if backend not in ("megatron", "research", "both"):
        raise ValueError("Unknown backend")
    if budget <= 0 or limit is not None and limit <= 0:
        raise ValueError("Positive budget/limit required")
    src = Path(__file__).parent
    digest = hashlib.sha256(json.dumps([c, domain, backend], sort_keys=True).encode())
    for filename in [
        "cost.py",
        "operators.py",
        "routing.py",
        "moe_step.py",
        "grouped.py",
        "ds_memory.py",
        "nano_memory.py",
        "bounds.py",
        "search.py",
        "sim.py",
        "config.py",
        "megatron.py",
        "api.py",
        "memory04.py",
        "runtime.py",
        "working_set.py",
    ]:
        digest.update((src / filename).read_bytes())
    if c["hardware"].get("use_curves"):
        digest.update((src / "data/kernels.json").read_bytes())
    key = digest.hexdigest()
    state = dict(
        key=key, cursor=0, top=[], native=[], rejected={}, tried=0, pruned=0, history=[], elapsed=0
    )
    if resume:
        if not checkpoint:
            raise ValueError("Supply checkpoint to resume")
        state = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        if key != state["key"]:
            raise ValueError("Input, domain, or model changed, cannot resume")
    reasons = Counter(state["rejected"])
    top = state["top"]
    native = state["native"]
    # For compact grids compute a bound for *every* pending option. Keeping
    # these in increasing order makes the unexplored minimum auditable.
    if not resume and count <= 1024 and "sat" not in domain.get("partition", []):
        order = []
        for i in range(count):
            if time.monotonic() - start > budget * 0.25:
                break
            try:
                s = prepare(c, item(i))
                lb, mem = _lower(c, s)
                if backend == "megatron" and s["level"] not in ("Native", "Adapter"):
                    lb = None
            except ValueError:
                lb = None
            order.append((lb, i))
        if len(order) == count:
            state["queue"] = sorted(order, key=lambda x: math.inf if x[0] is None else x[0])
    timer = start
    used = 0
    while state["cursor"] < count:
        now = time.monotonic()
        if now - start >= budget or (limit is not None and used >= limit):
            break
        if checkpoint and now - timer >= 5:
            state["rejected"] = dict(reasons)
            _save(checkpoint, state)
            timer = now
        pos = state["cursor"]
        state["cursor"] += 1
        i = state["queue"][pos][1] if "queue" in state else pos
        try:
            s = prepare(c, item(i))
        except ValueError as exc:
            reasons[str(exc)] += 1
            continue
        engineering = s["level"] in ("Native", "Adapter")
        if backend == "megatron" and not engineering:
            reasons["Requires a custom runtime"] += 1
            continue
        try:
            l, mem = _lower(c, s)
        except ValueError as exc:
            # e.g. a trace collected for EP=8 is not a valid EP=4 routing table.
            reasons[str(exc)] += 1
            continue
        if c["training"]["framework"] in ("nanotron", "megatron_deepspeed") or "storage" in c["training"]:
            mem = 0  # Framework allocator layouts supersede generic residency.
        if mem > (c["hardware"]["hbm_gb"] - c["hardware"]["reserve_gb"]) * 1e9 * (1 + 1e-10):
            reasons["Static state exceeds HBM"] += 1
            continue
        if top and l > top[0]["time"] and (not engineering or (native and l > native[0]["time"])):
            state["pruned"] += 1
            continue
        used += 1
        state["tried"] += 1
        r = _eval(c, s, b, False)
        if r["bound_violation"]:
            raise ArithmeticError("Simulation violated a bound. Check the declared work/peak assumptions.")
        if not r["feasible"]:
            reasons[r["rejection"]] += 1
            continue
        if not top or r["time"] < top[0]["time"]:
            state["history"].append([pos + 1, r["time"]])
        row = _brief(r)
        for dest in ([top, native] if engineering else [top]):
            # Do not give identical layouts extra slots for different proposal methods.
            signature = lambda x: {k: v for k, v in x["strategy"].items() if k != "partition"}
            if not any(signature(x) == signature(row) for x in dest):
                dest.append(row)
                dest.sort(
                    key=lambda x: (
                        x["time"],
                        ("Native", "Adapter", "Custom Runtime", "Research").index(x["strategy"]["level"]),
                        x["peak_gb"],
                    )
                )
                del dest[10:]
    state["elapsed"] += time.monotonic() - start
    state["rejected"] = dict(reasons)
    _save(checkpoint, state)
    done = state["cursor"] == count
    best = _eval(c, top[0]["strategy"], b, detail) if top else None
    if best and abs(best["time"] - top[0]["time"]) > 1e-8:
        raise ArithmeticError("Replay mismatch")
    if done:
        status = "PROVEN_OPTIMAL" if best else "INFEASIBLE"
    else:
        status = ("BOUNDED" if b["seconds"] else "HEURISTIC") if best else "UNKNOWN"
    lower = best["time"] if best and done else b["seconds"]
    if not done and best and "queue" in state:
        lb = state["queue"][state["cursor"]][0]
        lower = max(lower, min(best["time"], best["time"] if lb is None else lb))
        status = "BOUNDED" if lower else "HEURISTIC"
    return {
        **state,
        "status": status,
        "domain": domain,
        "count": count,
        "backend": backend,
        "bound": b,
        "best": best,
        "engineering": native[0] if native else None,
        "lower_seconds": lower,
        "gap": best["time"] / lower - 1 if best and lower else None,
        "scope": "Only the listed finite grid, legality rules and fixed deterministic simulator. No hardware optimality claim.",
    }


def sweep(config, *, batches=None, precisions=None, budget=10, limit=20, backend="both"):
    c = load(config)
    t = c["training"]
    h = c["hardware"]
    bs = t["global_batch"]
    if "lengths" in t and (batches is None or any(batch != bs for batch in batches)):
        raise ValueError("Specify one length distribution per changed batch or keep --batches fixed.")
    rows = []
    for batch in sorted(set(batches or [max(1, bs // 2), bs, 2 * bs, 4 * bs])):
        for prec in precisions or (["bf16", "fp8", "fp8_mx"] if h["gpu"] == "B200" else ["bf16", "fp8"]):
            cc = {**c, "training": {**t, "global_batch": batch, "precision": prec}}
            r = solve(cc, budget=budget, limit=limit, backend=backend, detail=False)
            rows.append(
                dict(
                    global_batch=batch,
                    precision=prec,
                    status=r["status"],
                    same_training=batch == bs and prec == t["precision"],
                    best=r["top"][0] if r["top"] else None,
                )
            )
    for row in rows:
        a = row["best"]
        row["pareto"] = bool(
            a
            and not any(
                b
                and b["tps_gpu"] >= a["tps_gpu"]
                and b["peak_gb"] <= a["peak_gb"]
                and (b["tps_gpu"] > a["tps_gpu"] or b["peak_gb"] < a["peak_gb"])
                for b in (x["best"] for x in rows)
            )
        )
    return dict(
        rows=rows,
        warning="Batch and precision changes can alter convergence. Comparison is throughput only.",
    )


def compare(baseline, optimized):
    a, b = load(baseline), load(optimized)
    x, y = replay(a, False), replay(b, False)
    changed = [
        k
        for k in ("training", "hardware", "model", "cross_layer_dependencies", "assumptions")
        if a.get(k) != b.get(k)
    ]
    return dict(
        baseline=_brief(x),
        candidate=_brief(y),
        changed=changed,
        speedup=(
            y["tokens_per_second"] / x["tokens_per_second"]
            if not changed and x["feasible"] and y["feasible"]
            else None
        ),
    )
