"""Legal grids, device mapping, interval DP and optional CP-SAT partitioning."""

from itertools import product
from math import prod, gcd
from .cost import describe, cross_cost, comm


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _ends(c, s):
    weights = [x["f"] + x["b"] + x["w"] for x in describe(c, s)]
    n = len(weights)
    penalties = [0.0] * (n + 1)
    seen = set()
    # Hyperedge fanout charged once per source at a given candidate cut.
    for e in c["cross_layer_dependencies"]:
        d = cross_cost(c, s, e)
        for j in range(e["src"] + 1, e["dst"] + 1):
            uid = (e["source_group"], j)
            if uid in seen:
                continue
            seen.add(uid)
            penalties[j] += comm(c, s, d["bytes"], 2, kind="cross")[0]
    return weights, penalties


def partition(c, s, count, method):
    n = len(c["model"]["layers"])
    if method == "even" or count == 1:
        return [int((i + 1) * n / count) - int(i * n / count) for i in range(count)]
    weights, penalties = _ends(c, s)
    prefix = [0]
    for x in weights:
        prefix.append(prefix[-1] + max(1, round(x * 1e9)))
    crossing = [round(x * 1e9) for x in penalties]
    # One simple proxy: load of the chunk + all side tensors live at its end.
    if method == "sat":
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:
            raise ValueError("Install parallel-planner[exact] to select partition=sat") from exc
        model = cp_model.CpModel()
        prev = 0
        prev_w = 0
        ends = []
        cap = model.new_int_var(0, prefix[-1] + max(crossing), "cap")
        for k in range(count):
            end = model.new_int_var(k + 1, n - count + k + 1, "end" + str(k))
            val = model.new_int_var(0, prefix[-1], "w" + str(k))
            net = model.new_int_var(0, max(crossing), "net" + str(k))
            model.add_element(end, prefix, val)
            model.add_element(end, crossing, net)
            model.add(end > prev)
            model.add(val - prev_w + net <= cap)
            ends.append(end)
            prev = end
            prev_w = val
        model.add(ends[-1] == n)
        model.minimize(cap)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = 2
        if solver.solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise ValueError("No CP-SAT cut in time")
        cuts = [0] + [solver.value(x) for x in ends]
        return [b - a for a, b in zip(cuts, cuts[1:])]
    _check(method == "dp", "Unknown partition method")
    table = {0: (0, [])}
    for k in range(1, count + 1):
        now = {}
        for j in range(k, n - count + k + 1):
            best, a = min(
                (max(v[0], prefix[j] - prefix[a] + crossing[j]), a) for a, v in table.items() if a < j
            )
            now[j] = (best, table[a][1] + [j - a])
        table = now
    return table[n][1]


def prepare(c, overrides=None):
    m = c["model"]
    h = c["hardware"]
    t = c["training"]
    s = dict(c["strategy"])
    s.update(overrides or {})
    for field in ("tp", "pp", "cp", "ep", "etp", "mbs", "vp"):
        _check(type(s[field]) is int and s[field] >= 1, field + " must be a positive integer")
    _check(s["zero"] in (0, 1, 2, 3), "Unsupported ZeRO stage")
    for key, opts in {
        "schedule": "1f1b gpipe interleaved zero_bubble dualpipe combined",
        "recompute": "none selective full",
        "cp_algo": "ring a2a",
        "collective": "ring tree",
        "cross": "local direct relay recompute stream offload",
        "placement": "compact striped",
    }.items():
        _check(s[key] in opts.split(), "Unsupported " + key)
    for key in ("offload", "overlap", "sp"):
        _check(type(s[key]) is bool, key + " must be boolean")
    _check(s["bucket_mb"] > 0, "bucket_mb must be positive")
    pp, tp, cp, ep, etp, vp = (s[k] for k in ("pp", "tp", "cp", "ep", "etp", "vp"))
    g = h["gpus"]
    ls = m["layers"]
    n = len(ls)
    _check(g % (pp * tp * cp) == 0, "TP × PP × CP must divide GPU count")
    _check(g % (pp * etp * ep) == 0, "ETP × EP × PP must divide GPU count")
    s.update(dp=g // (pp * tp * cp), edp=g // (pp * ep * etp))
    _check(s.get("shard_order", "compact") in ("compact", "ep_first"), "Check shard_order")
    _check(type(s.get("replica_per_tensor", False)) is bool, "replica_per_tensor must be boolean")
    if "ep_chunks" in s:
        _check(type(s["ep_chunks"]) is int and 0 < s["ep_chunks"] <= 32, "Check ep_chunks")
    if "dispatcher" in s:
        _check(s["dispatcher"] in ("alltoall", "fused"), "Check dispatcher")
    if any(k in s for k in ("ep_chunks", "expert_order", "dispatcher")):
        _check("routing" in t, "Expert controls require MoE layers")
    if "dense_shard_size" in s:
        width = s["dense_shard_size"]
        _check(
            type(width) is int and width > 0 and (s["dp"] * cp) % width == 0,
            "dense_shard_size must divide DP x CP",
        )
        _check(
            width == s["dp"] * cp or (s["zero"] == 3 and width > 1),
            "Partial dense sharding requires ZeRO-3 and multiple shards",
        )
    denom = s["dp"] * s["mbs"]
    _check(t["global_batch"] % denom == 0, "Global batch must be divisible by DP × microbatch")
    s["microbatches"] = t["global_batch"] // denom
    if "storage" in t:
        from .memory04 import validate

        validate(c, s)
    if t["foreach_workspace"]:
        _check(
            not s["offload"] and "storage" not in t,
            "Use storage.update for storage profiles. Foreach requires GPU optimizer.",
        )
    _check(
        t["seq"] % cp == 0 and (not s["sp"] or t["seq"] % (tp * cp) == 0),
        "Sequence cannot be sharded on CP/SP",
    )
    _check(
        cp == 1 or s["cp_algo"] != "ring" or t["seq"] % (2 * cp) == 0, "Balanced ring CP needs 2×CP chunks"
    )
    nano = t["framework"] == "nanotron"
    if t["framework"] == "megatron_deepspeed":
        from .ds_memory import _validate, ds_lengths

        _validate(c, s)
        if not s.get("lengths"):
            s["lengths"] = ds_lengths(c, s)
    _check(pp * vp <= n + int(nano), "More PP chunks than layers")
    if nano:
        from .nano_memory import nano_lengths, _validate

        _validate(c, s)
        _check(all(l["ffn_kind"] == "swiglu" for l in ls), "Nanotron requires SwiGLU")
        if not s.get("lengths"):
            s["lengths"] = nano_lengths(c, s)
    if s["schedule"] == "dualpipe":
        _check(
            pp % 2 == 0 and s["microbatches"] % 2 == 0 and vp == 1,
            "DualPipe uses two mirrored copies, even PP and even microbatches, vp=1",
        )
    if s["schedule"] == "interleaved":
        _check(vp > 1 and pp > 1, "Interleaved requires VP and PP > 1")
    if vp > 1:
        _check(
            s["schedule"] in ("interleaved", "combined") and pp > 1, "VP requires interleaved or combined"
        )
    if s["schedule"] == "combined":
        _check(ep > 1 and (pp == 1 or vp > 1), "Combined needs EP and PP1 or VPP")
    _check(ep == 1 or tp == 1 or s["sp"], "TP + EP requires sequence parallelism")
    _check(etp * ep == 1 or any(l["type"] == "moe" for l in ls), "No experts")
    if t["precision"] == "fp8_mx":
        _check(h["gpu"] == "B200" or h.get("supports_mx"), "MXFP8 requires explicit support")
    for l in ls:
        if l["type"] == "custom":
            _check(tp * cp * ep * etp == 1, "Opaque custom layers only support DP and PP")
            continue
        _check(
            l["heads"] % tp == 0 and l["hidden"] % tp == 0 and l["ffn"] % tp == 0,
            "Non-divisible head/width TP",
        )
        _check(l["kv_heads"] % tp == 0 or tp % l["kv_heads"] == 0, "Incompatible KV grouping")
        if s["cp_algo"] == "a2a":
            _check(l["kv_heads"] % (tp * cp) == 0, "CP A2A requires divisible KV heads")
        if l["type"] == "moe":
            _check(l["experts"] % ep == 0 and l["moe_ffn"] % etp == 0, "EP or ETP cannot shard experts")
    if not s.get("lengths"):
        s["lengths"] = partition(c, s, pp * vp, s.get("partition", "even"))
    lengths = s["lengths"]
    _check(
        len(lengths) == pp * vp
        and all(
            type(j) is int and (j > 0 or (nano and i == pp - 1 and j == 0)) for i, j in enumerate(lengths)
        )
        and sum(lengths) == n,
        "Positive chunk lengths must cover every layer exactly once",
    )
    mapping = [j for j, v in enumerate(lengths) for _ in range(v)]
    cross = s["cross"]
    edges = c["cross_layer_dependencies"]
    remote = any(mapping[e["src"]] != mapping[e["dst"]] for e in edges)
    _check(not (remote and cross == "local"), "Local policy crosses a PP/VPP chunk")
    allowed = {
        "direct": "materialize",
        "relay": "materialize",
        "local": "materialize",
        "offload": "offload",
        "recompute": "recompute",
        "stream": "streaming_fusion",
    }
    for e in edges:
        a = e["allowed_implementations"]
        _check(not a or cross in a or allowed[cross] in a, "Forbidden cross-layer implementation")
        if cross in ("recompute", "stream"):
            _check(
                e["kind"] in ("score", "probability") and not e["grad"],
                "Streaming/recompute requires detached dense score edges",
            )
            _check(
                ls[e["src"]]["attention"] not in ("mla", "sparse"),
                "Q/K regeneration here supports MHA/GQA only",
            )
    if not edges:
        _check(cross in ("direct", "local"), "No cross-layer edges")
    reasons = []
    level = "Native"
    if edges or any(l["type"] == "custom" for l in ls):
        reasons.append("Custom model or cross-layer contract required")
        level = "Adapter"
    if s["offload"] or s["zero"] > 1 or s["placement"] == "striped":
        reasons.append("Check optimizer, FSDP or rank file against the training stack")
        level = "Adapter"
    if remote or (edges and cross in ("recompute", "stream", "offload")):
        reasons.append("Auxiliary P2P / custom backward or score kernel required")
        level = "Custom Runtime"
    if s["schedule"] in ("dualpipe", "zero_bubble", "gpipe"):
        level = "Research"
        reasons.append("Custom scheduler; no stock Megatron flags")
    s.update(level=level, requirements=reasons)
    from .megatron import assess

    check = assess(c, s)
    s.update(level=check["level"], requirements=check["requirements"])
    return s


def rank_plan(c, s):
    """Rank coordinates in TP,CP,DP,PP order; expert coordinates use ETP,EP,EDP,PP."""
    h = c["hardware"]
    g = h["gpus"]
    n = h["per_node"]
    nodes = (g + n - 1) // n
    physical = list(range(g))
    if s["placement"] == "striped":
        physical.sort(key=lambda r: (r % n, r // n))

    def coord(r, keys):
        out = []
        for key in keys:
            out.append(r % s[key])
            r //= s[key]
        return out

    return [
        dict(
            rank=p,
            node=p // n,
            local=p % n,
            dense=coord(r, ("tp", "cp", "dp", "pp")),
            expert=coord(r, ("etp", "ep", "edp", "pp")),
        )
        for r, p in enumerate(physical)
    ]


def _divisors(n):
    return [x for x in range(1, n + 1) if n % x == 0]


def grid(c):
    """Create an implicit, indexable finite domain. Explicit grid replaces defaults."""
    cfg = c["search"]
    s = c["strategy"]
    h = c["hardware"]
    m = c["model"]
    g = h["gpus"]
    if "grid" in cfg:
        d = cfg["grid"]
    else:

        def choices(k, vals):
            return list(dict.fromkeys([s[k]] + list(vals)))

        n = len(m["layers"])
        div = _divisors(g)
        d = {
            "tp": choices("tp", [x for x in div if x <= 8 and m["heads"] % x == 0]),
            "pp": choices("pp", [x for x in div if x <= min(n, 32)]),
            "cp": choices("cp", [x for x in div if x <= 4]),
            "mbs": choices("mbs", [1, 2, 4]),
            "zero": choices("zero", [1, 3]),
            "recompute": choices("recompute", ["none", "selective", "full"]),
            "partition": ["even", "dp"],
            "overlap": choices("overlap", [True]),
            "pipeline": [[s["schedule"], s["vp"]], ["1f1b", 1], ["interleaved", 2], ["zero_bubble", 1]],
        }
        if any(l["type"] == "moe" for l in m["layers"]):
            d["ep"] = choices("ep", [x for x in div if x <= 128 and m["experts"] % x == 0])
            d["pipeline"] += [["combined", 2], ["dualpipe", 1]]
        if c["cross_layer_dependencies"]:
            d["cross"] = choices("cross", ["local", "direct", "stream", "relay", "recompute", "offload"])
    _check(isinstance(d, dict), "search.grid must be a mapping")
    _check(
        "pipeline" not in d or not {"schedule", "vp"}.intersection(d),
        "pipeline already sets schedule and vp",
    )
    _check(
        "pipeline" not in d or all(isinstance(p, list) and len(p) == 2 for p in d["pipeline"]),
        "pipeline expects [schedule,vp] pairs",
    )
    for k, v in d.items():
        _check(
            k in set(c["strategy"]) | {"pipeline", "partition", "dispatcher", "ep_chunks", "expert_order"}
            and k not in ("level", "dp", "edp", "microbatches", "requirements"),
            "Unknown search axis " + k,
        )
        _check(isinstance(v, list) and v, "Expected a nonempty array for " + k)
    total = prod(map(len, d.values()))
    stride = max(1, int(total * 0.61803398875))
    while gcd(stride, total) > 1:
        stride += 1

    def item(i):
        idx = i * stride % total
        r = {}
        for k, v in d.items():
            a = v[idx % len(v)]
            idx //= len(v)
            if k == "pipeline":
                r["schedule"], r["vp"] = a
            else:
                r[k] = a
        if ("pp" in r or "vp" in r or "partition" in r) and "lengths" not in r:
            r["lengths"] = []
        return r

    return d, total, item
