"""Dispatch/return stage graph, aggregated over a pipeline segment.
Independent chunk pairs are permitted to share an endpoint with ongoing GEMMs.
"""

from collections import defaultdict


def aggregate(ls, c, s):
    if not any(x.get("routing") for x in ls):
        return None
    # Preserve the pre-routing and return dependencies; do not treat the entire
    # expert exchange as one collective running alongside its own computation.
    slices = [defaultdict(float) for _ in range(3)]
    legs = {}
    q = s.get("ep_chunks", c["training"]["routing"]["chunks"])
    for x in ls:
        routing = x.get("routing")
        for op in x.get("operators", []):
            for j, secs in enumerate(op["phase_seconds"]):
                name = op["name"]
                if routing and name in (
                    "experts_in",
                    "expert conversions",
                    "experts_out",
                    "swiglu",
                    "gelu",
                    "recompute moe activation",
                ):
                    role = "expert"
                elif routing and name == "route & permute":
                    role = "packing"
                elif name in ("lm_head", "vocab_cross_entropy", "head gradient accumulation"):
                    role = "head"
                else:
                    role = "other"
                slices[j][role] += secs
                traffic = (
                    op["grouped"][j]["hbm_bytes"]
                    if "grouped" in op
                    else op["hbm_bytes"] * secs / max(1e-30, op["seconds"])
                )
                slices[j][role + "_bytes"] += traffic
        if not routing:
            continue
        for leg in routing["legs"]:
            d = legs.setdefault(leg["link"], defaultdict(float))
            for direction in ("dispatch", "combine"):
                d[direction] += leg[direction]["seconds"] * x["moe_copies"]
                d[direction + "_bytes"] += leg[direction]["bytes"] * x["moe_copies"]
            d["setup"] += leg["setup"] * x["moe_copies"]
            d["meta_bytes"] += leg["meta_bytes"] * x["moe_copies"]
    return dict(legs=legs, slices=slices, chunks=q)


def execute(step, phase, m, i, ready, start, priority):
    x = step.blocks[i]
    r = step.rank(i, m)
    g = step.g
    p = x["moe"]
    q = p["chunks"]
    name = x["name"]
    backward = phase == "B"

    def calc(label, dt, volume, deps):
        return g.node(r, m, phase, label + " " + name, dt, deps, priority, hbm_bytes=volume)

    def send(kind, label, dt, link, volume, deps):
        return g.node(r, m, kind, label + " " + name, dt, deps, (1, m), link, volume)

    base = ready
    etp = None
    for kind, size, dt, link, calls in x["comms"]:
        if kind == "etp":
            etp = (size, dt, link)
        if kind not in ("cp", "tp_b" if backward else "tp"):
            continue
        if kind == "cp" and backward:
            factor = 1 + int(step.s["cp_algo"] == "ring") + int(step.s["recompute"] == "full")
            size *= factor
            dt *= factor
        base = send(kind.split("_")[0], kind.upper() + " " + phase, dt, link, size, [base])
    repeat = backward and step.s["recompute"] == "full"
    for rev in ([False, True] if repeat else [backward]):
        key = "B" if rev else ("redo F" if repeat else "F")
        dt = x["b"] - int(repeat) * x["f"] if rev else x["f"]
        a = p["slices"][int(rev)]
        pre = "head" if rev else "other"
        post = "other" if rev else "head"
        lead = max(0.0, dt - a["expert"] - a["packing"] - a[post])
        before = calc(key + " pre", lead, a[pre + "_bytes"], [base])
        meta = [before]
        if not rev:
            for link, leg in p["legs"].items():
                if leg["setup"]:
                    meta.append(
                        send("ep_meta", key + " splits", leg["setup"], link, leg["meta_bytes"], [before])
                    )
        pack = calc(key + " pack", 0.5 * a["packing"], 0.5 * a["packing_bytes"], [before])
        # Host-driven FSDP2 cannot enqueue the next layer's implicit
        # forward all-gather across data-dependent device -> host reads.
        fences = step.rt.get("expert_dispatch_syncs", 0) * x["moe_copies"] if not rev else 0
        gate = None
        if fences:
            from .runtime import dispatch_wait

            step.host_fences += fences
            gate = g.node(
                r,
                m,
                "host_issue",
                key + " read routing splits " + name,
                dispatch_wait(step.c, fences),
                meta + [pack],
                priority,
            )
            if phase == "F" and step.rt["prefetch"] == "automatic":
                step.prefetch[phase, m, i] = gate
        returned = []
        for chunk in range(q):
            label = key + f" {chunk+1}/{q}"
            deps = [gate] if gate is not None else meta + [pack]
            # Double buffering. A third chunk waits until its predecessor's slot is free.
            if chunk >= 2:
                deps = deps + [returned[chunk - 2]]

            def transfer(direction, deps):
                done = []
                for link, leg in p["legs"].items():
                    done.append(
                        send(
                            "ep",
                            label + " " + direction + (" grad" if rev else ""),
                            leg[direction] / q,
                            link,
                            leg[direction + "_bytes"] / q,
                            deps,
                        )
                    )
                return done or deps

            deps = transfer("combine" if rev else "dispatch", deps)
            if etp:
                vol, delay, link = etp
                scale = (2 if rev else 1) / (2 * q)
                deps = [send("etp", label + " gather", scale * delay, link, scale * vol, deps)]
            if not rev and step.rt.get("expert_return_syncs"):
                from .runtime import dispatch_wait

                syncs = step.rt["expert_return_syncs"] * x["moe_copies"]
                step.host_fences += syncs
                host = g.node(
                    r,
                    m,
                    "host_issue",
                    label + " upload splits " + name,
                    dispatch_wait(step.c, syncs),
                    deps,
                    priority,
                )
                deps = [host]
                if phase == "F" and step.rt["prefetch"] == "automatic":
                    step.prefetch[phase, m, i] = host
            main = calc(label + " experts", a["expert"] / q, a["expert_bytes"] / q, deps)
            deps = [main]
            if etp:
                vol, delay, link = etp
                deps = [send("etp", label + " scatter", delay / (2 * q), link, vol / (2 * q), deps)]
            deps = transfer("dispatch" if rev else "combine", deps)
            returned.append(g.node(r, m, "", "", 0, deps, (0, m)))
        done = calc(key + " unpermute", 0.5 * a["packing"], 0.5 * a["packing_bytes"], returned)
        base = calc(key + " post", a[post], a[post + "_bytes"], [done])
    g.keep(r, x["scratch"], ready, base, "workspace")
    return start, base
