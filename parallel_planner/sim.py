"""Discrete event replay for one synchronous optimizer step.

We materialize logical chunks, splitting only at cross-layer endpoints.  A rank
represents its TP/CP/DP peers (not a promise of perfect hardware efficiency).
Simulation is deterministic. No measured schedule is needed as input.
"""

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, isfinite

from .cost import comm, cross_cost, describe, _bw, fabric
from . import moe_step, runtime


@dataclass(slots=True)
class Task:
    stage: int
    mb: int
    kind: str
    name: str
    dt: float
    deps: list
    lanes: tuple
    priority: tuple
    size: float = 0
    peer: int = -1
    link: str = ""
    hbm_bytes: float = 0.0


class Timeline:
    def __init__(self, p, hw=None):
        self.p = p
        self.tasks = []
        self.life = []
        self.state = [0.0] * p
        self.host = [0.0] * p
        hw = hw or {"mode": "ideal", "hbm_tbps": 1.0}
        ideal = hw["mode"] == "ideal"
        default = 0.15 if hw["mode"] == "robust" else 0.08
        self.sm = hw.get("comm_sm_fraction", 0.0 if ideal else default)
        self.joint = hw.get("sharing") == "joint" and not ideal
        self.ep_sm = hw.get("ep_sms", 0) / hw.get("sms", 1)
        self.independent = hw.get("sharing") == "independent"
        self.hbm = hw.get("comm_hbm_factor", 0.0 if ideal else 2.0)
        if not (0 <= self.sm < 1 and isfinite(self.hbm) and self.hbm >= 0):
            raise ValueError("comm_sm_fraction must be in [0,1), comm_hbm_factor finite and nonnegative")
        self.bw = hw["hbm_tbps"] * 1e12 * (1 if ideal else hw["bw_efficiency"])

    def node(self, r, m, kind, name, dt, deps, priority, link="", size=0, peer=-1, hbm_bytes=0):
        if dt < 0 or not isfinite(dt):
            raise ValueError(f"invalid task duration for {name}")
        if not dt:
            lanes = ()
        elif not link:
            lanes = (r,)
        else:
            base = {"nvlink": 1, "nic": 2, "pcie": 3, "host": 4}[link] * self.p
            lanes = (base + r,) if peer in (-1, r) else (base + r, base + peer)
        i = len(self.tasks)
        self.tasks.append(
            Task(r, m, kind, name, dt, list(deps), lanes, priority, size, peer, link, hbm_bytes)
        )
        return i

    def keep(self, r, size, start, end, name="activation", host=False):
        if size > 0:
            self.life.append((r + self.p * host, size, start, end, name))

    def run(self, overlap, detail):
        """Nonpreemptive list scheduling. Blocked tasks wait for a lane release."""
        tasks, p = self.tasks, self.p
        n = len(tasks)
        successors = [[] for _ in tasks]
        waiting = [0] * n
        avail, running = [], []
        for i, t in enumerate(tasks):
            if not overlap and t.link and t.dt:
                t.lanes += (t.stage,) if t.peer in (-1, t.stage) else (t.stage, t.peer)
            for parent in t.deps:
                successors[parent].append(i)
            waiting[i] = len(t.deps)
            if not t.deps:
                heappush(avail, (t.priority, i))
        lanes = [-1] * (5 * p)
        blocked = [[] for _ in lanes]
        order = []
        starts, ends = [0.0] * n, [0.0] * n
        now = 0.0
        contention = overlap and not (self.independent or self.joint) and (self.sm or self.hbm)
        joint = overlap and self.joint
        rates = [1.0] * n
        changed = set()
        load = [0.0] * p
        versions = [0] * n

        def rebalance():
            # Normalize all simultaneous services sharing an endpoint. Update
            # remaining solo work rather than restarting tasks at each overlap.
            affected = set()
            for rank in changed:
                affected.update(lanes[rank::p])
            affected.discard(-1)
            factors = {}
            for i in affected:
                for lane in tasks[i].lanes:
                    r = lane % p
                    if r in factors:
                        continue
                    sm = mem = 0.0
                    for idx in lanes[r::p]:
                        if idx < 0:
                            continue
                        task = tasks[idx]
                        if task.link:
                            sm += (
                                self.ep_sm if task.kind == "ep" else (0 if task.link == "pcie" else self.sm)
                            )
                            mem += min(1.0, self.hbm * task.size / (task.dt * self.bw))
                        elif task.kind != "host_issue":
                            sm += 1.0
                            mem += min(1.0, task.hbm_bytes / (task.dt * self.bw))
                    factors[r] = max(1.0, sm, mem)
            for idx in affected:
                speed = 1 / max(factors[lane % p] for lane in tasks[idx].lanes)
                if rates[idx] != speed and ends[idx] > now:
                    ends[idx] = now + (ends[idx] - now) * rates[idx] / speed
                    rates[idx] = speed
                    versions[idx] += 1
                    heappush(running, (ends[idx], idx, versions[idx]))
            changed.clear()

        def adjust(t, direction):
            """A link just became active/idle. Integrate the preceding rate exactly."""
            pressure = max(self.sm if t.link != "pcie" else 0.0, self.hbm * t.size / (t.dt * self.bw))
            for lane in t.lanes:
                rank = lane % p
                prev = max(0.05, 1 - load[rank])
                load[rank] = max(0.0, load[rank] + direction * pressure)
                idx = lanes[rank]
                if idx != -1 and ends[idx] > now:
                    remaining = (ends[idx] - now) * prev
                    ends[idx] = now + remaining / max(0.05, 1 - load[rank])
                    versions[idx] += 1
                    heappush(running, (ends[idx], idx, versions[idx]))

        while avail or running:
            while running and running[0][0] <= now:
                _, i, version = heappop(running)
                if version != versions[i]:
                    continue
                if contention and tasks[i].link and tasks[i].dt:
                    adjust(tasks[i], -1)
                for lane in tasks[i].lanes:
                    lanes[lane] = -1
                    if joint:
                        changed.add(lane % p)
                    for j in blocked[lane]:
                        heappush(avail, (tasks[j].priority, j))
                    blocked[lane].clear()
                for j in successors[i]:
                    waiting[j] -= 1
                    if not waiting[j]:
                        heappush(avail, (tasks[j].priority, j))
            while avail:
                _, i = heappop(avail)
                t = tasks[i]
                for lane in t.lanes:
                    if lanes[lane] != -1:
                        blocked[lane].append(i)
                        break
                else:
                    starts[i] = now
                    if contention and t.dt:
                        if t.link:
                            adjust(t, 1)
                            ends[i] = now + t.dt
                        else:
                            ends[i] = now + t.dt / max(0.05, 1 - load[t.stage])
                    else:
                        ends[i] = now + t.dt
                    order.append(i)
                    for lane in t.lanes:
                        lanes[lane] = i
                        if joint:
                            changed.add(lane % p)
                    heappush(running, (ends[i], i, 0))
                    if not t.dt:
                        break
            if joint and changed:
                rebalance()
            while running and versions[running[0][1]] != running[0][2]:
                heappop(running)
            if running:
                now = running[0][0]
        if len(order) != n:
            stuck = next(i for i in range(n) if waiting[i])
            raise ValueError(f"cyclic schedule near {tasks[stuck].name}, mb {tasks[stuck].mb}")
        peaks, host, highwater, series = self.memory(starts, ends, detail)
        out = dict(time=max(ends), peak_bytes=max(peaks), stage_peaks=peaks, host_peaks=host)
        if detail:
            out.update(self.diagnostics(starts, ends, order, highwater))
            penalties = defaultdict(float)
            for i, task in enumerate(tasks):
                penalties[task.kind] += max(0, ends[i] - starts[i] - task.dt)
            out["slowdown_seconds_by_kind"] = dict(penalties)
            out["memory_series"] = series
            composition = [defaultdict(float, persistent=x) for x in self.state]
            for r, size, a, b, label in self.life:
                if r >= p or starts[a] > highwater[r]:
                    continue
                stop = ends[b] if isinstance(b, int) else max(ends[i] for i in b)
                if highwater[r] < stop:
                    composition[r][label] += size
            out["memory_at_peak"] = [dict(x) for x in composition]
            if any(
                abs(sum(x.values()) - peaks[i]) > max(1.0, peaks[i] * 1e-9)
                for i, x in enumerate(composition)
            ):
                raise AssertionError("memory peak disagrees with live interval sum")
        return out

    def memory(self, starts, ends, detail):
        changes = [[] for _ in range(self.p * 2)]
        for r, size, begin, finish, label in self.life:
            a = starts[begin]
            b = ends[finish] if isinstance(finish, int) else max(ends[x] for x in finish)
            if b < a:
                raise ValueError("invalid lifetime of " + label)
            if b > a:
                changes[r].extend(((a, size), (b, -size)))
        peaks = self.state + self.host
        times = [0.0] * self.p
        duration, curves = max(ends), []
        for r, series in enumerate(changes):
            used = peaks[r]
            series.sort()  # half-open intervals: free before allocate
            if detail and r < self.p:
                curves.append(self.peak_series(used, series, duration))
            for at, amount in series:
                used += amount
                if used > peaks[r]:
                    peaks[r] = used
                    if r < self.p:
                        times[r] = at
        return peaks[: self.p], peaks[self.p :], times, curves

    @staticmethod
    def peak_series(used, series, duration):
        """Take window maxima, retaining the first peak instant even for brief spikes."""
        if not series or not duration:
            return [[0.0, used]]
        count = min(200, len(series))
        points, pos = [], 0
        for k in range(count):
            left = duration * k / count
            right = duration * (k + 1) / count
            while pos < len(series) and series[pos][0] <= left:
                used += series[pos][1]
                pos += 1
            peak, when = used, left
            while pos < len(series) and series[pos][0] < right:
                at, delta = series[pos]
                used += delta
                if used > peak:
                    peak, when = used, at
                pos += 1
            points.append([when, peak])
        return points

    def diagnostics(self, starts, ends, order, highwater):
        """Re-evaluate the same dispatch order for both counterfactuals."""
        p = self.p
        check = [0.0] * (p * 5)
        serial, zero = [0.0] * len(order), [0.0] * len(order)
        serial_free, zero_free = check.copy(), [0.0] * p
        events, volume, busy, penalty = [], defaultdict(float), [0.0] * p, [0.0] * p
        # Relax queues and contention, retaining dependencies and lane workloads.
        critical = [0.0] * len(order)
        lane_work = [0.0] * (p * 5)
        wire_time = defaultdict(float)
        for i in order:
            t = self.tasks[i]
            critical[i] = max((critical[j] for j in t.deps), default=0.0) + t.dt
            for lane in t.lanes:
                lane_work[lane] += t.dt
            if any(ends[j] > starts[i] for j in t.deps):
                raise AssertionError(f"dependency violated by event {i}")
            z = max((zero[j] for j in t.deps), default=0.0)
            a = max((serial[j] for j in t.deps), default=0.0)
            for lane in t.lanes:
                if check[lane] > starts[i]:
                    raise AssertionError(f"lane {lane} double-booked at event {i}")
                check[lane] = ends[i]
                a = max(a, serial_free[lane])
            if t.dt:
                a = max(a, serial_free[t.stage])
                if t.peer >= 0:
                    a = max(a, serial_free[t.peer])
                serial_free[t.stage] = a + t.dt
                if t.peer >= 0:
                    serial_free[t.peer] = a + t.dt
                for lane in t.lanes:
                    serial_free[lane] = a + t.dt
                if not t.link:
                    z = max(z, zero_free[t.stage]) + t.dt
                    zero_free[t.stage] = z
                    busy[t.stage] += ends[i] - starts[i]
                    penalty[t.stage] += max(0.0, ends[i] - starts[i] - t.dt)
            zero[i], serial[i] = z, a + t.dt
            if t.link:
                volume[t.kind] += t.size
                wire_time[t.kind] += t.dt
            if t.dt or t.size:
                events.append(
                    dict(
                        start=starts[i],
                        end=ends[i],
                        stage=t.stage,
                        kind=t.kind,
                        name=t.name,
                        mb=t.mb,
                        bytes=t.size,
                        peer=t.peer,
                        link=t.link,
                        solo=t.dt,
                        hbm_bytes=t.hbm_bytes,
                    )
                )
        # Marginal critical-path exposure under fixed order and frozen compute
        # durations. Removing an event does not remove its dependency edges.
        exposure = {}
        for kind in volume:
            finish = [0.0] * len(order)
            free = [0.0] * (p * 5)
            for i in order:
                t = self.tasks[i]
                a = max((finish[j] for j in t.deps), default=0.0)
                if t.link and t.kind == kind:
                    finish[i] = a
                    continue
                for lane in t.lanes:
                    a = max(a, free[lane])
                finish[i] = a + (ends[i] - starts[i])
                for lane in t.lanes:
                    free[lane] = finish[i]
            exposure[kind] = max(ends) - max(finish)
        return dict(
            events=events,
            serial_time=max(serial),
            zero_time=max(zero),
            fixed_order_exposure=exposure,
            fixed_layout_floors={
                "scheduled_path": max(critical),
                "compute_lane": max(lane_work[:p]),
                "nvlink_lane": max(lane_work[p : p * 2]),
                "nic_lane": max(lane_work[p * 2 : p * 3]),
                "pcie_lane": max(lane_work[p * 3 : p * 4]),
            },
            link_occupancy_seconds=dict(wire_time),
            traffic=dict(volume),
            compute_busy=busy,
            peak_at=highwater,
            contention_time=penalty,
            checks=dict(dependencies=True, exclusive_lanes=True, tasks=len(order)),
        )


def _segments(c, s, layers):
    """Keep heterogeneous costs exact in aggregate; cut where side tensors become ready."""
    if s["lengths"][-1] == 0:
        s = {**s, "lengths": s["lengths"][:-1] + [1]}
    cuts = {0, len(layers)}
    if s["zero"] == 3 and any(l.get("routing") for l in layers):
        # Transformer-block FSDP wrapping. One lookahead gather, not a full
        # pipeline-stage materialization with only one layer of workspace.
        cuts.update(range(len(layers)))
    for e in c.get("cross_layer_dependencies", ()):
        cuts.update((e["src"] + 1, e["dst"]))
    k = 0
    for length in s["lengths"]:
        k += length
        cuts.add(k)
    if k != len(layers) or min(s["lengths"]) < 1:
        raise ValueError("lengths must cover all layers in positive chunks")
    ids = [j for j, x in enumerate(s["lengths"]) for _ in range(x)]
    blocks, mapping = [], {}
    cuts = sorted(cuts)
    for a, b in zip(cuts, cuts[1:]):
        ls = layers[a:b]
        d = {
            k: sum(l.get(k, 0) for l in ls)
            for k in (
                "f",
                "b",
                "w",
                "act",
                "state",
                "host_state",
                "update",
                "dp_bytes",
                "edp_bytes",
                "tp_bytes",
                "cp_bytes",
                "ep_bytes",
                "etp_bytes",
                "etp_calls",
                "tp_calls",
                "tp_b_calls",
                "tp_b_bytes",
                "tp_window",
                "tp_b_window",
                "decoder_blocks",
                "cp_calls",
                "ep_calls",
            )
        }
        d.update(
            chunk=ids[a],
            name=f"L{a}" if b == a + 1 else f"L{a}-{b-1}",
            scratch=max(l["scratch"] for l in ls),
            pp_bytes=ls[-1]["pp_bytes"],
        )
        d["comms"] = []
        d["moe"] = moe_step.aggregate(ls, c, s)
        for k2 in ("optimizer_elements", "gradient_elements", "expert_tensors", "moe_copies"):
            d[k2] = sum(l.get(k2, 0) for l in ls)
        d["dense_tensors"] = sum(l.get("dense_tensors", 0) for l in ls)
        d["kv_sync"] = defaultdict(float)
        for entry in ls:
            if entry.get("kv_grad"):
                d["kv_sync"][entry["kv_group"]] += entry["kv_grad"]
        for kind in ("cp", "ep", "etp", "tp", "tp_b"):
            if d["moe"] and kind == "ep":
                continue
            size = d[kind + "_bytes"]
            if size:
                calls = max(1, int(d[kind + "_calls"]))
                rounds = calls + sum(l.get(kind + "_rounds", 0) for l in ls)
                dt, link = comm(c, s, size, s[kind.split("_")[0]], rounds, kind)
                d["comms"].append((kind, size, dt, link, calls))
        for l in range(a, b):
            mapping[l] = len(blocks)
        blocks.append(d)
    return blocks, mapping


class Step:
    def __init__(self, c, s):
        self.c, self.s = c, s
        self.p, self.m = s["pp"], s["microbatches"]
        self.mode = s["schedule"]
        self.dual = self.mode == "dualpipe"
        if self.dual and (self.p % 2 or self.m % 2):
            raise ValueError("dualpipe requires even PP and microbatch count")
        self.deferred = self.mode in ("zero_bubble", "combined", "dualpipe")
        self.g = Timeline(self.p, c["hardware"])
        self.blocks, self.mapping = _segments(c, s, describe(c, s))
        self.costs = [(e, cross_cost(c, s, e)) for e in c.get("cross_layer_dependencies", ())]
        self.update_wait = [[] for _ in range(self.p)]
        self.labels = {}
        self.copies = 2 if self.dual else 1
        self.stride = s["tp"] * s["cp"] * s["dp"]
        self.box = max(1, fabric(c["hardware"]) // self.stride)
        self.groups = {"dp": s.get("dense_shard_size", s["dp"] * s["cp"]), "edp": s["edp"]}
        self.replication = s["dp"] * s["cp"] // self.groups["dp"]
        self.bucket = max(1, s["bucket_mb"] * 1e6)
        self.perf = {}
        self.prefetch = {}
        self.rt = c.get("training", {}).get("runtime", {})
        self.host_fences = 0
        self.clipping_s = 0.0
        self.staging_s = 0.0
        self.nano = c.get("training", {}).get("framework") == "nanotron"
        self.ds = c.get("training", {}).get("framework") == "megatron_deepspeed"
        self.grad_bytes = c.get("training", {}).get("grad_bytes", 4)
        self.host_gap = 0.0

    def rank(self, block, mb):
        r = self.blocks[block]["chunk"] % self.p
        return self.p - 1 - r if self.dual and mb % 2 else r

    def transfer(self, deps, r, peer, mb, size, kind, label, calls=1):
        if not size or peer == r:
            return deps[-1]
        same = r // self.box == peer // self.box
        if self.s.get("placement") == "striped":
            hw = self.c["hardware"]
            same = (
                hw["gpus"] <= fabric(hw)
                or (r - peer) * self.stride % ceil(hw["gpus"] / hw["per_node"]) == 0
            )
        mode = kind + ("_intra" if same else "_inter")
        if kind == "pp" and self.nano:
            # Two blocking metadata exchanges followed by the actual tensor.
            calls *= 3
        sharded = kind == "pp" and self.ds and self.s["tp"] > 1
        if sharded:
            size /= self.s["tp"]
        key = (size, mode, calls)
        if key not in self.perf:
            self.perf[key] = comm(self.c, self.s, size, 2, calls, mode)
        dt, link = self.perf[key]
        result = self.g.node(r, mb, kind, label, dt, deps, (1, mb), link, size, peer)
        if sharded:
            n = self.s["tp"]
            volume = size * (n - 1)
            dt, link = comm(self.c, self.s, volume, n, 1, "tp")
            result = self.g.node(peer, mb, "tp", "PP tensor rebuild", dt, [result], (1, mb), link, volume)
            if label.startswith("dX"):
                result = self.g.node(
                    peer, mb, "tp", "PP saved output rebuild", dt, [result], (1, mb), link, volume
                )
        return result

    def collective(self, r, m, deps, size, group, kind, label, count_override=None):
        if size <= 0 or group <= 1:
            return deps[-1]
        calls = max(1, ceil(size / self.bucket))
        if self.nano and self.s["zero"] == 1:
            calls = 2 if label.startswith("all-reduce") else 1
        elif label.startswith("all-reduce"):
            calls = 2 * max(1, ceil(size * group / (2 * (group - 1) * self.bucket)))
        if count_override is not None:
            calls = count_override
        dt, link = comm(self.c, self.s, size, group, calls, kind)
        hw = self.c["hardware"]
        if kind in ("dp", "edp") and hw["mode"] != "ideal" and hw.get("dp_check_us"):
            count = calls // 2 if label.startswith("all-reduce") else calls
            if self.nano and not self.s["zero"]:
                # DDP buckets are formed from BF16 parameters and accumulate in FP32.
                count = ceil(count / 2)
            dt += issue_gap(dt, count * hw["dp_check_us"] * 1e-6, count, hw)
        stage = (
            self.rt.get("fsdp_staging")
            and self.s["zero"] == 3
            and self.c["training"].get("routing")
            and hw["mode"] != "ideal"
            and kind in ("dp", "edp")
        )
        gather = label.startswith("ZeRO-3 gather")
        if stage:
            # Flat copy-in reads and writes the local shard for AG or the
            # full unreduced gradient group for reduce-scatter.
            full = size * group / (group - 1)
            unit = full / group if gather else full
            from .cost import _bw

            bw = _bw(hw) * hw["hbm_tbps"] * 1e12
            st = 2 * unit / bw + hw["launch_us"] * 1e-6
            self.staging_s += st
            deps = [
                self.g.node(r, m, "staging", "FSDP pack " + label, st, deps, (2, m), hbm_bytes=2 * unit)
            ]
        transfer = self.g.node(r, m, kind, label, dt, deps, (2, m), link, size)
        if stage and gather:
            st = 2 * full / bw + hw["launch_us"] * 1e-6
            self.staging_s += st
            join = self.g.node(
                r, m, "staging", "FSDP copy out " + label, st, [transfer], (2, m), hbm_bytes=2 * full
            )
            self.g.keep(r, full, transfer, join, "FSDP collective buffer")
            return join
        return transfer

    def priority(self, phase, m, i):
        if phase == "F":
            if self.mode in ("interleaved", "combined"):
                return (4, m // self.p, self.blocks[i]["chunk"], m, -i)
            return (4, m, -i)
        if phase == "W":
            return (5 if self.deferred else 0, m, -i)
        return (2, m, -i)

    def op(self, phase, m, i, deps):
        g, x, r = self.g, self.blocks[i], self.rank(i, m)
        name, dt = phase + " " + x["name"], x[phase.lower()]
        priority = self.priority(phase, m, i)
        if phase == "W":
            traffic = (
                sum(v for k, v in x["moe"]["slices"][2].items() if k.endswith("_bytes")) if x["moe"] else 0
            )
            t = g.node(r, m, phase, name, dt, deps, priority, hbm_bytes=traffic)
            g.keep(r, x["scratch"], t, t, "workspace")
            return t, t
        start = g.node(r, m, "", "", 0, deps, priority)
        ready = start
        if self.s["zero"] == 3:
            prev = i + (-1 if phase == "F" else 1)
            ahead = (
                self.prefetch.get((phase, m, prev))
                if self.s["overlap"]
                and self.c.get("training", {}).get("routing")
                and self.rt.get("prefetch") != "demand"
                else None
            )
            if ahead is not None and self.blocks[prev]["chunk"] == x["chunk"]:
                ready = ahead
            first = len(g.tasks)
            for kind in ("dp", "edp"):
                group = self.groups[kind]
                size = (2 / self.grad_bytes) * x[kind + "_bytes"] * (group - 1) / group
                ready = self.collective(r, m, [ready], size, group, kind, "ZeRO-3 gather " + name)
            if len(g.tasks) == first:
                # A prefetch token only releases communication. With nothing
                # to gather, the operation still needs its activation or dX.
                ready = start
            elif self.c.get("training", {}).get("routing"):
                volume = sum(
                    2 / self.grad_bytes * x[kind + "_bytes"] for kind, n in self.groups.items() if n > 1
                )
                # A live second buffer before the operation (own scratch covers
                # it from the join onward). Enforce a credit of one prefetched layer.
                ready = g.node(r, m, "", "", 0, [ready, start], priority)
                g.keep(r, volume, first, ready, "gather buffer")
            self.prefetch[phase, m, i] = ready
        if x["moe"]:
            return moe_step.execute(self, phase, m, i, ready, start, priority)
        # A chunk of CP/EP messages can progress while the subsequent kernels run.
        # TP is modeled on the mandatory output path.
        tp_key = "tp" if phase == "F" else "tp_b"
        messages = []
        for k, v, d, l, a in x["comms"]:
            if k == tp_key:
                messages.append(("tp", v, d, l, a))
            elif k in ("cp", "ep", "etp"):
                factor = 1
                if phase == "B":
                    if k == "cp" and self.s["cp_algo"] == "ring":
                        factor += 1  # reacquire remote KV and return dKV
                    if k == "etp":
                        factor += 0.5
                    if self.s.get("recompute") == "full":
                        factor += 1
                messages.append((k, v * factor, d * factor, l, a * factor))
        # A conventional dispatch gates expert execution. Chunked overlap
        # requires an explicit combined schedule or an independent CP stream.
        early = [
            t
            for t in messages
            if (t[0] == "cp" or (t[0] == "ep" and self.mode in ("dualpipe", "combined"))) and t[4] > 1
        ]
        window = min(dt, x[tp_key + "_window"])
        # CPU dispatch and device execution are distinct resources. A debug
        # wrapper serializes CPU checks. Expose only demand above GPU time.
        hw = self.c["hardware"]
        if not hw["mode"] == "ideal":
            checks = sum(v[-1] for v in messages if v[0] == "tp")
            host = hw["host_forward_us" if phase == "F" else "host_backward_us"]
            cpu = (checks * hw["collective_check_us"] + host * x["decoder_blocks"]) * 1e-6
            device = dt + sum(v[2] for v in messages if v[0] == "tp") - window
            gap = issue_gap(device, cpu, max(checks, x["decoder_blocks"]), hw)
            if gap:
                self.host_gap += gap
                ready = g.node(r, m, "host_issue", "TP issue " + name, gap, [ready], priority)
        split = min((1 / a[-1] for a in early), default=1 - window / dt if dt else 1.0)
        first = g.node(r, m, phase, name, split * dt, [ready], priority)
        work = first
        if early or window:
            work = g.node(r, m, phase, name + " tail", dt * (1 - split), [first], (0, m))
        completion = [work]
        for kind, size, cost, link, calls in messages:
            trigger = (
                first if (kind, size, cost, link, calls) in early or (kind == "tp" and window) else work
            )
            send = g.node(r, m, kind, kind.upper() + " " + name, cost, [trigger], (1, m), link, size)
            completion.append(send)
        end = g.node(r, m, "", "", 0, completion, (0, m)) if len(completion) > 1 else work
        g.keep(r, x["scratch"], first, work, "workspace")
        # describe() already includes ZeRO-3 materialization in scratch.
        return start, end

    def main_path(self, m):
        f, b, w, g = [], {}, {}, self.g
        for i, x in enumerate(self.blocks):
            r = self.rank(i, m)
            deps = []
            if i:
                src = self.rank(i - 1, m)
                size = self.blocks[i - 1]["pp_bytes"]
                t = self.transfer([f[-1][1]], src, r, m, size, "pp", "activation → " + x["name"])
                deps.append(t)
            f.append(self.op("F", m, i, deps))
            if i and src != r and size:
                g.keep(r, size, t, f[-1][1], "PP receive")
        for i in reversed(range(len(f))):
            x, r = self.blocks[i], self.rank(i, m)
            deps = [f[i][1]]
            if i + 1 < len(f):
                peer = self.rank(i + 1, m)
                trigger = b[i + 1][1] if self.deferred else w[i + 1][1]
                t = self.transfer([trigger], peer, r, m, x["pp_bytes"], "pp", "dX → " + x["name"])
                deps.append(t)
            b[i] = self.op("B", m, i, deps)
            w[i] = self.op("W", m, i, [b[i][1]])
            if i + 1 < len(f) and peer != r:
                g.keep(r, x["pp_bytes"], t, b[i][1], "PP gradient")
            g.keep(r, x["act"], f[i][0], w[i][1])
            self.labels[m, i] = f[i], b[i], w[i]
        if self.costs:
            self.sides(m, f, b, w)

    def constrain(self):
        """Enforce warmup, alternating, drain and virtual chunk order."""
        if self.mode in ("interleaved", "combined"):
            self.virtual_order()
            return
        if self.mode not in ("1f1b", "gpipe"):
            # FIFO within each virtual stage and direction, no artificial ordering
            # between its F/B/W queues. A ready dX can bypass a deferred dW.
            for m in range(self.copies, self.m):
                for i in range(len(self.blocks)):
                    for cur, prev in zip(self.labels[m, i], self.labels[m - self.copies, i]):
                        self.g.tasks[cur[0]].deps.append(prev[1])
                    if self.deferred:
                        # Give a deferred W a deadline. Without credit limits the
                        # scheduler degenerates into GPipe's full activation peak.
                        if self.dual:
                            credit = self.p + 2 * (m % 2)
                        else:
                            credit = 2 * len(self.s["lengths"])
                        if m >= credit:
                            self.g.tasks[self.labels[m, i][0][0]].deps.append(
                                self.labels[m - credit, i][2][1]
                            )
            return
        for r in range(self.p):
            own = [i for i in range(len(self.blocks)) if self.rank(i, 0) == r]
            warm = self.m if self.mode == "gpipe" else min(self.m, self.p - r - 1)
            seq = [(m, 0) for m in range(warm)]
            for m in range(self.m - warm):
                seq.extend(((warm + m, 0), (m, 1)))
            seq.extend((m, 1) for m in range(self.m - warm, self.m))
            last = None
            for m, backward in seq:
                a, z = own[-1], own[0]
                if not backward:
                    a, z = z, a
                head = self.labels[m, a][backward][0]
                if last is not None:
                    self.g.tasks[head].deps.append(last)
                last = self.labels[m, z][backward * 2][1]

    def virtual_order(self):
        """Megatron-style VPP permutations. Reverse virtual chunk IDs, not samples, for B."""
        p, v, count = self.p, self.s["vp"], self.m
        combined = self.mode == "combined"
        by_chunk = defaultdict(list)
        for i, x in enumerate(self.blocks):
            by_chunk[x["chunk"]].append(i)
        # Short final groups can deadlock for v>2. Use whole groups and the
        # smallest divisor that lets every rank participate in steady state.
        width = next((w for w in range(p, count + 1) if count % w == 0), p)
        table = [
            (m, chunk)
            for offset in range(0, count, width)
            for chunk in range(v)
            for m in range(offset, min(count, offset + width))
        ]
        for r in range(p):

            def operation(index, backward):
                mb, chunk = table[index]
                logical = r + p * (v - 1 - chunk if backward else chunk)
                blocks = by_chunk[logical]
                if backward:
                    return self.labels[mb, blocks[-1]][1][0], self.labels[mb, blocks[0]][2][1]
                return self.labels[mb, blocks[0]][0][0], self.labels[mb, blocks[-1]][0][1]

            warm = min(len(table), 2 * (p - 1 - r) + (v - 1) * width + int(combined))
            prev = []
            for idx in range(len(table) + warm):
                after = []
                if idx < len(table):
                    head, tail = operation(idx, False)
                    self.g.tasks[head].deps.extend(prev)
                    after.append(tail)
                if idx >= warm:
                    head, tail = operation(idx - warm, True)
                    self.g.tasks[head].deps.extend(prev if combined or not after else after)
                    after.append(tail)
                prev = after

    def sides(self, m, f, b, w):
        """Point-to-point skip DAG. Cache immutable payloads, never merge different gradients."""
        g, route = self.g, self.s["cross"]
        hw = self.c["hardware"]
        groups = defaultdict(list)
        for e, cc in self.costs:
            groups[e["group"]].append((e, cc))
        cache = {}
        # Each cache entry is (ready event, allocation event, bytes, list of last readers).
        host_cache = {}
        for group, items in groups.items():
            j = self.mapping[items[0][0]["dst"]]
            dst = self.rank(j, m)
            ready, storage, combined, idx = [], [], 0.0, 0
            upstream = [f[self.mapping[e["src"]]][1] for e, _ in items]
            for e, cc in items:
                i = self.mapping[e["src"]]
                src = self.rank(i, m)
                tag = e.get("source_group") or (e["src"], e["kind"], cc["bytes"])
                label = f"{e['kind']} L{e['src']}→L{e['dst']}"
                if route == "local" and src != dst:
                    raise ValueError(f"local cross-layer placement splits {label}")
                rec = route == "recompute" and e["kind"] in ("score", "probability")
                tiled = route == "stream"
                size = cc["inputs"] if rec else cc["bytes"]
                if (tag, src) not in cache:
                    producer = f[i][1]
                    if rec and cc.get("cp_extra", 0):
                        producer = self.collective(
                            src, m, [producer], cc["cp_extra"], self.s["cp"], "cp", "gather K for " + label
                        )
                    if not rec and e["kind"] in ("score", "probability"):
                        # Returning an intermediate that a fused attention kernel would discard.
                        bandwidth = hw["hbm_tbps"] * 1e12 * _bw(hw)
                        producer = g.node(
                            src, m, "materialize", "save " + label, size / bandwidth, [producer], (1, m)
                        )
                    cache[tag, src] = producer, producer, size, []
                parent = cache[tag, src]
                path = [src]
                if src != dst:
                    if route == "relay":
                        for z in range(i + 1, j + 1):
                            q = self.rank(z, m)
                            if q != path[-1]:
                                path.append(q)
                    else:
                        path.append(dst)
                if route == "offload":
                    if tag not in host_cache:
                        delay, lane = comm(self.c, self.s, size, 2, kind="pcie")
                        spill = g.node(
                            src, m, "pcie", "D2H " + label, delay, [parent[0]], (1, m), lane, size
                        )
                        parent[3].append(spill)
                        host_cache[tag] = spill, []
                    spill, readers = host_cache[tag]
                    arrival = self.transfer([spill], src, dst, m, size, "cross", "host " + label)
                    load_deps = [arrival]
                    if j:
                        load_deps.append(f[j - 1][1])
                    delay, lane = comm(self.c, self.s, size, 2, kind="pcie")
                    t = g.node(dst, m, "pcie", "H2D " + label, delay, load_deps, (1, m), lane, size)
                    readers.append(t if src == dst else arrival)
                    if src != dst:
                        g.keep(dst, size, arrival, t, "host receive", True)
                    parent = t, t, size, []
                    cache[(tag, group, "reload"), dst] = parent
                else:
                    for r, q in zip(path, path[1:]):
                        key = ((tag, group, "tile") if tiled else tag, q)
                        if key not in cache:
                            deps, calls = [parent[0]], 1
                            if tiled:
                                deps += upstream
                                calls = max(1, ceil(size / max(1, cc["stream_bytes"])))
                            t = self.transfer(deps, r, q, m, size, "cross", label, calls)
                            parent[3].append(t)
                            cache[key] = t, t, cc["stream_bytes"] if tiled else size, []
                        parent = cache[key]
                arrival = parent[0]
                if rec:
                    # Recompute only when the consuming layer is close to ready.
                    deps = [arrival] + ([f[j - 1][1]] if j else [])
                    arrival = g.node(dst, m, "recompute", "restore " + label, cc["recompute"], deps, (2, m))
                    parent[3].append(arrival)
                    parent = arrival, arrival, cc["bytes"], []
                    cache[(tag, group, "restore"), dst] = parent
                ready.append(arrival)
                storage.append((parent, e["grad"]))
                combined += cc["combine"]
                if e["k"] and e["kind"] in ("score", "probability", "candidates"):
                    idx = max(idx, cc["index_bytes"])
                if e["grad"]:
                    # Backprop must wait for each consumer-specific adjoint.
                    t = b[j][1]
                    if rec:
                        t = g.node(dst, m, "recompute", "dQ,dK " + label, 2 * cc["recompute"], [t], (1, m))
                    for q, r in zip(reversed(path[1:]), reversed(path[:-1])):
                        nxt = self.transfer([t], q, r, m, size, "cross_grad", "grad " + label)
                        g.keep(q, size, t, nxt, "cross gradient")
                        t = nxt
                    g.tasks[b[i][0]].deps.append(t)
                    g.keep(src, size, t, b[i][1], "cross gradient")
            # Selection is after the joint aggregation; a per-source top-k is not equivalent.
            consume = g.node(
                dst, m, "combine", ("joint top-k " if idx else "combine ") + group, combined, ready, (2, m)
            )
            g.tasks[f[j][0]].deps.append(consume)
            g.keep(dst, idx, consume, b[j][1], "indices")
            for item, grad in storage:
                item[3].append(b[j][1] if grad else (consume if idx else f[j][1]))
        for (_, r), (available, allocation, size, readers) in cache.items():
            if readers:
                g.keep(r, size, allocation, readers, "cross tensor")
        for tag, (spill, readers) in host_cache.items():
            g.keep(g.tasks[spill].stage, g.tasks[spill].size, spill, readers, "host spill", True)

    def finish(self):
        """Reduce gradients only when their producer is ready, then update and re-shard."""
        s, g, zero = self.s, self.g, self.s["zero"]
        sync = self.update_wait
        updates = [0.0] * self.p
        optim = [0.0] * self.p
        gradients = [0.0] * self.p
        tensors = [0] * self.p
        all_writers = [[] for _ in range(self.p)]
        if self.rt.get("post_backward_replica"):
            for (mb, block), lbl in self.labels.items():
                all_writers[self.rank(block, mb)].append(lbl[2][1])
        post = [[] for _ in range(self.p)]
        for i, x in enumerate(self.blocks):
            mirrored = []
            for d in range(self.copies):
                r = self.rank(i, d)
                g.state[r] += x["state"]
                g.host[r] += x["host_state"]
                updates[r] += x["update"]
                optim[r] += x["optimizer_elements"]
                gradients[r] += x["gradient_elements"]
                tensors[r] += x["dense_tensors"] + x["expert_tensors"]
                writers = [self.labels[m, i][2][1] for m in range(d, self.m, self.copies)]
                reduced = list(writers)
                if x["kv_sync"]:
                    synced = []
                    for deps in ([[w] for w in writers] if zero >= 2 else [writers]):
                        mb = g.tasks[deps[-1]].mb
                        for copies, amount in x["kv_sync"].items():
                            volume = amount * 2 * (copies - 1) / copies
                            join = self.collective(
                                r, mb, deps, volume, copies, "tp", "all-reduce replicated KV"
                            )
                            deps = [join]
                        synced.extend(deps)
                    writers = synced
                    reduced += synced
                for kind, n in self.groups.items():
                    size = x[kind + "_bytes"]
                    if not size or n == 1:
                        continue
                    volume = size * (n - 1) / n
                    scatter = bool(zero and not (self.nano or self.ds))
                    name = ("reduce-scatter" if scatter else "all-reduce") + " " + x["name"]
                    if zero >= 2:
                        shards = []
                        for src in writers:
                            mb = g.tasks[src].mb
                            t = self.collective(r, mb, [src], volume, n, kind, name)
                            shards.append(t)
                            after = bool(all_writers[r])
                            if kind == "dp" and self.replication > 1 and (not after or src == writers[-1]):
                                replicas = self.replication
                                replica_wire = 2 * size / n * (replicas - 1) / replicas
                                rounds = (
                                    2 * x["dense_tensors"] if self.s.get("replica_per_tensor") else None
                                )
                                t = self.collective(
                                    r,
                                    mb,
                                    shards + all_writers[r] if after else [t],
                                    replica_wire,
                                    replicas,
                                    "replica",
                                    "all-reduce replicated dense shards",
                                    rounds,
                                )
                            reduced.append(t)
                            g.keep(r, min(size, self.bucket), src, t, "gradient bucket")
                    else:
                        communicated = volume
                        if self.ds and self.c["training"].get("ds_communication_dtype", "bf16") == "bf16":
                            communicated *= 0.5
                        rounds = (
                            2 * x["dense_tensors"]
                            if kind == "dp" and not scatter and self.s.get("replica_per_tensor")
                            else None
                        )
                        t = self.collective(
                            r,
                            -1,
                            writers + (all_writers[r] if kind == "dp" else []),
                            communicated * (1 if scatter else 2),
                            n,
                            kind,
                            name,
                            rounds,
                        )
                        reduced.append(t)
                    if zero in (1, 2):
                        post[r].append((kind, (2 / self.grad_bytes) * volume, n, x["name"]))
                sync[r] += reduced
                mirrored += reduced
            if self.dual:
                left, right = self.rank(i, 0), self.rank(i, 1)
                size = sum(x[k + "_bytes"] / (n if zero >= 2 else 1) for k, n in self.groups.items())
                if size:
                    event = self.transfer(mirrored, left, right, -1, size, "mirror", "mirror " + x["name"])
                    sync[left].append(event)
                    sync[right].append(event)
        model = self.c["model"]
        if (
            self.p > 1
            and model.get("tied")
            and model.get("include_head")
            and model.get("include_embeddings")
        ):
            n = self.groups["dp"] if zero >= 2 else 1
            size = self.grad_bytes * model["hidden"] * model["vocab"] / (s["tp"] * n)
            for d in range(self.copies):
                left, right = self.rank(0, d), self.rank(len(self.blocks) - 1, d)
                if left != right:
                    event = self.transfer(
                        sync[left] + sync[right], left, right, -1, size, "tied", "tied embedding gradient"
                    )
                    sync[left].append(event)
                    sync[right].append(event)
        for r in range(self.p):
            if self.rt.get("clip_norm"):
                dt, traffic = runtime.clip(self.c, gradients[r], tensors[r])
                self.clipping_s += dt
                sync[r] = [
                    g.node(r, -1, "clip", "Global gradient norm", dt, sync[r], (6, r), hbm_bytes=traffic)
                ]
            if s["offload"] and g.host[r]:
                # The cost model includes the PCIe round trip in update. Isolate
                # those two DMA operations for the zero-communication comparison.
                elements = optim[r] or g.host[r] / 12
                one_way = elements / (self.c["hardware"]["pcie_gbps"] * 1e9)
                pull = g.node(
                    r,
                    -1,
                    "pcie",
                    "CPU gradients",
                    self.grad_bytes * one_way,
                    sync[r],
                    (6, r),
                    "pcie",
                    self.grad_bytes * elements,
                )
                step = g.node(
                    r,
                    -1,
                    "optimizer",
                    "CPU AdamW",
                    max(0.0, updates[r] - (self.grad_bytes + 2) * one_way),
                    [pull],
                    (6, r),
                )
                opt = g.node(
                    r, -1, "pcie", "GPU weights", 2 * one_way, [step], (6, r), "pcie", 2 * elements
                )
                g.keep(r, self.grad_bytes * elements, pull, step, "host gradient", True)
                g.keep(r, 2 * elements, step, opt, "host weight", True)
            else:
                opt = g.node(r, -1, "optimizer", "AdamW", updates[r], sync[r], (6, r))
            if self.c.get("training", {}).get("foreach_workspace"):
                g.keep(r, optim[r] * self.c["training"]["moment_bytes"], opt, opt, "foreach update")
            for kind, volume, n, label in post[r]:
                self.collective(r, -1, [opt], volume, n, kind, "weight all-gather " + label)

    def replay(self, detail):
        hw = self.c["hardware"]
        self.g.state = [hw["reserve_gb"] * 1e9] * self.p
        for m in range(self.m):
            self.main_path(m)
        self.constrain()
        self.finish()
        out = self.g.run(self.s["overlap"], detail)
        out["host_issue_seconds_sum"] = self.host_gap
        if self.rt:
            p = runtime.input_period(self.c, self.s)
            device = out["time"]
            fixed = p["serial"] + p["h2d"]
            out["time"] = max(device + fixed, p["producer"])
            out["runtime_costs"] = dict(
                **p,
                device_step_s=device,
                exposed_input_s=out["time"] - device,
                host_fences=self.host_fences,
                host_fence_s=runtime.dispatch_wait(self.c, self.host_fences),
                clip_service_s=self.clipping_s,
                fsdp_staging_s=self.staging_s,
            )
            if detail:
                for key in ("serial_time", "zero_time"):
                    out[key] = max(out[key] + fixed, p["producer"])
                if out["time"] - device > 1e-12:
                    out["events"].append(
                        dict(
                            stage=0,
                            mb=-1,
                            kind="input",
                            name="Input | steady-state exposed",
                            link="",
                            start=device,
                            end=out["time"],
                            bytes=0,
                            peer=-1,
                            solo=out["time"] - device,
                            hbm_bytes=0,
                        )
                    )
        capacity = hw["hbm_gb"] * 1e9
        admission = out["peak_bytes"]
        if self.nano or self.ds:
            if self.ds:
                from .ds_memory import ds_memory as specialized_memory
            else:
                from .nano_memory import nano_memory as specialized_memory
            mem = specialized_memory(self.c, self.s)
            out.update(stage_peaks=mem["stage_peaks"], peak_bytes=mem["peak_bytes"], memory_profile=mem)
            admission = (
                mem["conservative_bytes"]
                if self.c["training"].get("memory_policy") == "conservative"
                else mem["peak_bytes"]
            )
            out["memory_risk"] = mem["optimistic_bytes"] <= capacity < mem["conservative_bytes"]
            if detail:
                out["generic_memory_diagnostics"] = {
                    k: out.pop(k) for k in ("peak_at", "memory_at_peak", "memory_series")
                }
                out["generic_memory_diagnostics"]["state_bytes"] = self.g.state.copy()
                self.g.state = [x["state_bytes"] + mem["reserve_bytes"] for x in mem["stages"]]
                out["memory_series"] = []
                out["peak_at"] = []
                out["memory_at_peak"] = [
                    dict(
                        resident=x["state_bytes"],
                        live=x["peak_allocated_bytes"] - x["state_bytes"],
                        reserve=mem["reserve_bytes"],
                    )
                    for x in mem["stages"]
                ]
        if "storage" in self.c.get("training", {}):
            from .memory04 import evaluate

            info = evaluate(self.c, self.s, out)
            out.update(info)
            admission = info["admission_bytes"]
            if detail:
                w = info["storage_windows"]
                out["generic_memory_diagnostics"] = {
                    key: out.pop(key) for key in ("peak_at", "memory_at_peak", "memory_series")
                }
                out["generic_memory_diagnostics"]["state_bytes"] = self.g.state.copy()
                self.g.state = [w["resident_bytes"] + w["reserve_bytes"]]
                out.update(
                    peak_at=[],
                    memory_series=[],
                    memory_at_peak=[
                        dict(
                            resident=w["resident_bytes"],
                            live=w["peak_allocated_bytes"] - w["resident_bytes"],
                            reserve=w["reserve_bytes"],
                        )
                    ],
                )
        out["admission_bytes"] = admission
        out["feasible"] = admission <= capacity
        if detail:
            out.update(
                state_bytes=self.g.state,
                exposed_time=out["time"] - out["zero_time"],
                overlap_saved=out["serial_time"] - out["time"],
            )
        return out


def simulate(c, s, detail=False):
    """Replay a normalized configuration and a prepared strategy (seconds and bytes)."""
    return Step(c, s).replay(detail)


def issue_gap(device, cpu, count, hw):
    """Additional time in a two-server pipeline with equal release quanta."""
    if hw["issue_mode"] == "serialized":
        return cpu
    return max(0, cpu - device) + min(device, cpu) / max(1, count)
