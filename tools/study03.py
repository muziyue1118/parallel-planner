"""Diagnostic replays, including post-score ablations. Never used to make predictions."""

import sys
import json
from pathlib import Path
from statistics import median
from collections import Counter
from copy import deepcopy
from unittest.mock import patch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.api import replay, solve
from parallel_planner.config import load
from parallel_planner.cost import peak, _bw
from parallel_planner.grouped import grouped
from parallel_planner.routing import ep_service


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def fluid(c, r, n, k, j, prec):
    # Keep the slow rank's packed shape, Grad accumulation and HBM service.
    # Relax wave occupancy and tile traversal/operand throughput only.
    x = grouped(c, r, n, k, j, prec)
    h = c["hardware"]
    cap = min(peak(c), h["bf16_tflops"] * 1e12) if prec == 2 else peak(c)
    x["seconds"] = max(x["padded_flops"] / cap / h["efficiency"], x["component_seconds"]["hbm"])
    return x


def payload(c, s, l, r):
    x = ep_service(c, s, l, r)
    for leg in x["legs"]:
        leg.update(setup=0, meta_bytes=0)
        for op in ("dispatch", "combine"):
            leg[op]["seconds"] = leg[op]["payload_seconds"]
    return x


def alt(c, hw=None, opt=None, strat=None):
    cfg = deepcopy(c)
    cfg["hardware"].update(hw or {})
    cfg["training"].setdefault("routing", {}).update(opt or {})
    cfg["strategy"].update(strat or {})
    return replay(cfg, False)


def detail(c):
    r = replay(c)
    t = r["time"]
    a = Counter()
    for row in r["operator_costs"]:
        for op in row["operators"]:
            a[op["name"]] += op["seconds"] * r["strategy"]["microbatches"] / r["strategy"]["pp"]
    gr = r["expert_routing"]
    return dict(
        time=t,
        tps=r["tps_gpu"],
        feasible=r["feasible"],
        peak=r["peak_gb"],
        grouped=a["experts_in"] + a["experts_out"],
        pre_post=a["gate and selection"] + a["route & permute"],
        avg_stage_solo=a,
        peak_ratio=max(x["peak_ratio"] for x in gr),
        pad=max(x["padding"] for x in gr),
        ep_exposure=r["fixed_order_exposure"].get("ep", 0),
        solo=r["serial_time"],
        zero=r["zero_time"],
        ceiling=r["bound"]["ceiling"] / c["hardware"]["gpus"],
        link_bytes=r["traffic"],
        combined=alt(c, strat={"schedule": "combined"})["time"] if c["strategy"]["ep"] > 1 else None,
        contention_delta=t - alt(c, hw=dict(sharing="independent"))["time"],
    )


def develop():
    out = []
    prev = read("reports/holdout/scores.json")["rows"]
    for case, old in zip(read("tools/holdout/inputs.json")[:6], prev):
        c = case["config"]
        assert old["id"] == case["id"] and not c["hardware"]["use_curves"]
        name = case["id"]
        print(name, flush=True)
        row = detail(c)
        t = row["time"]
        with patch("parallel_planner.grouped.grouped", fluid):
            geo = t - replay(c, False)["time"]
        with patch("parallel_planner.routing.ep_service", payload):
            latency = t - replay(c, False)["time"]
        # Adjacent release configuration assumptions, differ from archived public inputs.
        opt = {}
        strat = {}
        if name.startswith("qwen"):
            opt.update(fused_mlp=True, dispatcher="fused")
            strat.update(schedule="combined")
        if name == "oss120-GB200":
            opt.update(recompute_activation=True)
            strat.update(schedule="combined")
        adj = alt(c, opt=opt, strat=strat)
        # External L2 probe from arXiv:2612.19167 Table 3, already effective.
        l2_probe = {"GB200": 21.5, "GB300": 24.1}[c["hardware"]["gpu"]]
        row.update(
            id=name,
            old_t=old["predicted_step_s"],
            old_tps=old["predicted"],
            observed=old["observed"],
            observed_t=old["observed_step_s"],
            geo_delta=geo,
            latency_delta=latency,
            no_noise_delta=t - alt(c, opt=dict(mode="balanced"))["time"],
            correlated64=alt(c, opt=dict(correlated_tokens=64))["time"],
            half_ep_bw=alt(c, hw=dict(nvlink_gbps=c["hardware"]["nvlink_gbps"] / 2))["time"],
            l2_probe=alt(c, hw=dict(l2_tbps=l2_probe / 0.75))["time"],
            adjacent=dict(
                routing=opt, strategy=strat, time=adj["time"], tps=adj["tps_gpu"], feasible=adj["feasible"]
            ),
        )
        out.append(row)
    return out


def bloom():
    old = read("reports/memory_holdout/scores.json")["rows"][:2]
    out = []
    for case, baseline in zip(read("tools/memory_holdout/inputs.json")[:2], old):
        c = case["config"]
        assert case["id"] == baseline["id"]
        check = replay(c, False)
        c["training"]["framework"] = "megatron_deepspeed"
        r = replay(c, False)
        mem = r["memory_profile"]
        for i, stage in enumerate(mem["stages"]):
            out.append(
                dict(
                    id=case["id"],
                    stage=i,
                    mbs=c["strategy"]["mbs"],
                    old=baseline["stage_alloc_gib"][i],
                    generic=(check["stage_peaks"][i] - mem["reserve_bytes"]) / 2**30,
                    new=stage["peak_allocated_bytes"] / 2**30,
                    observed=baseline["observed_alloc_gib"][i],
                    binding=stage["binding"],
                    phases={k: v / 2**30 for k, v in stage["phases"].items()},
                )
            )
    return out


def diagnostic():
    d = read("reports/holdout03/scores.json")
    rows = d["rows"]
    out = []
    for x, y in zip(read("tools/holdout03/inputs.json")[:27], rows):
        c = x["config"]
        assert y["id"] == x["id"]
        a = detail(c)
        assert abs(a["time"] - y["predicted_step_s"]) < 1e-8
        a.update(
            id=x["id"],
            observed=y["observed"],
            observed_t=y["observed_step_s"],
            missing=y["observed_step_s"] - a["time"],
            group=x["group"],
        )
        out.append(a)
    ranking = []
    for group in d["rankings"]:
        match = [x for x in rows if x["group"] == group["group"] and x["feasible"]]
        rho = spearmanr([x["raw_observed"] for x in match], [x["predicted"] for x in match]).statistic
        ranking.append(dict(**group, spearman=float(rho)))
    return out, ranking


def synthetic():
    c = load(ROOT / "examples/route_trace.yaml")
    winners = solve(c)
    r = winners["best"]
    grid = []
    import itertools

    axes = c["search"]["grid"]
    for point in itertools.product(*axes.values()):
        s = dict(zip(axes, point))
        cfg = dict(c, strategy={**c["strategy"], **s})
        y = replay(cfg)
        grid.append(
            dict(
                **s,
                time=y["time"],
                tps=y["tokens_per_second"],
                peak_gb=y["peak_gb"],
                hot=y["expert_routing"][0]["peak_ratio"],
                independent=alt(cfg, hw=dict(sharing="independent"))["time"],
                serialized=alt(cfg, strat=dict(overlap=False))["time"],
                feasible=y["feasible"]
            )
        )
    assert min(x["time"] for x in grid if x["feasible"]) == r["time"]
    return dict(
        grid=grid,
        base_s=replay(c)["time"],
        best_s=r["time"],
        ceiling=r["bound"]["ceiling"],
        best_tps=r["tokens_per_second"],
        status=winners["status"],
        winner=r["strategy"],
    )


if __name__ == "__main__":
    a = develop()
    b = bloom()
    diag, ranks = diagnostic()
    data = dict(development=a, bloom=b, diagnostic=diag, rankings=ranks, synthetic=synthetic())
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/study03.json"
    dest.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(dest)
