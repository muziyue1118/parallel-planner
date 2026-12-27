"""Controlled, post-disclosure BioNeMo replays. Never part of forecast scoring."""

import json, sys, statistics
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner import replay


def run(cfg, **options):
    c = deepcopy(cfg)
    hw = options.pop("hardware", {})
    c["hardware"].update(hw)
    c["training"]["runtime"] = options
    return replay(c, detail=True)


def kernels(r):
    out = []
    for layer in r["operator_costs"]:
        for op in layer["operators"]:
            for i, p in enumerate(op.get("grouped", [])):
                out.append(
                    dict(layer=layer["layer"], operation=op["name"], pass_name=["F", "dX", "dW"][i], **p)
                )
    return dict(
        one_layer=[i for i in out if i["layer"] == 0],
        aggregate_s=sum(x["seconds"] for x in out),
        reload_gb=sum(x["reload_bytes"] for x in out) / 1e9,
        effective_tflops=sum(x["logical_flops"] for x in out) / sum(x["seconds"] for x in out) / 1e12,
        # Sum services only. Wall time requires interval union with all other operators.
        launches=sum(op["kernels"] for layer in r["operator_costs"] for op in layer["operators"]),
    )


def compact(r):
    return dict(
        time=r["time"],
        serial=r["serial_time"],
        no_comm=r["zero_time"],
        tps=r["tps_gpu"],
        peak_gb=r["peak_gb"],
        feasible=r["feasible"],
        over_bound=r["bound_violation"],
    )


def study(x):
    cfg = x["config"]
    h = cfg["hardware"]
    t = cfg["training"]
    cfg["hardware"]["use_curves"] = False
    common = dict(tile_policy="best", tile_order="compulsory", fsdp_staging=False)
    stages = dict()
    for label, updates in [
        ("controlled", {}),
        ("shape", dict(tile_policy="shape")),
        ("capacity", dict(tile_order="n")),
        ("standard", dict(fsdp_staging=True)),
        ("gates", dict(execution="eager", expert_dispatch_syncs=3, expert_return_syncs=1)),
        ("optimizer", dict(clip_norm=True, per_parameter_clip=True, post_backward_replica=True)),
        ("local", dict(local_permute=True, data_workers=1, batch_bytes_per_token=16)),
        ("decomposed", dict(eager_glu=t["precision"] == "bf16")),
    ]:
        common.update(updates)
        r = run(cfg, **common)
        stages[label] = compact(r)
    cap = dict(sustained_bf16_tflops=1437 if h["gpu"] == "B300" else 1396, sustained_fp8_tflops=2524)
    options = dict(
        power_cap=dict(hardware=cap),
        l2_23=dict(hardware=dict(l2_tbps=23 / r["config"]["hardware"]["bw_efficiency"])),
        m_first=dict(tile_order="m"),
        demand=dict(prefetch="demand"),
        ahead=dict(prefetch="ahead"),
        sync_10=dict(host_sync_us=10),
        sync_100=dict(host_sync_us=100),
        enqueue_10=dict(host_enqueue_us=10),
        enqueue_100=dict(host_enqueue_us=100),
        worker_10k=dict(data_tokens_per_s=10000),
        worker_100k=dict(data_tokens_per_s=100000),
        blocking_100k=dict(data_workers=0, data_tokens_per_s=100000),
    )
    if cfg["strategy"]["ep"] == 1:
        for a, b in [(128, 64), (64, 128), (128, 128), (128, 256), (256, 128), (64, 64)]:
            options[f"tile_{a}x{b}"] = dict(tile_policy="fixed", tile=[a, b])
    compare = {k: compact(run(cfg, **{**common, **changes})) for k, changes in options.items()}
    return dict(
        id=x["id"],
        group=x["group"],
        gpu=h["gpu"],
        ep=cfg["strategy"]["ep"],
        precision=t["precision"],
        stages=stages,
        scenario=common,
        runtime=r["runtime_costs"],
        kernels=kernels(r),
        sensitivity=compare,
        traffic_gb={k: v / 1e9 for k, v in r["traffic"].items()},
    )


def summarize(rows, key):
    def pt(row):
        return row["archive"] if key == "archive" else row["stages"][key]

    def score(k):
        return statistics.median(abs(pt(r)[k] / r["observed"][k] - 1) for r in rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    ranking = {}
    for g, points in groups.items():
        best = max(points, key=lambda r: r["observed"]["tps"])
        eligible = [r for r in points if pt(r)["feasible"]]
        pick = max(eligible, key=lambda r: pt(r)["tps"]) if eligible else None
        rho = float(
            spearmanr([pt(r)["tps"] for r in points], [r["observed"]["tps"] for r in points]).statistic
        )
        ranking[g] = dict(
            spearman=rho,
            best_ep=best["ep"],
            pick_ep=pick["ep"] if pick else None,
            regret=1 - pick["observed"]["tps"] / best["observed"]["tps"] if pick else 1,
        )
    return dict(
        med_tps=score("tps"),
        med_step=score("time"),
        feasible=sum(pt(r)["feasible"] for r in rows),
        ranking=ranking,
    )


def main():
    def read(name):
        return json.loads((ROOT / name).read_bytes())

    rows = [study(x) for x in read("tools/holdout03/inputs.json") if x["series"] in ("bio200", "bio300")]
    old = {x["id"]: x for x in read("reports/holdout03/scores.json")["rows"]}
    ceilings = read("reports/route_ceiling.json")
    for r in rows:
        d = old[r["id"]]
        r.update(
            observed=dict(time=d["observed_step_s"], tps=d["observed"]),
            archive=dict(time=d["predicted_step_s"], tps=d["predicted"], feasible=d["feasible"]),
        )
        if r["id"] in ceilings:
            r["old_certificate"] = ceilings[r["id"]]
    assert len(rows) == 16
    summary = {
        gpu: {
            label: summarize([x for x in rows if x["gpu"] == gpu], label)
            for label in ("archive", "standard", "local", "decomposed")
        }
        for gpu in ["B300", "B200"]
    }
    data = dict(
        scope="Mechanism study after disclosure. Local assumes host-dependent splits. Decomposed is a BF16 sensitivity case. Not included in held-out scores.",
        summary=summary,
        rows=rows,
    )
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/study04.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    for gpu, items in summary.items():
        for k, v in items.items():
            print(
                gpu,
                k,
                round(100 * v["med_tps"], 2),
                round(100 * v["med_step"], 2),
                v["feasible"],
                [
                    (w["pick_ep"], w["best_ep"], round(w["spearman"], 2), round(w["regret"] * 100, 2))
                    for w in v["ranking"].values()
                ],
            )


if __name__ == "__main__":
    main()
