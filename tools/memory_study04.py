"""Post-disclosure development replays. All quantitative inputs are hardware or source assumptions."""

from copy import deepcopy
import json, sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.api import replay


def read(path):
    return json.loads((ROOT / path).read_bytes())


def recipe(row):
    """Attach implementation details from documented development sources, never from OOM outcomes."""
    c = deepcopy(row["config"])
    t = c["training"]
    if row["series"] == "qwen":
        t["storage"] = dict(layout="native", qkv_bias=True, update="foreach")
    if row["series"] == "seis":
        t["storage"] = dict(layout="autocast", cold=True, ddp_bucket_copy=True, expand_kv=True)
    if row["series"] == "deepspeed":
        t["grad_bytes"] = 2
        t["storage"] = dict(
            layout="mixed",
            update="foreach",
            subgroup_elements=100_000_000,
            prefetch_elements=50_000_000,
            reduce_bucket_elements=500_000_000,
            overlap_buckets=1 if row["variant"] == "eager" else 3,
        )
    return c


def simulate(c):
    r = replay(c, False)
    cap = round(c["hardware"]["hbm_gb"] * 1e9)
    reserve = round(c["hardware"].get("reserve_gb", 3) * 1e9)
    peak = r["peak_bytes"] - reserve
    return dict(
        allocated_gib=peak / 2**30,
        total_gib=r["peak_bytes"] / 2**30,
        over_raw_capacity=peak > cap,
        budget_reject=not r["feasible"],
        detail=r.get("storage_windows"),
    )


def summarize(rows):
    failures = sum(y["observed_oom"] for y in rows)
    result = dict(total=len(rows), actual_oom=failures)
    for key in ("old", "plain", "profile"):
        err = [
            abs(r[key]["allocated_gib"] / r["observed_gib"] - 1)
            for r in rows
            if r["observed_gib"] is not None
        ]
        count = lambda kind, positive: sum(
            r["observed_oom"] == positive and r[key][kind] != positive for r in rows
        )
        result[key] = dict(
            missed=count("budget_reject", True),
            false_rejection=count("budget_reject", False),
            missed_without_reserve=count("over_raw_capacity", True),
            false_rejection_without_reserve=count("over_raw_capacity", False),
            paired=len(err),
            median_peak_ape=median(err) if err else None,
        )
    return result


def main():
    cases = read("tools/memory_holdout03/inputs.json")
    rows = []
    for x in cases:
        c = recipe(x)
        rows.append(
            dict(
                id=x["id"],
                profile_input=c["training"].get("storage"),
                grad_bytes=c["training"]["grad_bytes"],
                plain=simulate(x["config"]),
                profile=simulate(c),
            )
        )
    labels = read("reports/memory_holdout03/scores.json")["rows"]
    assert len(rows) == len(labels)
    for r, y in zip(rows, labels):
        assert r["id"] == y["id"]
        r.update(
            observed_oom=y["oom"],
            observed_gib=y.get("observed_alloc_gib"),
            primary=y["primary"],
            old=dict(
                allocated_gib=y["predicted_alloc_gib"],
                budget_reject=y["predicted_oom"],
                over_raw_capacity=y["predicted_alloc_gib"] > y["capacity_gib"],
            ),
        )
    result = dict(
        scope="Post-disclosure replay. Primary budget includes unchanged reserve. Raw capacity is diagnostic only.",
        primary=summarize([x for x in rows if x["primary"]]),
        supplement=summarize([x for x in rows if not x["primary"]]),
        rows=rows,
    )
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/memory_study04.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes((json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode())
    print(json.dumps(result["primary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
