"""Isolate only the one-layer FSDP all-gather lookahead. Post-score experiment."""

from unittest.mock import patch
import json, sys
from statistics import median
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.api import replay
from parallel_planner.sim import Step

op = Step.op


def demand(self, *args):
    self.prefetch.clear()
    return op(self, *args)


def main():
    base = json.loads((ROOT / "tools/holdout03/inputs.json").read_bytes())
    scores = json.loads((ROOT / "reports/holdout03/scores.json").read_bytes())["rows"]
    rows = []
    for x, y in zip(base, scores):
        if not x["series"].startswith("bio"):
            continue
        with patch.object(Step, "op", demand):
            r = replay(x["config"], False)
        assert x["id"] == y["id"]
        rows.append(
            dict(
                id=y["id"],
                series=x["series"],
                prefetch_s=y["predicted_step_s"],
                on_demand_s=r["time"],
                observed_s=y["observed_step_s"],
                on_demand_feasible=r["feasible"],
                on_demand_tps=r["tps_gpu"],
                on_demand_ape=abs(r["tps_gpu"] / y["observed"] - 1),
            )
        )
    for group in ("bio300", "bio200"):
        print(group, median(r["on_demand_ape"] for r in rows if r["series"] == group))
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/prefetch03.json"
    dest.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
