"""Check every valid candidate, including those the branch-and-bound search skipped."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner import solve
from parallel_planner.config import load
from parallel_planner.search import grid, prepare
from parallel_planner.sim import simulate


def main():
    c = load(ROOT / "reports/demo04/case.json")
    _, count, at = grid(c)
    valid = 0
    scores = []
    for idx in range(count):
        try:
            s = prepare(c, at(idx))
        except ValueError as exc:
            if "must divide GPU count" not in str(exc):
                raise
            continue
        r = simulate(c, s, True)
        valid += 1
        assert r["checks"]["dependencies"]
        if r["feasible"]:
            scores.append(r["time"])
    result = solve(c, backend="both", budget=120)
    assert count == 512 and valid == 240 and result["status"] == "PROVEN_OPTIMAL"
    assert abs(min(scores) - result["best"]["time"]) <= 1e-12
    print(f"{count} grid points, {valid} valid, {len(scores)} admitted, optimum {min(scores)*1e3:.6f} ms")


if __name__ == "__main__":
    main()
