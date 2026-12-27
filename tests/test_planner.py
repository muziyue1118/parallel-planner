import json
import math
import random
from pathlib import Path

import pytest
from parallel_planner import solve, replay, bound, sweep, compare
from parallel_planner.config import load
from parallel_planner.cli import main
from parallel_planner.indexer import select
from parallel_planner.bounds import allgather_cut, resource_lp
from parallel_planner.search import prepare, grid, rank_plan
from parallel_planner.cost import cross_cost
from parallel_planner.sim import simulate

BASE = Path(__file__).resolve().parents[1] / "examples"
TOY = BASE / "toy.yaml"


def test_sharded_topk_aggregates_before_selection():
    a, b = [0.5, 0.1, 0.4], [0.1, 0.5, 0.4]
    assert select([a], 1) + select([b], 1) == [0, 1]
    assert select([a, b], 1, shards=2) == [2]
    assert select([a, b], 2, valid=[True, True, False], shards=2) == [0, 1]
    rng = random.Random(0)
    inputs = [[rng.random() for _ in range(120)] for _ in range(3)]
    for q in range(1, 16):
        assert select(inputs, 9, [1, 2, 3], shards=q) == select(inputs, 9, [1, 2, 3])


def test_directional_cut_and_resource_relaxation():
    assert allgather_cut(1e9, 8, 4, 50) == 0.01
    assert allgather_cut(1e9, 8, 4, 50, 25) == 0.02
    assert resource_lp([10, 20], [[10, 10], [10, 10]])["seconds"] == pytest.approx(1.5)
    c = load(TOY)
    c["assumptions"] = {"mandatory_allgathers": [dict(total_bytes=1e9, ranks=4, left=2, gbps_out=50)]}
    assert bound(c)["seconds"] == 0.01
    assert bound(BASE / "graph.yaml")["ceiling"] is None


def test_exhaustive_matches_pruned():
    c = load(TOY)
    _, n, at = grid(c)
    scores = []
    for i in range(n):
        trial = at(i)
        if c["hardware"]["gpus"] % (trial["pp"] * trial["tp"]):
            continue
        s = prepare(c, trial)
        x = simulate(c, s)
        if x["feasible"]:
            scores.append(x["time"])
    result = solve(c, backend="both")
    assert result["status"] == "PROVEN_OPTIMAL" and result["gap"] == 0
    assert result["best"]["time"] == min(scores)
    assert result["pruned"] > 0
    assert max(result["best"]["fixed_layout_floors"].values()) <= min(scores) * (1 + 1e-9)


def test_checkpoint_and_scope(tmp_path):
    p = tmp_path / "progress.json"
    first = solve(TOY, limit=1, checkpoint=p)
    assert first["status"] == "BOUNDED"
    last = solve(TOY, checkpoint=p, resume=True)
    assert first["lower_seconds"] <= last["best"]["time"] <= first["best"]["time"]
    assert last["status"] == "PROVEN_OPTIMAL"
    c = load(TOY)
    c["hardware"]["nvlink_gbps"] *= 0.5
    with pytest.raises(ValueError, match="changed"):
        solve(c, resume=True, checkpoint=p)
    c["hardware"]["hbm_gb"] = 3.0000001
    assert solve(c)["status"] == "INFEASIBLE"


def test_plan_identity_and_opt_in_sweep():
    a = load(TOY)
    b = load(TOY)
    assert compare(a, b)["speedup"] == 1
    b["training"]["precision"] = "fp8"
    assert compare(a, b)["speedup"] is None
    data = sweep(a, batches=[16], precisions=["bf16", "fp8"], limit=1)
    assert [r["same_training"] for r in data["rows"]] == [True, False]
    assert any(r["pareto"] for r in data["rows"])


def test_moe_folding_and_coordinates():
    c = load(BASE / "moe.yaml")
    s = prepare(c)
    assert s["dp"] * s["pp"] * s["cp"] * s["tp"] == s["etp"] * s["ep"] * s["edp"] * s["pp"] == 32
    for placement in ("compact", "striped"):
        ranks = rank_plan(c, {**s, "placement": placement})
        for key in ("dense", "expert"):
            assert len({tuple(r[key]) for r in ranks}) == 32
        assert sorted(r["rank"] for r in ranks) == list(range(32))
    with pytest.raises(ValueError):
        prepare(c, {"ep": 3})


def test_indexer_graph_replay_and_flow(tmp_path):
    c = load(BASE / "indexer.yaml")
    s = prepare(c)
    assert len(c["cross_layer_dependencies"]) == 8
    x = cross_cost(c, s, c["cross_layer_dependencies"][0])
    assert x["bytes"] * s["tp"] == 4 * 2**30
    assert x["inputs"] < x["bytes"]
    assert x["inputs"] == 8192 * ((16 + 4) * 2 * 128 + 16 * 4)
    assert x["recompute"] >= (x["inputs"] + x["bytes"]) / (4.8e12 * 0.75)
    a = replay(c)
    assert a["traffic"]["cross"] > 0
    assert a["bound"]["ceiling"] >= a["tokens_per_second"]
    c["strategy"]["lengths"] = [3, 3, 3, 3]
    b = replay(c)
    assert b["traffic"].get("cross", 0) == 0
    assert a["bound"] == b["bound"]
    assert main(["replay", str(BASE / "indexer.yaml"), "-o", str(tmp_path)]) == 0
    assert replay(tmp_path / "selected.json", False)["time"] == pytest.approx(a["time"])
    assert "traceEvents" in json.loads((tmp_path / "trace.json").read_text())
    assert "__PAYLOAD__" not in (tmp_path / "report.html").read_text()


def test_sat_partition():
    pytest.importorskip("ortools.sat.python.cp_model")
    c = load(TOY)
    s = prepare(c, {"partition": "sat"})
    assert len(s["lengths"]) == 2 and sum(s["lengths"]) == 4
    assert simulate(c, s)["feasible"]


def test_large_published_shape():
    c = load(BASE / "published" / "bridge_b200_deepseek.json")
    r = replay(c, False)
    assert r["strategy"]["dp"] == 16 and r["strategy"]["edp"] == 2
    assert r["strategy"]["microbatches"] == 128
    assert r["bound"]["tokens"] == 2048 * 4096
    assert math.isfinite(r["time"]) and not r["bound_violation"]


def test_packing_counts_only_live_tokens_and_evaluates_triangles():
    c = load(TOY)
    c["training"]["lengths"] = [300, 1000] * 8
    padded = bound(c)
    c["training"]["packed"] = True
    packed = bound(c)
    assert padded["tokens"] == packed["tokens"] == 10400
    assert packed["model_flops"] < padded["model_flops"]
    assert not replay(c, False)["bound_violation"]
    with pytest.raises(ValueError):
        sweep(c, batches=[32])


def test_side_tensor_direction_and_conditional_bound():
    c = load(TOY)
    a = bound(c)
    c["assumptions"] = {"adam_moments_roundtrip": True}
    assert bound(c)["terms"]["memory"] == pytest.approx(16 * a["params"] / (3.35e12 * 4))
    c["assumptions"] = {}
    c["cross_layer_dependencies"] = [dict(src=0, dst=3, kind="hidden", grad=True)]
    d = replay(c)
    assert d["traffic"]["cross_grad"] == d["traffic"]["cross"]
    assert max(d["fixed_layout_floors"].values()) <= d["time"] + 1e-10
    assert all(v >= -1e-9 for v in d["fixed_order_exposure"].values())
