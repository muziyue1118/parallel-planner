"""Independent dimensional checks. No performance targets are used as fixtures."""

import pytest
from parallel_planner import replay, bound, solve
from parallel_planner.config import normalize
from parallel_planner.search import prepare, grid
from parallel_planner.sim import simulate, issue_gap
from parallel_planner.operators import waves
from parallel_planner.cost import describe, comm


def fixture():
    return dict(
        model=dict(hidden=512, heads=8, ffn=1024, vocab=4096, layers=4),
        hardware=dict(gpu="H100", gpus=8, use_curves=False),
        strategy=dict(tp=4, pp=2, sp=True),
        training=dict(seq=1024, global_batch=4),
    )


def test_different_shapes_and_frozen_bound():
    x = fixture()
    a = replay(x)
    x["hardware"].update(collective_check_us=3000, host_forward_us=200)
    b = replay(x)
    assert a["bound"] == b["bound"]
    assert b["time"] > a["time"]
    assert waves(1, 1, 16, 132) < waves(4096, 4096, 4096, 132) <= 1
    assert b["host_issue_seconds_sum"] > 0
    assert b["traffic"] == a["traffic"]


def test_host_pipe():
    for cpu, gpu in [(1, 3), (4, 2), (2, 2)]:
        assert (
            gpu + issue_gap(gpu, cpu, 4, dict(issue_mode="pipelined")) == max(cpu, gpu) + min(cpu, gpu) / 4
        )
        assert issue_gap(gpu, cpu, 4, dict(issue_mode="serialized")) == cpu


def test_wire_dimensions():
    c = normalize(fixture())
    s = prepare(c)
    l = describe(c, s)[1]
    single = 2 * 1024 * 512 * 3 / 4
    assert l["tp_bytes"] == 4 * single
    assert l["tp_b_bytes"] == 6 * single
    assert describe(c, {**s, "recompute": "full"})[1]["tp_b_bytes"] == 10 * single
    assert describe(c, {**s, "sp": False})[1]["tp_b_bytes"] == 4 * single


def test_gelu():
    c = fixture()
    a = bound(c)
    c["model"]["ffn_kind"] = "gelu"
    c["training"]["precision"] = "fp16"
    b = bound(c)
    assert a["peak_flops"] == b["peak_flops"]
    assert a["params"] - b["params"] == 4 * 512 * 1024
    assert a["required_flops"] - b["required_flops"] == 6 * 4 * 512 * 1024 * 1024 * 4


def test_fabric_and_stride():
    c = normalize(fixture())
    s = prepare(c)
    h = c["hardware"]
    h.update(gpus=16, mode="ideal", nic_gbps=50, nvlink_gbps=450)
    dt, link = comm(c, s, 15e9, 16, kind="tp")
    assert link == "nic" and dt == pytest.approx(14 / 450 + 1 / 50)
    assert comm(c, s, 1e6, 2, kind="dp")[1] == "nvlink"
    h.update(gpus=64, per_node=4, nvlink_domain_size=72)
    assert comm(c, s, 1e6, 64, kind="ep")[1] == "nvlink"
    assert comm(c, s, 1e6, 16, kind="tp")[1] == "nvlink"


def test_copy_gradients_and_memory_policy():
    c = fixture()
    c["training"]["framework"] = "nanotron"
    r = replay(c)
    assert r["strategy"]["lengths"] == [3, 1]
    c["training"]["memory_policy"] = "conservative"
    q = replay(c)
    assert q["time"] == r["time"]
    assert q["admission_bytes"] >= r["admission_bytes"]
    assert [sum(d.values()) for d in q["memory_at_peak"]] == pytest.approx(q["stage_peaks"])
    c["strategy"].update(tp=2, pp=4)
    r = replay(c)
    assert r["strategy"]["lengths"][-1] == 0
    assert not r["bound_violation"]
    assert r["operator_costs"][-1]["operators"][0]["name"] == "lm_head"


@pytest.mark.parametrize("z", [0, 1, 2, 3])
def test_replicated_kv(z):
    x = fixture()
    x["model"]["kv_heads"] = 2
    x["strategy"].update(zero=z)
    x["hardware"].update(gpus=16)
    r = replay(x)
    assert any("replicated KV" in e["name"] for e in r["events"])
    assert not r["bound_violation"]


def test_cp_recompute_and_experts():
    x = fixture()
    x["strategy"].update(cp=2, tp=1, ep=2, etp=2, pp=1)
    x["model"].update(experts=8, topk=2)
    a = replay(x)
    x["strategy"]["recompute"] = "full"
    b = replay(x)
    for k, ratio in [("cp", 4 / 3), ("etp", 7 / 5), ("ep", 3 / 2)]:
        assert b["traffic"][k] == pytest.approx(a["traffic"][k] * ratio)


@pytest.mark.parametrize("kind", ["dense", "gelu", "moe", "skip"])
def test_independent_grid_minima(kind):
    raw = fixture()
    raw["search"] = {"grid": {"tp": [1, 2, 4], "pp": [1, 2], "mbs": [1, 2], "recompute": ["none", "full"]}}
    if kind == "gelu":
        raw["model"]["ffn_kind"] = "gelu"
    if kind == "moe":
        raw["model"].update(experts=4, topk=2)
    if kind == "skip":
        raw["cross_layer_dependencies"] = [dict(src=0, dst=3, kind="score", k=8)]
    c = normalize(raw)
    _, n, item = grid(c)
    brute = []
    for i in range(n):
        try:
            s = prepare(c, item(i))
        except ValueError:
            continue
        y = simulate(c, s)
        if y["feasible"]:
            brute.append(y["time"])
    result = solve(c, backend="both")
    assert result["best"]["time"] == pytest.approx(min(brute)) and result["gap"] == 0
