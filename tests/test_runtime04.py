"""Checks with analytic expectations, independent of benchmark observations."""

import json, math
from io import BytesIO
from unittest.mock import patch
import pytest
from parallel_planner.api import replay
from parallel_planner.cli import main
from parallel_planner.quick import hub
from parallel_planner.config import load
from parallel_planner.working_set import traffic
from parallel_planner.grouped import grouped


def case(**rt):
    return dict(
        model=dict(hidden=256, heads=4, layers=3, experts=4, topk=2, moe_ffn=512, vocab=1024),
        hardware=dict(gpu="B300", gpus=4),
        training=dict(seq=128, global_batch=8, runtime=rt),
        strategy=dict(ep=1, zero=3),
    )


def test_explicit_cache_traversal():
    for a, b in [(271, 819), (540, 17), (4097, 177)]:
        for sm in [1, 2, 4, 7, 12]:
            tiles = [(i, j) for i in range(0, a, 128) for j in range(0, b, 64)]
            amount = 0
            for start in range(0, len(tiles), sm):
                rows, cols = zip(*tiles[start : start + sm])
                amount += sum(min(a - i, 128) for i in set(rows)) + sum(min(b - j, 64) for j in set(cols))
            assert traffic(a, b, 32, 128, 64, sm, 2, 0, "n") == amount * 64
            assert traffic(b, a, 32, 64, 128, sm, 2, 0, "m") == amount * 64
            assert traffic(a, b, 32, 128, 64, sm, 2, 2**40, "n") == 64 * (a + b)


@pytest.mark.parametrize(
    "pp,tp,ep,mbs,recompute", [(2, 4, 4, 1, "none"), (8, 1, 1, 2, "full"), (4, 2, 2, 2, "full")]
)
def test_prefetch_never_bypasses_activations_with_singleton_shards(pp, tp, ep, mbs, recompute):
    # Both DP and EDP have width one, so no layer ever gathers a parameter.
    c = case()
    c["model"].update(layers=12, experts=8)
    c["hardware"].update(gpus=8)
    c["training"].update(global_batch=16)
    c["strategy"].update(tp=tp, pp=pp, ep=ep, mbs=mbs, recompute=recompute)
    r = replay(c)
    c["training"]["runtime"].update(prefetch="demand")
    on_demand = replay(c)
    assert r["checks"]["dependencies"] and r["time"] == pytest.approx(on_demand["time"])
    assert r["stage_peaks"] == on_demand["stage_peaks"]


def test_barrier_and_prefetch():
    a = case(expert_dispatch_syncs=3, expert_return_syncs=1, host_sync_us=10, clip_norm=True)
    r = replay(a)
    v = r["runtime_costs"]
    assert v["host_fences"] == 24
    assert v["host_fence_s"] == pytest.approx(24e-5)
    assert v["clip_service_s"] > 0 and v["fsdp_staging_s"] > 0
    assert not r["traffic"].get("ep")
    a["strategy"]["recompute"] = "full"
    assert replay(a)["runtime_costs"]["host_fences"] == 48
    a["training"]["runtime"].update(fsdp_staging=False)
    assert not replay(a)["runtime_costs"]["fsdp_staging_s"]


def test_replicas_after_accumulation():
    c = case(post_backward_replica=True)
    c["strategy"]["dense_shard_size"] = 2
    r = replay(c)
    c["training"]["global_batch"] *= 2
    v = replay(c)
    assert r["traffic"]["replica"] > 0 and v["traffic"]["replica"] == r["traffic"]["replica"]


def test_rate_limited_producer():
    c = case(data_workers=2, data_tokens_per_s=64, source_bytes_per_token=8, data_io_gbps=2)
    r = replay(c)
    assert r["time"] == 2.0
    assert r["runtime_costs"]["local_tokens"] == 256
    assert r["runtime_costs"]["io"] == pytest.approx(4096e-9)
    c["training"]["runtime"]["data_workers"] = 0
    z = replay(c)
    assert z["time"] == pytest.approx(z["runtime_costs"]["device_step_s"] + 4 + 4096e-9)
    c["hardware"]["mode"] = "ideal"
    assert replay(c)["time"] < 2


@pytest.mark.parametrize(
    "settings",
    [
        dict(execution="graphed", expert_dispatch_syncs=1),
        dict(tile_policy="fixed", tile=[2, 64]),
        dict(host_sync_us=-1),
        dict(clip_norm=False, apply_clip=True),
        dict(data_io_gbps=10),
    ],
)
def test_incompatible(settings):
    with pytest.raises(ValueError):
        load(case(**settings))


def test_cap_is_not_an_efficiency_multiplier():
    cfg = case(tile_policy="fixed", tile=[256, 128])
    cfg["hardware"]["sustained_bf16_tflops"] = 30
    c = load(cfg)
    assert c["hardware"]["use_curves"] is False
    r = dict(counts=[[1024, 512]], padded=[[1024, 512]], chunks=1)
    for j in range(3):
        s = grouped(c, r, 1024, 2048, j, 2)
        assert s["tile"] == [256, 128] and s["matrix_cap_tflops"] == 30
        assert s["component_seconds"]["matrix"] == pytest.approx(s["issued_equivalent"] / 30e12)
        assert 0 < s["effective_tflops"] <= 30
        assert s["compulsory_hbm_bytes"] <= s["hbm_bytes"]


def test_quick_start(tmp_path):
    raw = dict(hidden_size=128, num_attention_heads=4, num_hidden_layers=2, vocab_size=128)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    dest = tmp_path / "demo"
    assert (
        main(
            [
                "estimate",
                str(tmp_path),
                "--gpu",
                "B200",
                "--gpus",
                "2",
                "--storage-layout",
                "native",
                "-o",
                str(dest),
            ]
        )
        == 0
    )
    summary = json.loads((dest / "summary.json").read_bytes())
    assert summary["estimate"]["tps_gpu"] > 0 and (dest / "report.html").exists()
    assert json.loads((dest / "case.json").read_bytes())["hardware"]["use_curves"] is False
    with patch("parallel_planner.quick.urlopen", return_value=BytesIO(json.dumps(raw).encode())) as get:
        assert hub("a/model", "abc")["hidden"] == 128
        assert get.call_args.args[0].endswith("/resolve/abc/config.json")
    with pytest.raises(ValueError):
        hub("bad/../../url")
    with patch(
        "parallel_planner.quick.urlopen",
        return_value=BytesIO(json.dumps(dict(raw, num_hidden_layers=9999999)).encode()),
    ):
        with pytest.raises(ValueError):
            hub("a/model")
