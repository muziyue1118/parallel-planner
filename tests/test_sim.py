"""Analytic fixtures independent of calibration curves or real GPUs."""

import unittest
from unittest.mock import patch

from parallel_planner.config import normalize
from parallel_planner.search import prepare
from parallel_planner.sim import Timeline, simulate


def fixture(p=4, m=8, schedule="1f1b", vp=1, **kwargs):
    c = dict(
        model={},
        cross_layer_dependencies=[],
        hardware=dict(
            gpu="H100",
            gpus=p,
            per_node=8,
            nics=8,
            mode="ideal",
            hbm_gb=80,
            reserve_gb=0,
            hbm_tbps=3.0,
            pcie_gbps=64,
            nic_gbps=50,
            nvlink_gbps=450,
            oversubscription=1,
            intra_us=0,
            inter_us=0,
        ),
    )
    s = dict(
        pp=p,
        microbatches=m,
        vp=vp,
        tp=1,
        cp=1,
        dp=1,
        ep=1,
        etp=1,
        edp=1,
        schedule=schedule,
        lengths=[1] * (p * vp),
        zero=0,
        offload=False,
        placement="compact",
        overlap=True,
        bucket_mb=128,
        collective="ring",
    )
    s.update(kwargs)
    return c, s


def evaluate(c, s, **costs):
    x = dict(f=1.0, b=0.5, w=0.5, act=1, scratch=0, pp_bytes=0)
    x.update(costs)
    with patch("parallel_planner.sim.describe", return_value=[x] * sum(s["lengths"])):
        return simulate(c, s, detail=True)


def cross(edges, route="direct", pp=2):
    c = normalize(
        dict(
            model=dict(layers=4, hidden=128, heads=2, ffn=256, vocab=1024),
            hardware=dict(gpus=pp, mode="ideal", reserve_gb=0),
            training=dict(global_batch=1, seq=256),
            strategy=dict(pp=pp, cross=route, zero=0),
            cross_layer_dependencies=edges,
        )
    )
    return simulate(c, prepare(c), detail=True)


class SimulationTests(unittest.TestCase):
    def test_pipeline_formula_and_lifetimes(self):
        for schedule, peaks in (("1f1b", [4, 3, 2, 1]), ("gpipe", [8] * 4)):
            r = evaluate(*fixture(schedule=schedule))
            self.assertEqual(r["time"], (8 + 4 - 1) * (1 + 0.5 + 0.5))
            self.assertEqual(r["stage_peaks"], peaks)
            self.assertEqual(r["time"], r["zero_time"])
            self.assertEqual(r["time"], r["serial_time"])
            self.assertEqual([e["kind"] for e in r["events"]].count("W"), 32)

    def test_fixed_order_virtual_cycles_and_tails(self):
        r = evaluate(*fixture(m=16, schedule="interleaved", vp=2))
        self.assertEqual(r["stage_peaks"], [11, 9, 7, 5])
        self.assertEqual(r["time"], 2 * (16 * 2 + 4 - 1))
        for mode in ("interleaved", "combined"):
            for m in (2, 5, 8, 13):
                r = evaluate(*fixture(m=m, schedule=mode, vp=3))
                self.assertEqual(len(r["events"]), m * 4 * 3 * 3)
                self.assertTrue(r["checks"]["dependencies"])

    def test_w_can_be_deferred_and_credit_bounded(self):
        r = evaluate(*fixture(schedule="zero_bubble", m=32))
        self.assertLess(r["time"], (32 + 4 - 1) * 2)
        self.assertLessEqual(r["peak_bytes"], 8)
        d = evaluate(*fixture(schedule="dualpipe", m=32), state=100, dp_bytes=4)
        self.assertEqual(d["state_bytes"], [200] * 4)
        self.assertLessEqual(d["peak_bytes"], 205)
        self.assertEqual(d["traffic"]["mirror"], 16)
        layers = {(e["stage"], e["mb"]): e["name"] for e in d["events"] if e["kind"] == "F"}
        self.assertEqual(layers[0, 0], "F L0")
        self.assertEqual(layers[0, 1], "F L3")

    def test_peak_includes_workspace_and_reserve(self):
        c, s = fixture(p=1)
        c["hardware"].update(hbm_gb=1, reserve_gb=0.25)
        r = evaluate(c, s, state=7e8, act=3e7, scratch=4e7)
        self.assertFalse(r["feasible"])
        self.assertEqual(r["peak_bytes"], 1.02e9)

    def test_memory_series_retains_short_spikes(self):
        r = evaluate(*fixture(p=2, m=128), act=100, scratch=400, state=50, w=1e-7)
        for stage, points in enumerate(r["memory_series"]):
            self.assertLessEqual(len(points), 200)
            self.assertEqual(points, sorted(points))
            self.assertEqual(max(x[1] for x in points), r["stage_peaks"][stage])
            self.assertEqual(sum(r["memory_at_peak"][stage].values()), r["stage_peaks"][stage])

    def test_branch_transfer_reuse_and_gradients(self):
        edges = [
            dict(src=0, dst=j, kind="custom", elements=1024, bytes_per_element=2, grad=True) for j in (2, 3)
        ]
        x = cross(edges)
        self.assertEqual(x["traffic"]["cross"], 2048)
        self.assertEqual(x["traffic"]["cross_grad"], 4096)
        finish = max(e["end"] for e in x["events"] if e["kind"] == "cross_grad")
        start = next(e["start"] for e in x["events"] if e["name"] == "B L0")
        self.assertGreaterEqual(start, finish)
        with self.assertRaises(ValueError):
            cross(edges, "local")

    def test_remote_relay_offload_and_recompute(self):
        e = [dict(src=0, dst=3, kind="score", grad=False, k=8)]
        direct = cross(e, pp=4)
        size = 2 * 2 * 256 * 256
        self.assertEqual(direct["traffic"]["cross"], size)
        self.assertEqual(cross(e, "relay", 4)["traffic"]["cross"], 3 * size)
        spill = cross(e, "offload")
        self.assertGreaterEqual(max(spill["host_peaks"]), size)
        self.assertEqual(spill["traffic"]["pcie"], 2 * size)
        self.assertEqual(cross(e, "stream")["traffic"]["cross"], size)
        regen = cross(e, "recompute")
        self.assertLess(regen["traffic"]["cross"], size)
        self.assertIn("recompute", {x["kind"] for x in regen["events"]})

    def test_multi_source_selection_barrier(self):
        # Key 2 wins the sum, yet is missing from both local top-1 sets.
        a, b = [0.5, 0.1, 0.4], [0.1, 0.5, 0.4]
        self.assertEqual(max(range(3), key=lambda k: a[k] + b[k]), 2)
        self.assertEqual({a.index(max(a)), b.index(max(b))}, {0, 1})
        edges = [
            dict(
                sources=[0, 1], dst=3, kind="probability", k=1, grad=False, aggregation="sum", group="index"
            )
        ]
        x = cross(edges)
        joint = [e for e in x["events"] if e["kind"] == "combine"]
        self.assertEqual(len(joint), 1)
        transfers = [e for e in x["events"] if e["kind"] == "cross"]
        self.assertEqual(len(transfers), 2)
        self.assertGreaterEqual(joint[0]["start"], max(e["end"] for e in transfers))
        self.assertNotIn("cross_grad", x["traffic"])

    def test_zero_volume_and_bucket_ownership(self):
        # FP32 gradient=400 bytes, BF16 weight=200 bytes, two replica ranks.
        for zero, expected in [(0, 400), (1, 300), (2, 2 * 200 + 100), (3, 2 * (200 + 2 * 100))]:
            c, s = fixture(p=1, m=2, dp=2, zero=zero)
            c["hardware"]["gpus"] = 2
            r = evaluate(c, s, dp_bytes=400)
            self.assertEqual(r["traffic"]["dp"], expected)
            self.assertGreaterEqual(r["serial_time"], r["time"])
            self.assertGreaterEqual(r["time"], r["zero_time"])

    def test_piecewise_contention_and_counterfactuals(self):
        # 10 s work. Communication starts at t=2 and lasts 4 s. At half speed,
        # 2 s of extra compute are exposed; stale preemption timestamps must not win.
        g = Timeline(2, dict(mode="ideal", hbm_tbps=1, comm_sm_fraction=0.5))
        g.node(0, 0, "F", "compute", 10, [], (0, 0))
        pre = g.node(1, 0, "F", "pre", 2, [], (0, 0))
        g.node(1, 0, "pp", "send", 4, [pre], (0, 0), "nic", 1, 0)
        r = g.run(True, True)
        self.assertEqual((r["zero_time"], r["time"], r["serial_time"]), (10, 12, 14))
        self.assertEqual(r["contention_time"][0], 2)

    def test_shared_link_blocks_even_without_compute(self):
        g = Timeline(3)
        for stage in (0, 1):
            g.node(stage, 0, "cross", "transfer", 2, [], (1, stage), "nic", 100, 2)
        r = g.run(True, True)
        self.assertEqual(r["time"], 4)
        self.assertEqual(r["zero_time"], 0)

    def test_reject_cycle(self):
        g = Timeline(1)
        g.node(0, 0, "F", "self-loop", 1, [0], (0, 0))
        with self.assertRaisesRegex(ValueError, "cyclic"):
            g.run(True, False)


if __name__ == "__main__":
    unittest.main()
