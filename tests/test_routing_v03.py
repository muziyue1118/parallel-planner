import random
import unittest
from pathlib import Path
from parallel_planner.config import load
from parallel_planner.grouped import makespan
from parallel_planner.api import replay, solve
from parallel_planner.search import grid
from parallel_planner.sim import Timeline


class ExpertTests(unittest.TestCase):
    def setUp(self):
        self.c = load(Path(__file__).resolve().parents[1] / "examples/route_trace.yaml")
        self.o = self.c["training"]["routing"]
        self.s = self.c["strategy"]

    def route(self):
        return replay(self.c)["expert_routing"][0]

    def test_placement(self):
        r = self.route()
        self.assertEqual(r["peak_ratio"], 3)
        self.assertEqual(r["matrix"][0], [1536, 256, 128, 128])
        self.assertEqual([x["records"] for x in r["legs"]], [1536, 3072])
        self.s.update(expert_order=[0, 4, 1, 5, 2, 6, 3, 7])
        a = self.route()
        self.assertEqual(a["peak_ratio"], 1.625)
        self.assertEqual(sum(a["loads"]), sum(r["loads"]))
        self.assertLess(a["wire_seconds"], r["wire_seconds"])

    def test_mass_and_correlations(self):
        self.o.update(mode="uniform")
        a = self.route()
        self.assertGreater(a["peak_ratio"], 1)
        self.assertAlmostEqual(sum(a["loads"]), 4 * 1024 * 2)
        self.assertAlmostEqual(a["rank_variance"], 2048 * 0.75 * 6 / 7)
        self.o.update(correlated_tokens=64)
        self.assertGreater(self.route()["peak_ratio"], a["peak_ratio"])
        self.o.update(mode="balanced")
        self.assertEqual(self.route()["peak_ratio"], 1)

    def test_probs_vs_trace(self):
        a = self.route()
        self.o.update(
            mode="probabilities", expert_probabilities=[v / 2048 for v in self.o["assignment_counts"][0]]
        )
        self.assertEqual(a["counts"], self.route()["counts"])
        self.o.update(expert_probabilities=[1] + [0] * 7)
        with self.assertRaises(ValueError):
            self.route()

    def test_invalid(self):
        self.o["assignment_counts"][2][0] += 1
        with self.assertRaises(ValueError):
            self.route()
        self.o.update(mode="balanced")
        self.s.update(expert_order=[0] * 8)
        with self.assertRaises(ValueError):
            self.route()
        del self.s["expert_order"]
        self.s.update(ep_chunks=33)
        with self.assertRaises(ValueError):
            self.route()

    def test_padding_site(self):
        self.o.update(pad_multiple=256)
        a = self.route()
        self.o.update(pad_before_dispatch=True, count_exchange="alltoall_int32")
        b = self.route()
        self.assertEqual(a["counts"], b["counts"])
        self.assertEqual(b["wire_matrix"][0], [1536, 512, 512, 512])
        self.assertGreater(b["padding"], a["padding"])
        self.assertEqual(b["legs"][1]["meta_bytes"], 2 * 4 * 2)
        self.assertEqual(b["legs"][1]["dispatch"]["bytes"], 3072 * (1024 * 2 + 4))
        self.o.update(mode="uniform")
        r = self.route()
        self.assertGreater(r["padding"], 0.25)
        self.assertLess(r["padding"], 0.75)

    def test_distinct_topk(self):
        for l in self.c["model"]["layers"]:
            l["topk"] = 8
        self.o.update(mode="uniform")
        self.assertEqual(self.route()["rank_variance"], 0)
        self.assertEqual(self.route()["peak_ratio"], 1)

    def test_wire_phases(self):
        r = replay(self.c)
        profile = r["expert_routing"][0]
        self.assertAlmostEqual(
            r["traffic"]["ep"],
            16 * 2 * sum(leg[d]["bytes"] for leg in profile["legs"] for d in ("dispatch", "combine")),
        )
        self.s["recompute"] = "full"
        z = replay(self.c)
        for k, ratio in (("ep", 1.5), ("ep_meta", 2)):
            self.assertAlmostEqual(z["traffic"][k] / r["traffic"][k], ratio)
        self.assertFalse(z["bound_violation"])

    def test_fp8(self):
        self.c["training"]["precision"] = "fp8"
        ops = replay(self.c)["operator_costs"][0]["operators"]
        self.assertIn("expert conversions", [x["name"] for x in ops])
        self.o["expert_precision"] = "bf16"
        self.assertNotIn(
            "expert conversions", [x["name"] for x in replay(self.c)["operator_costs"][0]["operators"]]
        )

    def test_single_domain_empty_exchange(self):
        self.o.update(assignment_counts=[[1024 if j // 2 == i else 0 for j in range(8)] for i in range(4)])
        r = replay(self.c)
        self.assertEqual(r["traffic"].get("ep", 0), 0)
        self.assertGreater(r["traffic"]["ep_meta"], 0)

    def test_persistent_reference(self):
        gen = random.Random(52)
        for _ in range(200):
            workers = gen.randint(1, 16)
            probs = [(gen.randint(0, 100), gen.randint(1, 11)) for _ in range(gen.randint(1, 18))]
            for sort in [True, False]:
                pairs = sorted(probs, key=lambda x: -x[1]) if sort else probs
                work = [v for n, v in pairs for _ in range(n)]
                self.assertEqual(
                    makespan(probs, workers, sort), max(sum(work[i::workers]) for i in range(workers))
                )

    def test_mismatched_trace_grid(self):
        self.c["search"]["grid"] = {"ep": [1, 2, 4]}
        a = solve(self.c)
        self.assertEqual(a["tried"], 1)
        self.assertEqual(sum(a["rejected"].values()), 2)

    def test_joint_rates(self):
        for hbm, ideal, expected in ((0, False, 12), (1, False, 14), (1, True, 10)):
            g = Timeline(
                1,
                dict(
                    mode="calibrated",
                    hbm_tbps=1,
                    sms=8,
                    ep_sms=4,
                    bw_efficiency=1,
                    sharing="independent" if ideal else "joint",
                ),
            )
            g.node(0, 0, "F", "compute", 10, [], (0,), hbm_bytes=hbm * 1e13)
            g.node(0, 0, "ep", "dispatch", 4, [], (1,), "nvlink", hbm * 2e12)
            r = g.run(True, True)
            self.assertAlmostEqual(r["time"], expected)
            self.assertAlmostEqual(r["slowdown_seconds_by_kind"]["ep"], expected - 10)

    def test_explicit_grid(self):
        domain, n, item = grid(self.c)
        reference = []
        for i in range(n):
            value = replay(dict(self.c, strategy={**self.s, **item(i)}))
            self.assertFalse(value["bound_violation"])
            self.assertTrue(value["checks"]["dependencies"])
            reference.append(value["time"])
        result = solve(self.c)
        self.assertEqual(result["status"], "PROVEN_OPTIMAL")
        self.assertEqual(n, 36)
        self.assertAlmostEqual(min(reference), result["best"]["time"])
        self.assertLess(min(reference), replay(self.c)["time"])

    def test_partial_sharding(self):
        self.o.update(mode="uniform")
        self.s.update(ep=2, zero=3, dense_shard_size=2, shard_order="ep_first", replica_per_tensor=True)
        a = replay(self.c)
        self.assertGreater(a["traffic"]["replica"], 0)
        self.assertGreater(a["slowdown_seconds_by_kind"]["dp"], 0)
        self.c["training"]["master_bytes"] = 2
        b = replay(self.c)
        self.assertLess(b["state_bytes"][0], a["state_bytes"][0])
        self.s.update(dense_shard_size=3)
        with self.assertRaises(ValueError):
            replay(self.c)
