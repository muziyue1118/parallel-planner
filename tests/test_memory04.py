"""Synthetic invariants for explicit peak windows. No external observations."""

from copy import deepcopy
import unittest
from parallel_planner.api import replay, solve
from parallel_planner.config import load
from parallel_planner.search import prepare
from parallel_planner.memory04 import _coalesce, _maxgroup, evaluate, screen


def toy(**storage):
    return dict(
        model=dict(hidden=512, heads=8, kv_heads=2, layers=4, vocab=8000, ffn=2048, tied=True),
        hardware=dict(gpu="H100", gpus=2, use_curves=False, reserve_gb=1),
        training=dict(seq=1024, global_batch=8, precision="bf16", storage=storage),
        strategy=dict(mbs=4, zero=0),
    )


class StorageWindows(unittest.TestCase):
    def test_default_path_is_unchanged(self):
        c = toy()
        del c["training"]["storage"]
        self.assertNotIn("storage_windows", replay(c))
        cfg = load(c)
        s = prepare(cfg)
        self.assertIsNone(evaluate(cfg, s, {}))
        snap = deepcopy(cfg)
        self.assertEqual(len(screen(cfg, s, replay(c, False))), 3)
        self.assertEqual(cfg, snap)

    def test_parameter_owner_dtype(self):
        s = 512
        P = (2 * s * s + 2 * s * 128 + 3 * s * 2048 + 2 * s) * 4 + s * 8000 + s
        for layout, width in (("native", 8), ("mixed", 18), ("autocast", 16)):
            result = replay(toy(layout=layout))
            w = result["storage_windows"]
            self.assertEqual(w["parameters"], P)
            self.assertEqual(w["steady_state_bytes"], width * P)
            self.assertEqual(result["peak_bytes"], w["reserve_bytes"] + max(w["phases"].values()))
            self.assertEqual(result["stage_peaks"], [result["peak_bytes"]])
            self.assertEqual(sum(result["memory_at_peak"][0].values()), result["peak_bytes"])

    def test_bias_and_norm(self):
        c = toy(layout="autocast", norm="layernorm", linear_bias=True, position_embeddings=1024)
        c["model"]["ffn_kind"] = "gelu"
        c["model"]["kv_heads"] = 8
        p = (4 * 512**2 + 2 * 512 * 2048 + 4 * 512 + 5 * 512 + 2048) * 4 + 2 * 512 + 512 * (1024 + 8000)
        self.assertEqual(replay(c)["storage_windows"]["parameters"], p)

    def test_expand_and_fuse_conservation(self):
        a = replay(toy(layout="autocast", expand_kv=True))["storage_windows"]
        b = replay(toy(layout="autocast", fused_qkv=True, fused_gate_up=True))["storage_windows"]
        self.assertEqual(a["parameters"], b["parameters"])
        x, y = a["first_layer_tape"], b["first_layer_tape"]
        self.assertEqual(x["attention"] - y["attention"], 4 * 4096 * (512 - 128))
        self.assertEqual(x["linear_inputs"] - y["linear_inputs"], 6 * 4096 * 512)

    def test_recompute(self):
        c = toy(layout="autocast")
        c["strategy"]["recompute"] = "full"
        w = replay(c)["storage_windows"]
        self.assertEqual(w["components"]["all_tapes"], 4 * 4096 * 512 * 4)
        self.assertGreater(
            w["phases"]["decoder_backward"], w["resident_bytes"] + w["components"]["all_tapes"]
        )

    def test_ce_lifetime(self):
        a = replay(toy(layout="autocast", cold=True))["storage_windows"]
        b = replay(toy(layout="autocast", cold=True, ce="chunked", ce_chunk_rows=64))["storage_windows"]
        self.assertEqual(a["components"]["ce_backward"], 3 * 4 * 4096 * 8000)
        self.assertEqual(
            a["phases"]["loss_backward"] - b["phases"]["loss_backward"], 14 * (4096 - 64) * 8000
        )
        self.assertEqual(a["phases"]["update"], b["phases"]["update"])

    def test_optimizer(self):
        a = replay(toy(layout="native", update="foreach"))["storage_windows"]
        b = replay(toy(layout="native", update="fused"))["storage_windows"]
        self.assertEqual(a["phases"]["update"] - b["phases"]["update"], 2 * a["parameters"])
        self.assertEqual(a["phases"]["loss"], b["phases"]["loss"])

    def test_reduction(self):
        self.assertEqual(_coalesce([6, 6], 10, 2), 0)
        self.assertEqual(_coalesce([5, 5], 10, 2), 12)
        self.assertEqual(_maxgroup([6, 6, 9], 10), 12)
        a = toy(layout="mixed", reduce_bucket_elements=500000, overlap_buckets=1)
        a["strategy"]["zero"] = 3
        b = deepcopy(a)
        b["training"]["storage"]["overlap_buckets"] = 3
        self.assertEqual(replay(b)["peak_bytes"] - replay(a)["peak_bytes"], 2 * 500000 * 2)
        self.assertGreater(replay(a)["storage_windows"]["components"]["reduce_temporary"], 0)

    def test_admission(self):
        c = toy(layout="autocast")
        a = replay(c)["storage_windows"]
        c["hardware"]["hbm_gb"] = a["peak_allocated_bytes"] / 1e9 + 0.9
        c["hardware"]["reserve_gb"] = 1
        r = replay(c)
        self.assertFalse(r["feasible"])
        self.assertTrue(r["memory_risk"])
        self.assertTrue(r["storage_windows"]["reserve_only_rejection"])
        self.assertFalse(r["storage_windows"]["over_allocated_capacity"])
        c["hardware"]["reserve_gb"] = 0
        self.assertTrue(replay(c)["feasible"])

    def test_policy(self):
        c = toy(layout="mixed", reduce_bucket_elements=50000000, prefetch_elements=1000000)
        c["strategy"]["zero"] = 3
        a = replay(c)
        c["training"]["storage"]["policy"] = "conservative"
        b = replay(c)
        self.assertEqual(a["peak_bytes"], b["peak_bytes"])
        self.assertGreater(b["admission_bytes"], a["admission_bytes"])
        self.assertEqual(b["admission_bytes"], b["storage_windows"]["conservative_bytes"])

    def test_input_guards_and_search(self):
        for fields in (
            dict(layout="other"),
            dict(cold=1),
            dict(typo=0),
            dict(ce="chunked"),
            dict(overlap_buckets=0),
        ):
            with self.assertRaises(ValueError):
                replay(toy(**fields))
        c = toy(layout="native")
        c["search"] = dict(grid=dict(tp=[1, 2]))
        out = solve(c)
        self.assertEqual(out["tried"], 1)
        self.assertEqual(out["status"], "PROVEN_OPTIMAL")
