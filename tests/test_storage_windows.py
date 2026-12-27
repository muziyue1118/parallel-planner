"""Independent arithmetic tests. No engine or observations required."""
import copy
from pathlib import Path
import json
import unittest

from tools.storage_windows import examples, windows


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.data = {x["id"]:x["config"] for x in examples()}

    def test_nonadditive_adam(self):
        cfg = self.data["qw7"]
        r = windows(cfg, layout="native_adamw", qkv_bias=True)
        p = 7721324544
        self.assertEqual(r["parameters"], p)
        self.assertEqual(r["totals_bytes"]["update"], 10*p)
        self.assertEqual(r["totals_bytes"]["loss"], 8*p + 2*512*4096*32 + 8*512*151936)
        self.assertFalse(r["window_exceeds_capacity"])
        self.assertTrue(r["window_plus_reserve_exceeds_capacity"])
        self.assertEqual(r["free_with_reserve_bytes"], 80*10**9-3*10**9-10*p)
        other = windows(cfg, layout="native_adamw", qkv_bias=True, foreach=False)
        self.assertEqual(other["totals_bytes"]["update"], 8*p)
        self.assertEqual(other["largest_window"], "loss")

    def test_gqa_eager(self):
        r = windows(self.data["seis4"], layout="eager_autocast", cold=True, foreach=False)
        self.assertEqual(r["parameters"], 113271552)
        w = r["windows_bytes"]["loss"]
        self.assertEqual(w["previous_moments"], 0)
        self.assertEqual(w["saved_blocks"], 16*4*4096*(34*768+8*2048+8+4*12))
        self.assertEqual(w["nll_copy"], 2**30)
        self.assertEqual(w["bf16_matrix_casts"], 2*(113271552-33*768))
        large = windows(self.data["seis8"], layout="eager_autocast", cold=True)
        self.assertGreater(large["window_gib"], 24)
        self.assertEqual(large["windows_bytes"]["loss"]["saved_blocks"], 2*w["saved_blocks"])

    def test_options_not_names(self):
        cfg = copy.deepcopy(self.data["seis4"])
        flags = dict(layout="eager_autocast", cold=True)
        original = windows(cfg, **flags)
        cfg["model"]["name"] = "unrelated"
        self.assertEqual(windows(cfg, **flags), original)
        cfg["strategy"]["tp"] = 2
        with self.assertRaises(ValueError):
            windows(cfg, **flags)

    def test_report(self):
        p = Path(__file__).resolve().parents[1] / "reports/storage_windows.json"
        report = json.loads(p.read_bytes())
        self.assertFalse(report["complete_peak"])
        self.assertEqual(report["rows"], [dict(id=x["id"], **windows(x["config"], **x["options"]))
                                          for x in examples()])


if __name__ == "__main__":
    unittest.main()
