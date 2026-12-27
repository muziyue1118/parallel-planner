"""Storage arithmetic by hand, independent of logs, job IDs and labels."""

import unittest

from parallel_planner.nano_memory import nano_lengths, nano_memory


def scenario(pp=1, dp=1, tp=1, zero=0, kv=4):
    model = dict(
        hidden=64, ffn=128, heads=4, kv_heads=kv, vocab=256, tied=True, layers=[{} for _ in range(6)]
    )
    config = dict(model=model, hardware=dict(reserve_gb=0), training=dict(seq=128))
    strategy = dict(pp=pp, tp=tp, dp=dp, mbs=2, zero=zero, microbatches=8)
    return config, strategy


class NanotronTests(unittest.TestCase):
    def test_partial_head_stage(self):
        c, s = scenario(pp=8)
        c["model"].update(hidden=2048, ffn=8192, vocab=131072, layers=[{}] * 16)
        self.assertEqual(nano_lengths(c, s), [3, 3, 3, 3, 2, 1, 1, 0])
        self.assertEqual(nano_lengths(c, dict(s, pp=4)), [5, 5, 5, 1])
        self.assertEqual(nano_lengths(c, dict(s, pp=2)), [10, 6])
        stages = nano_memory(c, s)["stages"]
        self.assertEqual(stages[-1]["params"], 2048 * 131072 + 2048)
        self.assertEqual(stages[-1]["live_tape_bytes"], 0)
        self.assertEqual(stages[0]["inflight"], 8)
        self.assertEqual(stages[-1]["inflight"], 1)

    def test_pp_counts_conserved(self):
        for pp in range(1, 11):
            c, s = scenario(pp=pp)
            values = nano_lengths(c, s)
            self.assertEqual(len(values), pp)
            self.assertEqual(sum(values), 6)
            self.assertGreaterEqual(min(values), 0)
        with self.assertRaises(ValueError):
            nano_lengths(*scenario(pp=11))

    def test_tied_endpoint_and_replicated_norm(self):
        c, s = scenario(tp=2)
        y = nano_memory(c, s)
        unit = (4 * 64**2 + 3 * 64 * 128) // 2 + 2 * 64
        self.assertEqual(y["stages"][0]["params"], 6 * unit + 64 * 256 // 2 + 64)
        stages = nano_memory(c, dict(s, pp=2, lengths=[1, 5]))["stages"]
        self.assertEqual(stages[0]["params"], unit + 64 * 256 // 2)
        self.assertEqual(stages[1]["params"], 5 * unit + 64 * 256 // 2 + 64)

    def test_optimizer_window_uses_full_fp32_grad_and_flatten(self):
        c, s = scenario(tp=2, dp=4, zero=1)
        y = nano_memory(c, s)
        a = y["stages"][0]
        p = a["params"]
        self.assertEqual(a["resident"]["fp32_grad"], p * 4)
        self.assertEqual(a["resident"]["master"] + a["resident"]["adam_moments"], p * 3)
        self.assertEqual(a["resident"]["ddp_bucket"], 0)
        self.assertEqual(y["reported_alloc_bytes"], a["state_bytes"] + p * 4 + p // 2)
        ddp = nano_memory(c, dict(s, zero=0))["stages"][0]
        self.assertEqual(ddp["resident"]["ddp_bucket"], p * 2)
        self.assertEqual(ddp["phases"]["optimizer"], ddp["state_bytes"])

    def test_each_parameter_is_sliced_separately(self):
        c, s = scenario(dp=3, zero=1)
        p = nano_memory(c, s)["stages"][0]
        self.assertGreater(p["owned_params"], (p["params"] + 2) // 3)

    def test_logits_and_switched_measurement_window(self):
        c, s = scenario(tp=2)
        base = nano_memory(c, s)
        x = base["stages"][0]
        rows = 2 * 128
        self.assertEqual(
            x["phases"]["loss"],
            x["state_bytes"]
            + x["live_tape_bytes"]
            + 4 * rows * 64 // 2
            + 4 * rows // 2
            + 8 * rows * 256 // 2,
        )
        c["hardware"]["reserve_gb"] = 1
        alt = nano_memory(c, s)
        self.assertEqual(alt["peak_bytes"] - base["peak_bytes"], 10**9)
        self.assertEqual(alt["reported_alloc_bytes"], base["reported_alloc_bytes"])

    def test_qkv_storage_alias_and_mlp(self):
        m = nano_memory(*scenario(tp=2))
        g = nano_memory(*scenario(tp=2, kv=2))
        self.assertEqual(m["activation_per_layer"]["mha_view_retention"], 2 * 2 * 256 * 64 // 2)
        self.assertEqual(g["activation_per_layer"]["mha_view_retention"], 0)
        self.assertEqual(g["activation_per_layer"]["swiglu"], 4 * 2 * 256 * 128 // 2)
        self.assertEqual(m["stages"][0]["resident"]["tp_buffers"], 2 * 2 * 256 * 64)

    def test_workspace_and_probe_are_distinct(self):
        c, s = scenario(dp=8)
        c["hardware"]["gpu"] = "H100"
        x = nano_memory(c, s)
        self.assertEqual(x["bandwidth_probe_bytes"], 11 * 2**29)
        c["hardware"]["nanotron_cublas_workspace_bytes"] = 0
        y = nano_memory(c, s)
        self.assertEqual(x["reported_alloc_bytes"] - y["reported_alloc_bytes"], 64 * 2**20)
        self.assertEqual(x["peak_bytes"] - y["peak_bytes"], 64 * 2**20)

    def test_scenarios_monotone(self):
        for pp in range(1, 8):
            for tp in (1, 2, 4):
                for dp in (1, 3, 8):
                    for zero in (0, 1):
                        c, s = scenario(pp, dp, tp, zero)
                        x = nano_memory(c, s)
                        for st in x["stages"]:
                            self.assertLessEqual(st["optimistic_bytes"], st["peak_bytes"])
                            self.assertLessEqual(st["peak_bytes"], st["conservative_bytes"])
                            self.assertEqual(st["peak_allocated_bytes"], max(st["phases"].values()))

    def test_unsupported_shapes_fail(self):
        c, s = scenario(tp=4, kv=2)
        with self.assertRaises(ValueError):
            nano_memory(c, s)
        with self.assertRaises(ValueError):
            nano_memory(*scenario(zero=2))
        with self.assertRaises(ValueError):
            nano_memory(c, dict(s, tp=1, lengths=[2]))


if __name__ == "__main__":
    unittest.main()
