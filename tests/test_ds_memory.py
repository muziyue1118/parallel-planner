"""Megatron-DeepSpeed profile checks use synthetic sizes and source invariants."""

import unittest

from parallel_planner.ds_memory import _optimizer_layout, ds_lengths, ds_memory


def scenario(pp=3, dp=4, tp=2, blocks=10, batches=8, recompute="full"):
    model = dict(
        hidden=64,
        ffn=256,
        heads=8,
        kv_heads=8,
        vocab=512,
        tied=True,
        ffn_kind="gelu",
        layers=[{} for _ in range(blocks)],
    )
    c = dict(model=model, hardware=dict(reserve_gb=0), training=dict(seq=128))
    s = dict(
        pp=pp,
        tp=tp,
        dp=dp,
        zero=1,
        mbs=2,
        microbatches=batches,
        sp=False,
        schedule="1f1b",
        recompute=recompute,
    )
    return c, s


class DeepSpeedMemoryTests(unittest.TestCase):
    def test_type_partitions_and_overrides(self):
        c, s = scenario()
        self.assertEqual(ds_lengths(c, s), [3, 4, 3])
        c["training"]["pp_partition_method"] = "type:transformer"
        self.assertEqual(ds_lengths(c, s), [4, 4, 2])
        c, s = scenario(pp=4, blocks=7)
        with self.assertRaises(ValueError):
            ds_lengths(c, s)
        s["lengths"] = [1, 3, 2, 1]
        self.assertEqual(ds_memory(c, s)["lengths"], s["lengths"])
        for wrong in ([0, 3, 2, 2], [1, 2, 3], [1, 1, 1, 1]):
            with self.assertRaises(ValueError):
                ds_memory(c, dict(s, lengths=wrong))

    def test_tp_bias_norm_replication_and_optimizer(self):
        c, s = scenario()
        first, middle, last = ds_memory(c, s)["stages"]
        h = 64
        block = 12 * h * h // 2 + 6 * h + 7 * h // 2
        endpoint = 512 * h // 2 + 2 * h
        self.assertEqual(middle["params"], 4 * block)
        self.assertEqual(first["params"], 3 * block + endpoint)
        self.assertEqual(last["params"], first["params"])
        r = middle["resident"]
        p = middle["params"]
        self.assertEqual(r["bf16_params"], 2 * p)
        self.assertEqual(r["fp32_grad"], 4 * p)
        self.assertEqual(r["master"] + r["adam_moments"], 12 * p // 4)
        self.assertEqual(middle["bf16_grad_bytes"], 2 * p)
        self.assertEqual(middle["fp32_cast_bytes"], 4 * (64 * 256 // 2))
        self.assertEqual(last["fp32_cast_bytes"], 4 * (512 * 64 // 2))
        self.assertEqual(
            middle["phases"]["startup"], 9 * p + r["alibi"] + r["attention_mask"]
        )
        c["training"]["embed_layernorm"] = False
        other = ds_memory(c, s)["stages"]
        self.assertEqual(other[0]["params"], first["params"] - 2 * h)
        self.assertEqual(other[-1]["params"], last["params"])

    def test_tied_head_shared_only_within_same_rank(self):
        c, s = scenario(pp=1)
        tied = ds_memory(c, s)["stages"][0]
        c["model"]["tied"] = False
        untied = ds_memory(c, s)["stages"][0]
        self.assertEqual(untied["params"] - tied["params"], 512 * 64 // 2)
        self.assertEqual(tied["retained_input_bytes"], 0)
        self.assertEqual(tied["resident"]["pp_receive"], 0)

    def test_reduce_appends_whole_flat_tensors(self):
        # Exactly at the threshold the next group must still join this bucket.
        layout = _optimizer_layout(
            [500_000_000, 16, 600_000_000], 8, 500_000_000, False
        )
        x, y = layout["reduce_buckets"]
        self.assertEqual(x["elements"], 500_000_016)
        self.assertEqual(x["flat_bytes"], 4 * 500_000_016)
        self.assertEqual(x["cast_bytes"], 2 * 500_000_016)
        self.assertEqual(y["flat_bytes"], 0)
        self.assertEqual(y["cast_bytes"], 2 * 600_000_000)
        self.assertEqual(layout["reduce_workspace_bytes"], 6 * 500_000_016)
        fp32 = _optimizer_layout([500_000_016, 650_000_000, 16], 8, 500_000_000, True)
        self.assertEqual(fp32["reduce_workspace_bytes"], 0)

    def test_allgather_floor_and_last_shard(self):
        layout = _optimizer_layout([101, 5, 8], 4, 32, False)
        self.assertEqual(layout["aligned_groups"], [104, 8, 8])
        # 104//32=3 calls covering 32+32+40 elements, plus two tiny groups.
        self.assertEqual(layout["allgather_calls"], 5)
        self.assertEqual(layout["allgather_workspace_bytes"], 2 * 40)
        self.assertEqual(layout["reduce_workspace_bytes"], 6 * (104 + 8 + 8))

    def test_pipeline_live_intervals(self):
        c, s = scenario()
        first, middle, last = ds_memory(c, s)["stages"]
        hidden = 2 * 2 * 128 * 64
        self.assertEqual([p["inflight"] for p in (first, middle, last)], [3, 2, 1])
        self.assertEqual([p["slots"] for p in (first, middle, last)], [4, 3, 2])
        micro = 4 * hidden + hidden // 2
        self.assertEqual(middle["live_tape_bytes"], 2 * micro)
        self.assertEqual(middle["resident"]["pp_receive"], hidden)
        self.assertEqual(middle["backward_io_bytes"], 4 * hidden + hidden // 2)
        self.assertEqual(
            middle["phases"]["accumulated_grad"],
            middle["state_bytes"]
            + micro
            + 2 * middle["params"]
            + middle["fp32_cast_bytes"]
            + middle["backward_io_bytes"],
        )
        self.assertEqual(last["output_slots_bytes"], 2 * 4 * 2 * 128 * 512 // 2)
        self.assertEqual(last["retained_input_bytes"], 2 * 2 * hidden)
        self.assertEqual(
            last["phases"]["gradient_reduction"],
            last["state_bytes"]
            + last["bf16_grad_bytes"]
            + last["output_slots_bytes"]
            + last["retained_input_bytes"]
            + last["optimizer_layout"]["reduce_workspace_bytes"],
        )
        one = ds_memory(c, dict(s, microbatches=1))["stages"][2]
        self.assertEqual(one["retained_input_bytes"], 2 * hidden)
        self.assertEqual(one["output_slots_bytes"], last["output_slots_bytes"] // 2)

    def test_before_first_backward_there_is_no_previous_gradient(self):
        c, s = scenario(batches=3)
        p = ds_memory(c, s)["stages"][0]
        q = ds_memory(c, dict(s, microbatches=4))["stages"][0]
        self.assertEqual(
            q["phases"]["forward"]
            - q["state_bytes"]
            - p["phases"]["forward"]
            + p["state_bytes"],
            2 * p["params"],
        )

    def test_uncheckpointed_dropout_and_gelu(self):
        c, s = scenario(recompute="none")
        rows, h, scores = 2 * 128, 64, 2 * 128 * 128 * 4
        # Materialized BF16 MHA block with GELU width 4H and dropout.
        expected = (10 + 24 // 2) * rows * h + 5 * scores + 16 * rows
        self.assertEqual(ds_memory(c, s)["activation_bytes"], expected)
        c["training"].update(hidden_dropout=0, attention_dropout=0)
        self.assertEqual(
            ds_memory(c, s)["activation_bytes"], expected - 2 * rows * h - 3 * scores
        )
        self.assertEqual(
            ds_memory(c, dict(s, recompute="full"))["activation_bytes"], 2 * rows * h
        )

    def test_reserve_and_scenarios(self):
        for recompute in ("none", "full"):
            for tp in (1, 2, 4):
                for pp in (1, 2, 3, 4):
                    for batches in (1, 4, 8):
                        c, s = scenario(
                            pp=pp, tp=tp, batches=batches, recompute=recompute
                        )
                        c["hardware"]["reserve_gb"] = 1.5
                        m = ds_memory(c, s)
                        self.assertEqual(
                            m["peak_bytes"], m["reported_alloc_bytes"] + 1_500_000_000
                        )
                        for stage in m["stages"]:
                            self.assertLessEqual(
                                stage["optimistic_bytes"], stage["peak_bytes"]
                            )
                            self.assertLessEqual(
                                stage["peak_bytes"], stage["conservative_bytes"]
                            )
                            self.assertEqual(
                                stage["peak_allocated_bytes"],
                                max(stage["phases"].values()),
                            )

    def test_invalid_inputs(self):
        c, s = scenario()
        for option in (
            dict(sp=True),
            dict(zero=0),
            dict(recompute="selective"),
            dict(tp=3),
        ):
            with self.assertRaises(ValueError):
                ds_memory(c, dict(s, **option))
        for option in (
            dict(grad_bytes=2),
            dict(attention_kernel="flash"),
            dict(hidden_dropout=1),
            dict(partition_activations=True),
            dict(ds_allgather_bucket_elements=0),
        ):
            with self.assertRaises(ValueError):
                ds_memory(dict(c, training=dict(c["training"], **option)), s)


if __name__ == "__main__":
    unittest.main()
