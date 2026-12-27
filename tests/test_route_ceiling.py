from pathlib import Path
import random
import unittest
from parallel_planner.api import replay
from tools.route_ceiling import certificate


class CeilingTests(unittest.TestCase):
    def test_every_routing_two_top2(self):
        import itertools

        for precision in ("bf16", "fp8"):
            cfg = dict(
                model=dict(hidden=256, heads=4, moe_ffn=512, layers=2, experts=4, topk=2, vocab=128),
                hardware=dict(gpu="H100", gpus=4, use_curves=False),
                training=dict(
                    precision=precision,
                    runtime=dict(tile_order="compulsory", tile_policy="best", fsdp_staging=False),
                    seq=2,
                    global_batch=4,
                    routing=dict(mode="balanced", pad_before_dispatch=True, pad_multiple=256),
                ),
                strategy=dict(ep=1, zero=3),
            )
            limit = certificate(cfg)
            for a in itertools.product(range(3), repeat=4):
                if sum(a) != 4:
                    continue
                cfg["training"]["routing"].update(mode="trace", assignment_counts=[list(a)])
                r = replay(cfg)
                self.assertLessEqual(r["time"], limit["route_upper_s"] + 1e-12)
                self.assertLessEqual(r["serial_time"], limit["route_upper_s"] + 1e-12)

    def test_random_large(self):
        gen = random.Random(277)
        cfg = dict(
            model=dict(hidden=2048, heads=16, moe_ffn=896, layers=3, experts=8, topk=2),
            hardware=dict(gpu="H100", gpus=4, use_curves=False),
            training=dict(
                runtime=dict(tile_order="compulsory", tile_policy="best", fsdp_staging=False),
                seq=8192,
                global_batch=4,
                routing=dict(mode="balanced", pad_multiple=256),
            ),
            strategy=dict(ep=1, zero=3),
        )
        limit = certificate(cfg)
        for _ in range(25):
            a = [gen.randint(0, 4096) for _ in range(4)]
            a += [4096 - v for v in a]
            cfg["training"]["routing"].update(mode="trace", assignment_counts=[a])
            self.assertLessEqual(replay(cfg)["serial_time"], limit["route_upper_s"] + 1e-12)

    def test_other_grids_rejected(self):
        with self.assertRaises(ValueError):
            certificate(Path(__file__).resolve().parents[1] / "examples/route_trace.yaml")
