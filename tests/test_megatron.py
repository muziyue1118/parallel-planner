import json
from pathlib import Path
import shlex
import tempfile
import unittest

from parallel_planner.config import normalize
from parallel_planner.megatron import assess, export
from parallel_planner.search import prepare


def setup(model=None, training=None, hardware=None, edges=None, **strategy):
    c = normalize(
        dict(
            model=dict(dict(hidden=4096, heads=32, kv_heads=8, layers=12), **(model or {})),
            hardware=dict(dict(gpu="H200", gpus=16), **(hardware or {})),
            training=dict(dict(seq=2048, global_batch=64), **(training or {})),
            strategy=strategy,
            cross_layer_dependencies=edges or [],
        )
    )
    return c, prepare(c)


def value(args, key):
    return args[args.index("--" + key) + 1]


class ExportTest(unittest.TestCase):
    def test_layout_and_recompute(self):
        c, s = setup(pp=2, tp=2, cp=2, vp=2, lengths=[3, 4, 3, 2], schedule="interleaved", recompute="full")
        with tempfile.TemporaryDirectory() as tmp:
            doc = export(c, s, Path(tmp))
            self.assertEqual(doc, json.loads((Path(tmp) / "megatron.json").read_text(encoding="utf-8")))
            fragment = (Path(tmp) / "megatron.args.txt").read_text(encoding="utf-8")
        self.assertEqual(doc["level"], "Native")
        self.assertEqual(doc["environment"]["CUDA_DEVICE_MAX_CONNECTIONS"], "1")
        args = doc["args"]
        self.assertEqual(shlex.split(fragment, comments=True), args)
        self.assertEqual(value(args, "pipeline-model-parallel-layout"), "Et*3|t*4|t*3|t*2L")
        self.assertEqual(value(args, "cp-comm-type"), "p2p")
        self.assertEqual(value(args, "num-query-groups"), "8")
        self.assertIn("--sequence-parallel", args)
        self.assertEqual(value(args, "recompute-method"), "uniform")
        self.assertEqual(value(args, "recompute-num-layers"), "1")
        self.assertNotIn("--num-layers-per-virtual-pipeline-stage", args)

    def test_moe(self):
        c, s = setup(
            model=dict(experts=16, moe_start=2, topk=2, moe_ffn=1024, shared_experts=1),
            hardware=dict(gpu="B200"),
            training=dict(precision="fp8_mx"),
            pp=2,
            vp=2,
            ep=4,
            schedule="combined",
            recompute="selective",
        )
        doc = assess(c, s)
        args = doc["args"]
        self.assertEqual(doc["level"], "Native")
        self.assertEqual(value(args, "expert-model-parallel-size"), "4")
        self.assertEqual(value(args, "moe-layer-freq"), "[0,0,1,1,1,1,1,1,1,1,1,1]")
        self.assertEqual(value(args, "moe-shared-expert-intermediate-size"), "1024")
        self.assertIn("--overlap-moe-expert-parallel-comm", args)
        self.assertIn("--delay-wgrad-compute", args)
        self.assertNotIn("--recompute-method", args)
        self.assertNotIn("--sequence-parallel", args)
        self.assertEqual(value(args, "fp8-recipe"), "mxfp8")

    def test_non_native_omits_args(self):
        for kwargs, expected in [
            (dict(pp=2, edges=[dict(src=0, dst=10, kind="probability")]), "Custom Runtime"),
            (dict(pp=2, schedule="dualpipe"), "Research"),
            (dict(pp=2, schedule="interleaved", vp=2, overlap=False), "Adapter"),
            (dict(pp=2, zero=3), "Adapter"),
            (dict(pp=2, edges=[dict(src=0, dst=1, kind="score")]), "Adapter"),
        ]:
            with self.subTest(options=kwargs), tempfile.TemporaryDirectory() as tmp:
                c, s = setup(**kwargs)
                doc = export(c, s, tmp)
                self.assertEqual(doc["level"], expected)
                self.assertTrue(doc["requirements"])
                self.assertFalse(doc["args"])
                fragment = (Path(tmp) / "megatron.args.txt").read_text(encoding="utf-8")
                self.assertEqual(shlex.split(fragment, comments=True), [])

    def test_mla_mtp(self):
        c, s = setup(model=dict(attention="mla", mtp=1), pp=2, cp=1, zero=0)
        args = assess(c, s)["args"]
        self.assertEqual(value(args, "q-lora-rank"), "1536")
        self.assertEqual(value(args, "pipeline-model-parallel-layout"), "Et*6|t*6mL")
        self.assertNotIn("--use-distributed-optimizer", args)
        self.assertNotIn("--group-query-attention", args)


if __name__ == "__main__":
    unittest.main()
