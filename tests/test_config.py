"""Contract tests for trusted imports, graph edges and normalization."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from parallel_planner.config import import_model, normalize, load


def scenario(model=None, **extra):
    return {
        "model": model or dict(hidden=64, heads=4, layers=5),
        "training": dict(seq=8, global_batch=16),
        **extra,
    }


def indexer():
    return dict(
        name="historical_attention_indexer",
        start=2,
        consumer={"layer": "i", "operator": "indexer"},
        sources=[
            dict(layer="i-2", output="attention_probability"),
            dict(layer="i-1", output="attention_probability"),
        ],
        aggregation=dict(type="weighted_sum", weights=[0.25, 0.75]),
        selection=dict(type="topk", k=4),
        gradient=dict(scores="detached", indices="discrete"),
        allowed_implementations=["materialize", "recompute", "streaming_fusion", "distributed_topk"],
    )


def custom(name):
    return dict(id=name, params=512, fwd_flops=1000, activation_bytes=512, output_bytes=128)


class ConfigTest(unittest.TestCase):
    def test_normalize(self):
        raw = scenario(hardware={"gpu": "H200", "nics": 4, "gpus": 64})
        c = normalize(raw)
        self.assertEqual(c, normalize(json.loads(json.dumps(c))))
        self.assertEqual(c["hardware"]["hbm_gb"], 141)
        self.assertEqual(c["hardware"]["nics"], 4)
        self.assertEqual(raw["model"]["layers"], 5)
        self.assertEqual(c["model"]["layers"][0]["head_dim"], 16)

    def test_invalid_inputs(self):
        for d in [
            scenario(dict(hidden=0, heads=4, layers=5)),
            scenario(hardware=dict(gpu="B201")),
            scenario(hardware=dict(gpus=0)),
            scenario(hardware=dict(oversubscription=0.75)),
            scenario(hardware=dict(efficiency=float("nan"))),
            scenario(dict(hidden=4, heads=4, layers=2, experts=8, topk=9)),
            scenario(strategy=dict(tp=True)),
            scenario(cross_layer_dependencies=[dict(src=2, dst=1)]),
            scenario(cross_layer_dependencies=[dict(src=0, dst=1, kind="indices", k=1, grad=True)]),
        ]:
            with self.subTest(raw=d), self.assertRaises(ValueError):
                normalize(d)

    def test_indexer(self):
        c = normalize(scenario(cross_layer_dependencies=[indexer()]))
        e = c["cross_layer_dependencies"]
        self.assertEqual(c, normalize(c))
        self.assertEqual(len(e), 6)
        self.assertEqual((e[0]["src"], e[1]["src"], e[0]["dst"]), (0, 1, 2))
        self.assertFalse(e[0]["grad"])
        self.assertEqual(e[1]["weight"], 0.75)
        self.assertEqual(e[0]["k"], 4)
        self.assertEqual(e[0]["kind"], "probability")
        self.assertEqual(e[0]["group"], e[1]["group"])
        self.assertEqual(e[1]["source_group"], e[2]["source_group"])
        self.assertIn("streaming_fusion", e[0]["allowed_implementations"])

    def test_history(self):
        rule = dict(offsets=[-2, -1], kind="score", aggregation="mean")

        def expanded(**options):
            return normalize(scenario(cross_layer_dependencies=[{**rule, **options}]))[
                "cross_layer_dependencies"
            ]

        with self.assertRaisesRegex(ValueError, "history"):
            expanded()
        self.assertEqual(len(expanded(history="skip")), 6)
        self.assertEqual(expanded(history="available")[0]["weight"], 1)
        self.assertEqual(expanded(history="available")[1]["weight"], 0.5)
        with self.assertRaises(ValueError):
            expanded(history="skip", offsets=[-1, 0])
        with self.assertRaises(ValueError):
            expanded(history="skip", sources=["i-1"], weights=[1])

    def test_custom_dag(self):
        graph = dict(
            nodes=[custom("output"), custom("left"), custom("in"), custom("right")],
            edges=[
                dict(src="in", dst="left"),
                dict(src="in", dst="right"),
                dict(src="left", dst="output", shape=["S", 16], dtype="fp32"),
                dict(src="right", dst="output", grad=False),
            ],
        )
        c = normalize(scenario(dict(graph=graph)))
        self.assertEqual(c, normalize(c))
        self.assertTrue(c["model"]["explicit_graph"])
        self.assertFalse(c["model"]["include_head"])
        self.assertEqual([z["id"] for z in c["model"]["layers"]], ["in", "left", "right", "output"])
        self.assertEqual(c["cross_layer_dependencies"][2]["elements"], 128)
        self.assertEqual(c["cross_layer_dependencies"][2]["bytes_per_element"], 4)
        graph["edges"].append(dict(src="output", dst="in"))
        with self.assertRaisesRegex(ValueError, "Cycle"):
            normalize(scenario(dict(graph=graph)))

    def test_hf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            hf = dict(
                model_type="deepseek_v3",
                hidden_size=7168,
                num_attention_heads=128,
                num_hidden_layers=6,
                n_routed_experts=256,
                first_k_dense_replace=3,
                num_experts_per_tok=8,
                q_lora_rank=1536,
                kv_lora_rank=512,
                moe_intermediate_size=2048,
                n_shared_experts=1,
            )
            (path / "config.json").write_text(json.dumps(hf))
            model = normalize(scenario(import_model(path)))["model"]
            self.assertEqual(model["attention"], "mla")
            self.assertEqual(model["moe_ffn"], 2048)
            self.assertEqual(model["layers"][2]["type"], "dense")
            self.assertEqual(model["layers"][3]["type"], "moe")
            self.assertEqual(model["kv_rank"], 512)
            f = path / "scenario.yaml"
            f.write_text("model: {hf_config: config.json}\ntraining: {seq: 256, global_batch: 8}\n")
            self.assertEqual(load(f)["model"], model)
            hf.update(index_topk=2048, index_n_heads=64, index_head_dim=128)
            (path / "config.json").write_text(json.dumps(hf))
            sparse_mla = import_model(path)
            self.assertEqual(sparse_mla["attention"], "mla")
            self.assertEqual(
                (sparse_mla["index_k"], sparse_mla["index_heads"], sparse_mla["index_dim"]), (2048, 64, 128)
            )

    def test_no_executable_import_via_config(self):
        with self.assertRaisesRegex(ValueError, "trusted=True"):
            import_model("untrusted.py")
        with self.assertRaisesRegex(ValueError, "trusted=True"):
            import_model("untrusted.pt2")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
    def test_torch(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "example.py"
            f.write_text(
                "import torch\n"
                "class Block(torch.nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.fc = torch.nn.Linear(4, 4)\n"
                "    def forward(self, x):\n"
                "        y = self.fc(x)\n"
                "        return y + y.relu()\n"
                "def build_model():\n"
                "    return Block(), (torch.empty(1, 8, 4),)\n"
            )
            raw = import_model(f, trusted=True)
            c = normalize(scenario(raw))
            self.assertEqual(c, normalize(c))
            self.assertEqual(sum(z["params"] for z in c["model"]["layers"]), 20)
            self.assertEqual(sum(z["required_flops"] for z in c["model"]["layers"]), 256)
            self.assertTrue(any(e["dst"] - e["src"] > 1 for e in c["cross_layer_dependencies"]))
            file = Path(tmp) / "example.pt2"
            torch.export.save(torch.export.export(torch.nn.Linear(4, 4), (torch.empty(2, 8, 4),)), file)
            model = import_model(file, trusted=True)
            self.assertEqual(model["export_batch"], 2)
            self.assertEqual(sum(z["fwd_flops"] for z in model["graph"]["nodes"]), 256)
            with self.assertRaisesRegex(ValueError, "export_seq"):
                cfg = scenario(model)
                cfg["training"]["seq"] = 16
                normalize(cfg)


if __name__ == "__main__":
    unittest.main()
