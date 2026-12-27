"""A zero-weight entry point for local model metadata and explicit HF requests."""

import json, re
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
from .config import _read, _hf, load, import_model, GPU_PRESETS
from .api import solve
from .report import report, dump

DEMO = {
    "demo-dense": dict(
        name="Dense demo", layers=24, hidden=2048, heads=16, kv_heads=4, ffn=5504, vocab=32000
    ),
    "demo-moe": dict(
        name="MoE demo",
        layers=12,
        hidden=2048,
        heads=16,
        kv_heads=4,
        ffn=5504,
        experts=8,
        topk=2,
        moe_ffn=4096,
        vocab=32000,
    ),
}


def hub(repo, revision="main"):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo):
        raise ValueError("--hf expects a public owner/model ID")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", revision):
        raise ValueError("Invalid revision")
    limit = 2**20
    with urlopen(
        f"https://huggingface.co/{repo}/resolve/{quote(revision)}/config.json", timeout=20
    ) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("HF config exceeds 1 MiB")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError("Expected HF config object")
    try:
        model = _hf(obj)
    except (TypeError, KeyError, ArithmeticError) as exc:
        raise ValueError("Invalid HF architecture fields") from exc
    model["name"] = repo
    return model


def configure(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "source", nargs="?", help="demo-moe, demo-dense, local config.json, directory, or scenario YAML"
    )
    group.add_argument("--hf", metavar="OWNER/MODEL", help="Fetch public config.json only")
    parser.add_argument("--revision", default="main", help="HF revision or commit")
    parser.add_argument("--gpu", type=str.upper, choices=sorted(GPU_PRESETS))
    for key in ("gpus", "seq", "batch", "per-node"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp8", "fp8_mx"])
    parser.add_argument("--hbm-gb", type=float)
    parser.add_argument("--nic-gbps", type=float, help="Per NIC unidirectional GB/s")
    parser.add_argument("--budget", type=float, default=12, help="Search budget in seconds")
    parser.add_argument(
        "--storage-layout", choices=["mixed", "native", "autocast"], help="Dense, DP-only memory model"
    )
    parser.add_argument("--out", "-o", type=Path, default=Path("results/estimate"))


def build(a):
    if a.hf:
        model = hub(a.hf, a.revision)
        cfg = {"model": model, "source_revision": a.revision}
    elif a.source in DEMO:
        cfg = {"model": dict(DEMO[a.source])}
    else:
        file = Path(a.source)
        if file.is_dir():
            file = file / "config.json"
        if file.suffix.lower() not in (".json", ".yaml", ".yml"):
            raise ValueError("Use JSON or YAML")
        raw = _read(file)
        if "model" in raw:
            cfg = raw
            if isinstance(raw["model"], str):
                cfg["model"] = import_model(file.parent / raw["model"])
            elif isinstance(raw["model"], dict) and "hf_config" in raw["model"]:
                m = raw["model"]
                cfg["model"] = {**import_model(file.parent / m.pop("hf_config")), **m}
        else:
            cfg = {"model": import_model(file)}
    h = cfg.setdefault("hardware", {})
    t = cfg.setdefault("training", {})
    if a.gpu:
        if str(h.get("gpu", a.gpu)).upper() != a.gpu:
            for k in (
                *GPU_PRESETS[a.gpu],
                "sms",
                "l2_mib",
                "supports_mx",
                "ep_sms",
                "operand_tbps",
                "sustained_bf16_tflops",
                "sustained_fp8_tflops",
                "l2_tbps",
            ):
                h.pop(k, None)
        h["gpu"] = a.gpu
    h.setdefault("gpu", "H100")
    if a.per_node is not None:
        h["per_node"] = a.per_node
        h["nvlink_domain_size"] = a.per_node
        h["nics"] = a.per_node
    for k, v in [("gpus", a.gpus), ("hbm_gb", a.hbm_gb), ("nic_gbps", a.nic_gbps)]:
        if v is not None:
            h[k] = v
    h.setdefault("gpus", 8)
    h.setdefault("per_node", min(8, h["gpus"]))
    h["use_curves"] = False
    if a.seq is not None:
        t["seq"] = a.seq
    if a.batch is not None:
        t["global_batch"] = a.batch
    if a.precision:
        t["precision"] = a.precision
    t.setdefault("precision", "bf16")
    t.setdefault("seq", 2048)
    t.setdefault("global_batch", 4 * h["gpus"])
    if a.storage_layout:
        t.setdefault("storage", {})["layout"] = a.storage_layout
    if h["gpu"] == "A100" and t["precision"].startswith("fp8"):
        raise ValueError("A100 has no native FP8 tensor cores")
    c = load(cfg)
    if not cfg.get("search", {}).get("grid"):
        # Restrict quick estimates to a tractable, visible domain. Full cases
        # with fixed strategies retain their constraints.
        if cfg.get("strategy"):
            axes = dict(mbs=[c["strategy"]["mbs"]])
        else:
            n = h["gpus"]
            local = [i for i in (1, 2, 4, 8) if i <= h["per_node"] and n % i == 0]
            pp = [i for i in (1, 2, 4, 8, 16, 32) if n % i == 0 and i <= len(c["model"]["layers"])]
            axes = dict(
                tp=local, pp=pp, mbs=[1, 2], zero=[1, 3] if n > 1 else [0], recompute=["none", "full"]
            )
            if "routing" in c["training"]:
                axes["ep"] = [
                    i
                    for i in (1, 2, 4, 8, 16, 32, 64)
                    if n % i == 0
                    and all(l["experts"] % i == 0 for l in c["model"]["layers"] if l["type"] == "moe")
                ]
            if t["seq"] >= 8192:
                axes["cp"] = [i for i in (1, 2, 4) if n % i == 0 and t["seq"] % (2 * i) == 0] or [1]
            if "storage" in t:
                axes.update(tp=[1], pp=[1], cp=[1])
            if n > 1 and "storage" in t:
                axes["zero"] = [0, 1, 2, 3]
        cfg["search"] = dict(grid=axes)
    return cfg


def run(a):
    cfg = build(a)
    c = load(cfg)
    h, t = c["hardware"], c["training"]
    a.out.mkdir(parents=True, exist_ok=True)
    dump(a.out / "case.json", cfg)
    print(
        f"{c['name']} | {h['gpus']} x {h['gpu']} | {t['precision']} | batch {t['global_batch']} | seq {t['seq']}"
    )
    for w in c["model"].get("import_warnings", []):
        print("Check:", w)
    result = solve(cfg, budget=a.budget, backend="both")
    report(result, a.out)
    r = result["best"]
    summary = {k: result[k] for k in ("status", "count", "cursor", "gap", "rejected", "bound", "scope")}
    summary.update(estimate=result["top"][0] if r else None, shortlist=result["top"][:3])
    print(result["status"], f"{result['cursor']}/{result['count']} grid points")
    if not r:
        print("No admitted plan. Inspect rejections in", a.out / "report.md")
        dump(a.out / "summary.json", summary)
        return 3
    s = r["strategy"]
    print(
        "  ".join(f"{k.upper()}={s[k]}" for k in ("dp", "tp", "pp", "cp", "ep", "etp", "mbs", "zero")),
        s["schedule"],
        s["recompute"],
    )
    print(
        f"Estimated {r['tokens_per_second']:,.0f} tokens/s total | {r['tps_gpu']:,.1f} per GPU | {r['time_ms']:.2f} ms/step"
    )
    print(
        f"Peak {r['peak_gb']:.2f} GB/GPU | admission {r['admission_bytes']/1e9:.2f} GB | budget {h['hbm_gb']} GB"
    )
    if r["bound"]["ceiling"]:
        print(f"Conditional ceiling {r['bound']['ceiling']:,.0f} tokens/s total")
    print("Simulation only. Verify the shortlist on your training stack.", s["level"])
    if c["training"]["framework"] == "generic" and not c["training"].get("storage"):
        from .memory04 import screen

        summary["memory_scenarios"] = screen(c, s, r)
        if any(not item["feasible"] for item in summary["memory_scenarios"]):
            print("Memory warning: another storage layout exceeds capacity. See summary.json")
    dump(a.out / "summary.json", summary)
    print(a.out / "report.html")
    return 0
