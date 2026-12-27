"""parallel-planner command line. All scenario paths stay local."""

import argparse
import json
from pathlib import Path
import sys
from .api import replay, solve, compare, bound, sweep
from .config import import_model, load
from .report import report, dump


def main(argv=None):
    parser = argparse.ArgumentParser(prog="parallel-planner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    from . import quick

    quick.configure(
        sub.add_parser(
            "estimate",
            help="Estimate training throughput directly from a local config or public Hugging Face model",
        )
    )
    for command in ("import-model", "bound", "replay", "solve", "compare", "sweep", "validate"):
        p = sub.add_parser(command)
        if command != "validate":
            p.add_argument("input", type=Path)
        p.add_argument("-o", "--out", type=Path, help="Output directory (file for import-model)")
        if command == "import-model":
            p.add_argument(
                "--trusted",
                action="store_true",
                help="Allow trusted local code or exported PyTorch programs",
            )
            p.add_argument("--factory", default="build_model")
            p.add_argument("--args", type=json.loads, default={})
            p.add_argument("--inputs", type=json.loads)
        if command in ("solve", "sweep"):
            p.add_argument("--budget", type=float, default=60 if command == "solve" else 10)
            p.add_argument("--limit", type=int, default=None if command == "solve" else 20)
            p.add_argument("--backend", choices=["megatron", "research", "both"], default="both")
        if command == "solve":
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--resume", action="store_true")
        if command == "compare":
            p.add_argument("alternative", type=Path)
        if command == "validate":
            p.add_argument("--suite", choices=["public", "full", "reports", "nanotron"], default="public")
        if command == "sweep":
            p.add_argument("--batches", nargs="+", type=int)
            p.add_argument("--precisions", nargs="+", choices=["bf16", "fp16", "fp8", "fp8_mx"])
    a = parser.parse_args(argv)
    out = a.out or Path("results") / a.cmd
    try:
        if a.cmd == "estimate":
            return quick.run(a)
        if a.cmd == "import-model":
            data = import_model(
                a.input, trusted=a.trusted, factory=a.factory, args=a.args, example_inputs=a.inputs
            )
            if a.out:
                out.parent.mkdir(parents=True, exist_ok=True)
                dump(out, data)
            else:
                print(json.dumps(data, ensure_ascii=False, indent=2))
            return 0
        out.mkdir(parents=True, exist_ok=True)
        if a.cmd == "validate":
            from .validation import validate

            data = validate(a.suite, out)
            print(json.dumps(data.get("nanotron", {}).get("summary", {}), ensure_ascii=False))
            print(out / "validation.md")
            return 0
        if a.cmd in ("solve", "replay"):
            baseline = None
            if a.cmd == "solve":
                data = solve(
                    a.input,
                    budget=a.budget,
                    limit=a.limit,
                    backend=a.backend,
                    checkpoint=a.checkpoint or out / "checkpoint.json",
                    resume=a.resume,
                )
                try:
                    baseline = replay(a.input, False)
                except ValueError:
                    pass
                print(data["status"], data["cursor"], "/", data["count"], "gap", data["gap"])
                if data["engineering"] and data["engineering"] != data["top"][0]:
                    c = load(a.input)
                    c["strategy"] = data["engineering"]["strategy"]
                    report(replay(c), out / "engineering", baseline)
            else:
                data = replay(a.input)
            report(data, out, baseline)
            r = data.get("best", data)
            if r:
                print(
                    "Fits" if r["feasible"] else "OVER CAPACITY",
                    f"{r['time_ms']:.3f} ms | {r['tps_gpu']:,.2f} tokens/s/GPU | {r['peak_gb']:.2f} GB | {r['strategy']['level']}",
                )
                print(out / "report.html")
            else:
                print(out / "report.md")
            return 0
        if a.cmd == "compare":
            data = compare(a.input, a.alternative)
        elif a.cmd == "bound":
            data = bound(a.input)
        else:
            data = sweep(
                a.input,
                batches=a.batches,
                precisions=a.precisions,
                budget=a.budget,
                limit=a.limit,
                backend=a.backend,
            )
        dump(out / (a.cmd + ".json"), data)
        compact = {k: v for k, v in data.items() if k not in ("layer_required", "per_sample_flops")}
        print(json.dumps(compact, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, ArithmeticError, ImportError) as exc:
        print(f"parallel-planner: {exc}", file=sys.stderr)
        return 2
