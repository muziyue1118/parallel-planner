"""Run the published v0.4 replay into a new directory, predicting all groups before reading observations."""

import argparse, hashlib, json, sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--check-archive",
        action="store_true",
        help="Check forecasts byte for byte against the original platform",
    )
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sets = []
    for group, script, prefix, option in (
        ("holdout04", "score", "", "--forecast-sha256"),
        ("holdout04", "pair", "pair-", "--forecast-sha256"),
        ("memory_holdout04", "score", "", "--expected-forecast"),
    ):
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "tools" / group / (script + ".py")),
            "--project",
            str(ROOT),
            "--out",
            str(out / group),
        ]
        subprocess.run(cmd + ["--predict-only"], check=True)
        name = prefix + "predictions.json"
        forecast = (out / group / name).read_bytes()
        digest = hashlib.sha256(forecast).hexdigest()
        archive = (ROOT / "reports" / "replay041" / group / name).read_bytes()
        frozen = (ROOT / "reports" / group / name).read_bytes()
        same_rows = json.loads(forecast)["rows"] == json.loads(frozen)["rows"]
        print(group, script, "same rows as pre-disclosure v0.4.0", same_rows, flush=True)
        identical = forecast == archive
        print(group, script, "byte-identical to release", identical, flush=True)
        if a.check_archive and not (identical and same_rows):
            raise ValueError("Forecast differs, check engine, inputs, Python version and platform")
        sets.append(cmd + ["--score-only", option, digest])
    for cmd in sets:
        subprocess.run(cmd, check=True)
    print("Replay complete", out)


if __name__ == "__main__":
    run()
