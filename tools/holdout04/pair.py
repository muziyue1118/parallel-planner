"""Separate two-configuration validation. Run after the inputs are fixed."""

import argparse
import json
from pathlib import Path

import score

INPUT = "802a6c319deabdf68a31d74064ec43d39748867fd268a1e4283a63c2acf64bcb"
PROTOCOL = "f05c8be442c555b56bc3b0c2b9397353744842ad404cb9875ad125f59c902958"
LABELS = "0af710901e2af4f0f493cb961035773f0c8e1cdf8c5b692527c091fce35d25be"


def ranking(rows):
    x, y = rows
    rho = None
    if all(r["predicted"] is not None for r in rows):
        direction = (x["predicted"] - y["predicted"]) * (x["observed"] - y["observed"])
        rho = 1 if direction > 0 else -1 if direction < 0 else None
    actual = max(rows, key=lambda r: r["observed"])
    pick = max((r for r in rows if r["feasible"]), key=lambda r: r["predicted"], default=None)
    return dict(
        spearman_all_modeled=rho,
        spearman_deployable=rho if all(r["feasible"] for r in rows) else None,
        recommendation=pick["id"] if pick else None,
        measured_best=actual["id"],
        selection_regret=1 - pick["observed"] / actual["observed"] if pick else 1.0,
        observed_throughput_change=y["observed"] / x["observed"] - 1,
        predicted_throughput_change=y["predicted"] / x["predicted"] - 1
        if x["predicted"] and y["predicted"] else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--predict-only", action="store_true")
    action.add_argument("--score-only", action="store_true")
    parser.add_argument("--forecast-sha256", default="")
    args = parser.parse_args()
    project = args.project.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = score.verified("pair_inputs.json", INPUT)
    score.verified("pair.md", PROTOCOL, raw=True)
    score.verified("protocol.md", score.PROTOCOL, raw=True)
    lock = dict(
        protocol_sha256=PROTOCOL,
        main_protocol_sha256=score.PROTOCOL,
        inputs_sha256=INPUT,
        engine_sha256=score.fingerprint(project),
        script_sha256=score.sha(Path(__file__).read_bytes()),
        helper_sha256=score.sha(Path(score.__file__).read_bytes()),
    )
    path = args.out / "pair-predictions.json"
    if args.predict_only:
        if path.exists():
            raise FileExistsError("Use a fresh output directory")
        rows = score.predict(cases, project)
        if score.fingerprint(project) != lock["engine_sha256"]:
            raise RuntimeError("Engine changed during prediction")
        score.write_json(path, dict(**lock, rows=rows))
        print("Forecast SHA-256", score.sha(path.read_bytes()))
        return
    data = path.read_bytes()
    saved = json.loads(data)
    if score.sha(data) != args.forecast_sha256.lower() or any(saved[k] != v for k, v in lock.items()):
        raise ValueError("Commitment mismatch")
    ids = [c["id"] for c in cases]
    if [r["id"] for r in saved["rows"]] != ids:
        raise ValueError("Prediction coverage mismatch")
    labels = score.verified("sealed/pair_observations.json", LABELS)
    if set(ids) != set(labels):
        raise ValueError("Observation coverage mismatch")
    rows = []
    for case, row in zip(cases, saved["rows"]):
        t = case["config"]["training"]
        source = labels[case["id"]]
        rate = source["tps_gpu"] * row["gpus"]
        step = t["seq"] * t["global_batch"] / rate
        result = score.score(case, row, dict(tokens_per_s=rate, step_time_s=step))
        result.update(
            observed_step_derived=True,
            trial_count=source["windows"],
            observed_peak_active_gib=source["peak_active_gib"],
        )
        rows.append(result)
    doc = dict(
        **lock,
        forecast_sha256=score.sha(data),
        labels_sha256=LABELS,
        summary=score.summary(rows),
        pair=ranking(rows),
        rows=rows,
    )
    score.write_json(args.out / "pair-scores.json", doc)
    print(args.out / "pair-scores.json")


if __name__ == "__main__":
    main()
