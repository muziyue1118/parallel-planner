"""Rebuild overview.html from committed forecasts and the separate development replay."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "reports" / (name + ".json")).read_bytes())


def build():
    data = {}
    for key, directory in [("time", "holdout04"), ("memory", "memory_holdout04")]:
        current = read(directory + "/scores")
        data[key] = {
            "summary": current["summary"]["primary"],
            "previous": read(directory + "_v03/scores")["summary"]["primary"],
            "rows": current["rows"],
        }
    data["pair"] = read("holdout04/pair-scores")["pair"]
    ceiling = read("route_ceiling")
    data["study"] = []
    study = read("study04")
    for r in study["rows"]:
        data["study"].append({
            "ranking": study["summary"][r["gpu"]]["local"]["ranking"][r["group"]],
            "gpu": r["gpu"],
            "precision": r["precision"],
            "ep": r["ep"],
            "observed": r["observed"]["time"],
            "archive": r["archive"]["time"],
            "limit": ceiling.get(r["id"], {}).get("route_upper_s"),
            **{k: r["stages"][k]["time"] for k in ("standard", "local", "decomposed")},
        })
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert template.count("@@DATA@@") == 1
    document = template.replace("@@DATA@@", payload.replace("<", "\\u003c"))
    (ROOT / "overview.html").write_bytes(document.encode())


if __name__ == "__main__":
    build()
