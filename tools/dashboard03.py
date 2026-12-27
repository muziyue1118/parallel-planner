"""Assemble a standalone view from immutable evaluations and later diagnostics."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def report(path):
    return json.loads((root / "reports" / path).read_bytes())


d = report("study03.json")
d["bounds"] = report("route_ceiling.json")
d["memory"] = report("memory_holdout03/scores.json")["rows"]
d["base"] = report("baseline03.json")
src = Path(__file__).with_name("dashboard03.html").read_text(encoding="utf8")
(root / "overview-v03.html").write_text(
    src.replace("__DATA__", json.dumps(d, allow_nan=False).replace("<", "\\u003c")), encoding="utf8"
)
