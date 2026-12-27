"""Rebuild the offline audit dashboard from the saved forecast files."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
p = json.loads((root/"reports/audit/paired.json").read_bytes())
p.pop("points")
p["holdout"] = json.loads((root/"reports/holdout/scores.json").read_bytes())["rows"]
src = Path(__file__).with_name("overview_template.html").read_text(encoding="utf-8")
(root/"overview-v02.html").write_text(src.replace("__DATA__",json.dumps(p).replace("</", "<\\/")), encoding="utf-8")
