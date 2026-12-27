"""Run an unmodified, extracted v0.2 package on v0.3 external configurations."""

import sys, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
legacy = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(legacy))
from parallel_planner import api, __version__

assert Path(api.__file__).resolve() == legacy / "parallel_planner/api.py" and __version__ == "0.2.0"
d = []
for x in json.loads((root / "tools/holdout03/inputs.json").read_bytes())[:27]:
    c = x["config"]
    for field in ("routing", "master_bytes"):
        c["training"].pop(field, None)
    for field in ("dense_shard_size", "shard_order", "replica_per_tensor"):
        c["strategy"].pop(field, None)
    y = api.replay(c, False)
    d.append(dict(id=x["id"], tps=y["tps_gpu"], step_s=y["time"], feasible=y["feasible"], gb=y["peak_gb"]))
Path(sys.argv[2]).write_text(json.dumps(d, indent=2), encoding="utf8")
