"""Convert primitive probes to a profile. Does not open benchmark CSV or labels."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
read=lambda x: json.loads((root/x).read_bytes())
out={"isolated":{},"shared":{},"p90":{}}
for n,case in [(2,"2x4"),(4,"4x2"),(8,"8"),(16,"16x1")]:
    d=read(f"gloo-{case}.json")
    latency=d["max_by_sample_index" if "x" in case else "rank_max_per_iteration"]["total"]
    out["shared"][n]=latency["median"]
    out["p90"][n]=latency["p90"]
    out["isolated"][n]=read(f"gloo-{n}.json")["rank_max_per_iteration"]["total"]["median"] if n<16 else latency["median"]
out["host_us"]=read("eager.json")["median_us"]
(root.parents[1]/"parallel_planner/data/gloo.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
