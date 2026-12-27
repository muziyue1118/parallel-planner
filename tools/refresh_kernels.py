"""Derive offline scalar throughput curves. Uses only public microbenchmarks, never end-to-end labels."""

from pathlib import Path
import io, json, sys, hashlib
from urllib.request import urlopen
import pandas as pd

commit = "7ef065f3466e1339421b4175f54da11a71153d4d"
url = f"https://raw.githubusercontent.com/dmlc/ScalePlan/{commit}/benchmarks/results/"
base = Path(__file__).resolve().parents[1] / "parallel_planner" / "data"
tables = {
    "source": url,
    "license": "CC BY-NC 4.0, Yuxin Tang (2026). Numeric summaries derived from ScalePlan. https://creativecommons.org/licenses/by-nc/4.0/",
    "inputs": {},
}


def read(name):
    data = (
        (Path(sys.argv[1]) / name).read_bytes()
        if len(sys.argv) > 1
        else urlopen(url + name + ".parquet", timeout=40).read()
    )
    tables["inputs"][name] = hashlib.sha256(data).hexdigest()
    return pd.read_parquet(io.BytesIO(data)).reset_index()


d = read("gemm_util")
d = d[
    (d.status == "OK")
    & (d.M >= 128)
    & (d.N >= 512)
    & (d.K >= 512)
    & (d.K <= 65536)
    & (d.N <= 131072)
    & (d["util_%"] > 0)
    & (d.dtype != "fp16")
]
tables["gemm"] = {f"{r.GPU_MODEL}:{r.dtype}:{r.M}:{r.N}:{r.K}": round(r.tflops, 3) for r in d.itertuples()}
for gpu in ["b200", "h200"]:
    x = read("sdpa_" + gpu)
    tables["sdpa_" + gpu] = {
        f"{int(i)}:{int(h)}": [round(g.fwd_tflops.median(), 3), round(g.bwd_tflops.median(), 3)]
        for (i, h), g in x[x.status == "OK"].groupby(["seq_len", "head_dim"])
    }
d = read("gemm_grouped_b200")
tables["grouped"] = {
    int(k): round(float(g.fwd_tflops.median()), 4)
    for k, g in d[(d.status == "OK") & (d.distribution == "balanced")].groupby("tokens_per_expert")
}
for kind, name, col in [
    ("ep", "a2a_b200_4node", "egress_gbps_p50"),
    ("dp", "dp_collectives_b200_4node", "busbw_gbps_p50"),
]:
    d = read(name)
    if kind == "dp":
        d = d[d.collective == "all_reduce"]
    # use only local high-volume plateau to avoid mixing fabric topology with card limits
    tables[kind + "_local"] = {
        int(k): round(float(g[col].max()), 3) for k, g in d[~d.inter_node].groupby("group_size")
    }
(base / "kernels.json").write_text(
    json.dumps(tables, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8"
)
