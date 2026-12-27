"""Conditional upper bound on EP1 simulator *time* over all discrete top-k routes.

Runs in a separate CLI process. A diagnostic of mechanisms, never a hardware bound.
No measured value is consumed by certificate(). Requires aligned per-expert padding.
"""

from pathlib import Path
from math import ceil
from unittest.mock import patch
import json, sys, argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.config import load
from parallel_planner.search import prepare
from parallel_planner.api import replay
from parallel_planner.routing import route
from parallel_planner.grouped import tile_model


def upper_tiles(m, n, k, j, sms, prec, sort):
    # For F/dX the number of tiles is linear in sum(m), K constant.
    # For dW every worker takes at most ceil(tiles_e/S) tiles from expert e.
    table = tile_model(m, n, k, j, sms, prec, sort)
    if j != 2:
        return table
    kk = 16 if prec == 2 else 32
    steps = sum(ceil(v / kk) + 1 for v in m)
    out = []
    for _, cache, _, a, b in table:
        limit = ceil(ceil(n / a) * ceil(k / b) / sms) * steps
        out.append((2 * a * b * kk * sms * limit, cache, 0, a, b))
    return tuple(out)


def upper_counts(c, s, l, rows, skew):
    a = route(c, s, l, rows, skew)
    E = l["experts"]
    block = c["training"]["routing"]["pad_multiple"]
    total = int(a["issued"])
    blocks = min(E * ceil(rows / block), ceil(total / block) + E - 1)
    # Synthetic majorant, not an actual trace. Only sums and the number of
    # active experts matter to the linear traffic expressions.
    a["padded"] = [[block] * (E - 1) + [block * (blocks - E + 1)]]
    a["recv_max"] = a["send_max"] = blocks * block
    return a


def certificate(cfg):
    c = load(cfg)
    s = prepare(c)
    t = c["training"]
    # The majorant uses the compulsory operand model and a free tile choice.
    # It does not bound a traversal with finite cache, fixed tile or producer stalls.
    if any(
        t["runtime"].get(k)
        for k in (
            "data_tokens_per_s",
            "data_io_gbps",
            "collate_us",
            "batch_bytes_per_token",
            "device_copy_us",
        )
    ):
        raise ValueError("Input stalls are outside this certificate")
    t["runtime"].update(tile_order="compulsory", tile_policy="best", fsdp_staging=False)
    o = t.get("routing", {})
    if (
        any(s[k] != 1 for k in ("ep", "etp", "pp", "tp", "cp", "vp"))
        or s["schedule"] != "1f1b"
        or t.get("packed")
        or c["cross_layer_dependencies"]
        or s["offload"]
        or not o
        or o["pad_multiple"] % 256
        or o["chunks"] != 1
        or c["hardware"].get("use_curves", True)
        or c["hardware"]["mode"] != "calibrated"
        or t["framework"] != "generic"
        or s["recompute"] != "none"
        or c["model"]["mtp"]
    ):
        raise ValueError(
            "Requires analytic 1F1B generic, EP=ETP=PP=TP=CP=VP=1, no side edges, MTP, checkpointing, packing or offload, one chunk, alignment multiple of 256"
        )
    base = replay(c)
    with patch("parallel_planner.routing.route", upper_counts), patch(
        "parallel_planner.grouped.tile_model", upper_tiles
    ):
        worst = replay(c)
    serial = sum(x["solo"] for x in worst["events"])
    groups = [
        dict(first=g["layers"][0], issued=g["issued"], padded_upper=sum(g["padded"][0]))
        for g in worst["expert_routing"]
    ]
    return dict(
        nominal_s=base["time"],
        serial_s=base["serial_time"],
        route_upper_s=serial,
        groups=groups,
        scope="Controlled EP1, compulsory operands, best tile, no FSDP staging. All traffic serialized. No hardware guarantee.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", nargs="?")
    p.add_argument("-o", "--out")
    a = p.parse_args()
    if a.case:
        doc = certificate(a.case)
    else:
        cases = json.loads((ROOT / "tools/holdout03/inputs.json").read_bytes())
        doc = {
            r["id"]: certificate(r["config"])
            for r in cases
            if r["series"].startswith("bio") and r["config"]["strategy"]["ep"] == 1
        }
    text = json.dumps(doc, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
