"""B300 BF16 forward-only grouped projection. Separate post-freeze check of a kernel service model."""

from pathlib import Path
import sys, json, statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.config import load
from parallel_planner.grouped import grouped

SOURCE = "https://www.taotianhua.com/olmo-core-moe/appendices/a-kernel-interfaces-and-profiling-reference/"
# Table 44, selected T rows printed by the authors, rounded useful TFLOP/s.
ROWS = [1, 16, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
OBS = {
    4: [4, 67, 520, 1086, 1236, 1306, 1356, 1335, 1252, 1186, 1168, 1167],
    8: [4, 68, 548, 1085, 1230, 1298, 1350, 1331, 1250, 1184, 1169, 1167],
}


def evaluate(e, t, order):
    c = load(
        dict(
            model=dict(hidden=8192, heads=64, experts=e, topk=1, layers=1),
            hardware=dict(gpu="B300", gpus=1, sms=148, bf16_tflops=2250, use_curves=False),
            training=dict(seq=t, global_batch=1, runtime=dict(tile_order=order, execution="graphed")),
        )
    )
    return grouped(c, dict(padded=[[t] * e], counts=[[t] * e], chunks=1), 81920 // e, 8192, 0, 2)


def main():
    rows = []
    for e in OBS:
        for t in ROWS:
            record = dict(experts=e, M=t, K=8192, N=81920 // e)
            for order in ("n", "m", "compulsory"):
                r = evaluate(e, t, order)
                record[order] = r["effective_tflops"]
                if order == "n":
                    record.update(
                        tile=r["tile"], limiter=r["bottleneck"], reload_gb=r["reload_bytes"] / 1e9
                    )
            rows.append(record)
    for r in rows:
        r["observed"] = OBS[r["experts"]][ROWS.index(r["M"])]
    errors = {
        group: {
            order: statistics.median(abs(r[order] / r["observed"] - 1) for r in items)
            for order in ("n", "m", "compulsory")
        }
        for group, items in dict(
            all=rows,
            tiny=[r for r in rows if r["M"] <= 128],
            middle=[r for r in rows if 256 <= r["M"] <= 4096],
            large=[r for r in rows if r["M"] >= 8192],
        ).items()
    }
    out = dict(
        source=SOURCE,
        table=44,
        scope="B300 graph, 2250 BF16 TFLOP/s reference, one forward projection. No tuning. N-major is the default.",
        medape=errors,
        rows=rows,
    )
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/kernel_check04.json"
    dest.write_bytes((json.dumps(out, indent=2) + "\n").encode())
    print(errors)
    for r in rows[12:]:
        print(r["M"], r["observed"], round(r["n"]), round(r["m"]), r["limiter"])


if __name__ == "__main__":
    main()
