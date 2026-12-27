"""Build a reproducible evaluation cache. No third-party Python packages needed."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
WORK = BASE.parents[1] / "work" if BASE.parent.name == "outputs" else BASE / "work"
COMMIT = "d58841ceda472c103c127a49a83526ec111f55d4"
SOURCE = f"https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/{COMMIT}/bench_final2_mfu2.csv"
DIGEST = "2b20c1ecbab9de9af9627c3ebb727f72bad447ceca1b5503e00abd74ac5e7958"


def download():
    for attempt in range(3):
        try:
            with urllib.request.urlopen(SOURCE, timeout=45) as response:
                return response.read()
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def extract(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Nanotron CSV SHA-256 mismatch. Verify the source revision.")
    raw = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    usable = [
        r
        for r in raw
        if r["after_pp_fix"] == "True"
        and (r["status"], r["oom_error"]) in {("Success", "False"), ("OOM", "True")}
    ]
    counts = collections.Counter(r["job_id"] for r in usable)
    rows = []
    for r in usable:
        if counts[r["job_id"]] > 1:
            continue  # conflicting labels for the same job: exclude both
        h, layers, heads, vocab, tp, pp, dp, mbs, ga, seq, zero = (
            int(float(r[k]))
            for k in (
                "hidden_size",
                "num_layers",
                "num_heads",
                "vocab_size",
                "tp",
                "pp",
                "dp",
                "mbs",
                "batch_accum",
                "seq_len",
                "zero_stage",
            )
        )
        oom = r["status"] == "OOM"
        kv = 8 if r["name"].endswith("_gqa8") else heads
        gbs = dp * mbs * ga
        # The raw OOM rows report batch size in tokens, successful rows in samples.
        if int(float(r["gbs"])) != gbs * (seq if oom else 1):
            raise ValueError(f"Inconsistent batch units for {r['job_id']}")
        if tp * pp * dp != int(float(r["nodes"])) * 8 or r["tp_mode"] != "REDUCE_SCATTER":
            raise ValueError(f"Unexpected topology for {r['job_id']}")
        if not oom and (
            r["dtype"] != "torch.bfloat16"
            or kv != int(float(r["num_kv_heads"]))
            or (h <= 3072) != (r["tie_word_embeddings"] == "True")
            or r["pp_engine"] != "OneForwardOneBackwardPipelineEngine"
        ):
            raise ValueError(f"Unsupported architecture for {r['job_id']}")
        rows.append(
            dict(
                id=r["job_id"],
                h=h,
                layers=layers,
                heads=heads,
                kv=kv,
                vocab=vocab,
                tp=tp,
                pp=pp,
                dp=dp,
                mbs=mbs,
                seq=seq,
                gbs=gbs,
                zero=zero,
                observed=None if oom else float(r["tok/s/gpu"]),
                # Nanotron divides by 1024**3 despite the column label.
                observed_alloc_gib=None if oom else float(r["Mem Alloc (GB)"]),
            )
        )
    return sorted(rows, key=lambda r: r["id"])


def sample(rows):
    # Freeze by workload and a hash of job ID. Do not use measured performance to rank.
    result = []
    for h, gpus, kv in [(2048, 32, 32), (3072, 64, 32), (4096, 64, 32), (8192, 128, 64), (8192, 256, 8)]:
        group = [
            r
            for r in rows
            if r["h"] == h
            and r["kv"] == kv
            and r["tp"] * r["pp"] * r["dp"] == gpus
            and r["vocab"] == 131072
            and r["gbs"] == 256
        ]
        group.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
        result.extend([r for r in group if r["observed"] is not None][:5])
        result.extend([r for r in group if r["observed"] is None][:1])
    return [{k: v for k, v in r.items() if k != "observed_alloc_gib"} for r in result]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, help="Use an already downloaded source CSV")
    p.add_argument("--sample", action="store_true", help="Reproduce the small offline selection")
    p.add_argument("--dest", type=Path)
    opts = p.parse_args()
    rows = extract(opts.csv.read_bytes() if opts.csv else download())
    if opts.sample:
        rows = sample(rows)
    dest = opts.dest or WORK / ("nanotron_sample.json" if opts.sample else "nanotron_full.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc = {"source": SOURCE, "sha256": DIGEST, "rows": rows}
    dest.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows -> {dest}")


if __name__ == "__main__":
    main()
