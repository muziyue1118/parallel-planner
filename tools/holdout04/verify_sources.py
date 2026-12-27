"""Optional source check. Not part of forecasting or offline scoring."""

from pathlib import Path
import argparse, concurrent.futures, hashlib, json, statistics
from urllib.request import urlopen
from urllib.parse import quote

BASE = Path(__file__).resolve().parent
REV = "d5458b9f8c3c4a767e6f2c894b008cb95200e6f7"
RAW = f"https://raw.githubusercontent.com/mlcommons/training_results_v6.1/{REV}/"
KEYS = (
    "global_batch_size",
    "micro_batch_size",
    "gradient_accumulation_steps",
    "max_sequence_length",
    "tensor_parallelism",
    "pipeline_parallelism",
    "context_parallelism",
    "expert_parallelism",
    "lowest_numerical_precision_in_linear",
    "lowest_numerical_precision_in_attn",
    "lowest_numerical_precision_in_comm",
    "opt_name",
    "opt_gradient_clip_norm",
    "config_filename",
)


def read_trial(data):
    events = [
        json.loads(l.split(":::MLLOG ", 1)[1]) for l in data.decode("utf8").splitlines() if ":::MLLOG " in l
    ]
    statuses = [e["metadata"]["status"] for e in events if e["key"] == "run_stop"]
    if statuses != ["success"]:
        if not statuses and b"DistNetworkError" in data:
            return None
        raise ValueError(f"Unrecognized run status {statuses}")
    args = {e["key"]: e["value"] for e in events if e["key"] in KEYS}
    blocks = []
    start = None
    for e in events:
        if e["key"] == "block_start":
            if start is not None:
                raise ValueError("Nested block")
            start = e
        if e["key"] == "block_stop":
            length = e["metadata"]["step"] - start["metadata"]["step"]
            ms = e["time_ms"] - start["time_ms"]
            if length <= 0 or ms <= 0:
                raise ValueError("Invalid time or step count")
            blocks.append((length, ms))
            start = None
    if start or len(blocks) < 2:
        raise ValueError("Incomplete benchmark")
    steps, ms = map(sum, zip(*blocks[1:]))
    return args, dict(blocks=len(blocks) - 1, steps=steps, elapsed_ms=ms, step_time_s=ms / steps / 1000)


def summarize(files):
    all_args = None
    trials = []
    failed = []
    for path, data in files:
        item = read_trial(data)
        if item is None:
            failed.append(path)
            continue
        args, timing = item
        if all_args is not None and args != all_args:
            raise ValueError(f"Mixed configuration {path}")
        all_args = args
        trials.append(dict(path=path, **timing))
    return all_args, dict(
        trials=trials, failed=failed, step_time_s=statistics.median(i["step_time_s"] for i in trials)
    )


def main():
    ap = argparse.ArgumentParser(
        description="Verify upstream MLPerf logs (internet or local clone) and the MINT paper (local PDF, pypdf)."
    )
    ap.add_argument(
        "--checkout", type=Path, help="Local checkout of mlcommons/training_results_v6.1 at " + REV
    )
    ap.add_argument("--paper", type=Path, help="Optional local arXiv:2612.29748v1 PDF")
    ap.add_argument("--pair-paper", type=Path, help="Optional local arXiv:2611.18956v1 PDF")
    opts = ap.parse_args()
    source = json.loads((BASE / "sources.json").read_bytes())
    labels = json.loads((BASE / "sealed/observations.json").read_bytes())

    def check(path):
        if opts.checkout:
            data = (opts.checkout / path).read_bytes()
        else:
            with urlopen(RAW + quote(path), timeout=90) as r:
                data = r.read()
        if hashlib.sha256(data).hexdigest() != source["files"][path]:
            raise ValueError("Hash mismatch for " + path)
        return path, data

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(check, source["files"]))
    for key, meta in source["cases"].items():
        args, observed = summarize((p, data[p]) for p in meta["logs"])
        if args != meta["logged"] or labels[key] != observed:
            raise ValueError(key)
    print(f"Verified {len(source['cases'])} MLPerf configurations, {len(data)} files.")
    if opts.paper:
        import pypdf
        import re

        data = opts.paper.read_bytes()
        if hashlib.sha256(data).hexdigest() != source["mint_sha256"]:
            raise ValueError("MINT revision mismatch")
        text = pypdf.PdfReader(opts.paper).pages[20].extract_text(extraction_mode="layout")
        match = re.search(r"OLMoE\s+Training\s+([0-9.]+)\s+([0-9,]+)", text)
        label = labels["mint-olmoe"]
        if (
            not match
            or float(match[1]) != label["step_time_s"]
            or int(match[2].replace(",", "")) != label["tokens_per_s"]
        ):
            raise ValueError("MINT table mismatch")
        print("Verified MINT training time and throughput.")
    if opts.pair_paper:
        import pypdf
        import re

        data = opts.pair_paper.read_bytes()
        if hashlib.sha256(data).hexdigest() != "8baff91c093f9b0b2ffff95f6f7ae2962d4e0ad0c3bc576d68aa06f7819a1866":
            raise ValueError("Olmo-core revision mismatch")
        text = pypdf.PdfReader(opts.pair_paper).pages[102].extract_text(extraction_mode="layout")
        values = re.findall(r"sustains([0-9.]+)Ktokens/s/GPUat([0-9.]+)GiB", re.sub(r"\s+", "", text))
        observed = json.loads((BASE / "sealed/pair_observations.json").read_bytes())
        expected = [(observed[k]["tps_gpu"], observed[k]["peak_active_gib"]) for k in ("olmo-none", "olmo-full")]
        if [(round(float(speed) * 1000), float(gib)) for speed, gib in values] != expected:
            raise ValueError("Olmo-core Figure 62 mismatch")
        print("Verified Olmo-core throughput and peak active GiB.")


if __name__ == "__main__":
    main()
