"""Post-freeze dense check. Read only MIT ORCD single-node Megatron text logs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
from statistics import mean, median
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from parallel_planner import replay

REPO = "mit-orcd/orcd-benchmarks"
REV = "ca385d2ec5d4468464bcfeb201b62a1dd770fa1e"
URL = f"https://raw.githubusercontent.com/{REPO}/{REV}/"
LOG = re.compile(r"(b[23]00)-nodes/output-megatron/megatron-1node-.*-g(\d+)\.(\d+)")
WINDOW = re.compile(r"iteration\s+(\d+)/\s*100\s+\| consumed samples:\s+(\d+) "
                    r"\| elapsed time per iteration \(ms\):\s*([\d.]+)")


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as src:
                return src.read().decode("utf-8")
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def model(gpu, n):
    return dict(
        model=dict(name="ORCD GPT", hidden=4096, layers=36, heads=32, kv_heads=32,
                   ffn=14336, ffn_kind="gelu", vocab=50432, tied=True),
        training=dict(seq=2048, global_batch=128 * n, grad_bytes=4, precision="bf16",
                      attention_kernel="flash", runtime=dict(clip_norm=True),
                      storage=dict(layout="mixed", norm="layernorm", position_embeddings=2048,
                                   linear_bias=True, fused_qkv=True, activation="fused",
                                   ce="eager", update="fused")),
        strategy=dict(tp=1, pp=1, mbs=4, zero=0, overlap=False, sp=False, recompute="none"),
        hardware=dict(gpu=gpu, gpus=n, per_node=8, use_curves=False),
    )


def parse(path):
    text = fetch(URL + path)
    device, count, job = LOG.fullmatch(path).groups()
    gpu, n = device.upper(), int(count)
    if "ChildFailedError" in text or "Exited with exit code 1" in text:
        return job + " failed job"
    if re.search(r"number of (?:skipped|nan) iterations:\s*[1-9]", text):
        return job + " skipped or nonfinite steps"
    windows = [(int(i), int(s), float(ms)) for i, s, ms in WINDOW.findall(text) if int(i) > 10]
    if ("[after training is done]" not in text
            or [i for i, _, _ in windows] != list(range(20, 101, 10))
            or any(s != i * n * 128 or ms <= 0 for i, s, ms in windows)):
        return job + " incomplete training or timing"
    args = dict(re.findall(r"^ +(\w+) +\.+ +(\S+)", text, re.M))
    for key, value in dict(num_layers=36, hidden_size=4096, ffn_hidden_size=14336,
                           seq_length=2048, num_attention_heads=32, global_batch_size=n * 128,
                           micro_batch_size=4, world_size=n, tensor_model_parallel_size=1,
                           pipeline_model_parallel_size=1, bf16=True, fp8=None, swiglu=False,
                           untie_embeddings_and_output_weights=False, overlap_grad_reduce=False,
                           use_distributed_optimizer=False, recompute_granularity=None).items():
        if args.get(key) != str(value):
            raise ValueError((job, key, args.get(key), value))
    if "new size: 50432" not in text or "grad_reduce_in_fp32=True" not in text:
        raise ValueError(job + " vocab or gradient reduction mismatch")
    observed = 2048 * 128 * n * 1000 / mean(x[2] for x in windows)
    timers = []
    if n == 1:
        for name in ("forward-backward", "batch-generator", "optimizer"):
            samples = re.findall(rf"\n  {name}:\s+rank\s+0: ([\d.]+)", text)
            if len(samples) < 9:
                raise ValueError((job, name, samples))
            timers.append(mean(map(float, samples[-9:])))
    return gpu, n, job, observed, timers


def main():
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    paths = sorted(x["path"] for x in tree["tree"] if LOG.fullmatch(x["path"]))
    if tree["truncated"] or len(paths) != 28:
        raise ValueError("Unexpected source inventory")
    with ThreadPoolExecutor(max_workers=5) as pool:
        logs = list(pool.map(parse, paths))
    rows, breakdown = [], []
    for gpu, n, job, obs, timers in (v for v in logs if not isinstance(v, str)):
        result = replay(model(gpu, n), detail=False)
        pred = result["tokens_per_second"]
        rows.append((gpu, n, job, obs, pred, pred / obs - 1, result["feasible"]))
        if n == 1:
            fb, batch, opt = timers
            breakdown.append(f"| {gpu} | {job} | {2048 * 128 * 1000 / obs:.1f} | "
                             f"{result['time_ms']:.1f} | {fb:.1f} | {batch:.1f} | {opt:.1f} |")
    lines = ["# MIT ORCD dense GPT, single node", "",
             "[Protocol and pinned sources](../tools/dense04/README.md). Post-freeze supplemental check.",
             "", "Excluded jobs — " + ", ".join(v for v in logs if isinstance(v, str)), "",
             "| GPU | Runs | Median APE | Mean APE | Mean signed error | Within 15% | Predicted fit |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for g in ("B200", "B300", "All"):
        group = [v for v in rows if g in ("All", v[0])]
        errors = [v[5] for v in group]
        lines.append(f"| {g} | {len(group)} | {median(map(abs, errors)):.2%} | "
                     f"{mean(map(abs, errors)):.2%} | {mean(errors):+.2%} | "
                     f"{sum(abs(x) <= .15 for x in errors)} | {sum(v[6] for v in group)} |")
    lines.extend(["", "Cluster tokens/s, including nominal estimates for any rejected runs.", "",
                  "| GPU | DP | Job | Measured | Predicted | Error | Predicted fit |",
                  "|---|---:|---|---:|---:|---:|---|"])
    for gpu, n, job, obs, pred, err, fit in rows:
        lines.append(f"| {gpu} | {n} | {job} | {obs:,.0f} | {pred:,.0f} | {err:+.2%} | {fit} |")
    lines.extend(["", "Single-device diagnostics in ms/step. Megatron timers may nest.",
                  "Forward-backward includes host-side overhead and batch generation.", "",
                  "| GPU | Job | Step | Predicted step | Forward-backward | Batch generator | Optimizer |",
                  "|---|---|---:|---:|---:|---:|---:|", *breakdown])
    out = ROOT / "reports/dense04.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:11]))


if __name__ == "__main__":
    main()
