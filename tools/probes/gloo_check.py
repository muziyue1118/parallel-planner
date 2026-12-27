"""Local sensitivity probe, not an H100 network measurement.
Run python -B gloo_check.py [2 4 8] on a machine with CPU torch, Gloo.
An unzipped CPU-only wheel can optionally be placed in ./torch-cpu/.
"""
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path
import sys
import json
import time
from datetime import timedelta


ROOT = Path(__file__).resolve().parent
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "OFF"
WARMUP = 20
SAMPLES = 120


def worker(rank, size, store_path, outdir):
    if (ROOT / "torch-cpu").exists():
        sys.path.insert(0, str(ROOT / "torch-cpu"))
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size,
                            init_method=store_path, timeout=timedelta(seconds=50))
    # Single-input 3D AG fingerprint (9 int64 slots) and dual tensor 3D RS (15 slots).
    # Slots: op type, sequence number, tensor count, dtypes, devices, dimensions and shape.
    fingerprints = [torch.arange(n, dtype=torch.int64) for n in (9, 15)]
    lengths = [torch.tensor([x.numel()], dtype=torch.int64) for x in fingerprints]
    gathered = [[torch.empty_like(x) for _ in range(size)] for x in fingerprints]
    gathered_len = [torch.empty_like(lengths[0]) for _ in range(size)]
    times = []
    try:
        dist.barrier()
        for i in range(WARMUP + SAMPLES):
            j = int(i % 10 >= 6)
            t0 = time.perf_counter_ns()
            dist.monitored_barrier(wait_all_ranks=True)
            t1 = time.perf_counter_ns()
            dist.all_gather(gathered_len, lengths[j])
            t2 = time.perf_counter_ns()
            dist.all_gather(gathered[j], fingerprints[j])
            t3 = time.perf_counter_ns()
            if i >= WARMUP:
                times.append([(t1-t0)/1e3, (t2-t1)/1e3, (t3-t2)/1e3, (t3-t0)/1e3])
        assert all(torch.equal(x, fingerprints[j]) for x in gathered[j])
        dist.barrier()
        Path(outdir, f"{rank}.json").write_text(json.dumps(dict(rank=rank, version=torch.__version__,
              debug=str(dist.get_debug_level()), samples_us=times)))
    finally:
        dist.destroy_process_group()


def summary(xs):
    return dict(median=statistics.median(xs), p90=sorted(xs)[int(.9*len(xs))-1])


def run(size):
    if size not in (2, 4, 8):
        raise ValueError(size)
    procs = []
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        url = (Path(d) / "gloo-rendezvous").as_uri()
        try:
            for rank in range(size):
                procs.append(subprocess.Popen([sys.executable, "-B", __file__, "worker", str(rank),
                                               str(size), url, d]))
            for proc in procs:
                if proc.wait(timeout=80):
                    raise RuntimeError(f"Failed, subprocess exit code {proc.returncode}")
            data = [json.loads(Path(d, f"{r}.json").read_text()) for r in range(size)]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
    names = ["barrier", "length_ag", "fingerprint_ag", "total"]
    stats = {name: summary([max(x["samples_us"][i][k] for x in data) for i in range(SAMPLES)])
             for k, name in enumerate(names)}
    item = dict(ranks=size, python=sys.version, platform=platform.platform(), torch=data[0]["version"],
                warmup=WARMUP, samples=SAMPLES, units="microseconds",
                rank_max_per_iteration=stats, rank_zero=summary([a[-1] for a in data[0]["samples_us"]]),
                data=data)
    (ROOT / f"gloo-{size}.json").write_text(json.dumps(item, indent=2))
    print(size, item["torch"], stats, item["rank_zero"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        for size in (sys.argv[1:] or [2,4,8]):
            run(int(size))
