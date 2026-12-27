"""Local Gloo contention probe. Run python -B gloo_groups.py 2x4 4x2 16x1.
Arguments indicate TP group size x independent groups on one host.
All processes rendezvous once after warmup. No cross-group barriers are
inserted into the measured loop. Group maxima by sample index thus measure
tail sensitivity, not a strict simultaneous wall-clock critical path.
"""
from gloo_check import ROOT, WARMUP, SAMPLES, summary
import sys, os, json, platform, subprocess, tempfile, time
from pathlib import Path
from datetime import timedelta

def wait_for(ready):
    start = time.monotonic()
    while not ready():
        if time.monotonic() - start > 65:
            raise TimeoutError("Rendezvous timed out")
        time.sleep(0.002)

def worker(group, rank, size, outdir):
    if (ROOT / "torch-cpu").exists():
        sys.path.insert(0, str(ROOT / "torch-cpu"))
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size,
                            init_method=(outdir/f"gloo-{group}").as_uri(), timeout=timedelta(seconds=50))
    fingerprints = [torch.arange(n, dtype=torch.int64) for n in (9, 15)]
    lengths = [torch.tensor([x.numel()], dtype=torch.int64) for x in fingerprints]
    gathered = [[torch.empty_like(x) for _ in range(size)] for x in fingerprints]
    gathered_len = [torch.empty_like(lengths[0]) for _ in range(size)]
    times = []
    try:
        dist.barrier()
        for i in range(WARMUP + SAMPLES):
            if i == WARMUP:
                (outdir/f"{group}-{rank}.ready").touch()
                wait_for((outdir/"go").exists)
                dist.barrier()
                t_start = time.perf_counter_ns()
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
        (outdir/f"{group}-{rank}.json").write_text(json.dumps(dict(group=group, rank=rank,
            version=torch.__version__, debug=str(dist.get_debug_level()), start_ns=t_start,
            finish_ns=t3, samples_us=times)))
    finally:
        dist.destroy_process_group()

def stats(data):
    return {name: summary([max(x["samples_us"][i][k] for x in data) for i in range(SAMPLES)])
            for k,name in enumerate(["barrier", "length_ag", "fingerprint_ag", "total"])}

def run(size, groups):
    if (size,groups) not in {(2,4),(4,2),(8,1),(16,1)}:
        raise ValueError((size,groups))
    procs = []
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        try:
            for g in range(groups):
                for rank in range(size):
                    procs.append(subprocess.Popen([sys.executable, "-B", __file__, "worker", str(g),
                                               str(rank), str(size), d]))
            wait_for(lambda: len(list(Path(d).glob("*.ready"))) == size*groups)
            Path(d,"go").touch()
            for proc in procs:
                if proc.wait(timeout=80):
                    raise RuntimeError(f"Failed, subprocess exit code {proc.returncode}")
            data = [json.loads(Path(d, f"{g}-{r}.json").read_text()) for g in range(groups) for r in range(size)]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
    span=max(x["finish_ns"] for x in data)-min(x["start_ns"] for x in data)
    common=min(x["finish_ns"] for x in data)-max(x["start_ns"] for x in data)
    item=dict(ranks=size, groups=groups, python=sys.version, platform=platform.platform(),
              torch=data[0]["version"], logical_cpus=os.cpu_count(), warmup=WARMUP,
              samples=SAMPLES, units="microseconds", concurrent_window_fraction=common/span,
              max_by_sample_index=stats(data), group_stats=[stats([x for x in data if x["group"]==g])
                                                             for g in range(groups)],data=data)
    (ROOT / f"gloo-{size}x{groups}.json").write_text(json.dumps(item, indent=2))
    print(size,groups,"concurrent",common/span,item["max_by_sample_index"]["total"],
          [x["total"] for x in item["group_stats"]],flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(*map(int,sys.argv[2:5]), Path(sys.argv[5]))
    else:
        for pair in (sys.argv[1:] or ["2x4","4x2"]):
            run(*map(int,pair.split("x")))
