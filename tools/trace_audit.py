"""Offline interval audit of a Chrome Trace Event JSON training step (Python 3.10+)."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json
import math
from pathlib import Path
import re
import sys

DEVICE = ("compute", "communication", "copy", "memset")
HOST = ("sync_api", "dispatch_api", "other_api", "data", "scalar_read")
CATEGORIES = DEVICE + HOST
DATA_MARKERS = (
    "dataloader",
    "collate_fn",
    "tokeniz",
    "data_prep",
    "data preparation",
    "input_pipeline",
    "load_batch",
    "get_batch",
    "fetch_batch",
)


def _valid(v):
    return type(v) in (float, int) and math.isfinite(v)


def _spans(events, stats):
    """Pair synchronous B/E events on each thread. Ignore asynchronous annotations."""
    stack = defaultdict(list)
    for e in events:
        if not isinstance(e, dict):
            continue
        phase = e.get("ph")
        if phase not in ("X", "B", "E"):
            continue
        key = str(e.get("pid", "?")), str(e.get("tid", "?"))
        start = e.get("ts")
        if not _valid(start):
            stats["bad_time"] += 1
            continue
        if phase == "B":
            stack[key].append(e)
            continue
        if phase == "E":
            if not stack[key]:
                stats["unpaired_end"] += 1
                continue
            end = start
            e = stack[key].pop()
            start = e["ts"]
        else:
            dur = e.get("dur")
            if not _valid(dur):
                stats["bad_time"] += 1
                continue
            end = start + dur
        if not _valid(end) or end <= start:
            stats["nonpositive_or_invalid_span"] += 1
            continue
        yield start, end, e
    stats["unpaired_begin"] = sum(map(len, stack.values()))


def _gpu_id(e, pids):
    args = e.get("args", {})
    if isinstance(args, dict):
        for k in ("device", "Device", "device_id", "Device Id", "Device ID", "gpu", "gpu_id"):
            v = args.get(k)
            match = re.fullmatch(r"(?:(?:cuda|gpu)[: ]*)?(\d+)", str(v), re.I)
            if match:
                return match[1]
    pid = str(e.get("pid", "?"))
    return pids.get(pid, "pid:" + pid)


def _classify(e, pids):
    name = str(e.get("name", "")).lower()
    cat = str(e.get("cat", "")).lower()
    # Never count an enclosing annotation as a kernel or a driver call.
    if "gpu_user_annotation" in cat:
        return None, None
    if "annotation" in cat or cat in ("cpu_op", "python_function"):
        if any(x in name for x in DATA_MARKERS):
            return "data", None
        if name.startswith(("aten::item", "aten::_local_scalar_dense", "aten::tolist")):
            return "scalar_read", None
        return None, None
    api = any(
        word in cat
        for word in ("cuda_runtime", "cuda_driver", "hip_runtime", "hip_api", "cuda api", "cuda driver")
    )
    if api or (
        not cat
        and re.match(
            r"^(?:cuda|hip|cu)(?:launch|graphlaunch|stream|event|devicesynchronize|ctxsynchronize|memcpy|memset)",
            name,
        )
    ):
        if "synchronize" in name or "waitsignal" in name:
            return "sync_api", None
        if any(word in name for word in ("launch", "memcpy", "memset", "waitevent", "eventrecord")):
            return "dispatch_api", None
        return "other_api", None
    pid = str(e.get("pid", "?"))
    if "memset" in cat or (pid in pids and name.startswith("memset")):
        return "memset", _gpu_id(e, pids)
    if "memcpy" in cat or "gpu_copy" in cat or (pid in pids and name.startswith("memcpy")):
        return "copy", _gpu_id(e, pids)
    if "kernel" in cat or "gpu_op" in cat or (pid in pids and not cat):
        comm = any(
            x in name
            for x in (
                "nccl",
                "rccl",
                "nvshmem",
                "deepep",
                "hybridep",
                "alltoall",
                "all_to_all",
                "allreduce",
                "all_reduce",
                "reduce_scatter",
                "allgather",
                "all_gather",
            )
        )
        return ("communication" if comm else "compute"), _gpu_id(e, pids)
    if not cat and any(x in name for x in DATA_MARKERS):
        return "data", None
    return None, None


def _measure(spans, start, end):
    """Integrate disjoint half-open intervals. No duration is charged twice to a partition."""
    boundaries = [(start, "", 0), (end, "", 0)]
    calls = Counter()
    for a, b, kind in spans:
        a, b = max(a, start), min(b, end)
        if b <= a:
            continue
        boundaries.extend(((a, kind, 1), (b, kind, -1)))
        calls[kind] += 1
    active = Counter()
    coverage = Counter()
    overlap = Counter()
    partition = Counter()
    host_gaps = Counter()
    gaps = []
    prev = start
    for at, kind, delta in sorted(boundaries):
        dt = at - prev
        if dt > 0:
            flags = [k for k in CATEGORIES if active[k] > 0]
            gpu = [k for k in flags if k in DEVICE]
            host = [k for k in flags if k in HOST]
            for key in flags:
                coverage[key] += dt
            for x, y in combinations(flags, 2):
                overlap[x + "+" + y] += dt
            if gpu:
                partition["gpu_busy"] += dt
            else:
                partition["host_only" if host else "unattributed"] += dt
                for key in host:
                    host_gaps[key] += dt
                if not host:
                    if gaps and gaps[-1][1] == prev:
                        gaps[-1][1] = at
                    else:
                        gaps.append([prev, at])
            if host:
                coverage["host_any"] += dt
            if gpu and host:
                coverage["gpu_and_host"] += dt
            if len(gpu) > 1:
                coverage["gpu_multiple_classes"] += dt
            if "communication" in gpu and len(gpu) == 1:
                coverage["communication_alone_on_gpu"] += dt
        active[kind] += delta
        prev = at
    if not math.isclose(sum(partition.values()), end - start, rel_tol=1e-9, abs_tol=1e-6):
        raise ArithmeticError("Duration conservation check failed")
    return dict(
        partition_us={k: partition[k] for k in ("gpu_busy", "host_only", "unattributed")},
        intervals={k: calls[k] for k in CATEGORIES},
        union_us={
            k: coverage[k]
            for k in CATEGORIES
            + ("host_any", "gpu_and_host", "gpu_multiple_classes", "communication_alone_on_gpu")
        },
        pair_overlap_us=dict(overlap),
        host_during_gpu_gaps_us={k: host_gaps[k] for k in HOST},
        longest_unattributed=[
            dict(offset_us=a - start, duration_us=b - a)
            for a, b in sorted(gaps, key=lambda x: x[0] - x[1])[:10]
        ],
    )


def audit(doc, *, step=None, start_us=None, end_us=None, gpu=None, host_pid=None, model_ms=None):
    """Return an interval audit in microseconds. No trace content is transmitted."""
    events = doc.get("traceEvents") if isinstance(doc, dict) else doc
    if not isinstance(events, list):
        raise ValueError("Expected Chrome JSON traceEvents or an array of events")
    if (start_us is None) != (end_us is None) or (start_us is not None and step is not None):
        raise ValueError("Choose --step or provide both --start-us and --end-us")
    pids = {}
    for e in events:
        if not isinstance(e, dict) or e.get("ph") != "M" or e.get("name") != "process_name":
            continue
        args = e.get("args")
        if not isinstance(args, dict):
            continue
        tag = re.match(r"^(?:GPU|CUDA)[: #]*(\d+)\b", str(args.get("name", "")), re.I)
        if tag:
            pids[str(e.get("pid"))] = tag[1]
    steps = []
    hosts = []
    devices = defaultdict(list)
    subgroups = defaultdict(list)
    ignored = Counter()
    unknown = Counter()
    for a, b, e in _spans(events, ignored):
        name = str(e.get("name", ""))
        pid = str(e.get("pid", "?"))
        selected_host = host_pid is None or pid == str(host_pid)
        if (
            (name.startswith("ProfilerStep#") or step is not None and name == str(step))
            and selected_host
            and "gpu_user_annotation" not in str(e.get("cat", ""))
        ):
            steps.append((name, a, b, pid))
        kind, dev = _classify(e, pids)
        if kind in DEVICE:
            devices[dev].append((a, b, kind))
            label = name.lower()
            if kind == "compute" and any(k in label for k in ("gemm", "matmul", "blaslt", "grouped_mm")):
                subgroups[dev].append((a, b, "gemm_like"))
            if kind == "copy":
                if any(k in label for k in ("htod", "h2d", "host to device")):
                    subgroups[dev].append((a, b, "h2d"))
                elif any(k in label for k in ("dtoh", "d2h", "device to host")):
                    subgroups[dev].append((a, b, "d2h"))
        elif kind in HOST and selected_host:
            hosts.append((a, b, kind))
        elif kind is None:
            unknown["unclassified_spans"] += 1
    warnings = []
    if not devices:
        raise ValueError(
            "No recognizable GPU spans. Enable device tracing or use a Chrome JSON export with kernel/memcpy categories."
        )
    if gpu is None:
        if len(devices) > 1:
            raise ValueError("Select --gpu explicitly. Available devices: " + ", ".join(sorted(devices)))
        gpu = next(iter(devices))
    gpu = str(gpu)
    if gpu not in devices:
        raise ValueError("Unknown GPU. Available devices: " + ", ".join(sorted(devices)))
    if start_us is not None:
        if not (_valid(start_us) and _valid(end_us) and end_us > start_us):
            raise ValueError("Invalid time range")
        source = "manual"
    elif step is not None or steps:
        target = str(step)
        if target.isdecimal():
            target = "ProfilerStep#" + target
        choices = [item for item in steps if step is None or item[0] == target]
        if len(choices) != 1:
            raise ValueError(
                "Select a unique --step and optionally --host-pid. ProfilerStep markers: " + str(len(steps))
            )
        source, start_us, end_us, _ = choices[0]
        if not re.fullmatch(r"ProfilerStep#\d+", source):
            source = "named_marker"
        warnings.append(
            "Host step markers can cut asynchronous GPU activity. Inspect adjacent steps or specify an explicit aligned window."
        )
    else:
        relevant = devices[gpu] + hosts
        start_us = min(x[0] for x in relevant)
        end_us = max(x[1] for x in relevant)
        source = "recognized_trace_extent"
        warnings.append("No step marker. This extent can include several updates, startup or cooldown.")
    if host_pid is None and len(devices) > 1:
        warnings.append(
            "Host annotations include all processes. Select --host-pid to restrict them to one rank."
        )
    if gpu.startswith("pid:"):
        warnings.append("Device metadata missing. A process may contain multiple GPU streams or devices.")
    if not any(a < end_us and b > start_us for a, b, _ in devices[gpu]):
        raise ValueError("No GPU activity in the chosen window. Check time units, device and process.")
    result = _measure(devices[gpu] + hosts, start_us, end_us)
    if result["union_us"]["host_any"] == 0:
        warnings.append(
            "No recognized host calls or data markers in this window. Check the host PID and trace categories."
        )
    if not result["intervals"]["compute"]:
        warnings.append("No non-communication kernels identified. Check kernel trace coverage.")
    if any(ignored.values()):
        warnings.append("Some spans are unpaired or invalid. See trace_diagnostics for whole-file counts.")
    details = Counter()
    last = {}
    for a, b, tag in sorted(subgroups[gpu]):
        left = max(a, start_us, last.get(tag, start_us))
        stop = min(end_us, b)
        if stop > left:
            details[tag] += stop - left
            last[tag] = stop
    result["device_subsets_us"] = {k: details[k] for k in ("gemm_like", "h2d", "d2h")}
    if model_ms is not None:
        if not _valid(model_ms) or model_ms <= 0:
            raise ValueError("model_ms must be positive")
        result["window_minus_model_us"] = end_us - start_us - model_ms * 1000
    return dict(
        gpu=gpu,
        source=source,
        start_us=start_us,
        end_us=end_us,
        duration_us=end_us - start_us,
        warnings=warnings,
        trace_diagnostics={**ignored, **unknown},
        **result,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--gpu", help="Device ID or pid:N when metadata is missing")
    parser.add_argument("--host-pid", help="Limit host-side spans and markers to this process")
    parser.add_argument("--step", help="ProfilerStep number (e.g. 30) or exact custom step marker")
    parser.add_argument("--start-us", type=float)
    parser.add_argument("--end-us", type=float)
    parser.add_argument("--model-ms", type=float, help="Optional comparably scoped estimated step time")
    parser.add_argument("-o", "--out", type=Path)
    args = parser.parse_args(argv)
    try:
        opener = gzip.open if args.trace.suffix.lower() == ".gz" else open
        with opener(args.trace, "rt", encoding="utf-8-sig") as f:
            doc = json.load(f)
        result = audit(
            doc,
            step=args.step,
            start_us=args.start_us,
            end_us=args.end_us,
            gpu=args.gpu,
            host_pid=args.host_pid,
            model_ms=args.model_ms,
        )
        data = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out:
            if args.out.resolve() == args.trace.resolve() or (
                args.out.exists() and args.out.samefile(args.trace)
            ):
                raise ValueError("Output must differ from input")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(data, encoding="utf8")
            print(args.out)
        else:
            sys.stdout.write(data)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
