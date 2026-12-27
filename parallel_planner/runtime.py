"""Optional execution assumptions. Latencies are inputs, never estimated from labels."""

from math import isfinite


def settings(t, h):
    u = t.setdefault("runtime", {})
    if not isinstance(u, dict):
        raise ValueError("training.runtime must be an object")
    for key, choices in dict(
        execution=("generic", "eager", "graphed"),
        prefetch=("automatic", "ahead", "demand"),
        tile_order=("n", "m", "compulsory"),
        tile_policy=("shape", "best", "fixed"),
    ).items():
        if u.setdefault(key, choices[0]) not in choices:
            raise ValueError("Bad runtime." + key)
    if u["tile_policy"] == "fixed":
        tile = u.get("tile")
        if not isinstance(tile, list) or tile not in [
            [128, 128],
            [128, 64],
            [64, 128],
            [64, 64],
            [128, 256],
            [256, 128],
        ]:
            raise ValueError("runtime.tile must be a supported [M,N] shape")
    defaults = dict(
        fsdp_staging=True,
        clip_norm=False,
        per_parameter_clip=False,
        apply_clip=False,
        post_backward_replica=False,
        eager_glu=False,
        local_permute=False,
    )
    for key, default in defaults.items():
        if type(u.setdefault(key, default)) is not bool:
            raise ValueError("Expected boolean runtime." + key)
    for key in ("data_workers", "expert_dispatch_syncs", "expert_return_syncs", "batch_bytes_per_token"):
        v = u.setdefault(key, 0)
        if type(v) is not int or v < 0:
            raise ValueError("Expected nonnegative integer runtime." + key)
    if u["apply_clip"] and not u["clip_norm"]:
        raise ValueError("apply_clip requires clip_norm")
    if u["execution"] == "graphed" and (u["expert_dispatch_syncs"] or u["expert_return_syncs"]):
        raise ValueError("A full graph cannot depend on host routing splits")
    cache = {
        "B200": 126,
        "B300": 126,
        "GB200": 126,
        "GB300": 126,
        "H100": 50,
        "H200": 50,
        "H800": 50,
        "A100": 40,
    }
    for obj, fields in [
        (h, dict(l2_mib=cache.get(h["gpu"], 0), sustained_bf16_tflops=0, sustained_fp8_tflops=0)),
        (
            u,
            dict(
                data_tokens_per_s=0,
                data_io_gbps=0,
                source_bytes_per_token=0,
                host_sync_us=0,
                host_enqueue_us=0,
                host_per_tensor_us=0,
                collate_us=0,
                device_copy_us=0,
            ),
        ),
    ]:
        for k, default in fields.items():
            val = obj.setdefault(k, default)
            if type(val) not in (float, int) or not isfinite(val) or val < 0:
                raise ValueError("Expected finite nonnegative " + k)
    if u.get("execution") == "graphed" and u.get("host_enqueue_us"):
        raise ValueError("Per-kernel host issue is incompatible with full graph replay")
    if h["mode"] != "ideal" and u["expert_dispatch_syncs"] and h.get("ep_host_us", 0):
        raise ValueError("Choose runtime expert_dispatch_syncs or ep_host_us to avoid double counting")
    if u["data_io_gbps"] and not u["source_bytes_per_token"]:
        raise ValueError("Data IO rate needs source_bytes_per_token")


def input_period(c, s):
    """Steady stream per rank, one update, shared IO budget per node."""
    h, t = c["hardware"], c["training"]
    u = t.get("runtime", {})
    count = t["seq"] * t["global_batch"] / s["dp"] if u else 0
    if not u or h["mode"] == "ideal":
        return dict(serial=0, producer=0, h2d=0)
    n = s["microbatches"]
    workers = u["data_workers"]
    readers = min(h["per_node"], s["dp"])
    io = (
        count * u["source_bytes_per_token"] * readers / (1e9 * u["data_io_gbps"])
        if u["data_io_gbps"]
        else 0
    )
    tokens = count / u["data_tokens_per_s"] if u["data_tokens_per_s"] else 0
    prep = (tokens + u["collate_us"] * 1e-6 * n) / max(workers, 1)
    # Sustained independent producer and disk. No concurrency credit for a
    # blocking iterator. Explicit device copies drain before first compute.
    h2d = count * u["batch_bytes_per_token"] / (h["pcie_gbps"] * 1e9) + u["device_copy_us"] * 1e-6 * n
    return dict(
        serial=0 if workers else io + prep,
        producer=max(io, prep) if workers else 0,
        h2d=h2d,
        tokenize=tokens,
        io=io,
        workers=workers,
        local_tokens=count,
    )


def dispatch_wait(c, count):
    u = c["training"].get("runtime", {})
    if not u or c["hardware"]["mode"] == "ideal":
        return 0.0
    return count * u["host_sync_us"] * 1e-6


def clip(c, elements, ntensors):
    from .cost import _bw

    h, t = c["hardware"], c["training"]
    u = t.get("runtime", {})
    if not u.get("clip_norm") or not elements or h["mode"] == "ideal":
        return 0.0, 0.0
    size = elements * t["grad_bytes"]
    bw = h["hbm_tbps"] * 1e12 * _bw(h)
    groups = max(1, ntensors) if u["per_parameter_clip"] else 1
    calls = (3 + int(u["apply_clip"])) * groups + 3
    volume = size * (1 + 2 * int(u["apply_clip"]))
    device = volume / bw + calls * h["launch_us"] * 1e-6
    if u["execution"] != "graphed":
        cpu = (u["host_per_tensor_us"] * groups + u["host_enqueue_us"] * calls) * 1e-6
        device = max(device, cpu) + u["host_sync_us"] * 1e-6
    return device, volume
