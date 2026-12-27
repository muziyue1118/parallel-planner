"""Data-only scenario inputs. Importing executable PyTorch is opt-in and separate."""

import copy
import json
import math
import re
from collections import defaultdict
from pathlib import Path

# Per accelerator. Dense Tensor Core peaks, decimal GB, TB/s, TFLOP/s, GB/s.
# Link bandwidth is unidirectional. See docs/inputs.md for assumptions and sources.
_GPU = {
    "H100": (80, 3.35, 989, 1979, 450),
    "H800": (80, 3.35, 989, 1979, 200),
    "H200": (141, 4.8, 989, 1979, 450),
    "B200": (180, 8.0, 2250, 4500, 900),
    "B300": (288, 8.0, 2500, 5000, 900),
    "A100": (80, 2.039, 312, 312, 300),
}
_PEAKS = ("hbm_gb", "hbm_tbps", "bf16_tflops", "fp8_tflops", "nvlink_gbps")
GPU_PRESETS = {k: dict(zip(_PEAKS, v)) for k, v in _GPU.items()}
_STRATEGY = dict(
    tp=1,
    pp=1,
    cp=1,
    ep=1,
    etp=1,
    vp=1,
    mbs=1,
    zero=1,
    schedule="1f1b",
    recompute="none",
    cross="direct",
    cp_algo="ring",
    overlap=True,
    lengths=[],
    offload=False,
    sp=True,
    bucket_mb=128,
    collective="ring",
    placement="compact",
)
_KINDS = ("score", "probability", "indices", "kv", "hidden", "index_k", "candidates", "custom")
_ALIASES = {
    "attention_probability": "probability",
    "attention_probabilities": "probability",
    "attention_score": "score",
    "attention_scores": "score",
    "logits": "score",
    "topk_indices": "indices",
    "hidden_states": "hidden",
    "candidate_scores": "candidates",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _num(x, where, *, integer=False, minimum=0, positive=False):
    valid = (
        isinstance(x, int if integer else (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
        and x >= minimum
        and (not positive or x > 0)
    )
    _check(valid, f"Invalid {'integer' if integer else 'number'} for {where}: {x!r}")
    return x


def _ints(d, keys, where, minimum=1):
    for k in keys.split():
        _num(d.get(k), f"{where}.{k}", integer=True, minimum=minimum)


def _options(x, allowed, where):
    _check(x in allowed, f"{where}: expected one of {', '.join(allowed)}, got {x!r}")
    return x


def _mapping(x, where):
    _check(isinstance(x, dict), f"{where} must be a mapping")
    return x


def _read(path):
    path = Path(path)
    data = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("Install PyYAML for YAML input, or use JSON") from exc
        try:
            return _mapping(yaml.safe_load(data), str(path))
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    return _mapping(json.loads(data), str(path))


def load(source):
    """Load a local YAML/JSON scenario or normalize a dictionary. Never executes model code."""
    if isinstance(source, dict):
        return normalize(source)
    path = Path(source)
    raw = _read(path)
    model = raw.get("model")
    if isinstance(model, str):
        raw["model"] = import_model(path.parent / model)
    elif isinstance(model, dict) and "hf_config" in model:
        raw["model"] = {**import_model(path.parent / model.pop("hf_config")), **model}
    return normalize(raw)


def _hardware(raw):
    gpu = str(raw.get("gpu", "H100")).upper()
    if gpu not in GPU_PRESETS:
        missing = set(_PEAKS) - raw.keys()
        _check(not missing, f"{gpu}: supply {sorted(missing)} for a custom GPU")
    h = dict(
        gpus=8,
        per_node=8,
        nic_gbps=50,
        pcie_gbps=64,
        intra_us=2.0,
        inter_us=6.0,
        oversubscription=1,
        cpu_gbps=300,
        cpu_gb=1024,
        numa_nodes=2,
        reserve_gb=3,
        efficiency=0.62,
        bw_efficiency=0.75,
        mode="calibrated",
    )
    h.update(GPU_PRESETS.get(gpu, {}))
    h.update(raw)
    h["gpu"] = gpu
    h.setdefault("use_curves", False)
    _check(type(h["use_curves"]) is bool, "hardware.use_curves must be boolean")
    if h["use_curves"] and not Path(__file__).with_name("data").joinpath("kernels.json").is_file():
        raise ValueError("Optional noncommercial table absent. Disable use_curves or see docs/data.md")
    if gpu in ("B200", "B300"):
        h.setdefault("supports_mx", True)
    h.setdefault("nics", h["per_node"])
    h.setdefault("nvlink_domain_size", h["per_node"])
    h.setdefault(
        "sms",
        {
            "A100": 108,
            "H100": 132,
            "H200": 132,
            "H800": 132,
            "B200": 148,
            "B300": 148,
            "GB200": 148,
            "GB300": 148,
        }.get(gpu, 128),
    )
    h.setdefault("launch_us", 2.0)
    h.setdefault("host_forward_us", 0.0)
    h.setdefault("host_backward_us", 0.0)
    h.setdefault("collective_check_us", 0.0)
    h.setdefault("dp_check_us", 0.0)
    h.setdefault("issue_mode", "pipelined")
    _options(h["issue_mode"], ("pipelined", "serialized"), "hardware.issue_mode")
    _num(h["dp_check_us"], "hardware.dp_check_us")
    _ints(h, "gpus per_node nics numa_nodes nvlink_domain_size sms", "hardware")
    for k in (*_PEAKS, "nic_gbps", "pcie_gbps", "cpu_gbps", "cpu_gb"):
        _num(h[k], f"hardware.{k}", positive=True)
    for k in (
        "intra_us",
        "inter_us",
        "reserve_gb",
        "launch_us",
        "host_forward_us",
        "host_backward_us",
        "collective_check_us",
    ):
        _num(h[k], f"hardware.{k}")
    _check(h["reserve_gb"] < h["hbm_gb"], "hardware.reserve_gb must be smaller than hbm_gb")
    _num(h["oversubscription"], "hardware.oversubscription", minimum=1)
    for k in ("efficiency", "bw_efficiency"):
        _check(_num(h[k], f"hardware.{k}", positive=True) <= 1, f"hardware.{k} must be <= 1")
    _options(h["mode"], ("calibrated", "ideal", "robust"), "hardware.mode")
    return h


def _model(raw):
    if ("hidden_size" in raw or "text_config" in raw or "n_embd" in raw) and "hidden" not in raw:
        raw = _hf(raw)
    m = dict(
        name="model",
        experts=1,
        topk=1,
        shared_experts=0,
        moe_start=0,
        tied=False,
        mtp=0,
        window=0,
        index_k=0,
        explicit_graph=False,
        ffn_kind="swiglu",
    )
    m.update(raw)
    layers = m.pop("layers", None)
    if isinstance(layers, int):
        _num(layers, "model.layers", integer=True, positive=True)
        layers = [{} for _ in range(layers)]
    _check(isinstance(layers, list) and layers, "model.layers must be a positive count or nonempty list")
    custom = all(isinstance(layer, dict) and layer.get("type") == "custom" for layer in layers)
    if custom:
        m.setdefault("hidden", 1)
        m.setdefault("heads", 1)
    m.setdefault("include_embeddings", not custom)
    m.setdefault("include_head", not custom)
    _ints(m, "hidden heads topk experts", "model")
    m.setdefault("vocab", 1 if custom else 32000)
    m.setdefault("ffn", 4 * m["hidden"])
    m.setdefault("kv_heads", m["heads"])
    m.setdefault("attention", "mha" if m["kv_heads"] == m["heads"] else "gqa")
    mla = m["attention"] == "mla" or bool(m.get("kv_rank"))
    m.setdefault("head_dim", 128 if mla else m["hidden"] // m["heads"])
    m.setdefault("value_dim", m["head_dim"])
    m.setdefault("moe_ffn", m["ffn"])
    m.setdefault("q_rank", 1536 if mla else 0)
    m.setdefault("kv_rank", 512 if mla else 0)
    m.setdefault("rope_dim", 64 if mla else 0)
    _ints(m, "vocab moe_layer_freq" if "moe_layer_freq" in m else "vocab", "model")
    _ints(m, "moe_start mtp", "model", 0)
    for k in ("tied", "include_embeddings", "include_head", "explicit_graph"):
        _check(isinstance(m[k], bool), f"model.{k} must be boolean")
    defaults = {
        k: v
        for k, v in m.items()
        if k not in ("cross_layer_dependencies", "metadata", "import_warnings", "graph", "edges")
    }
    merged = []
    for i, layer in enumerate(layers):
        where = f"model.layers[{i}]"
        if isinstance(layer, str):
            layer = dict(type=layer)
        d = {**defaults, **_mapping(layer, where), "index": i}
        _options(d["ffn_kind"], ("gelu", "swiglu"), where + ".ffn_kind")
        _ints(d, "experts", where)
        moe = d["experts"] > 1 and i >= m["moe_start"] and i % m.get("moe_layer_freq", 1) == 0
        d.setdefault("type", "moe" if moe else "dense")
        _options(d["type"], ("dense", "moe", "custom"), where + ".type")
        _options(d["attention"], ("mha", "gqa", "mla", "sparse"), where + ".attention")
        _ints(d, "hidden heads kv_heads head_dim value_dim ffn moe_ffn experts topk", where)
        _ints(d, "q_rank kv_rank rope_dim shared_experts window index_k", where, 0)
        _check(d["topk"] <= d["experts"], f"{where}: topk exceeds experts")
        _check(d["heads"] % d["kv_heads"] == 0, f"{where}: kv_heads must divide heads")
        if d["type"] == "custom":
            _ints(d, "params activation_bytes", where, 0)
            _num(d.get("fwd_flops"), where + ".fwd_flops")
            d.setdefault("output_bytes", d["activation_bytes"])
            _ints(d, "output_bytes", where, 0)
            for key in ("required_flops", "bwd_flops", "workspace_bytes"):
                if key in d:
                    _num(d[key], where + "." + key)
            _check(
                d.get("required_flops", 0) <= d["fwd_flops"] + d.get("bwd_flops", 2 * d["fwd_flops"]),
                "Required FLOPs cannot exceed the modeled forward plus backward work",
            )
            _num(d.get("workspace_bytes", 0), where + ".workspace_bytes", integer=True)
            backward = _num(d.get("bwd_flops", 2 * d["fwd_flops"]), where + ".bwd_flops")
            _check(
                _num(d.get("required_flops", 0), where + ".required_flops") <= backward + d["fwd_flops"],
                f"{where}.required_flops exceeds total modeled FLOPs",
            )
        merged.append(d)
    m["layers"] = merged
    return m


def normalize(raw):
    """Return a fresh JSON-compatible scenario. Already normalized scenarios are accepted."""
    c = copy.deepcopy(_mapping(raw, "scenario"))
    for key in ("model", "hardware", "training", "strategy", "search"):
        _mapping(c.setdefault(key, {}), key)
    model = c["model"]
    if "graph" in model:
        model = _unpack_graph(model)
    internal, external = model.pop("cross_layer_dependencies", []), c.get("cross_layer_dependencies", [])
    _check(
        isinstance(internal, list) and isinstance(external, list), "cross_layer_dependencies must be a list"
    )
    edges = internal + external
    m = c["model"] = _model(model)
    c.setdefault("name", m["name"])
    c["hardware"] = _hardware(c["hardware"])
    t = c["training"] = {
        **dict(precision="bf16", valid_fraction=1.0, skew=1.0, optimizer="adamw", framework="generic"),
        **c["training"],
    }
    _ints(t, "seq global_batch", "training")
    _check(
        not m.get("export_seq") or m["export_seq"] == t["seq"],
        "training.seq must match export_seq. Re-export with a different sequence length.",
    )
    _options(t["precision"], ("bf16", "fp16", "fp8", "fp8_mx"), "training.precision")
    _options(t["framework"], ("generic", "nanotron", "megatron_deepspeed"), "training.framework")
    if any(l["type"] == "moe" for l in m["layers"]):
        from .routing import settings

        settings(t, c["hardware"])
    if t["framework"] == "megatron_deepspeed":
        t.setdefault("attention_kernel", "materialized")
    t.setdefault(
        "attention_kernel",
        "materialized" if m["ffn_kind"] == "gelu" and t["precision"] == "fp16" else "flash",
    )
    t.setdefault("grad_bytes", 2 if t["precision"] == "fp16" else 4)
    t.setdefault("master_bytes", 4)
    t.setdefault("moment_bytes", 4)
    t.setdefault("foreach_workspace", False)
    if "storage" in t:
        from .memory04 import configure

        configure(t, c["hardware"])
    _check(type(t["moment_bytes"]) is int and t["moment_bytes"] in (2, 4), "moment_bytes must be 2 or 4")
    _check(type(t["foreach_workspace"]) is bool, "foreach_workspace must be boolean")
    _check(
        t["framework"] == "generic" or (t["moment_bytes"] == 4 and not t["foreach_workspace"]),
        "Fixed framework optimizer layout",
    )
    if t["moment_bytes"] != 4:
        _check(
            not c.get("assumptions", {}).get("adam_moments_roundtrip"),
            "FP32 moment certificate requires FP32 moments",
        )
    from .runtime import settings as execution_settings

    execution_settings(t, c["hardware"])
    _check(
        type(t["master_bytes"]) is int
        and t["master_bytes"] in (0, 2, 4)
        and (t["framework"] == "generic" or t["master_bytes"] == 4),
        "master_bytes must be 0, 2 or 4 for generic, 4 for framework profiles",
    )
    _check(t["grad_bytes"] in (2, 4), "training.grad_bytes must be 2 or 4")
    _check(
        t["framework"] != "nanotron" or (t["grad_bytes"] == 4 and t["attention_kernel"] == "flash"),
        "Nanotron profile models FP32 accumulation and FlashAttention",
    )
    _options(t.get("attention_kernel", "flash"), ("flash", "materialized"), "training.attention_kernel")
    _options(t.get("memory_policy", "nominal"), ("nominal", "conservative"), "training.memory_policy")
    _check(
        t.get("memory_policy") != "conservative" or t["framework"] in ("nanotron", "megatron_deepspeed"),
        "Conservative lifetime profile requires a supported specialized framework",
    )
    _options(t["optimizer"], ("adamw",), "training.optimizer")
    _check(
        _num(t["valid_fraction"], "training.valid_fraction", positive=True) <= 1,
        "training.valid_fraction must be <= 1",
    )
    _num(t["skew"], "training.skew", minimum=1)
    if "lengths" in t:
        _check(
            isinstance(t["lengths"], list) and len(t["lengths"]) == t["global_batch"],
            "training.lengths must specify one real length per sample",
        )
        for length in t["lengths"]:
            _num(length, "training.lengths", integer=True, positive=True)
            _check(length <= t["seq"], "Sample exceeds sequence length")
        t["valid_fraction"] = sum(t["lengths"]) / (t["global_batch"] * t["seq"])
    if "packed" in t:
        _check(isinstance(t["packed"], bool), "training.packed must be boolean")
        _check(not t["packed"] or "lengths" in t, "Supply lengths to account for packed attention")
    s = c["strategy"] = {**copy.deepcopy(_STRATEGY), **c["strategy"]}
    _ints(s, "tp pp cp ep etp vp mbs", "strategy")
    _ints(s, "zero", "strategy", 0)
    _check(s["zero"] <= 3, "strategy.zero must be 0..3")
    _num(s["bucket_mb"], "strategy.bucket_mb", positive=True)
    for k in ("overlap", "offload", "sp"):
        _check(isinstance(s[k], bool), f"strategy.{k} must be boolean")
    for k, options in {
        "schedule": "1f1b gpipe interleaved zero_bubble dualpipe combined",
        "recompute": "none selective full",
        "cross": "direct relay recompute stream offload local",
        "cp_algo": "ring a2a",
        "collective": "ring tree",
        "placement": "compact striped",
    }.items():
        _options(s[k], options.split(), f"strategy.{k}")
    _check(isinstance(s["lengths"], list), "strategy.lengths must be a list")
    for length in s["lengths"]:
        _num(length, "strategy.lengths", integer=True)
    c["cross_layer_dependencies"] = _expand_edges(edges, m, t["seq"]) if edges else []
    if t.get("packed"):
        _check(
            not (c["cross_layer_dependencies"] or any(l["type"] == "custom" for l in m["layers"])),
            "Packed custom/cross-layer tensors require explicit shape profiles",
        )
    return c


def _unpack_graph(raw):
    """Stable topological sort for a complete, explicit graph (no implicit chain edges)."""
    raw = dict(raw)
    graph = _mapping(raw.pop("graph"), "model.graph")
    _check("layers" not in raw, "Use either model.layers or model.graph")
    nodes, edges = graph.get("nodes"), graph.get("edges")
    _check(
        isinstance(nodes, list) and nodes and isinstance(edges, list),
        "model.graph requires nodes and edges lists",
    )
    index = {}
    for n in nodes:
        name = _mapping(n, "node").get("id")
        _check(isinstance(name, (str, int)) and name not in index, f"Invalid or repeated node id {name!r}")
        index[name] = n
    indegree = dict.fromkeys(index, 0)
    children = defaultdict(list)
    for e in edges:
        _mapping(e, "edge")
        a, b = e.get("src"), e.get("dst")
        _check(a in index and b in index, f"Missing node in graph edge {a!r} -> {b!r}")
        children[a].append(b)
        indegree[b] += 1
    order = [name for name, count in indegree.items() if not count]
    for a in order:
        for b in children[a]:
            indegree[b] -= 1
            if indegree[b] == 0:
                order.append(b)
    _check(len(order) == len(nodes), "Cycle in model.graph")
    positions = {name: i for i, name in enumerate(order)}
    raw["explicit_graph"] = True
    raw["layers"] = [{"type": "custom", **index[n]} for n in order]
    mapped = raw.setdefault("cross_layer_dependencies", [])
    for e in edges:
        d = {"kind": "custom", **e, "src": positions[e["src"]], "dst": positions[e["dst"]]}
        if d["kind"] == "custom" and "elements" not in d and "shape" not in d:
            d["elements"] = index[e["src"]].get("output_bytes", 0)
            d["bytes_per_element"] = 1
        mapped.append(d)
    return raw


def _source_index(token, dst):
    if isinstance(token, str):
        match = re.fullmatch(r"i\s*-\s*([1-9]\d*)", token)
        _check(match, f"Expected an integer or i-N for layer, got {token!r}")
        return dst - int(match[1])
    return _num(token, "source layer", integer=True)


def _edge_kind(value):
    return _options(_ALIASES.get(value, value), _KINDS, "edge kind")


def _edge_grad(edge, kind):
    grad = edge.get("grad")
    if grad is None:
        gradient = edge.get("gradient", {})
        if isinstance(gradient, dict):
            gradient = gradient.get("indices" if kind == "indices" else "scores")
        if gradient is None:
            grad = kind in ("hidden", "kv", "custom")
        elif isinstance(gradient, bool):
            grad = gradient
        else:
            _options(
                gradient,
                (
                    "detached",
                    "discrete",
                    "stop_gradient",
                    "full",
                    "differentiable",
                    "propagate",
                    "backprop",
                ),
                "gradient",
            )
            grad = gradient in ("full", "differentiable", "propagate", "backprop")
    _check(isinstance(grad, bool), "grad must be boolean")
    _check(not (kind == "indices" and grad), "Discrete indices cannot carry gradients")
    return grad


def _edge(d, src, dst, layer, seq, group, aggregation, weight, k):
    kind = _edge_kind(d.get("output", d.get("kind", "hidden")))
    bpe = d.get("bytes_per_element", 4 if kind == "indices" else 2)
    if "dtype" in d:
        sizes = {
            "fp8": 1,
            "uint8": 1,
            "int8": 1,
            "bf16": 2,
            "fp16": 2,
            "fp32": 4,
            "int32": 4,
            "int64": 8,
            "fp64": 8,
        }
        bpe = sizes[_options(d["dtype"], tuple(sizes), "dtype")]
        _check(
            "bytes_per_element" not in d or d["bytes_per_element"] == bpe,
            "Conflicting dtype and bytes_per_element",
        )
    elements = d.get("elements", 0)
    if "shape" in d:
        shape = d["shape"]
        _check(isinstance(shape, list) and shape and kind == "custom", "shape requires a custom edge")
        dims = {"S": seq, "H": layer["hidden"], "A": layer["heads"], "K": k}
        elements = math.prod(_num(dims.get(x, x), "shape", integer=True, positive=True) for x in shape)
    _check(kind != "custom" or elements > 0, "custom edge needs elements per sample or shape")
    heads = d.get("heads", layer["heads"])
    allowed = d.get("allowed_implementations", [])
    _check(
        isinstance(allowed, list) and all(isinstance(x, str) for x in allowed),
        "allowed_implementations must be a list of names",
    )
    # A source can feed several consumers. Ranking k affects the source size only for sparse data.
    source_k = k if kind in ("indices", "candidates") else 0
    source_group = d.get("source_group", f"{src}:{kind}:{heads}:{bpe}:{elements}:{source_k}")
    _check(isinstance(source_group, str) and source_group, "source_group must be a non-empty string")
    e = dict(
        src=src,
        dst=dst,
        kind=kind,
        grad=_edge_grad(d, kind),
        group=group,
        source_group=source_group,
        aggregation=aggregation,
        k=k,
        heads=heads,
        bytes_per_element=bpe,
        elements=elements,
        weight=weight,
        allowed_implementations=allowed,
        operator=d.get("operator", ""),
    )
    _ints(e, "heads bytes_per_element", "edge")
    _ints(e, "k elements", "edge", 0)
    if kind in ("indices", "candidates"):
        _check(k > 0, f"{kind} requires k")
    _check(
        isinstance(weight, (int, float)) and not isinstance(weight, bool) and math.isfinite(weight),
        "Weights must be finite numbers",
    )
    return e


def _expand_edges(edges, m, seq):
    _check(isinstance(edges, list), "cross_layer_dependencies must be a list")
    result = []
    n = len(m["layers"])
    for j, rule in enumerate(edges):
        _mapping(rule, "dependency")
        consumer = _mapping(rule.get("consumer", {}), "consumer")
        dst = rule.get("dst", consumer.get("layer", "i"))
        dynamic = dst == "i"
        if dynamic:
            start, stop, stride = rule.get("start", 0), rule.get("stop", n), rule.get("stride", 1)
            _num(start, "start", integer=True)
            _num(stop, "stop", integer=True)
            _num(stride, "stride", integer=True, positive=True)
            _check(start < stop <= n, "Expected 0 <= start < stop <= layer count")
            targets = range(start, stop, stride)
        else:
            _check(_num(dst, "dst", integer=True) < n, f"Unknown layer {dst}")
            targets = [dst]
        if "offsets" in rule:
            offsets = rule["offsets"]
            _check(
                isinstance(offsets, list) and all(type(i) is int and i < 0 for i in offsets),
                "offsets must be negative integers",
            )
            sources = [f"i{i}" for i in offsets]
        else:
            sources = rule.get("sources", [rule.get("src")])
        _check(isinstance(sources, list) and sources, "Nonempty dependency sources required")
        sources = [x if isinstance(x, dict) else {"layer": x} for x in sources]
        agg = rule.get("aggregation", "identity" if len(sources) == 1 else "sum")
        spec = agg if isinstance(agg, dict) else {"type": agg}
        agg = _options(
            spec.get("type"),
            ("identity", "none", "sum", "mean", "weighted_sum", "max", "concat", "union", "add", "custom"),
            "aggregation",
        )
        weights = spec.get("weights", rule.get("weights"))
        if weights is None:
            weights = [s.get("weight", rule.get("weight", 1.0)) for s in sources]
        _check(isinstance(weights, list) and len(weights) == len(sources), "Expected a weight per source")
        sel = _mapping(rule.get("selection", {}), "selection")
        _options(sel.get("type", "none"), ("none", "topk"), "selection.type")
        if sel.get("type") == "topk":
            _num(sel.get("k"), "selection.k", integer=True, positive=True)
        history = _options(rule.get("history", "error"), ("error", "skip", "available"), "history")
        for target in targets:
            k = sel.get("k", rule.get("k", m["layers"][target]["index_k"]))
            input_layers = [_source_index(s.get("layer", s.get("src")), target) for s in sources]
            _check(
                all(x < target for x in input_layers), f"Layer {target} has a cycle or future dependency"
            )
            if min(input_layers) < 0:
                _check(
                    dynamic and history != "error",
                    f"Insufficient history for layer {target}. Set start or history=skip/available",
                )
                if history == "skip":
                    continue
            group = str(rule.get("group", rule.get("name", f"edge{j}")))
            if dynamic:
                group += f":{target}"
            for src, source, weight in zip(input_layers, sources, weights):
                if src < 0:
                    continue
                d = {"operator": consumer.get("operator", ""), **rule, **source}
                if agg == "mean":
                    weight = (
                        1 / sum(i >= 0 for i in input_layers) if "weight" not in rule else rule["weight"]
                    )
                e = _edge(d, src, target, m["layers"][src], seq, group, agg, weight, k)
                result.append(e)
    groups, tensors = {}, {}
    for e in result:
        spec = (e["dst"], e["aggregation"], e["k"])
        _check(
            groups.setdefault(e["group"], spec) == spec,
            "Edges in an aggregation group must share destination, aggregation and k",
        )
        identity = (
            e["src"],
            e["kind"],
            e["heads"],
            e["bytes_per_element"],
            e["elements"],
            e["k"] if e["kind"] in ("indices", "candidates") else 0,
        )
        _check(
            tensors.setdefault(e["source_group"], identity) == identity,
            "A shared source_group must identify one source tensor with a consistent shape",
        )
    return sorted(result, key=lambda e: (e["dst"], e["src"], e["group"]))


def _hf(raw):
    """Translate local HF architecture metadata only. Never import remote model code."""
    obj = _mapping(raw.get("text_config", raw), "HF text_config")

    def get(*keys, default=None):
        return next((obj[k] for k in keys if obj.get(k) is not None), default)

    name = get("_name_or_path", "model_type", default="hf-model")
    hidden = get("hidden_size", "n_embd", "d_model")
    heads = get("num_attention_heads", "n_head", "n_heads")
    n = get("num_hidden_layers", "n_layer", "num_layers")
    for k, val in [("hidden_size", hidden), ("num_attention_heads", heads), ("num_hidden_layers", n)]:
        _num(val, f"HF {k}", integer=True, positive=True)
    _check(n <= 4096, "HF metadata exceeds 4096 layers")
    heads_kv = get("num_key_value_heads", "n_head_kv", default=heads)
    mla = bool(get("kv_lora_rank"))
    experts = get("num_local_experts", "num_experts", "n_routed_experts", default=1) or 1
    index_k = get("index_topk", "index_top_k", "indexer_topk", default=0)
    mha = "mha" if heads_kv == heads else "gqa"
    # Sparse MLA still has the low-rank projection path. index_k limits attended positions.
    attention = "mla" if mla else "sparse" if index_k else mha
    hidden_ff = get("intermediate_size", "n_inner", "ffn_dim", default=4 * hidden)
    moe_ff = get("moe_intermediate_size", default=hidden_ff)
    shared_ff = get("shared_expert_intermediate_size", default=0)
    warnings = [
        "Imported HF text architecture metadata only. Check custom operators and cross-layer dependencies."
    ]
    if "text_config" in raw:
        warnings.append("Only text_config is modeled. Supply non-text branches as custom nodes.")
    activation = get("hidden_act", "activation_function")
    if activation not in ("silu", "swiglu", "gelu", "gelu_new", None):
        warnings.append("Unknown FFN activation. Check ffn_kind and gating.")
    _num(moe_ff, "HF moe_intermediate_size", integer=True, positive=True)
    _num(experts, "HF num_experts", integer=True, positive=True)
    if shared_ff and shared_ff % moe_ff:
        warnings.append("Shared expert width rounded up to an integer number of experts.")
    if get("quantization_config"):
        warnings.append("Checkpoint quantization is not an instruction to change training precision.")
    model = dict(
        name=name,
        hidden=hidden,
        heads=heads,
        kv_heads=heads_kv,
        ffn=hidden_ff,
        ffn_kind="gelu" if activation in ("gelu", "gelu_new") else "swiglu",
        vocab=get("vocab_size", "n_vocab", default=32000),
        tied=get("tie_word_embeddings", default=False),
        layers=n,
        experts=experts,
        topk=get("num_experts_per_tok", "moe_top_k", default=1) if experts > 1 else 1,
        moe_ffn=moe_ff,
        shared_experts=get("n_shared_experts", "num_shared_experts", default=math.ceil(shared_ff / moe_ff)),
        moe_start=get("first_k_dense_replace", default=0),
        moe_layer_freq=get("moe_layer_freq", "decoder_sparse_step", default=1),
        attention=attention,
        mtp=get("num_nextn_predict_layers", "num_mtp_layers", default=0),
        index_k=index_k,
        import_warnings=warnings,
    )
    if mla:
        model.update(
            q_rank=get("q_lora_rank", default=0),
            kv_rank=obj["kv_lora_rank"],
            rope_dim=get("qk_rope_head_dim", default=64),
            head_dim=get("qk_nope_head_dim", default=128),
            value_dim=get("v_head_dim", default=128),
        )
    elif obj.get("head_dim"):
        model["head_dim"] = obj["head_dim"]
    if index_k:
        model["index_heads"] = get("index_n_heads", "indexer_n_heads", default=1)
        if get("index_head_dim", "indexer_head_dim"):
            model["index_dim"] = get("index_head_dim", "indexer_head_dim")
        else:
            warnings.append("Missing index_head_dim. Supply index_dim before estimating indexer matmuls.")
    if get("use_sliding_window", default=True):
        model["window"] = get("sliding_window", default=0)
    types = get("layer_types")
    dense = set(get("mlp_only_layers", default=[]))
    if types or dense or get("decoder_sparse_step", default=1) > 1:
        _check(not types or len(types) == n, "HF layer_types length must match num_hidden_layers")
        blocks = []
        for i in range(n):
            freq = model["moe_layer_freq"]
            pos = i + 1 if "decoder_sparse_step" in obj else i
            moe = experts > 1 and i not in dense and i >= model["moe_start"] and pos % freq == 0
            block = {"type": "moe" if moe else "dense"}
            if types:
                _options(
                    types[i],
                    ("full_attention", "sliding_attention"),
                    "HF layer_types (use custom nodes for unsupported layers)",
                )
                block["window"] = get("sliding_window", default=0) if types[i] == "sliding_attention" else 0
            blocks.append(block)
        model["layers"] = blocks
    return model


def import_model(path, *, trusted=False, factory="build_model", args=None, example_inputs=None):
    """Return a raw model suitable for scenario['model']; .py and .pt2 need explicit trust."""
    path = Path(path)
    if path.is_dir():
        path = path / "config.json"
    if path.suffix.lower() in (".py", ".pt2"):
        _check(trusted is True, "Executable or serialized PyTorch models require trusted=True")
        from .torch_import import from_torch

        return from_torch(path, factory, args, example_inputs)
    _check(path.suffix.lower() in (".yaml", ".yml", ".json"), "Expected JSON, YAML, .py or .pt2")
    obj = _read(path)
    if "model" in obj and isinstance(obj["model"], dict):
        obj = obj["model"]
    if "layers" in obj or "graph" in obj:
        return obj
    return _hf(obj)
