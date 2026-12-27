"""Trusted, optional torch.export adapter. No torch dependency in the solver."""

import importlib.util
import math
import operator
import sys
from pathlib import Path


def _inputs(torch, examples):
    def make(x):
        if isinstance(x, dict) and "shape" in x:
            dtype = getattr(torch, x.get("dtype", "float32"), None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError("Unknown PyTorch dtype")
            return torch.empty(tuple(x["shape"]), dtype=dtype, device="meta")
        if isinstance(x, torch.Tensor):
            return x.to("meta")
        return x

    if isinstance(examples, dict):
        return (), {k: make(v) for k, v in examples.items()}
    if isinstance(examples, torch.Tensor):
        examples = [examples]
    if not isinstance(examples, (tuple, list)):
        raise ValueError("Supply example_inputs or return (model, example_inputs) from the factory")
    return tuple(make(v) for v in examples), {}


def _export(torch, path, factory, args, examples):
    if path.suffix.lower() == ".pt2":
        return torch.export.load(path)
    spec = importlib.util.spec_from_file_location("_planner_user_model", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(spec.name)
    sys.modules[spec.name] = module
    try:
        with torch.device("meta"):
            spec.loader.exec_module(module)
            if not callable(getattr(module, factory, None)):
                raise ValueError(f"{path} needs a callable {factory}()")
            result = getattr(module, factory)(**(args or {}))
            if isinstance(result, torch.export.ExportedProgram):
                return result
            if isinstance(result, tuple) and len(result) == 2:
                result, supplied = result
                if examples is None:
                    examples = supplied
            if not isinstance(result, torch.nn.Module):
                raise ValueError("Expected torch.nn.Module or torch.export.ExportedProgram")
            inputs, kwargs = _inputs(torch, examples)
            return torch.export.export(result.to("meta"), inputs, kwargs=kwargs, strict=False)
    finally:
        if previous is not None:
            sys.modules[spec.name] = previous
        else:
            sys.modules.pop(spec.name, None)


def _flops(node, output, warnings):
    """Count dense contractions; other calls use an explicit screening approximation."""
    op = str(node.target).split(".")[1] if str(node.target).startswith("aten.") else "unknown"
    elems = sum(t.numel() for t in output)

    def val(i):
        return node.args[i].meta["val"]

    if op in ("linear", "matmul", "bmm", "mm", "addmm", "baddbmm", "mv"):
        width = val(1 if op in ("addmm", "baddbmm") else 0).shape[-1]
        return 2 * width * elems, True
    if op in ("conv1d", "conv2d", "conv3d", "convolution"):
        if op != "convolution" or (len(node.args) > 6 and node.args[6] is False):
            return 2 * math.prod(val(1).shape[1:]) * elems, True
    if op == "scaled_dot_product_attention":
        q, k, v = val(0), val(1), val(2)
        queries = math.prod(q.shape[:-1])
        causal = node.kwargs.get("is_causal", node.args[5] if len(node.args) > 5 else False)
        keys = (k.shape[-2] + 1) / 2 if causal and k.shape[-2] == q.shape[-2] else k.shape[-2]
        return int(2 * queries * keys * (q.shape[-1] + v.shape[-1])), False
    if op in (
        "view",
        "reshape",
        "unsqueeze",
        "squeeze",
        "expand",
        "slice",
        "t",
        "clone",
        "transpose",
        "permute",
        "alias",
        "detach",
        "contiguous",
        "embedding",
        "select",
        "cat",
        "split",
        "chunk",
        "split_with_sizes",
        "to",
        "copy",
        "_to_copy",
        "flatten",
    ):
        return 0, False
    if op not in ("add", "sub", "mul", "div", "relu", "neg", "pow", "abs", "gt", "lt"):
        warnings.add(f"{node.target}: approximate elementwise cost. Check fwd_flops manually.")
    return (
        elems
        * {
            "gelu": 8,
            "silu": 5,
            "softmax": 5,
            "_softmax": 5,
            "layer_norm": 8,
            "rms_norm": 5,
            "native_layer_norm": 8,
        }.get(op, 1),
        False,
    )


def _to_model(torch, ep, name):
    """Materialize a data-only DAG, tracking parameter ownership and tensor fan-out."""
    sig = ep.graph_signature
    parameters = sig.inputs_to_parameters
    user = set(sig.user_inputs)
    warnings = {
        "Export is a static forward sample. Verify backward FLOPs, retained tensors and runtime fusion.",
        "Explicit DAG nodes are scheduled in topological order. Model branches can require custom PP support.",
    }
    nodes, edges, tensors, seen = [], [], {}, {}
    batch = seq = None
    for node in ep.graph.nodes:
        if node.op == "placeholder" and node.name in user:
            t = node.meta.get("val")
            if isinstance(t, torch.Tensor) and t.ndim:
                batch = int(t.shape[0])
                if t.ndim >= 3 or (t.ndim == 2 and not t.is_floating_point()):
                    seq = int(t.shape[1])
                break
    if not batch or batch < 1:
        raise ValueError("Export needs a static, batch-first tensor input")

    def outputs(value):
        if isinstance(value, torch.Tensor):
            return [value]
        if isinstance(value, (list, tuple)):
            return [t for t in value if isinstance(t, torch.Tensor)]
        return []

    def sample_elems(t):
        if t.numel() % batch:
            raise ValueError("Shape is not divisible by the export batch. Re-export with batch size 1.")
        return int(t.numel() // batch)

    for node in ep.graph.nodes:
        placeholder = node.op == "placeholder"
        if node.op == "output" or (placeholder and node.name not in user):
            continue
        if node.op not in ("placeholder", "call_function"):
            raise ValueError(f"Unsupported export node {node.op}, supply custom per-node costs")
        val = node.meta.get("val")
        outs = outputs(val)
        if not outs:
            if node.users:
                raise ValueError(f"{node.name} lacks a static tensor shape. Use a fixed-shape export.")
            continue
        if node.target is operator.getitem:
            parent = tensors.get(node.args[0])
            if parent is not None and isinstance(node.args[1], int):
                tensors[node] = [parent[node.args[1]]]
                continue
        params, requires_grad = 0, False
        for arg in node.all_input_nodes:
            if arg.name in parameters:
                key = parameters[arg.name]
                p = arg.meta["val"]
                requires_grad |= bool(p.requires_grad)
                if key not in seen:
                    params += int(p.numel())
                    seen[key] = node.name
                elif seen[key] != node.name:
                    warnings.add(
                        f"Tied parameter {key} counted once. Keep {node.name} and {seen[key]} together."
                    )
                continue
            for src, slot, tensor, source_grad in tensors.get(arg, []):
                grad = source_grad and not str(node.target).startswith("aten.detach.")
                requires_grad |= grad
                if tensor.numel():
                    edges.append(
                        dict(
                            src=src,
                            dst=node.name,
                            kind="custom",
                            elements=sample_elems(tensor),
                            bytes_per_element=tensor.element_size(),
                            grad=grad,
                            source_group=f"{src}:{slot}",
                        )
                    )
        if placeholder:
            requires_grad = bool(outs[0].requires_grad)
        tensors[node] = [
            (node.name, i, t, requires_grad and t.is_floating_point()) for i, t in enumerate(outs)
        ]
        size = sum(sample_elems(t) * t.element_size() for t in outs)
        fwd, contraction = (0, False) if placeholder else _flops(node, outs, warnings)
        nodes.append(
            dict(
                id=node.name,
                op="input" if placeholder else str(node.target),
                params=params,
                fwd_flops=fwd / batch,
                bwd_flops=2 * fwd / batch if requires_grad else 0,
                required_flops=fwd / batch if contraction else 0,
                activation_bytes=0 if placeholder else size,
                output_bytes=size,
                output_shapes=[list(map(int, t.shape)) for t in outs],
                output_dtypes=[str(t.dtype) for t in outs],
            )
        )
    if len(nodes) < 2:
        raise ValueError("No model computation found in export")
    return dict(
        name=Path(name).stem,
        graph=dict(nodes=nodes, edges=edges),
        hidden=1,
        heads=1,
        include_embeddings=False,
        include_head=False,
        export_batch=batch,
        export_seq=seq,
        import_warnings=sorted(warnings),
    )


def from_torch(path, factory, args, example_inputs):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Optional PyTorch with torch.export is required for .py and .pt2") from exc
    try:
        ep = _export(torch, path, factory, args, example_inputs)
        return _to_model(torch, ep, path)
    except (ValueError, FileNotFoundError):
        raise
    except Exception as exc:
        raise ValueError(
            f"Cannot export {path}. Supply fixed-shape meta inputs or model.graph. {exc}"
        ) from exc
