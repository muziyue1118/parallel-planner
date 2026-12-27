"""Post-disclosure, explicit tensor storage windows. No estimator or label imports."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 2**30


def windows(cfg, *, layout, qkv_bias=False, foreach=True, cold=False, reserve_gb=3.0,
            retain_logits=True, logsoftmax_bytes=2, nll_copy_bytes=4):
    """One rank, dense SwiGLU, RMSNorm, uniform layers, no parameter sharding."""
    m, t, s, hw = (cfg[k] for k in ("model", "training", "strategy", "hardware"))
    if layout not in ("native_adamw", "eager_autocast"):
        raise ValueError("Supply an explicit layout")
    if (any(s.get(k, 1) != 1 for k in ("tp", "pp", "ep", "cp", "etp"))
            or s.get("zero", 0) or s.get("offload", False) or s.get("sp", False)
            or m.get("experts", 1) != 1 or m.get("ffn_kind", "swiglu") != "swiglu"
            or m.get("attention", "mha") not in ("mha", "gqa")
            or t.get("attention_kernel", "flash") != "flash" or t.get("precision") != "bf16"
            or t.get("optimizer", "adamw") != "adamw"):
        raise ValueError("Only unsharded, dense BF16 MHA/GQA, fused attention and AdamW")
    h, a, v, layers, width = (m[k] for k in ("hidden", "heads", "vocab", "layers", "ffn"))
    kv, seq, batch = m.get("kv_heads", a), t["seq"], s["mbs"]
    if (any(type(n) is not int or n <= 0 for n in (h, a, kv, v, layers, width, seq, batch))
            or h % a or a % kv or m.get("head_dim", h // a) != h // a
            or m.get("value_dim", h // a) != h // a):
        raise ValueError("Expected positive uniform dimensions with evenly grouped heads")
    if (not math.isfinite(reserve_gb) or reserve_gb < 0 or not 0 < hw["hbm_gb"] < math.inf
            or logsoftmax_bytes not in (2, 4) or nll_copy_bytes not in (0, 2, 4)
            or any(type(x) is not bool for x in (qkv_bias, foreach, cold, retain_logits))):
        raise ValueError("Invalid storage option")
    native = layout == "native_adamw"
    if s.get("recompute", "none") != ("full" if native else "none"):
        raise ValueError("native_adamw models layer checkpoints and eager_autocast uncheckpointed blocks")
    n = seq * batch
    x, f, y = n*h, n*width, n*v
    k = h * kv // a
    linear = 2*h*h + 2*h*k + 3*h*width
    params = ((1 if m.get("tied", False) else 2)*v*h + h
              + layers*(linear + 2*h + (h+2*k if qkv_bias else 0)))
    b = 2 if native else 4
    # No separate master copy. With FP32 storage autocast saves lower precision
    # operands for every matrix multiplication, including the tied LM head.
    step = dict(weights=b*params, grads=b*params, moments=2*b*params,
                foreach_sqrt=b*params if foreach else 0)
    saved = (dict(checkpoints=2*x) if native else
             dict(rms_input_and_unscaled=16*x, independent_input_casts=10*x,
                  expanded_qkvo=8*x, swiglu=8*f, rms_rstd=8*n, sdpa_lse=4*n*a))
    loss = dict(weights=b*params, previous_grads=0 if cold else b*params,
                previous_moments=0 if cold else 2*b*params,
                saved_blocks=sum(saved.values())*layers,
                bf16_matrix_casts=0 if native else 2*(linear*layers+v*h),
                logits=2*y if retain_logits else 0,
                logsoftmax=logsoftmax_bytes*y, nll_copy=nll_copy_bytes*y)
    # Compare simultaneous tensors only. No CE intermediates survive until AdamW.
    phases = {"loss":loss, "update":step}
    totals = {name: sum(parts.values()) for name, parts in phases.items()}
    peak = max(totals.values())
    capacity = round(hw["hbm_gb"]*1e9)
    reserve = round(reserve_gb*1e9)
    return dict(layout=layout, parameters=params, rows=n, options=dict(
        qkv_bias=qkv_bias, foreach=foreach, cold=cold, reserve_gb=reserve_gb,
        retain_logits=retain_logits, logsoftmax_bytes=logsoftmax_bytes,
        nll_copy_bytes=nll_copy_bytes), saved_per_layer_bytes=saved, windows_bytes=phases,
        totals_bytes=totals, largest_window=max(totals, key=totals.get),
        window_gib=peak/GIB, window_gb=peak/1e9, capacity_bytes=capacity,
        free_after_window_bytes=capacity-peak, free_with_reserve_bytes=capacity-peak-reserve,
        window_exceeds_capacity=peak>capacity, window_plus_reserve_exceeds_capacity=peak+reserve>capacity)


def examples():
    # Case IDs select frozen input data only. Layouts are explicit interventions.
    raw = json.loads((HERE/"memory_holdout03/inputs.json").read_bytes())
    data = {r["id"]:r["config"] for r in raw}
    rows = []
    for key in ("qw1_8", "qw7", "qw14", "qw72"):
        for use_foreach in (False, True):
            rows.append(dict(id=key, config=data[key],
                             options=dict(layout="native_adamw", qkv_bias=True, foreach=use_foreach)))
    for key in ("seis4", "seis8"):
        for nll_copy in (0, 4):
            rows.append(dict(id=key, config=data[key], options=dict(
                layout="eager_autocast", foreach=False, cold=True, nll_copy_bytes=nll_copy)))
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="JSON list of {id, config, options} records")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    cases = json.loads(args.input.read_bytes()) if args.input else examples()
    rows = [dict(id=r["id"], **windows(r["config"], **r["options"])) for r in cases]
    result = dict(scope="post_disclosure_diagnostic_only", complete_peak=False,
                  units="GB=10^9 bytes, GiB=2^30 bytes", rows=rows)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(text.encode())
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
