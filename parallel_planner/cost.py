"""One unpadded replica's logical work and one slow rank's service demands.
Only algebraic matmul work enters the physical certificate. Curves never do.
"""

import json
import math
from functools import lru_cache
from pathlib import Path
from .operators import service


@lru_cache(maxsize=1)
def curves():
    return json.loads((Path(__file__).parent / "data/kernels.json").read_text(encoding="utf-8"))


def tokens(c):
    t = c["training"]
    if "lengths" in t:
        return sum(t["lengths"])
    return max(1, int(t["seq"] * t["global_batch"] * t["valid_fraction"]))


def peak(c):
    hw = c["hardware"]
    return hw["fp8_tflops" if c["training"]["precision"].startswith("fp8") else "bf16_tflops"] * 1e12


def _pow(x, lo=128, hi=65536):
    return max(lo, min(hi, 2 ** round(math.log2(max(1, x)))))


def efficiency(c, m, n, k, *, expert=0):
    hw = c["hardware"]
    if hw["mode"] == "ideal":
        return 1.0, "ideal"
    gpu = hw["gpu"]
    dtype = "fp8" if c["training"]["precision"].startswith("fp8") else "bf16"
    typical = hw["efficiency"] * min(1.0, math.sqrt(max(1, m) / 1024))
    factor = 0.86 if hw["mode"] == "robust" else 1
    speed, src = None, "analytic"
    if hw.get("use_curves", True):
        if expert and gpu == "B200" and dtype == "bf16":
            table = curves()["grouped"]
            speed = table[str(min(map(int, table), key=lambda a: abs(math.log(a / max(1, expert)))))]
            src = "ScalePlan grouped BF16"
        else:
            key = f"{gpu}:{dtype}:{_pow(m)}:{_pow(n,512,131072)}:{_pow(k,512)}"
            speed = curves()["gemm"].get(key)
            src = "ScalePlan GEMM " + dtype if speed else "analytic"
    eta = speed * 1e12 / peak(c) if speed else typical
    return min(0.98, max(0.001, eta)) * factor, src


def _bw(hw):
    if hw["mode"] == "ideal":
        return 1.0
    return hw["bw_efficiency"] * (0.78 if hw["mode"] == "robust" else 1.0)


def layer_math(c, i):
    """Count fixed dense matmuls, not the cost of a particular parallel layout."""
    m, t = c["model"], c["training"]
    layer = m["layers"][i]
    z = t["seq"]
    if layer["type"] == "custom":
        f = layer["fwd_flops"]
        b = layer.get("bwd_flops", 2 * f)
        return dict(
            params=layer["params"],
            expert_params=0,
            active=0,
            attn=0,
            flops=f + b,
            required=layer.get("required_flops", 0),
            linear=f + b,
            fwd=f,
            expert_work=0,
            kv_width=0,
            index_work=0,
            extra_work=0,
        )
    h, a, v, d = layer["hidden"], layer["heads"], layer["value_dim"], layer["head_dim"]
    if layer["attention"] == "mla":
        r, p, q = layer["rope_dim"], layer["kv_rank"], layer["q_rank"]
        proj = (
            (h * q + q * a * (d + r) if q else h * a * (d + r)) + h * (p + r) + p * a * (d + v) + a * v * h
        )
        width = p + r
        d += r
    else:
        width = layer["kv_heads"] * (d + v)
        proj = h * (a * (d + v) + width)
    # S(S+1)/2 valid pairs for dense causal attention. A window includes self.
    cap = min(x for x in (z, layer["window"] or z, layer["index_k"] or z))
    pairs = cap * z - cap * (cap - 1) // 2
    if t.get("packed"):
        # Balanced packed scheduling. Each document has its own causal triangle.
        pairs = (
            sum(min(cap, n) * n - min(cap, n) * (min(cap, n) - 1) // 2 for n in t["lengths"])
            / t["global_batch"]
        )
        z = tokens(c) / t["global_batch"]
    attn = 6 * pairs * a * (d + v)
    index_work = 0
    if layer.get("index_dim", 0) and layer["index_k"]:
        index_pairs = (
            sum(n * (n + 1) // 2 for n in t["lengths"]) / t["global_batch"]
            if t.get("packed")
            else z * (z + 1) // 2
        )
        index_work = 2 * index_pairs * layer["index_dim"] * layer.get("index_heads", 1)
    moe = layer["type"] == "moe"
    matrices = 2 if layer["ffn_kind"] == "gelu" else 3
    expert = matrices * layer["moe_ffn"] * h if moe else 0
    active_exp = expert * layer["topk"]
    full_exp = expert * layer["experts"]
    dense = proj + (
        h * layer["experts"] + expert * layer["shared_experts"] if moe else matrices * h * layer["ffn"]
    )
    vocab = h * m["vocab"]
    first = i == 0 and m["include_embeddings"]
    final = i == len(m["layers"]) - 1
    out = final and m["include_head"]
    tied = out and m["include_embeddings"] and m["tied"]
    # Optional MTP depth replicates a decoder block + projection + shared LM head.
    copies = 1 + (m["mtp"] if final else 0)
    ffn_params = copies * (dense + 2 * h) + (copies - 1) * 2 * h * h
    params = ffn_params + copies * full_exp + (first + int(out and not tied)) * vocab
    linear = copies * (dense + active_exp + vocab * int(out)) + (copies - 1) * 2 * h * h
    attention = copies * attn
    extra = 30 * z * h * copies
    work = 6 * z * linear
    # Full logits head & hidden gradients. Exclude optional MTP and all
    # attention work from portable bound when sparse or packing is unspecified.
    required = 6 * z * (dense + active_exp + vocab * int(out))
    if (
        not layer["index_k"]
        and layer["attention"] != "sparse"
        and not t.get("packed", False)
        and t["valid_fraction"] == 1
    ):
        required += attn
    return dict(
        params=params,
        expert_params=copies * full_exp,
        active=linear,
        attn=attention,
        flops=work + attention + copies * index_work + extra,
        linear=work,
        fwd=(work + attention + extra) / 3 + copies * index_work,
        expert_work=6 * z * active_exp * copies,
        required=required,
        kv_width=width,
        index_work=index_work * copies,
        extra_work=extra,
    )


def _state(num, replicas, s, grad_bytes=4, master_bytes=4, moment_bytes=4):
    z = s["zero"]
    weights = num * 2 / (replicas if z == 3 else 1)
    grad = num * grad_bytes / (replicas if z >= 2 else 1)
    opt = num * (2 * moment_bytes + master_bytes) / (replicas if z >= 1 else 1)
    return weights + grad + (0 if s["offload"] else opt), opt, num * 2 if z == 3 and replicas > 1 else 0


def describe(c, s):
    """Repeated identical interior layers share a local cost computation."""
    m, t, hw = c["model"], c["training"], c["hardware"]
    tp, cp, mb, ep, etp = (s[k] for k in ("tp", "cp", "mbs", "ep", "etp"))
    if "routing" in t:
        adj = {
            k: s[key]
            for key, k in (
                ("expert_order", "expert_order"),
                ("ep_chunks", "chunks"),
                ("dispatcher", "dispatcher"),
            )
            if key in s
        }
        if adj:
            t = dict(t, routing={**t["routing"], **adj})
            c = dict(c, training=t)
    head_stage = bool(s.get("lengths") and s["lengths"][-1] == 0)
    if head_stage:
        # The decoder cost excludes the head when it has its own PP rank.
        c = dict(c, model=dict(m, include_head=False))
    z = t["seq"]
    rows = z * mb / cp * (t["valid_fraction"] if t.get("packed") else 1)
    bw = _bw(hw) * hw["hbm_tbps"] * 1e12
    local = mb / (cp * tp)
    result = []
    cache = {}
    for i, l in enumerate(m["layers"]):
        key = (
            tuple((k, str(v)) for k, v in l.items() if k not in ("index", "name"))
            if i not in (0, len(m["layers"]) - 1)
            else i
        )
        if key in cache:
            result.append(dict(cache[key]))
            continue
        x = layer_math(c, i)
        h = l["hidden"]
        is_moe = l["type"] == "moe"
        custom = l["type"] == "custom"
        exp = x["expert_params"] / ep / etp
        dn = (x["params"] - x["expert_params"]) / tp
        if is_moe:
            dn += h * l["experts"] * (1 - 1 / tp)
        if not custom:
            dn += 2 * h * (1 - 1 / tp)
            if l["attention"] != "mla" and tp > l["kv_heads"]:
                dn += h * (l["head_dim"] + l["value_dim"]) * (1 - l["kv_heads"] / tp)
        if (
            i == len(m["layers"]) - 1
            and not head_stage
            and m["tied"]
            and s["pp"] > 1
            and m["include_head"]
            and m["include_embeddings"]
        ):
            dn += h * m["vocab"] / tp
        st, op, ws = _state(
            dn,
            s.get("dense_shard_size", s["dp"] * cp),
            s,
            t["grad_bytes"],
            t.get("master_bytes", 4),
            t.get("moment_bytes", 4),
        )
        se, oe, we = _state(
            exp, s["edp"], s, t["grad_bytes"], t.get("master_bytes", 4), t.get("moment_bytes", 4)
        )
        opt_state = 2 * t.get("moment_bytes", 4) + t.get("master_bytes", 4)
        opt_elems = (op + oe) / opt_state
        update_bytes = 2 * opt_state + t["grad_bytes"] + 2 + 2 * int(t.get("master_bytes", 4) < 4)
        if t.get("foreach_workspace"):
            update_bytes += 2 * t.get("moment_bytes", 4)
        update = opt_elems * update_bytes / bw
        if s["offload"]:
            update = opt_elems * (
                update_bytes * hw["per_node"] / (hw["cpu_gbps"] * 1e9)
                + (t["grad_bytes"] + 2) / (hw["pcie_gbps"] * 1e9)
            )
        skew = t["skew"] if is_moe else 1.0
        if hw["mode"] == "robust" and is_moe:
            skew = max(skew, 1.25)
        routing = None
        if is_moe:
            from .routing import route, ep_service

            routing = ep_service(c, s, l, route(c, s, l, rows, skew))
            skew = routing["peak_ratio"]
        rate = peak(c)
        eff, src = efficiency(c, rows, l["ffn"] / tp, h)
        att_peak = min(rate, hw["bf16_tflops"] * 1e12)
        att_time = x["attn"] * local / (att_peak * (1 if hw["mode"] == "ideal" else 0.5))
        sdpa = None
        g = hw["gpu"].lower()
        if (
            hw.get("use_curves", True)
            and hw["mode"] != "ideal"
            and g in ("b200", "h200")
            and t["attention_kernel"] == "flash"
            and l["attention"] in ("mha", "gqa")
            and not l["window"]
            and not l["index_k"]
            and l["head_dim"] in (64, 128)
        ):
            af, ab = curves()["sdpa_" + g][f"{_pow(z,2048,16384)}:{l['head_dim']}"]
            sdpa = (
                x["attn"] * local / 3 / min(att_peak, af * 1e12),
                2 * x["attn"] * local / 3 / min(att_peak, ab * 1e12),
            )
            att_time = sum(sdpa)
            src += " + SDPA BF16"
        n = rows * h
        hidden_bytes = 2 * n / (tp if s["sp"] else 1)
        end = i == len(m["layers"]) - 1 and not head_stage
        if not custom:
            opcost = service(c, s, l, x, rows, att_time, skew, i == 0, end, sdpa=sdpa, routing=routing)
            src = opcost["calibration"] + (" + SDPA BF16" if "SDPA" in src else "")
            f = opcost["f"] + x["index_work"] * local / (rate * eff)
            b, w = opcost["b"], opcost["w"]
        else:
            opcost = {"ops": []}
            hidden_bytes = mb * l["output_bytes"] / tp / cp
            total = max(x["linear"] * local / (rate * eff), 3 * (2 * dn + hidden_bytes) / bw)
            total += 0 if hw["mode"] == "ideal" else 3 * hw["launch_us"] * 1e-6
            f = total * x["fwd"] / max(1, x["flops"])
            b, w = (total - f) * 0.54, (total - f) * 0.46
        if custom:
            act = mb * l["activation_bytes"] / tp / cp
            scratch = mb * l.get("workspace_bytes", 0) / tp / cp
        else:
            width = l["moe_ffn"] * (l["topk"] * skew + l["shared_experts"]) if is_moe else l["ffn"]
            act = 2 * hidden_bytes + rows / tp * (4 * h + 2 * x["kv_width"] + 6 * width + 4 * l["heads"])
            scratch = rows / tp * (2 * h + 4 * width)
            if is_moe:
                scratch += rows * l["topk"] * h * 4 / tp * skew
                opt = t["routing"]
                # Retained dispatched input and mapping. The transient scatter
                # buffers recycle after combine. Padding affects the saved MLP tape.
                real = max(routing["loads"])
                padded = max(map(sum, routing["padded"]))
                extra = (6 if l["ffn_kind"] == "swiglu" else 4) * (padded - real) * l["moe_ffn"] / etp
                if opt["recompute_activation"]:
                    extra -= 2 * padded * l["moe_ffn"] / etp
                saved_input = 2 * h * padded if ep > 1 or l["topk"] > 1 else 0
                act += saved_input + 8 * routing["issued"] + extra
                wire = max(routing["send_max"], routing["recv_max"])
                scratch += 4 * max(0, wire - routing["max_rank"]) * h
                scratch += 4 * wire * h * (min(opt["chunks"], 2) - 1) / opt["chunks"]
            if l["ffn_kind"] == "gelu":
                act -= 2 * rows * width / tp
            if not s["sp"] and tp > 1:
                act += 4 * rows * h * (1 - 1 / tp)
            if t.get("attention_kernel") == "materialized":
                if l["ffn_kind"] == "gelu" and not is_moe and l["attention"] == "mha":
                    # Korthikanti et al. classic GPT activation formula,
                    # generalized from width=4H. Include dropout masks.
                    act = 10 * rows * h / (tp if s["sp"] else 1) + rows * (8 * h + 4 * width) / tp
                act += 5 * rows * z * l["heads"] / tp
            if end and m["include_head"]:
                scratch += rows * m["vocab"] * 4 / tp
                act *= 1 + m["mtp"]
        if s["recompute"] == "full":
            scratch += act
            act = hidden_bytes
            b += f
        elif s["recompute"] == "selective":
            scratch += act * 0.32
            act *= 0.68
            b += (sdpa[0] if sdpa else att_time / 3) + 0.08 * f
        scratch += ws + we
        cpwire = 2 * rows * x["kv_width"] * (cp - 1) / min(tp, l["kv_heads"])
        if s["cp_algo"] == "a2a":
            cpwire = 2 * rows * (2 * h + x["kv_width"]) * (cp - 1) / cp / tp
        # Dispatch + combine, local destinations omitted. ETP has its own grid.
        epwire = (
            sum(leg["dispatch"]["bytes"] + leg["combine"]["bytes"] for leg in routing["legs"])
            if routing
            else 0
        )
        # The EP dispatch acts on sequence-sharded tokens. ETP gathers the
        # routed tokens of its expert group and scatters the output again.
        etpone = 2 * routing["recv_max"] * h * (etp - 1) if is_moe else 0
        copies = 1 + (m["mtp"] if end else 0)
        pairs = 0 if custom else copies * (1 if is_moe and not l["shared_experts"] else 2)
        replicas = tp // l["kv_heads"] if not custom and l["attention"] != "mla" else 0
        kv_grad = t["grad_bytes"] * h * (l["head_dim"] + l["value_dim"]) * copies if replicas > 1 else 0
        d = dict(
            x,
            f=f,
            b=b,
            w=w,
            act=act,
            scratch=scratch,
            state=st + se,
            host_state=op + oe if s["offload"] else 0,
            update=update,
            optimizer_elements=opt_elems,
            gradient_elements=(
                dn / (s.get("dense_shard_size", s["dp"] * cp) if s["zero"] >= 2 else 1)
                + exp / (s["edp"] if s["zero"] >= 2 else 1)
            ),
            expert_tensors=2 * (l["experts"] // ep) * copies if is_moe else 0,
            dp_bytes=t["grad_bytes"] * dn,
            edp_bytes=t["grad_bytes"] * exp,
            decoder_blocks=int(not custom),
            dense_tensors=(4 + (1 if is_moe else 2) + (2 if is_moe and l["shared_experts"] else 0)) * copies
            + int(i == 0 and m["include_embeddings"])
            + int(end) * (1 + int(not m["tied"] and m["include_head"])),
            operators=opcost["ops"],
            routing=routing,
            moe_copies=copies if routing else 0,
            cp_bytes=cpwire * copies,
            ep_bytes=epwire * copies,
            etp_bytes=2 * etpone * copies,
            etp_calls=2 * copies,
            kv_group=replicas,
            kv_grad=kv_grad,
            pp_bytes=0 if m["explicit_graph"] else hidden_bytes,
            **tp_service(c, s, n, opcost, pairs / 2, i == 0, end),
            cp_calls=copies * (2 if s["cp_algo"] == "a2a" else max(1, cp - 1)),
            ep_calls=2 * copies,
            calibration=src,
        )
        cache[key] = d
        result.append(d)
    if head_stage:
        cost = service({**c, "model": m}, s, l, x, rows, 0, 1, False, True, only_head=True)
        count = h * m["vocab"] / tp
        state, opt, _ = _state(count, s["dp"], s)
        result.append(
            dict(
                f=cost["f"],
                b=cost["b"],
                w=cost["w"],
                state=state,
                host_state=0,
                act=hidden_bytes,
                pp_bytes=0,
                scratch=rows * m["vocab"] * 8 / tp,
                update=opt / 12 * 30 / bw,
                dp_bytes=4 * count,
                edp_bytes=0,
                cp_bytes=0,
                ep_bytes=0,
                operators=cost["ops"],
                calibration=cost["calibration"],
                **tp_service({**c, "model": m}, s, n, cost, 0, False, True),
            )
        )
    return result


def tp_service(c, s, n, op, blocks, first, end):
    """Phase volumes, startups and independent compute available for async TP."""
    tp = s["tp"]
    nano = c["training"]["framework"] == "nanotron"
    one = 2 * n * (tp - 1) / tp
    head = int(end and c["model"]["include_head"] and "column" in op)
    emb = int(first and c["model"]["include_embeddings"] and "column" in op)
    if s["sp"]:
        # Two column/row pairs. Gather saved SP inputs a second time for dW.
        fw = 4 * blocks + head + emb
        bw = fw + 2 * blocks + head
        fb, bb = one * fw, one * bw
    else:
        fw, bw = 2 * blocks + emb, 2 * blocks + head
        fb, bb = 2 * one * fw, 2 * one * bw
    # Max, sum and target logits across the vocabulary partitions.
    extra = 3 * head if tp > 1 else 0
    fb += extra * 4 * n / c["model"]["hidden"] * 2 * (tp - 1) / tp
    if s["recompute"] == "full":
        bw += fw + extra
        bb += fb
    cf = cb = 0
    if tp > 1 and nano and s["overlap"]:
        cols = 2 * blocks + head
        per = comm(c, s, one, tp)[0]
        cf = min(op["column"][0] / tp, cols * per)
        cb = min(op["column"][1], cols * per) + min(op["row"][1] / tp, 2 * blocks * per)
    ar_f = extra + (0 if s["sp"] else fw)
    ar_b = (0 if s["sp"] else 2 * blocks + head) + (ar_f if s["recompute"] == "full" else 0)
    return dict(
        tp_bytes=fb,
        tp_calls=fw + extra,
        tp_b_bytes=bb,
        tp_b_calls=bw,
        tp_rounds=ar_f,
        tp_b_rounds=ar_b,
        tp_window=cf,
        tp_b_window=cb,
    )


def fabric(hw):
    n = hw["per_node"]
    domain = hw.get("nvlink_domain_size", n)
    # Whole-node balanced packing, e.g. four 64-GPU allocations on NVL72.
    if domain > n and hw["gpus"] > domain:
        parts = math.ceil(hw["gpus"] / domain)
        if hw["gpus"] % (parts * n) == 0:
            domain = hw["gpus"] // parts
    return domain


def comm(c, s, nbytes, group, calls=1, kind="tp"):
    """Volume already includes all algorithmic send steps. Model one busiest rank."""
    hw = c["hardware"]
    n = hw["per_node"]
    domain = fabric(hw)
    k = kind.split("_")[0]
    if k in ("pcie", "offload", "host"):
        return (nbytes / (hw["pcie_gbps"] * 1e9 * _bw(hw)), "pcie")
    # rank = TP + tp*(CP + cp*(DP + dp*PP)). DP includes CP replicas.
    stride = {
        "cp": s["tp"],
        "dp": s["tp"]
        * (
            (s["dp"] * s["cp"] // s["dense_shard_size"])
            if s.get("shard_order") == "ep_first" and s.get("dense_shard_size")
            else 1
        ),
        "replica": s["tp"] * (1 if s.get("shard_order") == "ep_first" else s.get("dense_shard_size", 1)),
        "edp": s["etp"] * s["ep"],
        "ep": s["etp"],
        "pp": s["tp"] * s["cp"] * s["dp"],
        "cross": s["tp"] * s["cp"] * s["dp"],
    }.get(k, 1)
    local_ranks = max(1, min(group, domain // stride))
    if s["placement"] == "striped" and hw["gpus"] > domain:
        local_ranks = 1
    domains = math.ceil(group / local_ranks)
    inter = hw["gpus"] > domain and (
        domains > 1 or (group * stride > 0 and domain % (group * stride) != 0 and hw["gpus"] > domain)
    )
    if inter and domains == 1:
        domains = 2
    if kind.endswith("_intra"):
        inter = False
    if kind.endswith("_inter"):
        inter = True
        domains = max(domains, 2)
    link = "nic" if inter else "nvlink"
    if nbytes <= 0:
        return 0.0, link
    local = hw["nvlink_gbps"]
    if not inter and hw["gpu"] == "B200" and hw.get("use_curves", True) and hw["mode"] != "ideal":
        curve = curves()["ep_local" if k == "ep" else "dp_local"]
        local = min(local, curve.get(str(group), local) / _bw(hw))
    remote = hw["nic_gbps"] * min(1.0, hw["nics"] / n) / hw["oversubscription"]
    if inter and hw.get("rack_uplink_gbps"):
        remote = min(remote, hw["rack_uplink_gbps"] / (hw.get("nodes_per_rack", 1) * n))
    # A hierarchical gather/reduce moves (D-1)/(p-1) of normalized ring
    # volume across domains per rank, with intra-domain fanout. A2A is personalized.
    hierarchical = k in ("tp", "etp", "dp", "edp", "replica") and group > 1
    if hierarchical:
        fraction = (domains - 1) / (group - 1) if inter else 0
        fraction = min(1, fraction)
    elif inter and k == "ep" and group > 1:
        fraction = min(1, (1 - 1 / domains) * group / (group - 1))
    else:
        fraction = int(inter)
    local_time = nbytes * (1 - fraction) / (local * 1e9 * _bw(hw))
    remote_time = nbytes * fraction / (remote * 1e9 * _bw(hw))

    def hops(p):
        return math.ceil(math.log2(p)) if s["collective"] == "tree" else p - 1

    if hierarchical:
        inner = hops(max(1, math.ceil(group / domains))) if inter else hops(group)
        outer = hops(domains) if inter else 0
    else:
        inner, outer = int(not inter), int(inter)
    latency = (hw["intra_us"] * inner + hw["inter_us"] * outer) * calls * 1e-6
    if hw["mode"] == "ideal":
        latency = 0
    return local_time + remote_time + latency, link


def cross_cost(c, s, e):
    l = c["model"]["layers"][e["src"]]
    t = c["training"]
    hw = c["hardware"]
    z = t["seq"]
    heads = e["heads"]
    k = min(z, e["k"] or z)
    n = s["mbs"] * z / s["cp"]
    hp = max(1, heads / s["tp"])
    kind = e["kind"]
    size = {
        "score": n * hp * z,
        "probability": n * hp * z,
        "indices": n * hp * k,
        "kv": n * max(1, l["kv_heads"] / s["tp"]) * (l["head_dim"] + l["value_dim"]),
        "hidden": n * l["hidden"] / (s["tp"] if s["sp"] else 1),
        "index_k": n * hp * l.get("index_dim", l["head_dim"]),
        "candidates": n * hp * k,
        "custom": e["elements"] * s["mbs"] / s["tp"] / s["cp"],
    }[kind]
    if l["attention"] == "mla" and kind == "kv":
        size = n * (l["kv_rank"] + l["rope_dim"])
    byte = size * e["bytes_per_element"]
    # Queries use each query head, while compact GQA keys are shared.
    key_heads = min(hp, max(1, l["kv_heads"] / s["tp"]))
    inputs = 2 * n * (hp + key_heads) * l["head_dim"]
    bw = hw["hbm_tbps"] * 1e12 * _bw(hw)
    # Score recompute sends Q, K and (for probabilities) LSE. CP also needs remote K.
    cp_extra = 2 * n * key_heads * l["head_dim"] * (s["cp"] - 1)
    inputs += cp_extra
    if kind == "probability":
        inputs += 4 * n * hp
    rate = peak(c) * (1.0 if hw["mode"] == "ideal" else hw["efficiency"])
    rec = max(size * (2 * l["head_dim"] + (5 if kind == "probability" else 0)) / rate, (inputs + byte) / bw)
    combines = 2 if e.get("aggregation") in ("weighted_sum", "sum", "mean", "max") else 0
    combine = (
        byte * (combines + (2 if e["k"] and kind in ("score", "probability", "candidates") else 0)) / bw
    )
    return dict(
        bytes=byte,
        recompute=rec,
        inputs=inputs,
        combine=combine,
        cp_extra=cp_extra,
        stream_bytes=byte * min(1, 128 / z),
        index_bytes=n * hp * k * 4,
    )
