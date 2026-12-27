"""Frozen public replays. Measurement fields are withheld from the simulator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
WORK = BASE.parents[1] / "work" if BASE.parent.name == "outputs" else BASE / "work"
SAMPLE = BASE / "parallel_planner/data/nanotron_sample.json"
PUBLISHED = BASE / "examples/published"
BUNDLED = SAMPLE.with_name("published.json")
SUITES = ("public", "full", "reports", "nanotron")
# Fixed intermediate sizes checked against the per-run Nanotron YAMLs.
_FFN = {2048: 8192, 3072: 8192, 4096: 14336, 8192: 28672, 16384: 53248}
_LABEL = {"benchmark": "基准", "aggregate": "全程均值", "proxy": "折算值", "scenario": "假设配置"}


def _config(r):
    """Only design variables; no throughput, memory measurements, OOM or bandwidth."""
    h = r["h"]
    # CPU sensitivity probe. No timing, bandwidth, memory or outcome from the run.
    tp = r["tp"]
    timing = json.loads(SAMPLE.with_name("gloo.json").read_bytes())

    def probe(p):
        return timing["shared"].get(str(min(p, 16)), 0) * max(1, p / 16)

    check = probe(tp)
    return dict(
        name=f"Nanotron {r['id']}",
        model=dict(
            name=f"Nanotron H{h}",
            hidden=h,
            layers=r["layers"],
            heads=r["heads"],
            kv_heads=r["kv"],
            ffn=_FFN[h],
            vocab=r["vocab"],
            tied=h <= 3072,
        ),
        training=dict(
            seq=r["seq"],
            global_batch=r["gbs"],
            precision="bf16",
            framework="nanotron",
            memory_policy="conservative",
        ),
        hardware=dict(
            gpu="H100",
            gpus=r["tp"] * r["dp"] * r["pp"],
            collective_check_us=check,
            dp_check_us=probe(r["dp"]),
            host_forward_us=timing["host_us"][0],
            host_backward_us=timing["host_us"][1],
        ),
        strategy=dict(
            tp=r["tp"],
            pp=r["pp"],
            mbs=r["mbs"],
            zero=r["zero"],
            sp=True,
            schedule="1f1b",
            bucket_mb=25,
            recompute="none",
        ),
    )


def _group(r):
    n = r["dp"] * r["tp"] * r["pp"]
    return f"H{r['h']}×{r['layers']} KV{r['kv']} V{r['vocab']} · " f"{n}卡 S{r['seq']} B{r['gbs']}"


def _ranks(values):
    # Average rank for ties.
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + j + 1) / 2
        i = j
    return ranks


def _rho(rows):
    if len(rows) < 2:
        return None
    x, y = [_ranks([r[k] for r in rows]) for k in ("observed", "predicted")]
    mu = (len(rows) + 1) / 2
    norm = math.sqrt(sum((v - mu) ** 2 for v in x) * sum((v - mu) ** 2 for v in y))
    return sum((a - mu) * (b - mu) for a, b in zip(x, y)) / norm if norm else None


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _p90(values):
    s = sorted(v for v in values if v is not None)
    return s[math.ceil(0.9 * len(s)) - 1] if s else None


def _exceeds(observed, limit):
    if observed is None or limit is None:
        return None
    return observed > limit * (1 + 1e-10)


def _checks(records):
    hits = [r.get("observed_over_ceiling") for r in records]
    return dict(
        ceiling_checked=sum(x is not None for x in hits), ceiling_exceeded=sum(x is True for x in hits)
    )


def _diagnostics(records):
    step = [r["step_ape"] for r in records if r.get("step_ape") is not None]
    mem = [r["alloc_ape"] for r in records if r.get("alloc_ape") is not None]
    return dict(
        **_checks(records),
        step_paired=len(step),
        median_step_ape=_median(step),
        p90_step_ape=_p90(step),
        alloc_paired=len(mem),
        median_alloc_ape=_median(mem),
        p90_alloc_ape=_p90(mem),
        median_worst_rank_alloc_ape=_median(r.get("worst_rank_alloc_ape") for r in records),
    )


def _rank_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    output = []
    for group, records in sorted(groups.items()):
        ok = [r for r in records if r["observed"] is not None]
        if len(ok) < 5:
            continue
        feasible = [r for r in records if r["feasible"]]
        top = max(feasible, key=lambda r: (r["predicted"], r["id"]), default=None)
        oracle = max(ok, key=lambda r: r["observed"])
        # Ranking includes true OOMs in the candidate pool, but never in the oracle.
        # Abstention or picking an OOM costs 100% of available throughput.
        achieved = (top["observed"] or 0) if top else 0
        paired = [r for r in ok if r["feasible"]]
        output.append(
            dict(
                group=group,
                candidates=len(records),
                success=len(ok),
                **_diagnostics(records),
                paired=len(paired),
                rho=_rho(paired),
                selection=top["id"] if top else None,
                selection_oom=bool(top and top["observed"] is None),
                selected_tps=achieved,
                best=oracle["id"],
                best_tps=oracle["observed"],
                loss=1 - achieved / oracle["observed"],
            )
        )
    return output


def _summary(rows, groups):
    ok = [r for r in rows if r["observed"] is not None]
    oom = [r for r in rows if r["observed"] is None]
    errors = sorted(abs(r["predicted"] / r["observed"] - 1) for r in ok if r["feasible"])
    missed = sum(r["feasible"] is True for r in oom)
    return dict(
        success=len(ok),
        oom=len(oom),
        paired=len(errors),
        **_diagnostics(rows),
        rejected=sum(r["feasible"] is None for r in rows),
        false_oom=sum(r["feasible"] is False for r in ok),
        missed_oom=missed,
        missed_oom_rate=missed / len(oom) if oom else None,
        median_ape=_median(errors),
        p90_ape=errors[math.ceil(0.9 * len(errors)) - 1] if errors else None,
        groups=len(groups),
        median_spearman=_median(g["rho"] for g in groups),
        median_loss=_median(g["loss"] for g in groups),
        within_10pct=sum(g["loss"] <= 0.1 + 1e-12 for g in groups),
        selected_oom=sum(g["selection_oom"] for g in groups),
        no_choice=sum(g["selection"] is None for g in groups),
    )


def _bias(rows):
    """Additional transfer diagnostic. Never fed back into the raw estimates."""
    paired = [r for r in rows if r["observed"] is not None and r["feasible"]]
    counts = []
    errors = []
    for tp in sorted({r["strategy"]["tp"] for r in paired}):
        same = [r for r in paired if r["strategy"]["tp"] == tp]
        ratios = [r["predicted"] / r["observed"] for r in same]
        counts.append(dict(tp=tp, paired=len(same), median_ratio=_median(ratios)))
        # All shapes of the same hidden width are held out together, including
        # alternative vocabularies, GQA choices, batch sizes and machine counts.
        for width in sorted({r["hidden"] for r in same}):
            calibration = [r for r in same if r["hidden"] != width]
            if len(calibration) < 10 or len({r["hidden"] for r in calibration}) < 2:
                continue
            factor = _median(r["observed"] / r["predicted"] for r in calibration)
            for r in same:
                if r["hidden"] == width:
                    adjusted = min(r["ceiling_tps_gpu"], r["predicted"] * factor)
                    errors.append(
                        (abs(r["predicted"] / r["observed"] - 1), abs(adjusted / r["observed"] - 1))
                    )
    return dict(
        by_tp=counts,
        transfer_rows=len(errors),
        uncorrected_ape=_median(a for a, _ in errors),
        transfer_ape=_median(b for _, b in errors),
    )


def _replay(cfg):
    from .api import replay

    try:
        result = replay(cfg, detail=False)
    except ValueError as exc:
        return dict(feasible=None, predicted=None, error=str(exc))
    fits = bool(result["feasible"])
    profile = result.get("memory_profile", {})
    extra = {}
    if profile:
        stage = max(profile["stages"], key=lambda r: r["peak_bytes"])
        extra = dict(
            reported_alloc_bytes=profile["reported_alloc_bytes"],
            peak_phase=stage["binding"],
            peak_stage=stage["stage"],
            optimistic_gb=profile["optimistic_bytes"] / 1e9,
            conservative_gb=profile["conservative_bytes"] / 1e9,
            admission_gb=result["admission_bytes"] / 1e9,
            nominal_fits=result["peak_gb"] <= cfg["hardware"].get("hbm_gb", 80),
            modeled_tps=result["tps_gpu"],
            host_gap_stage_sum=result["host_issue_seconds_sum"],
            bound_violation=result["bound_violation"],
            lengths=profile["lengths"],
        )
    bound = result["bound"]
    ceiling = bound["ceiling"] / cfg["hardware"]["gpus"]
    return dict(
        feasible=fits,
        predicted=result["tps_gpu"] if fits else None,
        ceiling_tps_gpu=ceiling,
        ceiling_model_tflops_gpu=ceiling * bound["model_flops"] / bound["tokens"] / 1e12,
        rank0_peak_gb=result["stage_peaks"][0] / 1e9,
        predicted_step_s=result["time"] if fits else None,
        peak_gb=result["peak_bytes"] / 1e9,
        mfu=result.get("mfu") if fits else None,
        **extra,
    )


def _measurements(r, prediction, reserve_gb):
    """Join labels only after prediction. CSV 'GB' uses GiB and the writer is rank 0."""
    alloc = r.get("observed_alloc_gib")
    step_ape = observed_step = alloc_ape = worst_ape = rank0 = worst = None
    if r["observed"] is not None:
        tokens_per_gpu = r["seq"] * r["gbs"] / (r["dp"] * r["tp"] * r["pp"])
        observed_step = tokens_per_gpu / r["observed"]
        if prediction["feasible"]:
            step_ape = abs(r["observed"] / prediction["predicted"] - 1)
    if "peak_gb" in prediction:
        rank0 = (prediction["rank0_peak_gb"] - reserve_gb) * 1e9 / 2**30
        if "reported_alloc_bytes" in prediction:
            rank0 = prediction["reported_alloc_bytes"] / 2**30
        worst = (prediction["peak_gb"] - reserve_gb) * 1e9 / 2**30
        if alloc is not None and alloc > 0:
            alloc_ape = abs(rank0 / alloc - 1)
            worst_ape = abs(worst / alloc - 1)
    return dict(
        observed_step_s=observed_step,
        step_ape=step_ape,
        observed_alloc_gib=alloc,
        rank0_alloc_gib=rank0,
        worst_rank_alloc_gib=worst,
        alloc_ape=alloc_ape,
        worst_rank_alloc_ape=worst_ape,
        observed_over_ceiling=_exceeds(r["observed"], prediction.get("ceiling_tps_gpu")),
    )


def _community(path, full=False):
    from .config import normalize

    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python tools/refresh_public.py first.")
    data = json.loads(path.read_bytes())
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    expected = (
        "5dddbf2abb6e16798d9a94fe3a7aae9621349539d676c9a1e2bc40c41954663c"
        if full
        else "a1d8b98ec656bba8ae280f119fdb2e727fc84a4b726f74db6b735afa528d90ea"
    )
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Validation cache mismatch. Rebuild from the pinned Nanotron source.")
    rows = []
    for r in data["rows"]:
        cfg = _config(r)
        prediction = _replay(cfg)
        reserve = normalize(cfg)["hardware"]["reserve_gb"]
        rows.append(
            dict(
                id=r["id"],
                group=_group(r),
                observed=r["observed"],
                hidden=r["h"],
                strategy={**cfg["strategy"], "dp": r["dp"]},
                **prediction,
                reserve_gb=reserve,
                **_measurements(r, prediction, reserve),
            )
        )
    groups = _rank_groups(rows)
    workloads = defaultdict(list)
    for row in rows:
        workloads[row["group"]].append(row)
    checks = [
        dict(group=k, success=sum(r["observed"] is not None for r in v), **_diagnostics(v))
        for k, v in sorted(workloads.items())
    ]
    return dict(
        source=data["source"],
        cache_sha256=hashlib.sha256(payload).hexdigest(),
        summary=_summary(rows, groups),
        groups=groups,
        bias=_bias(rows),
        all_workloads=checks,
        rows=rows,
    )


def _alternatives(name):
    # Fixed, auditable search sets. No measured throughput is involved in their generation.
    return {
        "bridge_h100_llama70b": [
            dict(tp=2, pp=8),
            dict(tp=4, pp=4),
            dict(tp=8, pp=4),
            dict(vp=2),
            dict(recompute="selective"),
        ],
        "bridge_b200_llama405b": [
            dict(tp=4, cp=1),
            dict(tp=8, cp=1),
            dict(vp=4),
            dict(tp=2, pp=8, cp=2),
            dict(recompute="selective"),
        ],
        "bridge_b200_deepseek": [
            dict(ep=16),
            dict(ep=32, pp=8),
            dict(pp=8),
            dict(pp=8, vp=2, schedule="interleaved", ep=16),
            dict(recompute="selective"),
        ],
        "deepseek_h800_pretraining": [dict(ep=32), dict(ep=16), dict(mbs=2), dict(recompute="none")],
        "meta_h100_llama405b": [
            dict(tp=4),
            dict(schedule="1f1b", zero=1),
            dict(schedule="interleaved", vp=4, zero=1),
        ],
        "nemo_h200_llama2": [dict(tp=4, pp=2), dict(tp=4, pp=2, recompute="full")],
        "nemo_h200_llama2_13b": [dict(tp=4), dict(tp=1, zero=3), dict(tp=2, mbs=2)],
    }[name]


def _published(name, raw):
    cfg = dict(raw)
    evidence = cfg.pop("evidence")
    orig = _replay(cfg)
    preset = cfg["strategy"].get("recompute", "none")
    fallback = {preset: orig}
    # Recompute is rarely disclosed. Keep the original above; show additional
    # memory assumptions separately, choosing by feasibility, never by accuracy.
    if not orig["feasible"]:
        for mode in ("none", "selective", "full"):
            if mode != preset:
                fallback[mode] = _replay({**cfg, "strategy": {**cfg["strategy"], "recompute": mode}})
    mode = next(
        (m for m in (preset, "none", "selective", "full") if m in fallback and fallback[m]["feasible"]),
        preset,
    )
    reference = fallback[mode]
    unit = evidence["unit"]
    compare = reference["predicted"]
    if unit == "TFLOP/s/GPU" and reference["feasible"]:
        from .config import normalize

        compare = reference["mfu"] * normalize(cfg)["hardware"]["bf16_tflops"]
    ref_strategy = {**cfg["strategy"], "recompute": mode}
    no_overlap = _replay({**cfg, "strategy": {**ref_strategy, "overlap": False}})
    overlap_gain = (
        reference["predicted"] / no_overlap["predicted"] - 1
        if reference["feasible"] and no_overlap["feasible"]
        else None
    )
    trials = []
    for change in _alternatives(name):
        if all(ref_strategy.get(k) == v for k, v in change.items()):
            continue
        alt = {**cfg, "strategy": {**ref_strategy, **change}}
        trials.append(dict(change=change, **_replay(alt)))
    best = max((r for r in trials if r["feasible"]), key=lambda r: r["predicted"], default=None)
    ratio = best["predicted"] / reference["predicted"] - 1 if best and reference["feasible"] else None
    alt_compare = compare * (1 + ratio) if ratio is not None else None
    limit = reference.get("ceiling_model_tflops_gpu" if unit == "TFLOP/s/GPU" else "ceiling_tps_gpu")
    return dict(
        id=name,
        name=cfg["name"],
        **evidence,
        ceiling_in_public_units=limit,
        observed_over_ceiling=_exceeds(evidence["observed"], limit),
        step_ape=(
            abs(evidence["observed"] / compare - 1)
            if compare and evidence["category"] == "benchmark"
            else None
        ),
        recompute_trials=fallback,
        reference_recompute=mode,
        no_overlap=no_overlap,
        overlap_gain=overlap_gain,
        alternative_in_public_units=alt_compare,
        original=orig,
        strategy=cfg["strategy"],
        comparable_prediction=compare,
        relative_error=compare / evidence["observed"] - 1 if compare is not None else None,
        alternatives=trials,
        best_alternative=best,
        projected_gain=ratio,
    )


def _fmt(v, spec=".1%"):
    return format(v, spec) if v is not None else "—"


def _markdown(doc):
    lines = [
        "# 公开训练数据对照",
        "",
        "所有模拟均在本机 CPU 上完成。实测列来自公开来源。预测吞吐和步时误差仅在模型判为可运行时给出。",
        "",
    ]
    if "nanotron" in doc:
        n = doc["nanotron"]
        s = n["summary"]
        lines += [
            "## Nanotron · H100 · BF16",
            "",
            "v0.2 使用 Nanotron 专用显存生命周期和保守并存场景做容量筛选。计时包括本机 Gloo 调试开销情景。该样本已用于开发。全表回放和独立留出请分别解读。",
            "",
            f"[原始数据]({n['source']}) 经筛选后，本次包含 {s['success']} 条成功记录和 {s['oom']} 条显存不足记录。"
            f"有 {s['paired']} 条成功记录可比较吞吐，绝对相对误差中位数 **{_fmt(s['median_ape'])}**，"
            f"P90 为 {_fmt(s['p90_ape'])}。模型把 {s['false_oom']} 条成功记录判为超限，"
            f"漏报 {s['missed_oom']} 条显存不足，占已知 OOM 的 {_fmt(s['missed_oom_rate'])}，"
            f"另有 {s['rejected']} 条无法建模。",
            "",
            f"按固定工作量反推步时，{s['step_paired']} 条可比记录的绝对相对误差中位数为 "
            f"**{_fmt(s['median_step_ape'])}**，P90 为 {_fmt(s['p90_step_ape'])}。"
            f"实测吞吐超过条件上限的记录有 {s['ceiling_exceeded']}/{s['ceiling_checked']} 条。"
            "该检查包括实测成功但模拟超限的配置，详情含不足 5 条的组见 JSON 的 all_workloads。",
            "",
        ]
        if s["alloc_paired"]:
            lines += [
                f"显存按 [Nanotron 的记录方式](https://github.com/huggingface/nanotron/blob/1f0462609114cd12df7f3e943c40378009d20ab9/src/nanotron/helpers.py#L609-L675) "
                f"比较 rank 0 的 Mem Alloc，列名标为 GB，实际单位为 GiB。{s['alloc_paired']} 条记录的"
                f"优化器统计窗口分配量绝对相对误差中位数为 **{_fmt(s['median_alloc_ape'])}**，P90 为 "
                f"{_fmt(s['p90_alloc_ape'])}。取模拟集群所有卡中的最大显存峰值与同一标签比较，"
                f"中位误差为 {_fmt(s['median_worst_rank_alloc_ape'])}，仅供口径对照。"
                "模拟分配量只扣除人为预留，分配器、缓存、临时张量和不同 rank 均可能产生差异。"
                "容量判定仍使用包含预留的最大峰值。",
                "",
            ]
        else:
            lines += ["小样本未附显存分配标签。完整套件提供 rank 0 峰值分配量的误差。", ""]
        lines += [
            f"比较至少有 5 条成功记录的 {s['groups']} 组实验。按预测选出的配置在 {s['within_10pct']} 组中"
            f"距组内实测最快不超过 10%。吞吐损失中位数 **{_fmt(s['median_loss'])}**，"
            f"组内 Spearman 相关系数中位数 {_fmt(s['median_spearman'], '.3f')}。"
            f"误选显存不足 {s['selected_oom']} 组，无可行选择 {s['no_choice']} 组。",
            "",
            "选中显存不足或未选出配置时，按损失全部吞吐计。组内最优只覆盖有记录的候选。"
            "相关系数只比较实测和预测均可运行的配置。两列吞吐均为实测 token/s/GPU。",
            "",
            "| 工作负载 | 可比/成功 | 选中任务 | 选中吞吐 | 最快任务 | 最快吞吐 | 损失 | ρ | 超界/检查 |",
            "|---|---:|---|---:|---|---:|---:|---:|---:|",
        ]
        for g in n["groups"]:
            lines.append(
                f"| {g['group']} | {g['paired']}/{g['success']} | {g['selection'] or '—'} | "
                f"{g['selected_tps']:,.1f} | {g['best']} | {g['best_tps']:,.1f} | "
                f"{_fmt(g['loss'])} | {_fmt(g['rho'], '.2f')} | "
                f"{g['ceiling_exceeded']}/{g['ceiling_checked']} |"
            )
        lines += ["", "H 表示隐藏维度，KV 为键值头数，V 为词表大小，S 为序长，B 为全局样本数。", ""]
        b = n["bias"]
        lines += [
            "### 张量并行度与系统偏差",
            "",
            "倍率取每条模拟吞吐除以实测吞吐的中位数。大于 1 表示偏乐观。",
            "",
            "| TP | 对比数 | 吞吐倍率 |",
            "|---:|---:|---:|",
        ]
        for cell in b["by_tp"]:
            lines.append(f"| {cell['tp']} | {cell['paired']} | {cell['median_ratio']:.2f}× |")
        if b["transfer_rows"]:
            lines += [
                "",
                f"单独检验经验校正能否跨模型迁移。在 {b['transfer_rows']} 个测点上，"
                f"逐一留出同隐藏宽度的全部模型后，用其他模型同 TP 的中位倍率校正，"
                f"绝对相对误差中位数由 {_fmt(b['uncorrected_ape'])} 变为 {_fmt(b['transfer_ape'])}。"
                "此诊断不改变上方的原始排序和误差。",
            ]
        lines += [""]
    if "reports" in doc:
        counts = doc["report_checks"]
        lines += [
            "## 厂商与基模报告",
            "",
            "基准按公开并行度重放，其他行只比较量级。相对偏差为模拟值除以公开值再减一。"
            "预设超限时额外按无、选择性、全部重算顺序尝试，第一种可行假设作为参考。"
            "替代方案与参考方案共用硬件和训练任务，未在厂商集群验证。",
            "",
            f"公开数字超过相应条件上限的场景有 {counts['ceiling_exceeded']}/{counts['ceiling_checked']} 个。"
            "TFLOP/s 按模型工作量折算，未知精度、全程均值等场景仅作一致性检查。"
            f"可直接比较的 {counts['step_paired']} 个基准步时绝对相对误差中位数为 "
            f"{_fmt(counts['median_step_ape'])}。",
            "",
            "| 模型与出处 | 口径 | 单位 | 公开 | 参考重算 | 模拟 | 相对偏差 | 最快替代方案的改动 | 预计变化 |",
            "|---|---|---|---:|---|---:|---:|---|---:|",
        ]
        notes = []
        for r in doc["reports"]:
            alt = r["best_alternative"]
            change = ", ".join(f"{k}={v}" for k, v in alt["change"].items()) if alt else "无可行替代"
            label = _LABEL[r["category"]]
            value = _fmt(r["comparable_prediction"], ",.1f")
            if r["original"]["feasible"] is False and r["comparable_prediction"] is None:
                value = f"超限 {r['original']['peak_gb']:.1f} GB"
            lines.append(
                f"| [{r['name']}]({r['source']}) | {label} | {r['unit']} | "
                f"{r['observed']:,.1f} | {r['reference_recompute']} | {value} | {_fmt(r['relative_error'], '+.1%')} | "
                f"{change} | {_fmt(r['projected_gain'], '+.1%')} |"
            )
            extra = ""
            if r["comparable_prediction"] is None:
                extra = " 无可行参考方案，无法判断增益。"
            elif (
                r["alternative_in_public_units"] is not None
                and r["alternative_in_public_units"] < r["observed"]
            ):
                extra = (
                    f" 替代模拟为 {r['alternative_in_public_units']:,.1f} {r['unit']}，仍低于公开值，"
                    "无法据此认定存在实际提升。"
                )
            if len(r["recompute_trials"]) > 1:
                parts = [
                    f"{m} {p['peak_gb']:.1f} GB" for m, p in r["recompute_trials"].items() if "peak_gb" in p
                ]
                if parts:
                    extra += " 模拟峰值分别为 " + "、".join(parts) + "。"
            notes.append(f"- **{r['name']}**　{r['note']}{extra}")
        lines += [
            "",
            "负值表示给定替代项均慢于参考方案。所有重算假设均超限时，不报告加速比。"
            "若预测偏差大于候选差异，不宜据此判断厂商方案可改进。",
            "",
            "以下均为 token/s/GPU。上限只约束固定算子算法、数值精度与训练语义下的实现，"
            "未承诺任何平台可以达到。模拟值不使用厂商实测值进行缩放。"
            "关闭重叠时，仅禁止同一卡上的计算与通信并发，保留跨卡并行。"
            "重叠增益为参考吞吐除以关闭重叠后的吞吐再减一。两次模拟都须满足内存限制。"
            "负值可能由资源竞争与调度顺序导致。",
            "",
            "| 模型 | 条件上限 | 公开值超界 | 关闭重叠 | 参考模拟 | 重叠增益 | 最快替代模拟 |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for r in doc["reports"]:
            ref = r["recompute_trials"][r["reference_recompute"]]
            alt = r["best_alternative"] or {}
            check = {True: "是", False: "否", None: "未比较"}[r["observed_over_ceiling"]]
            lines.append(
                f"| {r['name']} | {_fmt(ref.get('ceiling_tps_gpu'), ',.1f')} | "
                f"{check} | "
                f"{_fmt(r['no_overlap']['predicted'], ',.1f')} | {_fmt(ref['predicted'], ',.1f')} | "
                f"{_fmt(r['overlap_gain'], '+.1%')} | {_fmt(alt.get('predicted'), ',.1f')} |"
            )
        lines += ["", *notes, ""]
    lines += ["详细测点、候选与模拟失败原因见同目录的 validation.json。"]
    return "\n".join(lines) + "\n"


def validate(suite="public", out=None):
    """Evaluate bundled measurements offline. Full mode needs the pinned external cache."""
    if suite not in SUITES:
        raise ValueError(f"Unsupported validation suite {suite!r}; choose one of {SUITES}")
    result = {"suite": suite}
    if suite != "reports":
        full = Path(os.environ.get("PARALLEL_PLANNER_VALIDATION_CACHE", WORK / "nanotron_full.json"))
        result["nanotron"] = _community(full if suite == "full" else SAMPLE, suite == "full")
    if suite != "nanotron":
        scenarios = json.loads(BUNDLED.read_text(encoding="utf-8"))
        result["reports"] = [_published(name, cfg) for name, cfg in sorted(scenarios.items())]
        result["report_checks"] = _diagnostics(result["reports"])
        if not result["reports"]:
            raise FileNotFoundError(f"Published scenarios missing from {PUBLISHED}")
    if out is not None:
        dest = Path(out)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "validation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (dest / "validation.md").write_text(_markdown(result), encoding="utf-8")
    return result
