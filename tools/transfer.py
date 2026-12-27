"""Optional post-hoc analysis. Reads an existing audit and never changes the planner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from parallel_planner.validation import _rank_groups, _summary


def features(row):
    """Whitelist design variables and raw simulation outputs only."""
    s = row["strategy"]
    tp, pp, dp, mb = (math.log2(s[k]) for k in ("tp", "pp", "dp", "mbs"))
    h = math.log2(row["hidden"] / 4096)
    _, layers, kv, vocab, _, seq, batch = map(int, re.findall(r"\d+", row["group"]))
    utilization = math.log2(row["predicted"] / row["ceiling_tps_gpu"])
    # Explicit interactions describe algorithmic changes at a node boundary and
    # pressure from small matrices. Values have no dependence on realized speed.
    return [
        1.0,
        h,
        math.log2(layers / 32),
        math.log2(kv / 32),
        math.log2(vocab / 131072),
        math.log2(seq / 4096),
        math.log2(batch / 256),
        tp,
        pp,
        dp,
        mb,
        s["zero"],
        tp + pp + dp,
        int(tp > 3),
        int(tp > 0),
        int(pp > 0),
        tp * mb,
        tp * h,
        pp * mb,
        pp * tp,
        mb * h,
        tp * tp,
        dp * tp,
        utilization,
        math.log2(row["peak_gb"] / 80),
        math.log2(row["predicted_step_s"]),
    ]


def cross_predict(records, split):
    feasible = [r for r in records if r["feasible"]]
    x = np.array([features(r) for r in feasible], dtype=float)
    labels = np.array([r[split] for r in feasible])
    # Never exclude an OOM from the prediction or selection pool based on its label.
    predictions = {}
    sizes = []
    for held in sorted(set(labels)):
        test = labels == held
        train = np.array(
            [i for i, r in enumerate(feasible) if not test[i] and r["observed"] is not None], dtype=int
        )
        if not len(train):
            raise ValueError("Need a distinct training group with successful measurements")
        sizes.append(len(train))
        y = np.array([math.log(feasible[i]["observed"] / feasible[i]["predicted"]) for i in train])
        center, scale = x[train].mean(axis=0), x[train].std(axis=0)
        center[0] = 0.0
        scale[scale < 1e-9] = 1.0
        design = (x - center) / scale
        a = design[train]
        penalty = np.eye(a.shape[1]) * 10.0
        penalty[0, 0] = 0.0
        beta = np.linalg.solve(a.T @ a + penalty, a.T @ y)
        for i in np.flatnonzero(test):
            r = feasible[i]
            estimate = r["predicted"] * math.exp(float(design[i] @ beta))
            predictions[r["id"]] = min(r["ceiling_tps_gpu"], estimate)
    result = [{**r, "predicted": predictions.get(r["id"])} for r in records]
    return result, (len(sizes), min(sizes), max(sizes))


def metrics(rows):
    # Strip old step errors before scoring the cross-fitted throughput.
    rows = [
        {
            **r,
            "step_ape": (
                abs(r["observed"] / r["predicted"] - 1) if r["observed"] and r["feasible"] else None
            ),
        }
        for r in rows
    ]
    groups = _rank_groups(rows)
    return _summary(rows, groups), {g["group"]: g for g in groups}


def report(path):
    payload = path.read_bytes()
    rows = json.loads(payload)["nanotron"]["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate job IDs")
    base, groups = metrics(rows)
    runs = [("原模拟", base, groups)]
    details = []
    for split, label in [("group", "整组留出"), ("hidden", "整种宽度留出")]:
        corrected, (folds, low, high) = cross_predict(rows, split)
        summary, scored = metrics(corrected)
        runs.append((label, summary, scored))
        wins = sum(scored[k]["loss"] < v["loss"] for k, v in groups.items())
        worse = sum(scored[k]["loss"] > v["loss"] for k, v in groups.items())
        details.append(
            f"- **{label}**　{folds} 折，每折训练样本 {low} 至 {high} 条。"
            f"与原模拟相比，{wins} 组损失下降，{worse} 组上升，其余持平。"
        )
    lines = [
        "# Nanotron 吞吐校正能否迁移",
        "",
        f"使用 {base['paired']} 个实测成功且模拟可行的 H100 测点评估吞吐。"
        f"另在 {base['groups']} 个工作负载组中比较选择损失。每组至少有五个成功任务。"
        "全部校正结果都是留出预测，不会改变原始规划器。",
        "",
        "| 方法 | 吞吐绝对相对误差中位数 | P90 | 步时绝对相对误差中位数 | 排序 ρ 中位数 | 选择损失中位数 | 损失 ≤10% | 误选 OOM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s, _ in runs:
        lines.append(
            f"| {label} | {s['median_ape']:.1%} | {s['p90_ape']:.1%} | "
            f"{s['median_step_ape']:.1%} | {s['median_spearman']:.3f} | "
            f"{s['median_loss']:.1%} | {s['within_10pct']}/{s['groups']} | {s['selected_oom']} |"
        )
    lines += [
        "",
        *details,
        "",
        "整组留出允许从同一模型的其他集群规模学习。整种宽度留出同时隔离该宽度的所有批次、模型变体和集群规模。"
        "实测 OOM 仍有机会被误选，误选或无可行方案按损失 100% 计。"
        "候选和显存判定始终保持原样，误差降低不保证选到更好的配置。",
        "",
        "这是同一公开数据集内的探索性诊断，无法据此推断跨 GPU 或跨训练框架的精度。"
        "方法与复现命令见 [实验说明](../../docs/transfer.md)。",
        "",
        "## 各组损失",
        "",
        "| 工作负载 | 原模拟 | 整组留出 | 整种宽度留出 |",
        "|---|---:|---:|---:|",
    ]
    for k in sorted(groups):
        lines.append("| " + k + " | " + " | ".join(f"{g[k]['loss']:.1%}" for _, _, g in runs) + " |")
    lines += ["", f"输入 validation.json 的 SHA-256 为 `{hashlib.sha256(payload).hexdigest()}`。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "reports/audit/validation.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/audit/transfer.md")
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error("Output must differ from the audit JSON")
    content = report(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(args.out)
