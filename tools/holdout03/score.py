"""Blind MoE replay. Score only after saving forecasts. Python 3.10+, no runtime downloads."""
import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
PROTOCOL = "d0ab77ac7b74b61ecec0414274b0842ceb694d1769c51603954bee529b146800"
INPUT = "3da16711483533b62f1906473427fc6bdaabe65e62f725f2d8abb5b076d1b116"
LABELS = "5e22ab1eb07dca6f7647463cda461d04cd60b8e8d4e8b7e564333ace409112f7"
BIO = "https://github.com/NVIDIA-BioNeMo/bionemo-recipes/tree/76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/benchmarks"
SOURCES = {
    "bio300": ("BioNeMo B300 · 全新平台", BIO),
    "bio200": ("BioNeMo B200 · 复用平台", BIO),
    "nemo": ("NeMo 25.07 · 复用平台", "https://docs.nvidia.com/nemo-framework/user-guide/25.11/performance/archive/25.07-performance-summary.html"),
    "bridge": ("Kimi K2 · 跨优化器附录", "https://docs.nvidia.com/nemo/megatron-bridge/0.8.0/performance-summary-archive.html"),
    "eos": ("Eos · MFU 排序", "https://arxiv.org/pdf/2504.14960v3#page=18"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected, parse=True):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Frozen data mismatch: {path}")
    return json.loads(data) if parse else data


def dump(file, obj):
    file.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def fingerprint(project):
    package = project / "parallel_planner"
    files = {p.relative_to(package).as_posix(): sha(p.read_bytes())
             for p in sorted(package.rglob("*")) if p.suffix in (".py", ".json", ".toml")}
    if "api.py" not in files:
        raise ValueError("Point --project at the folder containing parallel_planner/api.py")
    return sha(json.dumps(files, sort_keys=True).encode())


def predict(cases, project):
    sys.path.insert(0, str(project))
    from parallel_planner import api
    if Path(api.__file__).resolve() != project / "parallel_planner/api.py":
        raise RuntimeError("Expected local project code")
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"{i}/{len(cases)} {case['id']}", flush=True)
        cfg = case["config"]
        hw = cfg["hardware"]
        if hw["use_curves"] is not False:
            raise ValueError("Measured curves must remain disabled")
        estimate = dict(id=case["id"], series=case["series"], group=case["group"], gpu=hw["gpu"],
                        gpus=hw["gpus"], ceiling=None, feasible=None, peak_gb=None, predicted=None,
                        predicted_step_s=None, rejection="")
        try:
            result = api.replay(cfg, detail=False)
            ok = bool(result["feasible"])
            estimate.update(feasible=ok, peak_gb=result["peak_gb"],
                            ceiling=result["bound"]["ceiling"] / hw["gpus"],
                            predicted=result["tps_gpu"] if ok else None,
                            predicted_step_s=result["time"] if ok else None,
                            rejection=result["rejection"], strategy=result["strategy"])
        except ValueError as exc:
            estimate["rejection"] = str(exc)
        rows.append(estimate)
    return rows


def score(case, pred, label):
    t = case["config"]["training"]
    if case["series"] == "eos":
        return dict(**pred, raw_observed=label["mfu_pct"], raw_unit="MFU (%)",
                    observed=None, observed_step_s=None, over_ceiling=None,
                    throughput_ape=None, step_ape=None, relative_error=None)
    obs = label["tokens_per_s_per_gpu"]
    # BioNeMo publishes separate means. Do not infer its measured time by inverting mean throughput.
    step = label.get("step_time_s", t["seq"] * t["global_batch"] / pred["gpus"] / obs)
    speed, seconds = pred["predicted"], pred["predicted_step_s"]
    return dict(**pred, raw_observed=obs, raw_unit="token/s/GPU", observed=obs,
                observed_step_s=step, direct_step="step_time_s" in label,
                observed_window_mem_gb=label.get("mem_gb"),
                over_ceiling=obs > pred["ceiling"] * (1 + 1e-10) if pred["ceiling"] else None,
                relative_error=speed/obs-1 if speed is not None else None,
                throughput_ape=abs(speed/obs-1) if speed is not None else None,
                step_ape=abs(seconds/step-1) if seconds is not None else None)


def quantiles(values):
    x = sorted(v for v in values if v is not None)
    return (statistics.median(x), x[math.ceil(.9*len(x))-1]) if x else (None, None)


def summary(rows):
    med, p90 = quantiles(r["throughput_ape"] for r in rows)
    smed, sp90 = quantiles(r["step_ape"] for r in rows)
    return dict(n=len(rows), paired=sum(r["throughput_ape"] is not None for r in rows),
                feasible=sum(r["feasible"] is True for r in rows),
                rejected=sum(r["feasible"] is None for r in rows),
                infeasible=sum(r["feasible"] is False for r in rows),
                median_tps_ape=med, p90_tps_ape=p90, median_step_ape=smed, p90_step_ape=sp90,
                checked=sum(r["over_ceiling"] is not None for r in rows),
                exceeded=sum(r["over_ceiling"] is True for r in rows))


def rank(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["group"]:
            groups[r["group"]].append(r)
    result = []
    for name, items in groups.items():
        if len(items) < 2:
            continue
        valid = [r for r in items if r["feasible"]]
        # Deterministic tiebreak on case id (independent of source row order).
        chosen = min(valid, key=lambda r: (-r["predicted"], r["id"])) if valid else None
        best = max(items, key=lambda r: r["raw_observed"])
        loss = 1 - chosen["raw_observed"]/best["raw_observed"] if chosen else 1.
        pairs = [(a["predicted"]-b["predicted"])*(a["raw_observed"]-b["raw_observed"])
                 for a, b in combinations(valid, 2) if a["raw_observed"] != b["raw_observed"]]
        result.append(dict(group=name, series=best["series"], n=len(items), valid=len(valid),
                           best=best["id"], selected=chosen["id"] if chosen else None,
                           hit=loss == 0, regret=loss, pairs=len(pairs),
                           correct=sum(x > 0 for x in pairs), ties=sum(x == 0 for x in pairs)))
    return result


def rank_summary(groups):
    med, p90 = quantiles(g["regret"] for g in groups)
    return dict(groups=len(groups), selected=sum(bool(g["selected"]) for g in groups),
                hits=sum(g["hit"] for g in groups), median_regret=med, p90_regret=p90,
                pairs=sum(g["pairs"] for g in groups), correct=sum(g["correct"] for g in groups),
                ties=sum(g["ties"] for g in groups))


def fmt(x, spec=".1%"):
    return format(x, spec) if x is not None else "—"


def markdown(doc):
    lines = ["# 新 MoE 模型与并行策略外部验证", "",
             "全新硬件与模型的主验证是 BioNeMo 单机 8 卡 B300。B200、H100、GB200、GB300 曾用于开发或验证，单独报告。"
             "公开实机训练测量只在预测文件写盘后读取。共用模型、软件和集群的重复条件相互相关。", ""]
    if any(r["series"] != "eos" for r in doc["rows"]):
        lines.extend(["## 绝对速度", "",
            "吞吐和步时均报告绝对相对误差。P90 使用最近秩。预测不可行项计入覆盖率和可计算的超界检查。"
            "实测步时优先采用原始 CSV 记录，其余按固定 token 数和实测吞吐反算。", "",
            "| 组别 | 可比/总数 | 预测超限 | 未支持 | 吞吐中位 | 吞吐 P90 | 步时中位 | 步时 P90 | 实测超界/检查 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key, s in doc["summary"].items():
            if key == "eos":
                continue
            if key in SOURCES:
                name = f"[{SOURCES[key][0]}]({SOURCES[key][1]})"
            else:
                name = key
            lines.append(f"| {name} | {s['paired']}/{s['n']} | {s['infeasible']} | {s['rejected']} | "
                         f"{fmt(s['median_tps_ape'])} | {fmt(s['p90_tps_ape'])} | {fmt(s['median_step_ape'])} | "
                         f"{fmt(s['p90_step_ape'])} | {s['exceeded']}/{s['checked']} |")
        lines.extend(["", "吞吐和条件上限均为 token/s/GPU。步时单位为秒。窗口显存是稳定区间的平均已分配显存，"
                      "模拟值是含预留的峰值，两列不做误差比较。", "",
                      "| 条件 | 实测 | 预测 | 有符号偏差 | 条件上限 | 实测超界 | 实测步时 | 预测步时 | 窗口显存¹ | 模拟峰值 GB |",
                      "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"])
        for r in doc["rows"]:
            if r["series"] == "eos":
                continue
            over = {True:"是", False:"否", None:"—"}[r["over_ceiling"]]
            lines.append(f"| {r['id']} | {r['observed']:,.0f} | {fmt(r['predicted'], ',.1f')} | "
                         f"{fmt(r['relative_error'], '+.1%')} | {fmt(r['ceiling'], ',.1f')} | {over} | "
                         f"{r['observed_step_s']:.3f} | {fmt(r['predicted_step_s'], '.3f')} | "
                         f"{fmt(r['observed_window_mem_gb'], '.1f')} | {fmt(r['peak_gb'], '.1f')} |")
        lines += ["", "¹ 原表 mem_gb 实为步后静息分配的 GiB 均值。BioNeMo 使用真实 DCLM 数据、THD 打包与分层 FSDP2。每层前向后重新分片，"
                  "根模块例外未单独建模。以满长序列近似打包。fp8_mx 为 MXFP8，使用完整 FP32 主权重。BF16 配置附加 2 字节余数。"
                  "窗口吞吐与步时分别求均值，二者无需精确互逆。", "",
                  "NeMo 表中 H100 的 8×22B 批次与 GA 相矛盾。固定已公布的 GBS 256，推得 GA 128，原表为 32。"
                  "Kimi K2 以 AdamW 近似 Muon，属于跨优化器附录。两者均应单独核查。", ""]
    lines.extend(["## 同工作负载的策略选择", "",
        "各组分别匹配平台、软件、模型、精度、卡数、全局批次和序长。按最高可行预测吞吐选方案。"
        "损失为 1 − 所选实测值 / 组内实测最大值。全组均不可行记 100%。"
        "成对命中只在双方预测可行且实测不相同的组合上统计，预测并列单列。", "",
        "| 组别 | 有选择/组数 | 选中最快 | 中位损失 | P90 损失 | 成对命中 | 预测并列 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for k, s in doc["rank_summary"].items():
        lines.append(f"| [{SOURCES[k][0]}]({SOURCES[k][1]}) | {s['selected']}/{s['groups']} | "
                     f"{s['hits']} | {fmt(s['median_regret'], '.2%')} | {fmt(s['p90_regret'], '.2%')} | "
                     f"{s['correct']}/{s['pairs']} | {s['ties']} |")
    lines.extend(["", "| 条件 | 可行/策略 | 预测选择 | 实测最快 | 损失 |",
                  "|---|---:|---|---|---:|"])
    for g in doc["rankings"]:
        selected = g["selected"].removeprefix(g["group"]+"-") if g["selected"] else "无"
        best = g["best"].removeprefix(g["group"]+"-")
        lines.append(f"| {g['group']} | {g['valid']}/{g['n']} | {selected} | {best} | {g['regret']:.2%} |")
    if "eos" in doc["summary"]:
        s = doc["summary"]["eos"]
        lines += ["", f"Eos 共 {s['n']} 条，预测可行 {s['feasible']} 条。公开的 MFU 仅在同工作负载内按比例比较，"
                  "不折算绝对 token/s，不参与超界检查。论文使用 capacity factor 1，未给每组微批次、虚拟分块、"
                  "重算与逐层调度细节，统一取 MBS 1、VP 1、无重算。结果只反映这些假设下的排序。"]
    bad = [r for r in doc["rows"] if not r["feasible"]]
    if bad:
        lines += ["", "## 超限或未支持", ""]
        lines += [f"- {r['id']} · {r['rejection']}" for r in bad]
    lines += ["", "## 文件校验", "", f"- 预注册 SHA-256 为 {PROTOCOL}", f"- 输入 SHA-256 为 {INPUT}",
              f"- 标签 SHA-256 为 {LABELS}", f"- 预测代码 SHA-256 为 {doc['engine_sha256']}",
              f"- 评分脚本 SHA-256 为 {doc['script_sha256']}", f"- 预测文件 SHA-256 为 {doc['forecast_sha256']}", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path("reports/holdout03"))
    p.add_argument("--suite", choices=("all", "throughput", "eos"), default="all")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    p.add_argument("--forecast-sha256", help="Optional external forecast commitment for --score-only")
    args = p.parse_args()
    if args.forecast_sha256 and not args.score_only:
        p.error("--forecast-sha256 requires --score-only")
    project = args.project.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    verified(BASE / "protocol.md", PROTOCOL, parse=False)
    all_cases = verified(BASE / "inputs.json", INPUT)
    cases = [c for c in all_cases if args.suite == "all" or (c["series"] == "eos") == (args.suite == "eos")]
    forecast = out / "predictions.json"
    engine = fingerprint(project)
    commitment = dict(protocol_sha256=PROTOCOL, inputs_sha256=INPUT, engine_sha256=engine,
                      script_sha256=sha(Path(__file__).read_bytes()), suite=args.suite)
    if not args.score_only:
        rows = predict(cases, project)
        if engine != fingerprint(project):
            raise RuntimeError("Engine changed while predicting")
        dump(forecast, dict(**commitment, rows=rows))
        print(f"Forecast SHA-256 {sha(forecast.read_bytes())}", flush=True)
    if args.predict_only:
        return
    saved = forecast.read_bytes()
    doc = json.loads(saved)
    if args.forecast_sha256 and args.forecast_sha256.lower() != sha(saved):
        raise ValueError("Forecast digest changed")
    if any(doc[k] != v for k, v in commitment.items()):
        raise ValueError("Engine, script, protocol, suite or inputs changed")
    if [r["id"] for r in doc["rows"]] != [c["id"] for c in cases]:
        raise ValueError("Case order or coverage changed")
    # No observation file access before the complete prediction set is persisted.
    labels = verified(BASE / "sealed/observations.json", LABELS)
    if set(labels) != {c["id"] for c in all_cases}:
        raise ValueError("Label coverage mismatch")
    scored = [score(case, row, labels[case["id"]]) for case, row in zip(cases, doc["rows"])]
    by_source = {k:summary([r for r in scored if r["series"] == k])
                 for k in SOURCES if any(r["series"] == k for r in scored)}
    for group in dict.fromkeys(r["group"] for r in scored if r["series"].startswith("bio")):
        by_source[group] = summary([r for r in scored if r["group"] == group])
    rankings = rank(scored)
    rank_stats = {k:rank_summary([g for g in rankings if g["series"] == k])
                  for k in SOURCES if any(g["series"] == k for g in rankings)}
    doc.update(forecast_sha256=sha(saved), labels_sha256=LABELS, rows=scored, summary=by_source,
               rankings=rankings, rank_summary=rank_stats)
    dump(out / "scores.json", doc)
    (out / "holdout.md").write_text(markdown(doc), encoding="utf-8")
    print(out / "holdout.md")


if __name__ == "__main__":
    main()
