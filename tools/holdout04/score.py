"""Commit predictions before reading held-out observations. Python 3.10+."""

import argparse, hashlib, json, math, statistics, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROTOCOL = "b4cd209d2853457a82aa85423972db032e19496851245e7ad805b3f11709ab98"
INPUT = "ce571f4904ab8f140860fc81e6c850eec0e1ea3ced2e7290af824c004d5670e5"
LABELS = "1bbffdc544dc92feb391215d17e0ccbc0826e89e86553a9f9dd7e0b53fca6825"
SOURCES = "e243f4aacf44248372f9878f66be75ea9537f7cca5c23d03073d49f1ce8d072f"
URL = "https://github.com/mlcommons/training_results_v6.1/tree/d5458b9f8c3c4a767e6f2c894b008cb95200e6f7/"
NAMES = {
    "vr": "VR200 · 新平台与新尺寸",
    "b200": "B200 · 新尺寸",
    "b300": "B300 · 新尺寸",
    "gb": "GB200 / GB300 · 新尺寸",
    "mint": "H100 · OLMoE 新架构",
    "supplement": "同布局的软件或部署对照",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(name, expected, raw=False):
    b = (BASE / name).read_bytes()
    if sha(b) != expected:
        raise ValueError(f"Unexpected digest for {name}")
    return b if raw else json.loads(b)


def write_json(path, d):
    path.write_bytes((json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def fingerprint(project):
    pkg = project / "parallel_planner"
    files = {
        x.relative_to(pkg).as_posix(): sha(x.read_bytes())
        for x in sorted(pkg.rglob("*"))
        if x.suffix in (".py", ".json", ".toml")
    }
    if "api.py" not in files:
        raise ValueError("Expected --project directory containing parallel_planner/api.py")
    return sha(json.dumps(files, sort_keys=True).encode())


def predict(cases, project):
    sys.path.insert(0, str(project))
    from parallel_planner import api

    if Path(api.__file__).resolve() != project / "parallel_planner/api.py":
        raise RuntimeError("Wrong engine path")
    out = []
    for c in cases:
        cfg = c["config"]
        hw = cfg["hardware"]
        if hw.get("use_curves") is not False:
            raise ValueError("Measured curves must be off")
        src = c["source"]
        row = dict(
            id=c["id"],
            series=c["series"],
            gpu=hw["gpu"],
            gpus=hw["gpus"],
            ep=cfg["strategy"]["ep"],
            source=src if src.startswith("https://") else URL + src,
            ceiling=None,
            feasible=None,
            rejection="",
            predicted=None,
            predicted_step_s=None,
            peak_gb=None,
        )
        try:
            result = api.replay(cfg, detail=False)
            row.update(
                ceiling=result["bound"]["ceiling"] / hw["gpus"],
                predicted=result["tps_gpu"],
                predicted_step_s=result["time"],
                feasible=bool(result["feasible"]),
                rejection=result["rejection"],
                peak_gb=result["peak_gb"],
                strategy=result["strategy"],
                bound_violation=bool(result["bound_violation"]),
            )
        except ValueError as exc:
            row["rejection"] = str(exc)
        out.append(row)
    return out


def score(case, row, label):
    t = case["config"]["training"]
    step = label["step_time_s"]
    observed = label.get("tokens_per_s", t["seq"] * t["global_batch"] / step) / row["gpus"]
    rel = row["predicted"] / observed - 1 if row["predicted"] is not None else None
    trials = label.get("trials", [])
    return dict(
        **row,
        observed=observed,
        observed_step_s=step,
        trial_count=len(trials) or None,
        failed_trials=len(label.get("failed", [])),
        trial_step_s=[x["step_time_s"] for x in trials],
        over_ceiling=observed > row["ceiling"] * (1 + 1e-10) if row["ceiling"] else None,
        relative_error=rel,
        throughput_ape=abs(rel) if rel is not None else None,
        step_ape=abs(row["predicted_step_s"] / step - 1) if rel is not None else None,
    )


def stats(rows):
    out = dict(paired=len(rows))
    for key, k in [("throughput_ape", "tps"), ("step_ape", "step")]:
        values = sorted(r[key] for r in rows)
        out["median_" + k + "_ape"] = statistics.median(values) if values else None
        out["p90_" + k + "_ape"] = values[math.ceil(0.9 * len(values)) - 1] if values else None
    return out


def summary(rows):
    eligible = [r for r in rows if r["feasible"]]
    allmodeled = [r for r in rows if r["predicted"] is not None]
    return dict(
        n=len(rows),
        feasible=len(eligible),
        infeasible=sum(r["feasible"] is False for r in rows),
        rejected=sum(r["feasible"] is None for r in rows),
        checked=sum(r["over_ceiling"] is not None for r in rows),
        exceeded=sum(r["over_ceiling"] is True for r in rows),
        prediction_exceeded=sum(bool(r.get("bound_violation")) for r in rows),
        overpredicted=sum(r["relative_error"] > 0 for r in allmodeled),
        **stats(eligible),
        counterfactual=stats(allmodeled),
    )


def fmt(x, f=".1%"):
    return format(x, f) if x is not None else "—"


def markdown(doc):
    lines = [
        "# 第四轮外部 MoE 训练吞吐核查",
        "",
        "主验证采用 NVIDIA Vera Rubin VR200 上的 MLPerf GPT-OSS 20B。同系列 120B 已在过去使用，20B 为未见规模且使用基准专用模型。另有既有平台和新架构 OLMoE。相同输入的框架或机器变化单列。",
        "",
        "## 可行项与全量反事实",
        "",
        "仅可行行进入部署列。全量列含判为超限的可计算行，不能将其作为可部署候选。所有误差均取逐项绝对相对误差，P90 为最近秩。",
        "",
        "| 分组 | 可行 / 总数 | 超限 | 不支持 | 部署吞吐中位 | 部署步时中位 | 全量吞吐中位 / P90 | 全量步时中位 / P90 | 实测超界 / 检查 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in {**NAMES, "primary": "主集汇总，不含对照"}.items():
        s = doc["summary"][key]
        a = s["counterfactual"]
        lines.append(
            f"| {name} | {s['paired']}/{s['n']} | {s['infeasible']} | {s['rejected']} | {fmt(s['median_tps_ape'])} | {fmt(s['median_step_ape'])} | {fmt(a['median_tps_ape'])} / {fmt(a['p90_tps_ape'])} | {fmt(a['median_step_ape'])} / {fmt(a['p90_step_ape'])} | {s['exceeded']}/{s['checked']} |"
        )
    lines += [
        "",
        "## 测点",
        "",
        "吞吐及条件上界单位为 tokens/s/GPU。步时单位为秒，峰值为含预留的模拟 GB。† 表示反事实值。",
        "",
        "| 数据来源 | EP | 完成试验 | 实测 | 预测 | 吞吐偏差 | 实测步时 | 预测步时 | 条件上界 | 峰值 GB | 准入 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in doc["rows"]:
        flag = "†" if r["feasible"] is False else ""
        lines.append(
            f"| [{r['id']}]({r['source']}) | {r['ep']} | {r['trial_count'] or '—'} | {fmt(r['observed'],',.1f')} | {fmt(r['predicted'],',.1f')}{flag} | {fmt(r['relative_error'],'+.1%')} | {r['observed_step_s']:.4f} | {fmt(r['predicted_step_s'],'.4f')}{flag} | {fmt(r['ceiling'],',.0f')} | {fmt(r['peak_gb'],'.2f')} | {r['rejection'] or '通过'} |"
        )
    lines += [
        "",
        "- MLPerf Training v6.1 的每份日志跳过第一训练块，后续闭合块的总时长除以对应总步数，再对完成试验取中位数。原始记录为墙钟边界，非逐核时间。单卡吞吐按固定 token 数反算。",
        "- 这是对公开日志的非官方再分析，未声称为 MLCommons 的官方成绩。MINT 使用论文独立公布的总吞吐和时间。",
        "- 同平台的不同规模、软件栈或提交方不能视为同一组可选策略。没有满足严格同条件的排序组，Spearman 和首选损失不评分。",
        "- 所有观测都来自完成的训练。不可行意味着模拟器误拒该公开配置或假设不一致。本组无法计算真实 OOM 漏报。",
        "- 原始日志、版本与硬件假设见试验包 README.md。",
        "",
        "## 校验",
        "",
    ]
    lines.extend(f"- {key}　`{v}`" for key, v in doc.items() if key.endswith("_sha256"))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path("reports/holdout04"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    p.add_argument("--forecast-sha256")
    a = p.parse_args()
    if a.score_only and not a.forecast_sha256:
        p.error("--score-only requires --forecast-sha256 from the prediction phase")
    if a.predict_only and a.forecast_sha256:
        p.error("Forecast hash is only checked when scoring")
    project = a.project.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    verified("protocol.md", PROTOCOL, True)
    cases = verified("inputs.json", INPUT)
    engine = fingerprint(project)
    lock = dict(
        protocol_sha256=PROTOCOL,
        inputs_sha256=INPUT,
        engine_sha256=engine,
        script_sha256=sha(Path(__file__).read_bytes()),
    )
    forecast = out / "predictions.json"
    if a.predict_only:
        if forecast.exists():
            raise FileExistsError("Use a fresh output directory for each run")
        rows = predict(cases, project)
        if engine != fingerprint(project):
            raise RuntimeError("Engine changed during prediction")
        write_json(forecast, dict(**lock, rows=rows))
        print("Forecast SHA-256", sha(forecast.read_bytes()))
        return
    data = forecast.read_bytes()
    saved = json.loads(data)
    if sha(data) != a.forecast_sha256.lower() or any(saved[k] != v for k, v in lock.items()):
        raise ValueError("Commitment mismatch")
    if [r["id"] for r in saved["rows"]] != [c["id"] for c in cases]:
        raise ValueError("Prediction coverage mismatch")
    verified("sources.json", SOURCES)
    labels = verified("sealed/observations.json", LABELS)
    if set(labels) != {c["id"] for c in cases}:
        raise ValueError("Observation coverage mismatch")
    rows = [score(c, r, labels[r["id"]]) for c, r in zip(cases, saved["rows"])]
    result = {k: summary([r for r in rows if r["series"] == k]) for k in NAMES}
    result["primary"] = summary([r for r in rows if r["series"] != "supplement"])
    doc = dict(
        **lock,
        forecast_sha256=sha(data),
        labels_sha256=LABELS,
        sources_sha256=SOURCES,
        summary=result,
        rows=rows,
    )
    write_json(out / "scores.json", doc)
    (out / "holdout.md").write_text(markdown(doc), encoding="utf8")
    print(out / "holdout.md")


if __name__ == "__main__":
    main()
