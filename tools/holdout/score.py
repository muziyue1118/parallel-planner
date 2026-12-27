"""Predict first, persist the forecast, then reveal the external hardware measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
INPUT = "0cf3be243b12c61052402836dc23de7a280bb679c9fb75fd305ddc755ef24aa2"
LABELS = "eb6154d99b64facf91650d6a99639efe38369e4504e16f406caa0e0c8af68cff"
SERIES = {
    "bridge": ("NVIDIA MoE", "token/s/GPU", "https://docs.nvidia.com/nemo/megatron-bridge/0.5.0/performance-summary-archive.html"),
    "selene": ("Selene GPT", "TFLOP/s/GPU", "https://arxiv.org/pdf/2104.04473#page=8"),
    "bloom": ("BLOOM", "s/step", "https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/README.md#important-checkpoints"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Frozen data mismatch: {path}")
    return json.loads(data)


def dump(file, obj):
    file.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def fingerprint(project):
    package = project / "parallel_planner"
    files = {str(p.relative_to(package).as_posix()): sha(p.read_bytes())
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
    for case in cases:
        cfg = case["config"]
        hardware = cfg["hardware"]
        assert hardware["use_curves"] is False
        count = hardware["gpus"]
        estimate = dict(id=case["id"], series=case["series"], gpu=hardware["gpu"], gpus=count,
                        ceiling=None, feasible=None, peak_gb=None, predicted=None, rejection="")
        try:
            result = api.replay(cfg, detail=False)
            estimate.update(feasible=bool(result["feasible"]), peak_gb=result["peak_gb"],
                            ceiling=result["bound"]["ceiling"] / count,
                            predicted=result["tps_gpu"] if result["feasible"] else None,
                            rejection=result["rejection"], strategy=result["strategy"])
        except ValueError as exc:
            estimate["rejection"] = str(exc)
        rows.append(estimate)
    return rows


def score(case, pred, label):
    cfg = case["config"]
    t, m = cfg["training"], cfg["model"]
    per_gpu_step = t["global_batch"] * t["seq"] / pred["gpus"]
    series = pred["series"]
    # Map published units to tokens/s/GPU using only the benchmark's own definition.
    if series == "selene":
        h, l = m["hidden"], m["layers"]
        # Narayanan et al., Eq. 3. Includes full forward recomputation and dense QK^T.
        flops_per_token = 96 * l * h**2 + 16 * t["seq"] * l * h + 6 * m["vocab"] * h
        obs = label * 1e12 / flops_per_token
        convert = lambda x: x * flops_per_token / 1e12
    elif series == "bloom":
        obs = per_gpu_step / label
        convert = lambda x: per_gpu_step / x
    else:
        obs = label
        convert = lambda x: x
    speed = pred["predicted"]
    return dict(**pred, raw_observed=label, raw_unit=SERIES[series][1],
                raw_predicted=convert(speed) if speed is not None else None,
                observed=obs, observed_step_s=per_gpu_step / obs,
                predicted_step_s=per_gpu_step / speed if speed is not None else None,
                over_ceiling=obs > pred["ceiling"] * (1 + 1e-10) if pred["ceiling"] else None,
                observed_fraction=obs / pred["ceiling"] if pred["ceiling"] else None,
                relative_error=speed / obs - 1 if speed is not None else None,
                throughput_ape=abs(speed / obs - 1) if speed is not None else None,
                step_ape=abs(obs / speed - 1) if speed is not None else None)


def summary(rows):
    errors = sorted(r["throughput_ape"] for r in rows if r["feasible"])
    n = len(errors)
    return dict(n=len(rows), paired=n, rejected=sum(r["feasible"] is None for r in rows),
                infeasible=sum(r["feasible"] is False for r in rows),
                median_tps_ape=statistics.median(errors) if n else None,
                p90_tps_ape=errors[math.ceil(.9*n)-1] if n else None,
                median_step_ape=statistics.median(r["step_ape"] for r in rows if r["feasible"]) if n else None,
                checked=sum(r["over_ceiling"] is not None for r in rows),
                exceeded=sum(r["over_ceiling"] is True for r in rows))


def fmt(x, spec=".1%"):
    return format(x, spec) if x is not None else "—"


def markdown(doc):
    lines = ["# 未参与校准的模型与平台", "",
             "预注册后固定策略，关闭实测内核曲线。全部预测先写盘，随后读取标签。"
             "每个负载只测一个公开配置，不能据此评估并行策略搜索的最优性。", "",
             "| 来源 | 可比/总数 | 预测超限 | 未支持 | 吞吐误差中位数 | P90 | 步时误差中位数 | 实测超界/检查 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, s in doc["summary"].items():
        name = "全部" if key == "all" else f"[{SERIES[key][0]}]({SERIES[key][2]})"
        lines.append(f"| {name} | {s['paired']}/{s['n']} | {s['infeasible']} | {s['rejected']} | "
                     f"{fmt(s['median_tps_ape'])} | {fmt(s['p90_tps_ape'])} | {fmt(s['median_step_ape'])} | "
                     f"{s['exceeded']}/{s['checked']} |")
    lines += ["", "误差汇总取绝对相对误差。下表有符号偏差按单卡 token/s 计算。条件上限也用单卡 token/s，"
              "不与原单位的 TFLOP/s 或步时直接比较。模拟峰值包括预留显存。", "",
              "| 条件 | GPU | 原单位 | 公开值 | 模拟值 | 实测折算 | 模拟折算 | 偏差 | 条件上限 | 超界 | 峰值 GB |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in doc["rows"]:
        over = {True:"是", False:"否", None:"—"}[r["over_ceiling"]]
        lines.append(f"| {r['id']} | {r['gpus']}×{r['gpu']} | {r['raw_unit']} | "
                     f"{r['raw_observed']:,.2f} | {fmt(r['raw_predicted'], ',.2f')} | "
                     f"{r['observed']:,.1f} | {fmt(r['predicted'], ',.1f')} | {fmt(r['relative_error'], '+.1%')} | "
                     f"{fmt(r['ceiling'], ',.1f')} | {over} | {fmt(r['peak_gb'], '.1f')} |")
    lines += ["", "## 解释与局限", "",
              "- NVIDIA 26.04.01 是实机训练步基准。输入可能为模拟数据，均衡路由假设不代表真实 MoE 长尾。",
              "- Selene GPT 按论文式 (3) 含重算的工作量换算。微批次和虚拟分块为假设。",
              "- BLOOM 使用真实多语种预训练的第 85,376 次迭代记录。单次日志不能代表全程均值。",
              "- 这些记录来自同一厂商的多代平台。重复架构和软件栈相互相关，不能把样本数当作独立重复次数。"]
    for r in doc["rows"]:
        if not r["feasible"]:
            lines.append(f"- {r['id']} 未纳入误差分位统计。原因是 {r['rejection']}。")
    lines += ["", "## 复核指纹", "", f"- 输入 SHA-256 为 {INPUT}", f"- 标签 SHA-256 为 {LABELS}",
              f"- 预测代码 SHA-256 为 {doc['engine_sha256']}", f"- 预测文件 SHA-256 为 {doc['forecast_sha256']}", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path("reports/holdout"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    project = args.project.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = verified(BASE / "inputs.json", INPUT)
    forecast = out / "predictions.json"
    engine = fingerprint(project)
    if not args.score_only:
        rows = predict(cases, project)
        if engine != fingerprint(project):
            raise RuntimeError("Engine changed while predicting")
        dump(forecast, dict(inputs_sha256=INPUT, engine_sha256=engine, rows=rows))
        print(f"Forecast SHA-256 {sha(forecast.read_bytes())}", flush=True)
    if args.predict_only:
        return
    saved = forecast.read_bytes()
    doc = json.loads(saved)
    if doc["engine_sha256"] != engine or doc["inputs_sha256"] != INPUT:
        raise ValueError("Engine or input digest changed")
    if [r["id"] for r in doc["rows"]] != [c["id"] for c in cases]:
        raise ValueError("Case order or coverage changed")
    # First access to labels happens only after the complete forecast is persisted.
    labels = verified(BASE / "sealed/observations.json", LABELS)
    scored = [score(case, row, labels[case["id"]]) for case, row in zip(cases, doc["rows"])]
    summary_by_source = {k:summary([r for r in scored if r["series"] == k]) for k in SERIES}
    summary_by_source["all"] = summary(scored)
    doc.update(forecast_sha256=sha(saved), labels_sha256=LABELS, rows=scored, summary=summary_by_source)
    dump(out / "scores.json", doc)
    (out / "holdout.md").write_text(markdown(doc), encoding="utf-8")
    print(out / "holdout.md")


if __name__ == "__main__":
    main()
