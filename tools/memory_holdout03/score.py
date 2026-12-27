"""Freeze predictions first, then score the exact signed-off case list offline."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
INPUT = "aa89822b476cb5e7f9267f07d37873583754067419340476d95f9cc505d0909d"
OBS = "e8048eb10d0473fc92f2e44bdd6f2f5d2858b1c4042a8733ea2c0f07986ec2f0"
PROTOCOL = "eeee969e4eccdcf040babe319d746a2d17156c8fd629e32134bed9028b0d17f9"
GIB = 2**30


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(p, expected):
    data = p.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Unexpected content in {p}")
    return data


def save(p, obj, mode="wb"):
    with p.open(mode) as f:
        f.write((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def fingerprint(root):
    src = root / "parallel_planner"
    files = {p.relative_to(src).as_posix(): sha(p.read_bytes()) for p in sorted(src.rglob("*"))
             if p.suffix in {".py", ".json", ".toml", ".csv", ".yaml", ".yml"}}
    if "api.py" not in files:
        raise ValueError("Expected project root containing parallel_planner/api.py")
    return sha(json.dumps(files, sort_keys=True).encode())


def predict(root, cases):
    sys.path.insert(0, str(root))
    from parallel_planner import api, config
    if Path(api.__file__).resolve() != root / "parallel_planner/api.py":
        raise ValueError("Unexpected planner module")
    rows = []
    for case in cases:
        cfg = case["config"]
        if cfg["hardware"]["use_curves"] is not False:
            raise ValueError("Empirical curves must be disabled")
        p = dict(id=case["id"], series=case["series"], primary=case["primary"],
                 model=cfg["model"]["name"], gpu=cfg["hardware"]["gpu"], variant=case["variant"],
                 predicted_oom=None, rejection="")
        try:
            hw = config.normalize(cfg)["hardware"]
            run = api.replay(cfg, detail=False)
            p.update(capacity_gib=hw["hbm_gb"]*1e9/GIB, reserve_gb=hw["reserve_gb"],
                     total_peak_gib=run["peak_bytes"]/GIB, rejection=run["rejection"],
                     predicted_alloc_gib=(max(run["stage_peaks"])-hw["reserve_gb"]*1e9)/GIB)
            if run["feasible"]:
                p["predicted_oom"] = False
            elif run["rejection"] == "HBM capacity":
                p["predicted_oom"] = True
        except ValueError as exc:
            p["rejection"] = str(exc)
        rows.append(p)
    return rows


def merge(p, obs):
    if type(obs["oom"]) is not bool:
        raise ValueError("Missing explicit capacity label")
    row = {**p, **obs}
    if "peak_allocated_bytes" in obs:
        obs_gib = obs["peak_allocated_bytes"]/GIB
        row["observed_alloc_gib"] = obs_gib
        if p["predicted_oom"] is not None:
            row["peak_ape"] = abs(p["predicted_alloc_gib"]/obs_gib - 1)
    return row


def ratio(x, n):
    return x/n if n else None


def stats(rows):
    scored = [r for r in rows if r["predicted_oom"] is not None]
    def count(a, b):
        return sum(r["oom"] is a and r["predicted_oom"] is b for r in scored)
    tp, fn, tn, fp = count(True, True), count(True, False), count(False, False), count(False, True)
    errs = [r["peak_ape"] for r in scored if "peak_ape" in r]
    return dict(total=len(rows), unsupported=len(rows)-len(scored), tp=tp, tn=tn, fn=fn, fp=fp,
                missed_oom_rate=ratio(fn, fn+tp), false_alarm_rate=ratio(fp, fp+tn),
                alloc_runs=len(errs), peak_median_ape=statistics.median(errs) if errs else None)


def rate(value):
    return "—" if value is None else f"{value:.1%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def outcome(value):
    return {True:"OOM", False:"可运行", None:"无判定"}[value]


def markdown(doc):
    lines = ["# 新平台外部显存验证", "",
             "每个可表达的模型与布局组合只计入主集一次。编译器或启动环境变化的对照列在补充集，两组不合并报告准确率。"
             "正例为 OOM。未支持的配置单独统计，零分母用横线表示。", "",
             "| 分组 | 总数 | 正确判 OOM | 正确判可运行 | 漏报 | 误报 | 无判定 | 漏报率 | 误报率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, a in doc["summary"].items():
        lines.append(f"| {key} | {a['total']} | {a['tp']} | {a['tn']} | {a['fn']} | {a['fp']} | "
                     f"{a['unsupported']} | {rate(a['missed_oom_rate'])} | {rate(a['false_alarm_rate'])} |")
    s = doc["summary"]["primary"]
    lines += ["", f"主集有 {s['alloc_runs']} 条口径可比的峰值记录，绝对百分比误差中位数为 {rate(s['peak_median_ape'])}。"
              "分配峰值已扣除人工预留，容量判定保留预留。不同来源与同一设备的行并非独立抽样。", "",
              "| 样本 | 平台 | 分组 | 含预留 GiB | 预测 | 观测 | 去预留 GiB | 实测分配 GiB | 绝对百分比误差 |",
              "|---|---|---|---:|---|---|---:|---:|---:|"]
    for r in doc["rows"]:
        group = "主集" if r["primary"] else "补充"
        lines.append(f"| {r['id']} | {r['gpu']} | {group} | {num(r.get('total_peak_gib'))} | "
                     f"{outcome(r['predicted_oom'])} | {outcome(r['oom'])} | {num(r.get('predicted_alloc_gib'))} | "
                     f"{num(r.get('observed_alloc_gib'))} | {rate(r.get('peak_ape'))} |")
    lines += ["", "## 解释范围", "",
              "- A800 只给 GPU 用量，AMD 给 MaxText 设备峰值。两者保留原始数字，不纳入 PyTorch 分配峰值误差。",
              "- A30 峰值按项目作者给出的训练步探针记录，T4 取主进程汇总。个别秩的中途快照不能当作全程峰值。",
              "- T4 的编译选项和 B300 的环境变量不进入估算器。相同输入无法区分编译与环境导致的显存变化。这些样本反映运行时敏感性。",
              "- 采用通用实现近似各框架。样本来自公开实测和问题报告，设备型号和模型未做随机抽样。来源与限制见本试验包的 sealed/sources.md。", ""]
    for r in doc["rows"]:
        if r["predicted_oom"] is None:
            lines.append(f"- {r['id']} 无法判定，原因是 {r['rejection']}。")
    lines += ["", f"预测 SHA-256 为 `{doc['forecast_sha256']}`。", "",
              f"引擎 SHA-256 为 `{doc['engine_sha256']}`。", ""]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=Path.cwd())
    cli.add_argument("--out", type=Path, default=Path("reports/memory_holdout03"))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    cli.add_argument("--expected-forecast", help="Externally recorded SHA-256 for --score-only")
    args = cli.parse_args()
    if args.expected_forecast and not args.score_only:
        cli.error("--expected-forecast requires --score-only")
    root = args.project.resolve()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    f = out / "predictions.json"
    receipt = out / "predictions.sha256"
    check(HERE/"protocol.md", PROTOCOL)
    cases = json.loads(check(HERE/"inputs.json", INPUT))
    keys = [r["id"] for r in cases]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate case id")
    identity = dict(engine_sha256=fingerprint(root), inputs_sha256=INPUT,
                    protocol_sha256=PROTOCOL, scorer_sha256=sha(Path(__file__).read_bytes()))
    if not args.score_only:
        if f.exists() or receipt.exists():
            raise FileExistsError("Preserve the old forecast and use a new output directory")
        rows = predict(root, cases)
        if fingerprint(root) != identity["engine_sha256"]:
            raise RuntimeError("The engine changed while predicting")
        save(f, dict(**identity, rows=rows), "xb")
        digest = sha(f.read_bytes())
        receipt.write_text(digest+"\n", encoding="ascii")
        print("Forecast SHA-256", digest, flush=True)
    if args.predict_only:
        return
    digest = receipt.read_text(encoding="ascii").strip()
    if args.expected_forecast and digest != args.expected_forecast.lower():
        raise ValueError("External forecast hash mismatched")
    doc = json.loads(check(f, digest))
    if any(doc.get(k) != v for k,v in identity.items()) or [r["id"] for r in doc["rows"]] != keys:
        raise ValueError("Engine, inputs, scorer or coverage changed")
    obs = json.loads(check(HERE/"sealed/observations.json", OBS))
    if set(obs) != set(keys):
        raise ValueError("Missing or extra observations")
    rows = [merge(r, obs[r["id"]]) for r in doc["rows"]]
    primary = [r for r in rows if r["primary"]]
    summaries = {"primary":stats(primary)}
    for field in ("series", "gpu"):
        for key in sorted({r[field] for r in primary}):
            summaries[f"{field} / {key}"] = stats([r for r in primary if r[field] == key])
    summaries["supplement"] = stats([r for r in rows if not r["primary"]])
    doc.update(forecast_sha256=digest, labels_sha256=OBS, rows=rows, summary=summaries)
    save(out / "scores.json", doc)
    (out / "memory_holdout.md").write_text(markdown(doc), encoding="utf-8")
    print(out / "memory_holdout.md")


if __name__ == "__main__":
    main()
