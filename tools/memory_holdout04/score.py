"""Freeze predictions first, then score the exact signed-off case list offline."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
INPUT = "5574b3da231bf5b6385c9d976d4c8f41f22455cb7d9d20620fdb1f3dcaaf102d"
OBS = "a5dc11c646184d7b6a8763253a18e425ab564fab5cfd700d1c84b802b784d07b"
PROTOCOL = "4a0f3492e347833403817ef742e67694c44d4d042376c7a6f0fdc3d1c569ec85"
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
    files = {
        p.relative_to(src).as_posix(): sha(p.read_bytes())
        for p in sorted(src.rglob("*"))
        if p.suffix in {".py", ".json", ".toml", ".csv", ".yaml", ".yml"}
    }
    if "api.py" not in files:
        raise ValueError("Expected project root containing parallel_planner/api.py")
    return sha(json.dumps(files, sort_keys=True).encode())


def predict(root, cases, v03):
    sys.path.insert(0, str(root))
    from parallel_planner import api, config

    if Path(api.__file__).resolve() != root / "parallel_planner/api.py":
        raise ValueError("Unexpected planner module")
    rows = []
    for case in cases:
        cfg = copy.deepcopy(case["config"])
        if v03:
            # Translate the recipe to the fields actually available in 0.3.
            t = cfg["training"]
            storage = t.pop("storage", {})
            t.pop("moment_bytes", None)
            if storage.get("layout") == "autocast":
                t.update(grad_bytes=4, master_bytes=0)
        if cfg["hardware"]["use_curves"] is not False:
            raise ValueError("Empirical curves must be disabled")
        p = dict(
            id=case["id"],
            series=case["series"],
            primary=case["primary"],
            novelty=case["novelty"],
            model=cfg["model"]["name"],
            gpu=cfg["hardware"]["gpu"],
            variant=case["variant"],
            predicted_oom=None,
            rejection="",
        )
        try:
            hw = config.normalize(cfg)["hardware"]
            run = api.replay(cfg, detail=False)
            p.update(
                capacity_gib=hw["hbm_gb"] * 1e9 / GIB,
                reserve_gb=hw["reserve_gb"],
                total_peak_gib=run["peak_bytes"] / GIB,
                rejection=run["rejection"],
                predicted_alloc_gib=(max(run["stage_peaks"]) - hw["reserve_gb"] * 1e9) / GIB,
            )
            w = run.get("storage_windows", {})
            p.update(
                admission_gib=run.get("admission_bytes", run["peak_bytes"]) / GIB,
                memory_risk=run.get("memory_risk"),
                binding=w.get("binding"),
                reserve_only_rejection=w.get("reserve_only_rejection"),
            )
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
        obs_gib = obs["peak_allocated_bytes"] / GIB
        row["observed_alloc_gib"] = obs_gib
        if p["predicted_oom"] is not None:
            row["peak_ape"] = abs(p["predicted_alloc_gib"] / obs_gib - 1)
    return row


def ratio(x, n):
    return x / n if n else None


def stats(rows):
    scored = [r for r in rows if r["predicted_oom"] is not None]

    def count(a, b):
        return sum(r["oom"] is a and r["predicted_oom"] is b for r in scored)

    tp, fn, tn, fp = count(True, True), count(True, False), count(False, False), count(False, True)
    errs = sorted(r["peak_ape"] for r in scored if "peak_ape" in r)
    return dict(
        total=len(rows),
        coverage=ratio(len(scored), len(rows)),
        unsupported=len(rows) - len(scored),
        tp=tp,
        tn=tn,
        fn=fn,
        fp=fp,
        missed_oom_rate=ratio(fn, fn + tp),
        false_alarm_rate=ratio(fp, fp + tn),
        alloc_runs=len(errs),
        peak_p90_ape=errs[(9 * len(errs) - 1) // 10] if errs else None,
        peak_median_ape=statistics.median(errs) if errs else None,
    )


def rate(value):
    return "—" if value is None else f"{value:.1%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def outcome(value):
    return {True: "OOM", False: "可运行", None: "无判定"}[value]


def markdown(doc):
    lines = [
        "# 独立显存与 OOM 验证",
        "",
        "v0.3 归档引擎的对照回放" if doc["v03"] else "v0.4 本轮评估",
        "",
        "每个可表达的模型与布局组合只计入主集一次。相同输入上编译器变化的对照列在补充集，两组不合并报告准确率。"
        "正例为 OOM。未支持的配置单独统计，零分母用横线表示。",
        "",
        "| 分组 | 总数 | 覆盖率 | 正确判 OOM | 正确判可运行 | 漏报 | 误报 | 无判定 | 漏报率 | 误报率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, a in doc["summary"].items():
        lines.append(
            f"| {key} | {a['total']} | {rate(a['coverage'])} | {a['tp']} | {a['tn']} | {a['fn']} | {a['fp']} | "
            f"{a['unsupported']} | {rate(a['missed_oom_rate'])} | {rate(a['false_alarm_rate'])} |"
        )
    s = doc["summary"]["primary"]
    lines += [
        "",
        f"主集有 {s['alloc_runs']} 条口径可比的峰值记录，绝对百分比误差中位数为 {rate(s['peak_median_ape'])}，最近秩 P90 为 {rate(s['peak_p90_ape'])}。"
        "分配峰值已扣除人工预留，容量判定保留预留。不同来源与同一设备的行并非独立抽样。",
        "",
        "| 样本 | 平台 | 分组 | 含预留 GiB | 预测 | 观测 | 去预留 GiB | 实测分配 GiB | 绝对百分比误差 |",
        "|---|---|---|---:|---|---|---:|---:|---:|",
    ]
    for r in doc["rows"]:
        group = "主集" if r["primary"] else "补充"
        lines.append(
            f"| {r['id']} | {r['gpu']} | {group} | {num(r.get('total_peak_gib'))} | "
            f"{outcome(r['predicted_oom'])} | {outcome(r['oom'])} | {num(r.get('predicted_alloc_gib'))} | "
            f"{num(r.get('observed_alloc_gib'))} | {rate(r.get('peak_ape'))} |"
        )
    lines += [
        "",
        "## 解释范围",
        "",
        "- new_device 是此前未验证的硬件型号，seen_device 是复用平台。GPT-2 124M、Qwen2.5 Instruct 和 OLMoE 为新模型实例，家族可能与历史集相关。",
        "- RTX 5090 的 DP 扩展记录没有显存峰值，只验容量。备用编译对照与主组不混算。",
        "- 数字按训练分配峰值统一换算成 GiB，失败前局部读数不作峰值。样本不独立，零漏报也不能保证总体漏报率低于 5%。",
        "- 来源、字段与局限见 [证据说明](../../tools/memory_holdout04/sealed/sources.md)。",
        "",
    ]
    for r in doc["rows"]:
        if r["predicted_oom"] is None:
            lines.append(f"- {r['id']} 无法判定，原因是 {r['rejection']}。")
    lines += [
        "",
        f"预测 SHA-256 为 `{doc['forecast_sha256']}`。",
        "",
        f"引擎 SHA-256 为 `{doc['engine_sha256']}`。",
        "",
    ]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=Path.cwd())
    cli.add_argument("--out", type=Path, default=Path("reports/memory_holdout04"))
    cli.add_argument(
        "--v03", action="store_true", help="Use an extracted 0.3.0 checkout as a legacy control"
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    cli.add_argument("--expected-forecast", help="Externally recorded SHA-256 for --score-only")
    args = cli.parse_args()
    if args.expected_forecast and not args.score_only:
        cli.error("--expected-forecast requires --score-only")
    root = args.project.resolve()
    if args.v03 and '__version__ = "0.3.0"' not in (root / "parallel_planner" / "__init__.py").read_text(
        encoding="utf8"
    ):
        cli.error("--v03 requires a v0.3.0 checkout")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    f = out / "predictions.json"
    receipt = out / "predictions.sha256"
    check(HERE / "protocol.md", PROTOCOL)
    cases = json.loads(check(HERE / "inputs.json", INPUT))
    keys = [r["id"] for r in cases]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate case id")
    identity = dict(
        v03=args.v03,
        engine_sha256=fingerprint(root),
        inputs_sha256=INPUT,
        protocol_sha256=PROTOCOL,
        scorer_sha256=sha(Path(__file__).read_bytes()),
    )
    if not args.score_only:
        if f.exists() or receipt.exists():
            raise FileExistsError("Preserve the old forecast and use a new output directory")
        rows = predict(root, cases, args.v03)
        if fingerprint(root) != identity["engine_sha256"]:
            raise RuntimeError("The engine changed while predicting")
        save(f, dict(**identity, rows=rows), "xb")
        digest = sha(f.read_bytes())
        receipt.write_text(digest + "\n", encoding="ascii")
        print("Forecast SHA-256", digest, flush=True)
    if args.predict_only:
        return
    digest = receipt.read_text(encoding="ascii").strip()
    if args.expected_forecast and digest != args.expected_forecast.lower():
        raise ValueError("External forecast hash mismatched")
    doc = json.loads(check(f, digest))
    if any(doc.get(k) != v for k, v in identity.items()) or [r["id"] for r in doc["rows"]] != keys:
        raise ValueError("Engine, inputs, scorer or coverage changed")
    obs = json.loads(check(HERE / "sealed/observations.json", OBS))
    if set(obs) != set(keys):
        raise ValueError("Missing or extra observations")
    rows = [merge(r, obs[r["id"]]) for r in doc["rows"]]
    primary = [r for r in rows if r["primary"]]
    summaries = {"primary": stats(primary)}
    for field in ("novelty", "series", "gpu"):
        for key in sorted({r[field] for r in primary}):
            summaries[f"{field} / {key}"] = stats([r for r in primary if r[field] == key])
    summaries["supplement"] = stats([r for r in rows if not r["primary"]])
    doc.update(forecast_sha256=digest, labels_sha256=OBS, rows=rows, summary=summaries)
    save(out / "scores.json", doc)
    (out / "memory_holdout.md").write_text(markdown(doc), encoding="utf-8")
    print(out / "memory_holdout.md")


if __name__ == "__main__":
    main()
