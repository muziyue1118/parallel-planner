"""Independent external capacity checks. Write predictions before reading any observation."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
INPUT = "038463928007929e41b0eee7331f278941b642545b53beef748d4afb9ab0f604"
LABELS = "1d4b8c1ee6486679351f68520e19bc8ca2460224b5e2c106ab0c31e5721aac45"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(root):
    paths = root / "parallel_planner"
    files = {p.relative_to(paths).as_posix():sha(p.read_bytes())
             for p in sorted(paths.rglob("*")) if p.suffix in (".py", ".json", ".toml")}
    if "api.py" not in files:
        raise ValueError("Unsupported project directory")
    return sha(json.dumps(files, sort_keys=True).encode())


def read(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Input changed: {path}")
    return json.loads(data)


def write(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def predict(root, cases):
    sys.path.insert(0, str(root))
    from parallel_planner import api, config
    if Path(api.__file__).resolve() != root / "parallel_planner/api.py":
        raise RuntimeError("Expected local project code")
    rows = []
    for case in cases:
        raw = case["config"]
        assert raw["hardware"]["use_curves"] is False
        p = dict(id=case["id"], series=case["series"], predicted_oom=None, rejection="",
                 model=raw["model"]["name"], gpus=raw["hardware"]["gpus"], gpu=raw["hardware"]["gpu"])
        try:
            reserve = config.normalize(raw)["hardware"]["reserve_gb"]
            result = api.replay(raw, detail=False)
            # Never deduct headroom to decide feasibility. Only deduct for allocation comparisons.
            p.update(predicted_oom=not result["feasible"], rejection=result["rejection"],
                     stage_alloc_gib=[(v - reserve * 1e9) / 2**30 for v in result["stage_peaks"]],
                     reserve_gb=reserve, total_peak_gib=result["peak_bytes"] / 2**30,
                     capacity_gib=raw["hardware"]["hbm_gb"] * 1e9 / 2**30)
        except ValueError as exc:
            p["rejection"] = str(exc)
        rows.append(p)
    return rows


def join(p, label):
    row = {**p, **label}
    if "per_stage_max_mib" in label and "stage_alloc_gib" in p:
        est = p["stage_alloc_gib"]
        obs = [v / 1024 for v in label["per_stage_max_mib"]]
        if len(est) != len(obs):
            raise ValueError("Mismatched pipeline stage count")
        row.update(observed_alloc_gib=obs, stage_ape=[abs(a/b-1) for a,b in zip(est,obs)],
                   peak_ape=abs(max(est)/max(obs)-1))
    return row


def divide(a, b):
    return a/b if b else None


def median(xs):
    return statistics.median(xs) if xs else None


def stats(rows):
    total = len(rows)
    scored = [r for r in rows if r["predicted_oom"] is not None]
    tp = sum(r["oom"] and r["predicted_oom"] for r in scored)
    tn = sum(not r["oom"] and not r["predicted_oom"] for r in scored)
    fn = sum(r["oom"] and not r["predicted_oom"] for r in scored)
    fp = sum(not r["oom"] and r["predicted_oom"] for r in scored)
    return dict(total=total, unsupported=total-len(scored), tp=tp, tn=tn, fp=fp, fn=fn,
                missed_oom_rate=divide(fn, fn+tp), false_alarm_rate=divide(fp, fp+tn),
                alloc_runs=sum("peak_ape" in r for r in scored),
                peak_median_ape=median([r["peak_ape"] for r in scored if "peak_ape" in r]),
                stage_median_ape=median([a for r in scored for a in r.get("stage_ape", [])]))


def rate(value):
    return "—" if value is None else f"{value:.1%}"


def markdown(doc):
    s = doc["summary"]["all"]
    lines = ["# 外部显存验证", "",
             "两个 BLOOM 多语种预训练快照提供分段峰值，另外两组文献提供实际运行结果。"
             "评分前封存模拟值。没有对未披露的连续显存标签赋值。正例表示 OOM。", "",
             "| 来源 | 总数 | 正确判超限 | 正确判可行 | 漏报 | 误报 | 无预测 | 漏报率 | 误报率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, a in doc["summary"].items():
        lines.append(f"| {key} | {a['total']} | {a['tp']} | {a['tn']} | {a['fn']} | {a['fp']} | "
                     f"{a['unsupported']} | {rate(a['missed_oom_rate'])} | {rate(a['false_alarm_rate'])} |")
    lines += ["", "论文专门展示 OOM 的子集会影响类别比例。上述分母只包含可评分任务，"
              "这些小样本的漏报率和误报率不能代表实际集群的总体概率。", "",
              "| 任务 | GPU | 观测 | 判定 | 容量 GiB | 模拟峰值含预留 GiB |",
              "|---|---|---|---|---:|---:|"]
    for r in doc["rows"]:
        verdict = {True:"OOM", False:"可行", None:"未支持"}[r["predicted_oom"]]
        actual = "OOM" if r["oom"] else "已运行"
        cap = f"{r['capacity_gib']:.2f}" if "capacity_gib" in r else "—"
        peak = f"{r['total_peak_gib']:.2f}" if "total_peak_gib" in r else "—"
        lines.append(f"| {r['id']} | {r['gpus']}×{r['gpu']} | {actual} | {verdict} | {cap} | {peak} |")
    lines += ["", "## BLOOM 已分配峰值", "",
              f"快照最大值的绝对相对误差中位数为 {rate(s['peak_median_ape'])}，"
              f"逐段绝对相对误差中位数为 {rate(s['stage_median_ape'])}。"
              "按段取一个数据副本中四个有日志的 TP rank 的 max allocated 最大值。"
              "仅在这里扣除模型人为预留。每个快照的 12 个阶段共享同一次训练，不能视作独立重复。", "",
              "| 任务 | PP 段（从 0 起） | 实测 GiB | 模拟 GiB | 绝对相对误差 |",
              "|---|---:|---:|---:|---:|"]
    for r in doc["rows"]:
        if "peak_ape" not in r:
            continue
        obs = r["observed_alloc_gib"]
        est = r["stage_alloc_gib"]
        for i, (a,b,e) in enumerate(zip(obs, est, r["stage_ape"])):
            lines.append(f"| {r['id']} | {i} | {a:.2f} | {b:.2f} | {e:.1%} |")
        lines.append(f"| {r['id']} | **最大值** | {max(obs):.2f} | {max(est):.2f} | {r['peak_ape']:.1%} |")
    lines += ["", "## 来源和边界", "",
              "- [BigScience 训练日志](https://huggingface.co/bigscience/tr11-176B-logs/blob/67ef5a3a19e97dd114efe55be55ffaca37683638/logs/main/main_log.txt) 的第 1 与 21,681 步。两次都是进程启动后的首批记录，"
              "包括启动期分配。与吞吐外部集中的 BLOOM 共享同一训练任务，但这些显存值没有用于标定。",
              "- [DeepSpeed 官方教程](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/zero.md) 的 GPT-2 三组配置。按正文选取 8 卡和 32 卡，使用 FP16、S1024 和填充词表 50304。"
              "原文对设备截图的描述有歧义，序长和词表为假设。",
              "- [LLMem 图 7 与 §7.1–7.2](https://www.ijcai.org/proceedings/2024/0699.pdf#page=6) 报告单卡、批次 1、S512 和梯度检查点的 OOM。"
              "只取可定位配置的四个模型。作者图中的预测柱不作为实测显存。采用 FP16 AdamW 假设，OPT 的非门控 FFN 由相同矩阵形状的 GELU 近似。", "",
              f"预测文件 SHA-256 为 {doc['forecast_sha256']}，代码 SHA-256 为 {doc['engine_sha256']}。", ""]
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=Path.cwd())
    cli.add_argument("--out", type=Path, default=Path("reports/memory_holdout"))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--predict-only", action="store_true")
    group.add_argument("--score-only", action="store_true")
    args = cli.parse_args()
    root = args.project.resolve()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    forecast = out / "predictions.json"
    cases = read(HERE/"inputs.json", INPUT)
    engine = fingerprint(root)
    if not args.score_only:
        rows = predict(root, cases)
        if engine != fingerprint(root):
            raise RuntimeError("Source changed while predicting")
        write(forecast, dict(inputs_sha256=INPUT, engine_sha256=engine, rows=rows))
        print("Forecast SHA-256", sha(forecast.read_bytes()), flush=True)
    if args.predict_only:
        return
    saved = forecast.read_bytes()
    doc = json.loads(saved)
    if doc["engine_sha256"] != engine or doc["inputs_sha256"] != INPUT:
        raise ValueError("Model or configuration changed")
    if [r["id"] for r in doc["rows"]] != [r["id"] for r in cases]:
        raise ValueError("Coverage mismatch")
    labels = read(HERE/"sealed/observations.json", LABELS)
    rows = [join(r, labels[r["id"]]) for r in doc["rows"]]
    summary = {key:stats([r for r in rows if r["series"] == key]) for key in ("bloom", "deepspeed", "llmem")}
    summary["all"] = stats(rows)
    doc.update(forecast_sha256=sha(saved), labels_sha256=LABELS, rows=rows, summary=summary)
    write(out / "scores.json", doc)
    (out / "memory_holdout.md").write_text(markdown(doc), encoding="utf-8")
    print(out / "memory_holdout.md")


if __name__ == "__main__":
    main()
