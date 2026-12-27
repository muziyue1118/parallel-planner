"""Recheck 31 explicitly disclosed historical jobs. No general dataset discovery."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import statistics
import sys
from urllib.error import HTTPError
from urllib.request import urlopen

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from parallel_planner.nano_memory import nano_lengths, nano_memory

REV = "d58841ceda472c103c127a49a83526ec111f55d4"
SOURCE = f"https://huggingface.co/datasets/nanotron/ultrascale-playbook-data/resolve/{REV}/"
DIGEST = "2b20c1ecbab9de9af9627c3ebb727f72bad447ceca1b5503e00abd74ac5e7958"
OK = "14097158 14098532 14098541 14098552 14098564 14098565 14098624 14098990 14102868 14102878 14113218 14113500 14280956".split()
OOM = "14113494 14113351 14113361 14113511 14311348 14113365 14280989 14113510 14113515 14311336 14311334 14113220 14113238 14280946 14280960 14280978 14311340 14278914".split()
DEFAULT = BASE / "reports/peaks"
FFN = {2048: 8192, 3072: 8192, 4096: 14336, 8192: 28672, 16384: 53248}
MIB = 2**20


def require(flag, message):
    if not flag:
        raise ValueError(message)


def read_data(path, url, fetch):
    if path.is_file():
        return path.read_bytes()
    if not fetch:
        if path.name == "14113511.out":
            return None
        raise FileNotFoundError(f"{path} missing. Supply the historical cache or use --fetch")
    try:
        with urlopen(url, timeout=120) as response:
            raw = response.read()
    except HTTPError as exc:
        if exc.code == 404 and path.name == "14113511.out":
            return None
        raise
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    return raw


def shape(row):
    def get(k):
        return int(float(row[k]))

    h, a = get("hidden_size"), get("num_heads")
    return dict(
        hidden_size=h,
        num_hidden_layers=get("num_layers"),
        num_attention_heads=a,
        num_key_value_heads=8 if row["name"].endswith("_gqa8") else a,
        intermediate_size=FFN[h],
        vocab_size=get("vocab_size"),
        sequence_length=get("seq_len"),
        dp=get("dp"),
        pp=get("pp"),
        tp=get("tp"),
        zero_stage=get("zero_stage"),
        batch_accumulation_per_replica=get("batch_accum"),
        micro_batch_size=get("mbs"),
        tie_word_embeddings=h <= 3072,
    )


def evaluate(x):
    c = dict(
        model=dict(
            hidden=x["hidden_size"],
            heads=x["num_attention_heads"],
            kv_heads=x["num_key_value_heads"],
            ffn=x["intermediate_size"],
            layers=[{}] * x["num_hidden_layers"],
            vocab=x["vocab_size"],
            tied=x["tie_word_embeddings"],
        ),
        training=dict(seq=x["sequence_length"], precision="bf16"),
        hardware=dict(gpu="H100", reserve_gb=3),
    )
    s = dict(
        pp=x["pp"],
        dp=x["dp"],
        tp=x["tp"],
        zero=x["zero_stage"],
        mbs=x["micro_batch_size"],
        microbatches=x["batch_accumulation_per_replica"],
    )
    s["lengths"] = nano_lengths(c, s)
    y = nano_memory(c, s)
    # Compare the log window that excludes the optimizer with matching phases.
    phases = y["stages"][0]["phases"]
    training_peak = max(a for k, a in phases.items() if k != "optimizer")
    return dict(
        lengths=s["lengths"],
        pp0_fwd_bwd_mib=training_peak / MIB,
        rank0_csv_gib=y["reported_alloc_bytes"] / 2**30,
        job_peak_gb=y["peak_bytes"] / 1e9,
        job_conservative_gb=y["conservative_bytes"] / 1e9,
    )


def extract_oom(text):
    start = text.find("OutOfMemoryError:")
    if start == -1:
        match = re.search(r"NCCL WARN Failed to CUDA calloc (\d+) bytes", text)
        require(match, "no CUDA or NCCL allocation failure")
        return dict(
            site="NCCL", line=text.count("\n", 0, match.start()) + 1, request_mib=int(match[1]) / MIB
        )
    line = text[start:].splitlines()[0]

    def mib(pattern):
        hit = re.search(pattern, line)
        if not hit:
            return None
        return float(hit[1]) * {"MiB": 1.0, "GiB": 1024.0, "KiB": 1 / 1024.0}[hit[2]]

    indicator = {
        "sharded_logits - logits_max": "loss center",
        "lambda x: x.float()": "loss cast",
        "F.linear(tensor, weight, bias)": "row projection",
        "sharded_tensor = torch.empty(": "row shard",
        "self.act(gate_states) * up_states": "SwiGLU",
        "_C._nn.silu": "SiLU",
        "key_value_states = torch.cat": "KV concat",
        "Variable._execution_engine.run_backward": "backward",
    }
    # Multiple ranks can interleave stack traces. The closest identifiable
    # call is only a location hint. Never impute missing numbers from another rank.
    context = text[max(0, start - 1000) : start]
    index, site = max((context.rfind(marker), label) for marker, label in indicator.items())
    amount = r"([0-9.]+) ([GMK]iB)"
    return dict(
        site=site if index >= 0 else "unknown",
        line=text.count("\n", 0, start) + 1,
        request_mib=mib("Tried to allocate " + amount),
        allocated_mib=mib("memory " + amount + " is allocated"),
        unallocated_reserved_mib=mib(amount + " is reserved by PyTorch but unallocated"),
        free_mib=mib(amount + " is free"),
        capacity_mib=mib(r"cap\w+ of " + amount),
    )


def log_evidence(row, args):
    job = row["job_id"]
    relative = row["log_file"]
    require(re.fullmatch(r"logs/" + job + r"-bench_[a-zA-Z0-9_.-]+\.out", relative), job)
    source = SOURCE + relative
    raw = read_data(args.cache / (job + ".out"), source, args.fetch)
    x = shape(row)
    result = dict(
        id=job,
        url=source,
        csv_status=row["status"],
        shape=x,
        csv_alloc_gib=None if job in OOM else float(row["Mem Alloc (GB)"]),
    )
    if raw is None:
        return dict(result, linked=False, evidence="missing_at_pinned_revision")
    text = raw.decode("utf-8", errors="replace")
    require(re.search(r"--rdzv_id=" + job + r"\b", text), f"{job} job ID mismatch")
    for key, value in x.items():
        match = re.search(r"\b" + key + r"=(\d+|True|False)\b", text)
        require(match and match[1] == str(value), f"{job} mismatched {key}, expected {value}")
    name = re.search(r"\brun='([^']+)'", text)[1]
    require(name.partition("_")[2] == row["name"].partition("_")[2], f"{job} run mismatch")
    result.update(
        linked=True,
        log_sha256=sha256(raw).hexdigest(),
        checks=["rendezvous_id", "run_suffix", "all_shape_fields"],
        name_prefix_match=name == row["name"],
    )
    if job in OOM:
        result.update(evidence="allocation_failure", failure=extract_oom(text))
    else:
        require(re.search(r"\|\s*" + job + r"\s*\|", text), f"{job} missing benchmark table")
        records = list(
            re.finditer(
                r"DP=0\|PP=0\|TP=0\|[^\n]+Memory usage: [\d.]+MiB\. Peak allocated ([\d.]+)MiB", text
            )
        )
        require(len(records) >= 4 and len(records) % 2 == 0, f"{job} reset window ambiguous")
        result.update(
            evidence="rank0_forward_backward",
            pp0_fwd_bwd_mib=float(records[-1][1]),
            line=text.count("\n", 0, records[-1].start()) + 1,
            record_count=len(records),
        )
    return result


def collect(args):
    raw = read_data(args.csv, SOURCE + "bench_final2_mfu2.csv", args.fetch)
    require(sha256(raw).hexdigest() == DIGEST, "Historical CSV checksum mismatch")
    selected = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        job = row["job_id"]
        if job not in OK + OOM:
            continue
        require(job not in selected, f"duplicate ID {job}")
        require(
            row["after_pp_fix"] == "True"
            and row["status"] == ("OOM" if job in OOM else "Success")
            and row["oom_error"] == str(job in OOM),
            f"inconsistent row {job}",
        )
        selected[job] = row
    return [log_evidence(selected[job], args) for job in OK + OOM]


def build(rows):
    require([r["id"] for r in rows] == OK + OOM, "wrong job cohort")
    for row in rows:
        row["model"] = evaluate(row["shape"])
    peaks = [r for r in rows if r["id"] in OK]
    failed = [r for r in rows if r["id"] in OOM]
    recorded = [r for r in failed if r["linked"]]
    mean = statistics.mean(abs(r["model"]["pp0_fwd_bwd_mib"] / r["pp0_fwd_bwd_mib"] - 1) for r in peaks)
    nominal = sum(r["model"]["job_peak_gb"] > 80 for r in failed)
    conservative = sum(r["model"]["job_conservative_gb"] > 80 for r in failed)
    return dict(
        revision=REV,
        csv_sha256=DIGEST,
        csv_url=SOURCE + "bench_final2_mfu2.csv",
        windows=dict(
            rank0_forward_backward="Last complete forward/backward memory interval before the benchmark table, DP=PP=TP=0, MiB.",
            csv_alloc_gib="Rank 0 maximum allocated since reset after pipeline batch, GiB.",
            allocation_failure="First CUDA OOM or NCCL allocation failure in merged log. Site inferred from nearby frames.",
        ),
        summary=dict(
            success_logs=len(peaks),
            peak_mape=mean,
            oom_rows=len(failed),
            oom_log_count=len(recorded),
            nominal_rejections=nominal,
            conservative_rejections=conservative,
        ),
        jobs=rows,
    )


def report(doc):
    s = doc["summary"]
    rows = doc["jobs"]
    lines = [
        "# Nanotron 历史显存日志复核",
        "",
        f"固定诊断样本中的 {s['success_logs']} 份成功日志，首卡前反向窗口峰值的平均绝对百分比误差为 **{100*s['peak_mape']:.3f}%**。"
        "这组样本用于排查实现差异，不代表独立盲测或整个集群的误差。",
        "",
        f"记录来自[固定版本 CSV]({doc['csv_url']})。每个可下载日志均核对启动作业号、运行名中模型规模以外的字段和 14 项配置。"
        "原始文件的 SHA-256、测量行号及输入见 [manifest.json](manifest.json)。清单保留规模前缀不一致的标记。",
        "",
        "## 两个独立的测量窗口",
        "",
        "前反向取 DP、PP、TP 均为零的进程在基准表之前最后一次训练区间的分配峰值，不含预留。"
        "CSV 的显存字段对应前反向之后重置计数器到写表之间的优化器窗口。两列单位不同。",
        "",
        "| 日志 | 前反向实测 MiB | 前反向预测 MiB | CSV 实测 GiB | 优化器预测 GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows[: len(OK)]:
        y = row["model"]
        lines.append(
            f"| [{row['id']}]({row['url']}) | {row['pp0_fwd_bwd_mib']:.2f} | "
            f"{y['pp0_fwd_bwd_mib']:.2f} | {row['csv_alloc_gib']:.2f} | {y['rank0_csv_gib']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 旧版漏报诊断",
            "",
            f"18 条历史 OOM 中有 {s['oom_log_count']} 份日志能复核。按 80 GB 容量、3 GB 预留，"
            f"当前名义情景识别 {s['nominal_rejections']} 条，保守情景提示 {s['conservative_rejections']} 条。"
            "这是特意选出的旧版漏报子集，不能计算整体召回率。",
            "",
            "位置取交织日志中首个可识别异常附近的调用栈。已分配和缓存未用是异常当刻的 PyTorch 统计。"
            "未用块可能不连续或仍被其他流占用。容量判定使用所有阶段的预测峰值，包含预留。",
            "",
            "| 日志 | 失败位置线索 | 申请 MiB | 已分配 MiB | 缓存未用 MiB | 名义 GB | 保守 GB |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows[len(OK) :]:
        y, f = row["model"], row.get("failure", {})
        values = [
            "—" if f.get(key) is None else f"{f[key]:.2f}"
            for key in ("request_mib", "allocated_mib", "unallocated_reserved_mib")
        ]
        lines.append(
            f"| [{row['id']}]({row['url']}) | {f.get('site','原链接缺失')} | "
            + " | ".join(values)
            + f" | {y['job_peak_gb']:.2f} | {y['job_conservative_gb']:.2f} |"
        )
    lines.extend(["", "方法、复测命令和适用范围见[显存模型说明](../../docs/nano_memory.md)。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--csv", type=Path, default=Path("work/bench_final2_mfu2.csv"))
    parser.add_argument("--cache", type=Path, default=Path("work/nano_diag"))
    parser.add_argument("--fetch", action="store_true", help="download missing historical inputs")
    parser.add_argument("--parse", action="store_true", help="parse cached logs and CSV")
    parser.add_argument("--write", action="store_true", help="write a new manifest and Markdown summary")
    args = parser.parse_args()
    source = DEFAULT / "manifest.json"
    if args.fetch or args.parse:
        rows = collect(args)
    else:
        rows = json.loads(source.read_text(encoding="utf-8"))["jobs"]
    result = build(rows)
    summary = report(result)
    if args.write:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.out / "summary.md").write_text(summary, encoding="utf-8")
    else:
        require(result == json.loads(source.read_text(encoding="utf-8")), "manifest mismatch")
        require(summary == (DEFAULT / "summary.md").read_text(encoding="utf-8"), "report mismatch")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
