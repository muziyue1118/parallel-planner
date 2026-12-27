"""Replicate the two-source ablation without GPU access."""

from pathlib import Path
import sys, json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parallel_planner.config import load
from parallel_planner.api import replay
from parallel_planner.report import report, dump


def main():
    case = ROOT / "examples" / "indexer.yaml"
    base = load(case)
    rows = []
    out = ROOT / "reports" / "indexer"
    out.mkdir(parents=True, exist_ok=True)
    for lengths in ([2, 3, 3, 4], [3, 3, 3, 3]):
        for cross in ("direct", "stream", "recompute", "relay"):
            c = {**base, "strategy": {**base["strategy"], "lengths": lengths, "cross": cross}}
            r = replay(c)
            if not rows:
                report(r, ROOT / "reports" / "original")
            rows.append(
                dict(
                    lengths=lengths,
                    policy=cross,
                    tps_gpu=r["tps_gpu"],
                    ms=r["time_ms"],
                    peak_gb=r["peak_gb"],
                    extra_gib=r["traffic"].get("cross", 0) / 2**30,
                    exposed_ms=r["exposed_time"] * 1000,
                    independent_ms=r["fixed_order_exposure"].get("cross", 0) * 1000,
                    level=r["strategy"]["level"],
                )
            )
    dump(out / "ablation.json", rows)
    baseline = rows[0]
    best = max(rows, key=lambda z: z["tps_gpu"])
    selected = json.loads((out / "result.json").read_text(encoding="utf-8"))
    x = selected["result"]
    s = x["strategy"]
    lines = [
        "# 前两层分数如何改变 PP 切点",
        "",
        "这是合成预训练模型的对照计算，所有吞吐均为模拟。12 层，32 个 Query 头，8 个 KV 头，序列 8192，BF16，全局 32 个样本，16 张 H200，两节点各 8 卡。每三层中的最后一层按同一位置前两层的注意力概率均值选 Top-512，再执行稀疏注意力。历史分数停止梯度。",
        "",
        "## 仅改变分段与保存方式",
        "",
        "固定 TP2、PP4、DP2、CP1、MBS1 和 1F1B。以下流量是一个 TP 分片沿各 PP 阶段的总量，未乘 DP 和 TP。",
        "",
        "| 分段层数 | 策略 | 跨层 GiB | 步时 ms | 每卡 tokens/s | 峰值 GB | 单独移除跨层传输节省 ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for a in rows:
        lines.append(
            f"| {a['lengths']} | {a['policy']} | {a['extra_gib']:,.3f} | {a['ms']:,.1f} | {a['tps_gpu']:,.0f} | {a['peak_gb']:.1f} | {a['independent_ms']:,.1f} |"
        )
    lines += [
        "",
        "原切法分别拆开前三个依赖组。每个历史分数张量的 TP 分片有 16 × 8192² × 2 B = 2 GiB。三个切点各有两个分片需传输，16 个微批合计 192 GiB。保持每组三层完整时，额外跨阶段传递消失，仍需保存或重算分数。"
        + "表中最后一列固定了执行顺序与计算耗时，不含不同路径之间的交互。stream 在接收端分块，仍发送完整数据。三个切点均为相邻阶段，所以 relay 在这里与 direct 相同。",
        "",
        f"固定网格内最高吞吐为 {best['tps_gpu']:,.0f} tokens/s/GPU，较原切法提高 {best['tps_gpu']/baseline['tps_gpu']-1:.1%}。这是同成本模型的条件比较。",
        "",
        "## 进一步搜索",
        "",
        f"进一步开放 TP、PP、CP、微批、调度、切点与跨层策略，检查 {selected['search']['cursor']}/{selected['search']['count']} 个组合。每卡峰值条件上限为 {x['bound']['ceiling']/16:,.0f} tokens/s。模型内最佳方案预测 {x['tps_gpu']:,.0f} tokens/s/GPU，集群 {x['tokens_per_second']:,.0f} tokens/s，达到条件上限的 {x['physical_utilization']:.1%}。",
        f"选择 TP{s['tp']} / PP{s['pp']} / CP{s['cp']} / DP{s['dp']} / MBS{s['mbs']}，分段 {s['lengths']}，{s['schedule']}，{s['cross']}。实现等级 {s['level']}。",
        "",
        "最优声明限于 YAML 定义的有限网格。分段候选只有均分和超边代价动态规划两类。两层融合、跨阶段传输和重算的实测内核尚未标定。数值结果适合确定下一轮实验顺序。",
        "",
        "[查看原方案事件](../original/report.html)　·　[查看搜索结果](report.html)　·　[实验输入](../../examples/indexer.yaml)",
    ]
    (out / "study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
