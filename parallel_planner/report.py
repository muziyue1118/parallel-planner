"""Offline artifacts, no remote scripts or telemetry."""

import json
from pathlib import Path
from .api import scenarios
from .search import rank_plan


def dump(file, obj):
    Path(file).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def trace(events):
    return {
        "traceEvents": [
            dict(
                name=x["name"],
                cat=x["kind"],
                ph="X",
                ts=x["start"] * 1e6,
                dur=(x["end"] - x["start"]) * 1e6,
                pid=x["stage"] + 1,
                tid={"": 1, "nvlink": 2, "nic": 3, "pcie": 4}.get(x["link"], 5),
                args=dict(microbatch=x["mb"], bytes=x["bytes"], link=x["link"], peer=x["peer"]),
            )
            for x in events
        ]
    }


def report(result, out, baseline=None):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    r = result.get("best", result)
    meta = {k: v for k, v in result.items() if k != "best"} if "best" in result else {}
    if not r:
        dump(out / "result.json", result)
        (out / "report.md").write_text(
            "# " + result["status"] + "\n\n" + json.dumps(result["rejected"], ensure_ascii=False),
            encoding="utf-8",
        )
        return
    c, s = r["config"], r["strategy"]
    events = r["events"]
    from .megatron import export

    backend = export(c, s, out)
    hardware = c["hardware"]
    n = hardware["gpus"]
    bound = r["bound"]
    sc = scenarios(c)
    dump(out / "ranks.json", rank_plan(c, s))
    dump(out / "selected.json", c)
    dump(out / "trace.json", trace(events))
    payload = {
        "result": {k: v for k, v in r.items() if k != "events"},
        "search": meta,
        "baseline": baseline,
        "scenarios": sc,
        "backend": backend,
    }
    dump(out / "result.json", payload)
    cap = bound["ceiling"]
    gap = meta.get("gap")
    level = backend["level"]
    status = meta.get("status", "REPLAY")
    msg = "内存预算内" if r["feasible"] else "不可部署 · " + r["rejection"]
    data = [
        f"# {c['name']}",
        "",
        f"**{status} · {msg} · {level}**",
        "",
        f"单步 {r['time']*1000:,.2f} ms，模拟吞吐 {r['tokens_per_second']:,.0f} tokens/s，每卡 {r['tps_gpu']:,.1f}，MFU {r['mfu']:.1%}，峰值 {r['peak_gb']:.2f} GB。",
        (
            f"条件吞吐上界 {cap:,.0f} tokens/s，模拟方案达到 {r['physical_utilization']:.1%}。"
            if cap
            else "缺少可证明的有限上界。"
        ),
        "",
        f"DP {s['dp']} · TP {s['tp']} · PP {s['pp']} · CP {s['cp']} · EP {s['ep']} · ETP {s['etp']} · EDP {s['edp']} · VP {s['vp']}",
        f"每微批 {s['mbs']} 个样本，每次更新 {s['microbatches']} 个微批，使用 {s['schedule']} 和 {s['cross']}。",
        f"分段层数 {s['lengths']}。按虚拟块优先排列。",
        "",
        f"禁止算通重叠 {r['serial_time']*1e3:.2f} ms，实际调度模拟 {r['time']*1e3:.2f} ms，零通信 {r['zero_time']*1e3:.2f} ms。",
        f"重叠净收益 {r['overlap_saved']*1e3:.2f} ms，暴露代价 {r['exposed_time']*1e3:.2f} ms。",
    ]
    if r.get("storage_windows"):
        w = r["storage_windows"]
        data += [
            "",
            "## 显存窗口",
            "",
            f"布局 {w['layout']}，峰值来自 {w['binding']}。估计分配 {w['peak_allocated_bytes']/2**30:.3f} GiB，含预留的准入量 {r['admission_bytes']/2**30:.3f} GiB。",
            "",
            "| 窗口 | 分配 GiB |",
            "|---|---:|",
        ] + [f"| {k} | {v/2**30:.3f} |" for k, v in w["phases"].items()]
    if r.get("runtime_costs"):
        v = r["runtime_costs"]
        data += [
            "",
            "## 运行时",
            "",
            f"设备调度 {v['device_step_s']*1000:.3f} ms，输入额外暴露 {v['exposed_input_s']*1000:.3f} ms。路由主机依赖 {v['host_fences']} 次，指定的往返服务共 {v['host_fence_s']*1000:.3f} ms。梯度范数服务合计 {v['clip_service_s']*1000:.3f} ms。未提供的主机与输入时延按零增量处理。",
        ]
    if r.get("expert_routing"):
        data += [
            "",
            "## 专家负载与通信",
            "",
            "每层每微批，含前向和反向，不含重算。通信时间按两个域可并行、四段依次执行估计，尚未扣除掩盖。",
            "",
            "| 首层编号 / 层数 | 模式 | 分块 | 最忙 rank / 平均 | 额外填充 | EP ms | 域内 / 跨域记录 |",
            "|---|---|---|---|---|---|---|",
        ]
        details = []
        for a in r["expert_routing"]:
            i = a["layers"][0]
            rows = {leg["link"]: leg["records"] for leg in a["legs"]}
            data.append(
                f"| {i} / {len(a['layers'])} | {a['mode']} | {a['chunks']} | {a['peak_ratio']:.3f} | {a['padding']:.1%} | {1000*a['wire_seconds']:.3f} | {rows.get('nvlink',0):,.0f} / {rows.get('nic',0):,.0f} |"
            )
            for op in r["operator_costs"][i]["operators"]:
                for phase, item in zip(("F", "dX", "dW"), op.get("grouped", [])):
                    details.append(
                        f"| {i} | {op['name']} | {phase} | {item['rank']} | {item['tile']} | {item['occupancy']:.1%} | {item['bottleneck']} | {1000*item['seconds']:.3f} |"
                    )
        data += [
            "",
            "Grouped GEMM 的 tile 占用按执行工作量加权。下表时间不含启动。",
            "",
            "| 首层 | 投影 | 方向 | 慢 rank | tile | 占用 | 瓶颈 | ms |",
            "|---|---|---|---|---|---|---|---|",
        ] + details
        data += [
            "",
            "各类任务的资源争用延长时间合计如下。不同 rank 和同时运行的任务有重叠，不能直接当作步时增量。",
            "",
            " · ".join(
                f"{key} {1000*v:.3f} ms" for key, v in r["slowdown_seconds_by_kind"].items() if v > 1e-10
            )
            or "无可见争用。",
        ]
    if r.get("memory_profile"):
        mem = r["memory_profile"]
        data += [
            "",
            "## " + c["training"]["framework"] + " 显存窗口",
            "",
            f"方案准入显存 {r['admission_bytes']/1e9:.3f} GB，名义峰值 {r['peak_gb']:.3f} GB。缓冲区提前释放与同时驻留情景分别为 {mem['optimistic_bytes']/1e9:.3f} 与 {mem['conservative_bytes']/1e9:.3f} GB。",
            (
                f"首卡优化器窗口分配 {mem['reported_alloc_bytes']/2**30:.3f} GiB。全步最大峰值另算，容量筛选包含预留。"
                if c["training"]["framework"] == "nanotron"
                else f"最大预计分配 {mem['reported_alloc_bytes']/2**30:.3f} GiB。启动峰值不含预留为 {mem['startup_bytes']/2**30:.3f} GiB。"
            ),
            "",
            "| 阶段 | 解码层 | 在途微批 | 峰值阶段 | 分配 GiB |",
            "|---|---|---|---|---|",
        ]
        data += [
            f"| {x['stage']} | {x['layers']} | {x['inflight']} | {x['binding']} | {x['peak_allocated_bytes']/2**30:.3f} |"
            for x in mem["stages"]
        ]
    if meta:
        data += [
            "",
            f"搜索覆盖 {meta['cursor']}/{meta['count']}，回放 {meta['tried']}，安全剪枝 {meta['pruned']}。",
            (
                f"同一有限域、同一模拟器内的最大剩余加速 {gap:.2%}。"
                if gap is not None
                else "没有数值最优性差距。"
            ),
        ]
    if baseline and baseline["feasible"] and r["feasible"]:
        data += [
            "",
            f"相对输入配置的模拟吞吐变化 {r['tokens_per_second']/baseline['tokens_per_second']-1:+.2%}。",
        ]
    data += ["", "## 敏感性", "", "| 情景 | 每卡 tokens/s | 峰值 GB | 容量 |", "|---|---:|---:|---|"]
    data += [
        f"| {k} | {x['tps_gpu']:,.1f} | {x['peak_gb']:.2f} | {'通过' if x['feasible'] else '超限'} |"
        for k, x in sc.items()
    ]
    data += [
        "",
        "以上是模拟结果。情景差异不等于统计置信区间。物理界仅对指定数学工作和峰值成立。工程参数需要在目标训练栈核验。",
    ]
    data += ["- " + str(v) for v in backend.get("requirements", [])]
    (out / "report.md").write_text("\n".join(data) + "\n", encoding="utf-8")
    payload["events"] = events
    packed = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = (Path(__file__).parent / "data" / "report.html").read_text(encoding="utf-8")
    (out / "report.html").write_text(template.replace("__PAYLOAD__", packed), encoding="utf-8")
