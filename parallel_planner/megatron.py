"""Conservative, static argument fragments for the Megatron-LM core_v0.21.0 training CLI.

Sources (tagged rather than nightly)
https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/training/arguments.py
https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/transformer/transformer_config.py
https://docs.nvidia.com/megatron/0.21.0/parallelism-guide/pipeline-parallel-layout
"""

import json
from pathlib import Path
import shlex

_LEVELS = ("Native", "Adapter", "Custom Runtime", "Research")


def _layout(lengths, mtp):
    chunks = ["t" if count == 1 else f"t*{count}" for count in lengths]
    chunks[0] = "E" + chunks[0]
    chunks[-1] += "m" * mtp + "L"
    return "|".join(chunks)


def assess(c, s):
    """Inspect an already prepared mapping. No installation or execution of Megatron."""
    m, t, h = c["model"], c["training"], c["hardware"]
    layers = m["layers"]
    experts = [layer for layer in layers if layer["type"] == "moe"]
    pp, vp, cp, tp = (s[k] for k in ("pp", "vp", "cp", "tp"))
    combined = s["schedule"] == "combined"
    level = s.get("level", "Native")
    reasons = list(s.get("requirements", []))
    notes = [
        "原生表示可用 0.21.0 的参数表达该映射。未在目标 GPU 上运行训练。",
        "仅为参数片段，需合并相同模型配方中的分词器、词表、位置编码、归一化、数据、学习率及运行参数。",
        "通信算法、链路分配及重叠时长为模拟假设，须在目标 NCCL、Transformer Engine 和集群上复核。",
    ]
    env = {}

    def require(message, minimum="Adapter"):
        nonlocal level
        if _LEVELS.index(minimum) > _LEVELS.index(level):
            level = minimum
        if message not in reasons:
            reasons.append(message)

    if s["schedule"] not in ("combined", "1f1b", "interleaved"):
        require("需要目标框架之外的流水线调度器。", "Research")
    if s["zero"] > 1 or s["offload"]:
        require("分片梯度、参数或主机卸载需要单独的 FSDP / 优化器配置。")
    o = t.get("routing", {})
    if (
        s.get("ep_chunks", o.get("chunks", 1)) > 1
        or s.get("dispatcher", o.get("dispatcher")) == "fused"
        or o.get("pad_before_dispatch")
        or o.get("fused_mlp")
    ):
        require("需要匹配分块、填充和融合策略的专家内核或通信适配。")
    if "expert_order" in s or "expert_order" in o or any("expert_order" in l for l in experts):
        require("须同步重排专家权重、路由 ID 及优化器状态。")
    if t.get("framework") == "megatron_deepspeed":
        require("此显存约定针对 Megatron-DeepSpeed，不能由 Megatron-Core 参数复现。")
    if s["placement"] != "compact":
        require("需要按计划重排物理 rank。")
    if c["cross_layer_dependencies"] or m["explicit_graph"] or any(l["type"] == "custom" for l in layers):
        require("需要逐层模型适配，检查辅助张量及反向传播路径。")
    if not m["include_embeddings"] or not m["include_head"]:
        require("裁剪输入或输出层的模型需要独立的 model provider。")
    if any(l["attention"] == "sparse" or l["index_k"] or l["window"] for l in layers):
        require("稀疏、索引或滑窗注意力需要模型专用的内核和掩码配方。")
    common = (
        "hidden",
        "heads",
        "kv_heads",
        "head_dim",
        "value_dim",
        "ffn",
        "attention",
        "q_rank",
        "kv_rank",
        "rope_dim",
    )
    if any(any(l[k] != m[k] for k in common) for l in layers):
        require("存在逐层异构维度或注意力，单组 GPT 参数不能描述。")
    if experts and any(
        any(l[k] != m[k] for k in ("experts", "topk", "moe_ffn", "shared_experts")) for l in experts
    ):
        require("逐层专家参数不一致，需要自定义 MoE 定义。")
    if m["attention"] == "mla":
        notes.append("MLA 的 RoPE/YaRN 和归一化细节须沿用原模型配方。")
        if cp > 1 and s["cp_algo"] == "a2a":
            require("请先确认当前 Transformer Engine 对 MLA + CP all-to-all 的支持。")
    elif m["value_dim"] != m["head_dim"]:
        require("非 MLA 的 QK 和 V 宽度不一致。")
    if cp > 1 and t["seq"] % (2 * cp):
        require("该版本静态上下文并行要求序列长度能被 2 × CP 整除。")
    if vp > 1 and pp == 2 and not s["overlap"]:
        require("PP=2 的交错流水线要求 P2P 重叠。")
    if vp > 1 and s["microbatches"] < pp:
        require("交错流水线的微批次数小于默认微批分组大小，请另行配置调度。")
    if vp > 1 and s["microbatches"] % pp:
        require("默认 VPP 微批分组存在不足 PP 的尾组，请另行配置调度。")
    if pp > 1 and vp == 1 and s["overlap"]:
        notes.append("普通 1F1B 不开启跨阶段 P2P 重叠。应另行核对该项模拟收益。")
    if combined:
        if s["ep"] < 2 or not experts or (pp > 1 and vp == 1) or not s["overlap"]:
            require("Combined 1F1B 要求启用重叠、EP > 1 且多级流水线使用 VPP。")
        if s["microbatches"] < 2:
            require("单微批没有 Combined 1F1B 的相邻微批重叠窗口。")
        if s["recompute"] == "full":
            require("Combined 全量重算要求关闭 dropout、CUDA Graph 和激活分片，请按原配方核查。")
        notes.append(
            "Combined 使用 alltoall 和延后权重梯度。需 PyTorch ≥ 2.6 及支持该组合的 Transformer Engine。"
        )
    if h["gpu"] in ("H100", "H800", "H200") and (tp > 1 or cp > 1):
        if combined:
            notes.append(
                "Hopper 上 TP/CP 与专家重叠的连接数偏好冲突，需要对比 CUDA_DEVICE_MAX_CONNECTIONS=1 和 32。"
            )
        else:
            env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    if t["precision"] == "fp8_mx" and not (h["gpu"] == "B200" or h.get("supports_mx")):
        require("MXFP8 需要明确的硬件与 Transformer Engine 支持。")
    if t.get("framework") == "megatron_deepspeed":
        require("旧版 Megatron-DeepSpeed 的梯度、优化器分片和激活内存需历史配方。")
    if "dense_shard_size" in s:
        require("跨分片组的梯度同步需要混合分片进程组。")
    if (
        t.get("routing", {}).get("chunks", 1) > 1
        or any(l.get("expert_order") for l in layers)
        or t.get("routing", {}).get("expert_order")
    ):
        require("自定义专家放置或分块流水需要运行时适配。")
    if t.get("framework") == "nanotron":
        require("Nanotron 的分层、优化器、通信及内存生命周期需要单独复核。")
    if len({l["ffn_kind"] for l in layers}) > 1:
        require("逐层混合 GELU/SwiGLU 需要自定义层。")
    if t["precision"].startswith("fp8"):
        notes.append("精度片段采用 BF16 基础权重。请确认 FP8 格式、缩放和 MoE 内核与原模型配方一致。")
    if s["zero"] == 1:
        notes.append("使用 Megatron 分布式优化器作为 ZeRO-1 近似映射，复核真实梯度桶和参数预取。")
    args = _args(m, t, s, experts) if level == "Native" else []
    return dict(
        level=level,
        requirements=reasons,
        args=args,
        environment=env,
        target="NVIDIA/Megatron-LM@core_v0.21.0",
        notes=notes,
        fragment_only=True,
    )


def _args(m, t, s, experts):
    args = []

    def add(flag, value=None):
        args.append("--" + flag)
        if value is not None:
            args.append(str(value))

    for key, flag in (
        ("tp", "tensor-model-parallel-size"),
        ("pp", "pipeline-model-parallel-size"),
        ("cp", "context-parallel-size"),
        ("mbs", "micro-batch-size"),
    ):
        add(flag, s[key])
    add("global-batch-size", t["global_batch"])
    add("seq-length", t["seq"])
    add("num-layers", len(m["layers"]))
    add("hidden-size", m["hidden"])
    add("num-attention-heads", m["heads"])
    add("ffn-hidden-size", m["ffn"])
    if m["ffn_kind"] == "swiglu":
        add("swiglu")
    add("disable-bias-linear")
    if not m["tied"]:
        add("untie-embeddings-and-output-weights")
    if m["attention"] == "mla":
        add("multi-latent-attention")
        if m["q_rank"]:
            add("q-lora-rank", m["q_rank"])
        add("kv-lora-rank", m["kv_rank"])
        add("qk-head-dim", m["head_dim"])
        add("qk-pos-emb-head-dim", m["rope_dim"])
        add("v-head-dim", m["value_dim"])
    else:
        add("kv-channels", m["head_dim"])
        if m["kv_heads"] != m["heads"]:
            add("group-query-attention")
            add("num-query-groups", m["kv_heads"])
    if m["mtp"]:
        add("mtp-num-layers", m["mtp"])
    if s["pp"] > 1:
        add("pipeline-model-parallel-layout", _layout(s["lengths"], m["mtp"]))
    if s["vp"] > 1 and not s["overlap"]:
        add("no-overlap-p2p-communication")
    if s["sp"] and s["tp"] > 1:
        add("sequence-parallel")
    if s["cp"] > 1:
        add("cp-comm-type", "a2a" if s["cp_algo"] == "a2a" else "p2p")
    if experts:
        add("expert-model-parallel-size", s["ep"])
        add("expert-tensor-parallel-size", s["etp"])
        add("num-experts", m["experts"])
        add("moe-router-topk", m["topk"])
        add("moe-ffn-hidden-size", m["moe_ffn"])
        add("moe-token-dispatcher-type", "alltoall")
        if m["shared_experts"]:
            add("moe-shared-expert-intermediate-size", m["shared_experts"] * m["moe_ffn"])
        if len(experts) != len(m["layers"]):
            add("moe-layer-freq", "[" + ",".join(str(int(l["type"] == "moe")) for l in m["layers"]) + "]")
    if s["schedule"] == "combined":
        add("overlap-moe-expert-parallel-comm")
        add("delay-wgrad-compute")
    if s["recompute"] != "none":
        add("recompute-granularity", s["recompute"])
        if s["recompute"] == "full":
            add("recompute-method", "uniform")
            add("recompute-num-layers", 1)
    add("fp16" if t["precision"] == "fp16" else "bf16")
    if t["precision"].startswith("fp8"):
        mx = t["precision"] == "fp8_mx"
        add("fp8-format", "e4m3" if mx else "hybrid")
        add("fp8-recipe", "mxfp8" if mx else "tensorwise")
    if s["zero"] == 1:
        add("use-distributed-optimizer")
    if s["overlap"] and (s["dp"] * s["cp"] > 1 or (experts and s["edp"] > 1)):
        add("overlap-grad-reduce")
        # Megatron bucket size is in elements. The cost model reduces FP32 gradients.
        add("ddp-bucket-size", max(1, int(s["bucket_mb"] * 1_000_000 / 4)))
        if s["zero"] == 1:
            add("overlap-param-gather")
    return args


def export(c, s, out):
    """Write only argument fragments. Non-native schedules receive a diagnostic file."""
    report = assess(c, s)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = ["# Megatron Core 0.21.0 | " + report["level"]]
    if report["args"]:
        text.append("# POSIX shell argument fragment. Merge with the original model and data recipe.")
        for name, value in report["environment"].items():
            text.append(f"# Required environment: {name}={value}")
        text.append(shlex.join(report["args"]))
    else:
        text.append("# No native argument fragment. Resolve the following incompatibilities first.")
        text.extend("# " + reason for reason in report["requirements"])
    (out / "megatron.args.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (out / "megatron.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
