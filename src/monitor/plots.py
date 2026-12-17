"""从已登记的不可变实验记录自动生成高清 PNG 分析图表。

设计约束：
1. 始终使用无头后端 ``Agg``，确保在无图形界面的 WSL / Linux 服务器上稳定渲染。
2. 所有图表只从已通过 SHA-256 校验的本地记录生成，绝不手写硬编码实验数字。
3. 生成的 PNG 默认写入 ``outputs/plots/``（被 ``.gitignore`` 排除，不污染 Git 历史）。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from monitor.experiments import EvaluationRecord

# 主线方法固定展示顺序，确保不同阶段新增实验后图表排列仍保持实验演进逻辑。
METHOD_ORDER = (
    "Initial",
    "SFT",
    "RSFT",
    "RSFT-Matched",
    "DPO",
    "GRPO",
    "Dr.GRPO",
    "RLOO",
    "DAPO",
    "DAPO v2",
    "DAPO-KL",
    "DAPO-KL v2",
    "PPO",
)

METHOD_COLORS: dict[str, str] = {
    "Initial": "#4C72B0",
    "SFT": "#C44E52",
    "RSFT": "#DD8452",
    "RSFT-Matched": "#937860",
    "DPO": "#55A868",
    "GRPO": "#8172B3",
    "Dr.GRPO": "#6B5B95",
    "RLOO": "#64B5CD",
    "DAPO": "#E17C05",
    "DAPO v2": "#C45B00",
    "DAPO-KL": "#2A8C82",
    "DAPO-KL v2": "#1A6B62",
    "PPO": "#CCB974",
}

OUTCOME_COLORS: dict[str, str] = {
    "correct": "#55A868",
    "incorrect": "#DD8452",
    "format_failure": "#C44E52",
    "parse_failure": "#8172B3",
    "truncated": "#8C8C8C",
}

DIFFICULTY_LEVELS = ("easy", "medium", "hard")
DIFFICULTY_LABELS = {
    "easy": "Easy (pass >= 75%)",
    "medium": "Medium (25% < pass < 75%)",
    "hard": "Hard (pass <= 25%)",
}


def _display_label(entry: dict[str, Any]) -> str:
    """图表标签优先使用显式 display_label，避免同算法不同预算的多次运行重名。"""
    label = entry.get("display_label")
    return str(label) if label else str(entry["algorithm"])


def sort_registered_runs(
    entries: Sequence[tuple[dict[str, Any], EvaluationRecord]],
) -> list[tuple[dict[str, Any], EvaluationRecord]]:
    """按后训练演进顺序排列已登记评测，未列出的算法按名称附后。"""
    order_index = {name: idx for idx, name in enumerate(METHOD_ORDER)}

    def _order_key(
        item: tuple[dict[str, Any], EvaluationRecord],
    ) -> tuple[int, str, str]:
        entry = item[0]
        label = _display_label(entry)
        rank = order_index.get(
            label, order_index.get(str(entry["algorithm"]), len(METHOD_ORDER))
        )
        return (rank, label, str(entry["id"]))

    return sorted(entries, key=_order_key)


def _method_color(algorithm: str, fallback_index: int) -> str:
    if algorithm in METHOD_COLORS:
        return METHOD_COLORS[algorithm]
    palette = ("#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD")
    return palette[fallback_index % len(palette)]


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_difficulty_map(path: Path) -> dict[str, str]:
    """读取 E0.5 冻结的 Initial 难度分层映射（question_id -> easy/medium/hard）。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Invalid difficulty_groups file: {path}")
    mapping: dict[str, str] = {}
    for item in questions:
        qid = str(item["id"])
        diff = str(item["difficulty"])
        if diff not in DIFFICULTY_LEVELS:
            raise ValueError(f"Unknown difficulty label {diff!r} for {qid}")
        mapping[qid] = diff
    return mapping


def compute_difficulty_breakdown(
    record: EvaluationRecord,
    difficulty_map: dict[str, str],
) -> dict[str, dict[str, float | int]]:
    """按冻结的 Initial 难度分层计算单次评测的正确率与题数。"""
    sample_ids = {str(sample["id"]) for sample in record.samples}
    if sample_ids != set(difficulty_map):
        raise ValueError(
            "Evaluation question IDs do not match frozen difficulty_groups.json"
        )
    totals = {level: 0 for level in DIFFICULTY_LEVELS}
    corrects = {level: 0 for level in DIFFICULTY_LEVELS}
    for sample in record.samples:
        level = difficulty_map[str(sample["id"])]
        totals[level] += 1
        if sample["verification"]["outcome"] == "correct":
            corrects[level] += 1
    breakdown: dict[str, dict[str, float | int]] = {}
    for level in DIFFICULTY_LEVELS:
        count = totals[level]
        breakdown[level] = {
            "examples": count,
            "correct": corrects[level],
            "accuracy_pct": (100.0 * corrects[level] / count) if count else 0.0,
        }
    return breakdown


def plot_overall_accuracy(
    entries: Sequence[tuple[dict[str, Any], EvaluationRecord]],
    output_path: Path,
    *,
    initial_pass_at_8_pct: float | None = None,
) -> Path:
    """图 1：同协议贪心准确率总览（含 95% Wilson 置信区间与 Pass@8 上限参考线）。"""
    _apply_clean_style()
    ordered = sort_registered_runs(entries)
    labels = [_display_label(entry) for entry, _ in ordered]
    accuracies = [100.0 * rec.statistics["greedy_accuracy"] for _, rec in ordered]
    colors = [_method_color(label, idx) for idx, label in enumerate(labels)]

    # 95% Wilson 区间用于单次 500 题抽样不确定性参考（非跨 seed 方差）。
    yerr_low: list[float] = []
    yerr_high: list[float] = []
    for (_, rec), acc in zip(ordered, accuracies, strict=True):
        wilson = rec.statistics.get("accuracy_95pct_wilson")
        if wilson and len(wilson) == 2:
            yerr_low.append(max(0.0, acc - 100.0 * wilson[0]))
            yerr_high.append(max(0.0, 100.0 * wilson[1] - acc))
        else:
            yerr_low.append(0.0)
            yerr_high.append(0.0)

    initial_acc = next(
        (
            acc
            for label, acc in zip(labels, accuracies, strict=True)
            if label == "Initial"
        ),
        None,
    )

    fig_width = max(7.5, 1.5 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(fig_width, 5.2), dpi=200)
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        accuracies,
        width=0.56,
        color=colors,
        edgecolor="#222222",
        linewidth=0.8,
        yerr=[yerr_low, yerr_high],
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
        zorder=3,
    )

    if initial_acc is not None:
        ax.axhline(
            initial_acc,
            color="#4C72B0",
            linestyle=":",
            linewidth=1.3,
            alpha=0.85,
            label=f"Initial Greedy Baseline ({initial_acc:.1f}%)",
            zorder=2,
        )
    if initial_pass_at_8_pct is not None:
        ax.axhline(
            initial_pass_at_8_pct,
            color="#2E8B57",
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
            label=f"Initial Pass@8 Upper Bound ({initial_pass_at_8_pct:.1f}%)",
            zorder=2,
        )

    for idx, (bar, acc, label) in enumerate(zip(bars, accuracies, labels, strict=True)):
        top = acc + yerr_high[idx]
        delta_text = ""
        if initial_acc is not None and label != "Initial":
            delta = acc - initial_acc
            delta_text = f"\n({delta:+.1f} pp)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top + 0.8,
            f"{acc:.1f}%{delta_text}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.78,
            },
            zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Greedy Validation Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title(
        "GSM8K Frozen 500-Val: Same-Protocol Greedy Accuracy vs Initial Pass@8",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    if initial_acc is not None or initial_pass_at_8_pct is not None:
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.5)
    fig.text(
        0.5,
        0.01,
        "Error bars: 95% Wilson CI (n=500 single-run). Shared Initial: Qwen2.5-0.5B-Instruct.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_difficulty_stratification(
    entries: Sequence[tuple[dict[str, Any], EvaluationRecord]],
    difficulty_map: dict[str, str],
    output_path: Path,
) -> Path:
    """图 2：按 Initial 固定难度分层（Easy / Medium / Hard）的多方法分组柱状图。"""
    _apply_clean_style()
    ordered = sort_registered_runs(entries)
    breakdowns = [
        (_display_label(entry), compute_difficulty_breakdown(record, difficulty_map))
        for entry, record in ordered
    ]

    first_bd = breakdowns[0][1]
    group_labels = [
        f"{DIFFICULTY_LABELS[lvl]}\n(n={first_bd[lvl]['examples']})"
        for lvl in DIFFICULTY_LEVELS
    ]

    num_methods = len(breakdowns)
    group_x = np.arange(len(DIFFICULTY_LEVELS))
    total_width = 0.78
    bar_width = total_width / max(num_methods, 1)

    fig, ax = plt.subplots(figsize=(max(8.5, 1.4 * num_methods + 4.5), 5.4), dpi=200)
    for idx, (algorithm, bd) in enumerate(breakdowns):
        offset = (idx - (num_methods - 1) / 2.0) * bar_width
        vals = [float(bd[lvl]["accuracy_pct"]) for lvl in DIFFICULTY_LEVELS]
        bars = ax.bar(
            group_x + offset,
            vals,
            width=bar_width * 0.92,
            label=algorithm,
            color=_method_color(algorithm, idx),
            edgecolor="#222222",
            linewidth=0.7,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.1,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                rotation=0 if num_methods <= 5 else 35,
            )

    ax.set_xticks(group_x)
    ax.set_xticklabels(group_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Greedy Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 108)
    ax.set_title(
        "Accuracy Stratified by Frozen Initial Sampling Difficulty (E0.5, n=8)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        loc="upper right",
        ncol=min(num_methods, 4),
        frameon=True,
        framealpha=0.92,
        fontsize=9.2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_outcomes_and_length(
    entries: Sequence[tuple[dict[str, Any], EvaluationRecord]],
    output_path: Path,
) -> Path:
    """图 3：双联诊断图（左：互斥结果占比堆叠柱；右：回答均长与 P95 长度对比）。"""
    _apply_clean_style()
    ordered = sort_registered_runs(entries)
    labels = [_display_label(entry) for entry, _ in ordered]
    x = np.arange(len(labels))

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(max(11.0, 1.8 * len(labels) + 4.5), 4.8), dpi=200
    )

    # 左图：五类互斥结局占比
    outcome_order = (
        "correct",
        "incorrect",
        "format_failure",
        "parse_failure",
        "truncated",
    )
    bottom = np.zeros(len(labels))
    for outcome in outcome_order:
        fractions = []
        for _, rec in ordered:
            row = next(
                (
                    item
                    for item in rec.statistics["outcomes"]
                    if item["outcome"] == outcome
                ),
                None,
            )
            fractions.append(100.0 * row["fraction"] if row is not None else 0.0)
        vals = np.array(fractions)
        ax_left.bar(
            x,
            vals,
            bottom=bottom,
            width=0.55,
            label=outcome,
            color=OUTCOME_COLORS[outcome],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        bottom += vals

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels, fontsize=9.8, fontweight="bold", rotation=12)
    ax_left.set_ylabel("Outcome Share (%)", fontsize=10.5)
    ax_left.set_ylim(0, 102)
    ax_left.set_title(
        "Verification Outcome Breakdown", fontsize=11.5, fontweight="bold"
    )
    ax_left.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    # 右图：回答平均长度与 P95 长度 vs 512 token 预算上限
    means = [float(rec.statistics["length"]["mean"]) for _, rec in ordered]
    p95s = [float(rec.statistics["length"]["p95"]) for _, rec in ordered]
    width = 0.34
    bars_mean = ax_right.bar(
        x - width / 2,
        means,
        width=width,
        label="Mean tokens",
        color="#4C72B0",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    bars_p95 = ax_right.bar(
        x + width / 2,
        p95s,
        width=width,
        label="P95 tokens",
        color="#9EB9E3",
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    ax_right.axhline(
        512,
        color="#C44E52",
        linestyle="--",
        linewidth=1.3,
        label="Max budget (512)",
        zorder=2,
    )
    for bar, val in zip(bars_mean, means, strict=True):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    for bar, val in zip(bars_p95, p95s, strict=True):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#333333",
        )
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(labels, fontsize=9.8, fontweight="bold", rotation=12)
    ax_right.set_ylabel("Response Length (tokens)", fontsize=10.5)
    ax_right.set_ylim(0, 605)
    ax_right.set_title("Response Length Distribution", fontsize=11.5, fontweight="bold")
    ax_right.legend(
        loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=8.3
    )

    fig.suptitle(
        "GSM8K 500-Val Diagnostics: Outcome Composition & Length Control",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_initial_pass_at_k(
    sampling_entry: dict[str, Any],
    output_path: Path,
    *,
    greedy_accuracy_pct: float | None = None,
) -> Path:
    """图 4：E0.5 Initial 500×8 采样潜能曲线（左）与组内答对数分布（右）。"""
    _apply_clean_style()
    metrics = sampling_entry["sampling_metrics"]
    pass_at_k = metrics["pass_at_k"]
    ks = sorted(int(k) for k in pass_at_k)
    pass_vals = [100.0 * float(pass_at_k[str(k)]) for k in ks]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    # 左图：无偏 Pass@k 曲线
    x_pos = np.arange(len(ks))
    ax_left.plot(
        x_pos,
        pass_vals,
        marker="o",
        markersize=8,
        linewidth=2.4,
        color="#2E8B57",
        label="Unbiased Pass@k (T=1.0, top_k=0)",
        zorder=4,
    )
    ax_left.fill_between(x_pos, pass_vals, alpha=0.14, color="#2E8B57", zorder=2)
    for xp, val in zip(x_pos, pass_vals, strict=True):
        ax_left.text(
            xp,
            val + 2.4,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1E5F3A",
        )
    if greedy_accuracy_pct is not None:
        ax_left.axhline(
            greedy_accuracy_pct,
            color="#4C72B0",
            linestyle="--",
            linewidth=1.5,
            label=f"Initial Greedy ({greedy_accuracy_pct:.1f}%)",
            zorder=3,
        )
    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([f"Pass@{k}" for k in ks], fontsize=10.5, fontweight="bold")
    ax_left.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax_left.set_ylim(0, 100)
    ax_left.set_title(
        "Unbiased Pass@k Potential Curve", fontsize=11.5, fontweight="bold"
    )
    ax_left.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9.0)

    # 右图：每题 8 次采样答对次数直方图（标出 RL 有效混合组区间）
    hist = metrics["correct_count_histogram"]
    counts = [int(item["correct_count"]) for item in hist]
    examples = [int(item["examples"]) for item in hist]
    n_samples = int(metrics["num_samples_per_example"])
    bar_colors = [
        "#C44E52" if c == 0 else ("#4C72B0" if c == n_samples else "#55A868")
        for c in counts
    ]
    bars = ax_right.bar(
        counts,
        examples,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=0.7,
        zorder=3,
    )
    for bar, ex in zip(bars, examples, strict=True):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2.0,
            ex + 1.8,
            str(ex),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    mixed_pct = 100.0 * float(metrics["effective_group_fraction"])
    zero_var_pct = 100.0 * float(metrics["zero_variance_group_fraction"])
    ax_right.set_xticks(counts)
    ax_right.set_xlabel(
        f"Correct Samples per Question (out of n={n_samples})", fontsize=10.2
    )
    ax_right.set_ylabel("Number of Questions", fontsize=10.5)
    ax_right.set_ylim(0, max(examples) * 1.18)
    ax_right.set_title(
        f"Group Variance Diagnostic: Mixed={mixed_pct:.1f}%, Zero-Var={zero_var_pct:.1f}%",
        fontsize=11.0,
        fontweight="bold",
    )
    from matplotlib.patches import Patch

    ax_right.legend(
        handles=[
            Patch(
                facecolor="#C44E52", edgecolor="#222222", label="All-Wrong (zero-var)"
            ),
            Patch(
                facecolor="#55A868", edgecolor="#222222", label="Mixed (RL/DPO signal)"
            ),
            Patch(
                facecolor="#4C72B0", edgecolor="#222222", label="All-Correct (zero-var)"
            ),
        ],
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.5,
    )

    fig.suptitle(
        "E0.5 Initial Sampling Analysis (500 Questions × 8 Samples)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.84, wspace=0.24)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _moving_average(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0 or window <= 1:
        return arr
    out = np.empty_like(arr)
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = (cumsum[i + 1] - cumsum[start]) / (i - start + 1)
    return out


def plot_dpo_training_dynamics(
    metrics_jsonl: Path,
    output_path: Path,
    *,
    smooth_window: int = 25,
) -> Path:
    """图 5：DPO 训练轨迹（左：Loss 与 Reward Accuracy；右：Margin 与 Chosen/Rejected 同步下移）。"""
    _apply_clean_style()
    steps: list[int] = []
    losses: list[float] = []
    accs: list[float] = []
    margins: list[float] = []
    r_chosen: list[float] = []
    r_rejected: list[float] = []

    with metrics_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "train/loss" not in row or "train/rewards_margin" not in row:
                continue
            step_val = row.get("train/optimizer_step", row.get("optimizer_step"))
            if step_val is None:
                continue
            steps.append(int(step_val))
            losses.append(float(row["train/loss"]))
            accs.append(100.0 * float(row["train/rewards_accuracy"]))
            margins.append(float(row["train/rewards_margin"]))
            r_chosen.append(float(row["train/rewards_chosen"]))
            r_rejected.append(float(row["train/rewards_rejected"]))

    if not steps:
        raise ValueError(f"No DPO training step records found in {metrics_jsonl}")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=200)

    # 左图：DPO Loss 与双轴 Reward Accuracy
    loss_ma = _moving_average(losses, smooth_window)
    acc_ma = _moving_average(accs, smooth_window)
    ax_left.plot(steps, losses, color="#4C72B0", alpha=0.18, linewidth=0.9)
    l1 = ax_left.plot(
        steps,
        loss_ma,
        color="#4C72B0",
        linewidth=2.2,
        label=f"DPO Loss (MA-{smooth_window})",
    )
    ax_left.axhline(
        np.log(2.0),
        color="#888888",
        linestyle=":",
        linewidth=1.2,
        label="ln(2) = 0.693",
    )
    ax_left.set_xlabel("Optimizer Step", fontsize=10.5)
    ax_left.set_ylabel("DPO Loss", fontsize=10.5, color="#4C72B0")
    ax_left.tick_params(axis="y", labelcolor="#4C72B0")
    ax_left.set_title(
        "Loss & Pairwise Reward Accuracy", fontsize=11.5, fontweight="bold"
    )

    ax_acc = ax_left.twinx()
    ax_acc.spines["top"].set_visible(False)
    ax_acc.grid(False)
    l2 = ax_acc.plot(
        steps,
        acc_ma,
        color="#55A868",
        linewidth=2.0,
        linestyle="--",
        label=f"Reward Accuracy % (MA-{smooth_window})",
    )
    ax_acc.set_ylabel("Reward Accuracy (%)", fontsize=10.5, color="#55A868")
    ax_acc.tick_params(axis="y", labelcolor="#55A868")
    ax_acc.set_ylim(40, 85)
    lines = l1 + l2
    ax_left.legend(
        lines,
        [line.get_label() for line in lines],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.8,
    )

    # 右图：隐式奖励 Margin 与 Chosen/Rejected 同步下移（Squeeze）
    ax_right.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1)
    ax_right.plot(
        steps,
        _moving_average(margins, smooth_window),
        color="#55A868",
        linewidth=2.3,
        label="rewards_margin (chosen - rejected)",
    )
    ax_right.plot(
        steps,
        _moving_average(r_chosen, smooth_window),
        color="#4C72B0",
        linewidth=2.1,
        label="rewards_chosen (β·logratio)",
    )
    ax_right.plot(
        steps,
        _moving_average(r_rejected, smooth_window),
        color="#C44E52",
        linewidth=2.1,
        label="rewards_rejected (β·logratio)",
    )
    ax_right.set_xlabel("Optimizer Step", fontsize=10.5)
    ax_right.set_ylabel("Implicit Reward (β · log π/π_ref)", fontsize=10.5)
    ax_right.set_title(
        "Implicit Reward Margin & Chosen/Rejected Squeeze",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_right.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.8)

    fig.suptitle(
        "E1 DPO Training Dynamics (3,697 Mixed Pairs, β=0.1, lr=5e-7)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_grpo_training_dynamics(
    metrics_jsonl: Path,
    output_path: Path,
    *,
    smooth_window: int | None = None,
) -> Path:
    """图 6：GRPO 在线 RL 训练动态（左：在线采样奖励与回答长度；右：Schulman k3 KL 与策略熵）。"""
    _apply_clean_style()
    steps: list[int] = []
    rewards: list[float] = []
    kls: list[float] = []
    entropies: list[float] = []
    lengths: list[float] = []
    last_row: dict[str, Any] = {}

    with metrics_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "train/rollout_step" not in row or "train/reward_mean" not in row:
                continue
            last_row = row
            steps.append(int(row["train/rollout_step"]))
            rewards.append(100.0 * float(row["train/reward_mean"]))
            kls.append(float(row.get("train/kl_mean", 0.0)))
            entropies.append(float(row.get("train/policy_entropy", 0.0)))
            lengths.append(float(row.get("train/mean_response_tokens", 0.0)))

    if not steps:
        raise ValueError(f"No GRPO training step records found in {metrics_jsonl}")

    effective_window = (
        smooth_window
        if smooth_window is not None
        else max(15, min(35, len(steps) // 25))
    )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # 左图：在线采样奖励（%）与平均回答长度（tokens）
    rew_ma = _moving_average(rewards, effective_window)
    len_ma = _moving_average(lengths, effective_window)
    ax_left.plot(steps, rewards, color="#8172B3", alpha=0.16, linewidth=0.8)
    l1 = ax_left.plot(
        steps,
        rew_ma,
        color="#8172B3",
        linewidth=2.3,
        label=f"Online Reward % (MA-{effective_window})",
    )
    ax_left.set_xlabel("Rollout Step (4 prompts × 8 rollouts / step)", fontsize=10.2)
    ax_left.set_ylabel("Online Sample Reward (%)", fontsize=10.5, color="#8172B3")
    ax_left.tick_params(axis="y", labelcolor="#8172B3")
    ax_left.set_ylim(25, 85)
    ax_left.set_title(
        "Online Sample Accuracy & Response Length", fontsize=11.5, fontweight="bold"
    )

    ax_len = ax_left.twinx()
    ax_len.spines["top"].set_visible(False)
    ax_len.grid(False)
    l2 = ax_len.plot(
        steps,
        len_ma,
        color="#DD8452",
        linewidth=2.0,
        linestyle="--",
        label=f"Mean Response Tokens (MA-{effective_window})",
    )
    ax_len.set_ylabel("Mean Response Length (tokens)", fontsize=10.5, color="#DD8452")
    ax_len.tick_params(axis="y", labelcolor="#DD8452")
    ax_len.set_ylim(200, 380)
    lines_l = l1 + l2
    ax_left.legend(
        lines_l,
        [ln.get_label() for ln in lines_l],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.6,
    )

    # 右图：Schulman k3 KL 散度与策略熵（nats）
    kl_ma = _moving_average(kls, effective_window)
    ent_ma = _moving_average(entropies, effective_window)
    r1 = ax_right.plot(
        steps,
        kl_ma,
        color="#C44E52",
        linewidth=2.2,
        label=f"Schulman k3 KL (MA-{effective_window})",
    )
    ax_right.set_xlabel("Rollout Step", fontsize=10.2)
    ax_right.set_ylabel("Per-Token KL (nats)", fontsize=10.5, color="#C44E52")
    ax_right.tick_params(axis="y", labelcolor="#C44E52")
    ax_right.set_title(
        "KL Divergence & Policy Entropy", fontsize=11.5, fontweight="bold"
    )

    ax_ent = ax_right.twinx()
    ax_ent.spines["top"].set_visible(False)
    ax_ent.grid(False)
    r2 = ax_ent.plot(
        steps,
        ent_ma,
        color="#4C72B0",
        linewidth=2.1,
        linestyle="--",
        label=f"Policy Entropy (MA-{effective_window})",
    )
    ax_ent.set_ylabel("Response Token Entropy (nats)", fontsize=10.5, color="#4C72B0")
    ax_ent.tick_params(axis="y", labelcolor="#4C72B0")
    ax_ent.set_ylim(0.10, 0.42)
    lines_r = r1 + r2
    ax_right.legend(
        lines_r,
        [ln.get_label() for ln in lines_r],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.6,
    )

    total_steps = steps[-1]
    total_gens = last_row.get("cost/rollout_generations")
    total_opt_steps = last_row.get("train/optimizer_step")
    subtitle_parts = [f"{total_steps:,} Rollout Steps"]
    if isinstance(total_gens, (int, float)) and total_gens > 0:
        subtitle_parts.append(f"{int(total_gens):,} Generations")
    if isinstance(total_opt_steps, (int, float)) and total_opt_steps > 0:
        subtitle_parts.append(f"{int(total_opt_steps):,} Opt Steps")
    fig.suptitle(
        f"E1 GRPO Online RL Dynamics ({', '.join(subtitle_parts)})",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.84, wspace=0.34)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_ppo_training_dynamics(
    metrics_jsonl: Path,
    output_path: Path,
    *,
    smooth_window: int | None = None,
) -> Path:
    """图 7：PPO Actor-Critic 训练动态（左：在线采样奖励与 Critic 解释方差；右：价值损失与 KL）。"""
    _apply_clean_style()
    steps: list[int] = []
    rewards: list[float] = []
    evs: list[float] = []
    v_losses: list[float] = []
    kls: list[float] = []
    last_row: dict[str, Any] = {}

    with metrics_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "train/rollout_step" not in row or "train/explained_variance" not in row:
                continue
            last_row = row
            steps.append(int(row["train/rollout_step"]))
            rewards.append(100.0 * float(row["train/reward_mean"]))
            evs.append(float(row["train/explained_variance"]))
            v_losses.append(float(row.get("train/value_loss", 0.0)))
            kls.append(float(row.get("train/kl_mean", 0.0)))

    if not steps:
        raise ValueError(f"No PPO training step records found in {metrics_jsonl}")

    effective_window = (
        smooth_window
        if smooth_window is not None
        else max(15, min(35, len(steps) // 25))
    )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # 左图：在线采样奖励（%）与 Critic 解释方差（Explained Variance）
    rew_ma = _moving_average(rewards, effective_window)
    ev_ma = _moving_average(evs, effective_window)
    ax_left.plot(steps, rewards, color="#CCB974", alpha=0.18, linewidth=0.8)
    l1 = ax_left.plot(
        steps,
        rew_ma,
        color="#B09B3B",
        linewidth=2.3,
        label=f"Online Reward % (MA-{effective_window})",
    )
    ax_left.set_xlabel("Rollout Step (4 prompts × 8 rollouts / step)", fontsize=10.2)
    ax_left.set_ylabel("Online Sample Reward (%)", fontsize=10.5, color="#8C7A2B")
    ax_left.tick_params(axis="y", labelcolor="#8C7A2B")
    ax_left.set_ylim(25, 85)
    ax_left.set_title(
        "Online Reward & Critic Explained Variance", fontsize=11.5, fontweight="bold"
    )

    ax_ev = ax_left.twinx()
    ax_ev.spines["top"].set_visible(False)
    ax_ev.grid(False)
    ax_ev.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
    l2 = ax_ev.plot(
        steps,
        ev_ma,
        color="#2E8B57",
        linewidth=2.1,
        linestyle="--",
        label=f"Critic Explained Variance (MA-{effective_window})",
    )
    ax_ev.set_ylabel("Explained Variance (EV)", fontsize=10.5, color="#2E8B57")
    ax_ev.tick_params(axis="y", labelcolor="#2E8B57")
    ax_ev.set_ylim(-0.08, 0.38)
    lines_l = l1 + l2
    ax_left.legend(
        lines_l,
        [ln.get_label() for ln in lines_l],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.6,
    )

    # 右图：Critic Value MSE Loss 与 Schulman k3 KL
    vl_ma = _moving_average(v_losses, effective_window)
    kl_ma = _moving_average(kls, effective_window)
    r1 = ax_right.plot(
        steps,
        vl_ma,
        color="#4C72B0",
        linewidth=2.2,
        label=f"Critic Value Loss (MA-{effective_window})",
    )
    ax_right.set_xlabel("Rollout Step", fontsize=10.2)
    ax_right.set_ylabel("Value Loss (0.5 · MSE)", fontsize=10.5, color="#4C72B0")
    ax_right.tick_params(axis="y", labelcolor="#4C72B0")
    ax_right.set_title(
        "Critic Value Loss & KL Divergence", fontsize=11.5, fontweight="bold"
    )

    ax_kl = ax_right.twinx()
    ax_kl.spines["top"].set_visible(False)
    ax_kl.grid(False)
    r2 = ax_kl.plot(
        steps,
        kl_ma,
        color="#C44E52",
        linewidth=2.1,
        linestyle="--",
        label=f"Schulman k3 KL (MA-{effective_window})",
    )
    ax_kl.set_ylabel("Per-Token KL (nats)", fontsize=10.5, color="#C44E52")
    ax_kl.tick_params(axis="y", labelcolor="#C44E52")
    lines_r = r1 + r2
    ax_right.legend(
        lines_r,
        [ln.get_label() for ln in lines_r],
        loc="center right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.6,
    )

    total_steps = steps[-1]
    total_gens = last_row.get("cost/rollout_generations")
    total_opt_steps = last_row.get("train/optimizer_step")
    subtitle_parts = [f"{total_steps:,} Rollout Steps"]
    if isinstance(total_gens, (int, float)) and total_gens > 0:
        subtitle_parts.append(f"{int(total_gens):,} Generations")
    if isinstance(total_opt_steps, (int, float)) and total_opt_steps > 0:
        subtitle_parts.append(f"{int(total_opt_steps):,} Opt Steps")
    fig.suptitle(
        f"E4 PPO Actor-Critic Dynamics ({', '.join(subtitle_parts)})",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.84, wspace=0.34)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_dapo_training_dynamics(
    metrics_jsonl: Path,
    output_path: Path,
    *,
    smooth_window: int | None = None,
) -> Path:
    """图 8：DAPO 等预算动态采样训练轨迹（左：在线采样奖励冲顶与长度收敛；右：无 KL 下熵收缩与 Clip-Higher）。"""
    _apply_clean_style()
    steps: list[int] = []
    rewards: list[float] = []
    lengths: list[float] = []
    upd_steps: list[int] = []
    entropies: list[float] = []
    clips_all: list[float] = []
    clips_high: list[float] = []
    last_row: dict[str, Any] = {}

    with metrics_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if "train/rollout_step" not in row or "train/reward_mean" not in row:
                continue
            last_row = row
            step = int(row["train/rollout_step"])
            steps.append(step)
            rewards.append(100.0 * float(row["train/reward_mean"]))
            lengths.append(float(row.get("train/mean_response_tokens", 0.0)))
            if "train/policy_entropy" in row:
                upd_steps.append(step)
                entropies.append(float(row["train/policy_entropy"]))
                clips_all.append(100.0 * float(row.get("train/clip_fraction", 0.0)))
                clips_high.append(
                    100.0 * float(row.get("train/clip_high_fraction", 0.0))
                )

    if not steps or not upd_steps:
        raise ValueError(f"No DAPO training step records found in {metrics_jsonl}")

    effective_window = (
        smooth_window
        if smooth_window is not None
        else max(15, min(35, len(steps) // 25))
    )
    upd_window = max(10, min(25, len(upd_steps) // 20))

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # 左图：在线采样奖励（%）冲上 63.8% 与平均回答长度收敛
    rew_ma = _moving_average(rewards, effective_window)
    len_ma = _moving_average(lengths, effective_window)
    ax_left.plot(steps, rewards, color="#E17C05", alpha=0.16, linewidth=0.8)
    l1 = ax_left.plot(
        steps,
        rew_ma,
        color="#E17C05",
        linewidth=2.3,
        label=f"Online Reward % (MA-{effective_window})",
    )
    ax_left.set_xlabel("Rollout Step (29,600 Equal-Budget Generations)", fontsize=10.2)
    ax_left.set_ylabel("Online Sample Reward (%)", fontsize=10.5, color="#B86200")
    ax_left.tick_params(axis="y", labelcolor="#B86200")
    ax_left.set_ylim(25, 85)
    ax_left.set_title(
        "Online Reward Surge & Length Tightening (token_mean)",
        fontsize=11.2,
        fontweight="bold",
    )

    ax_len = ax_left.twinx()
    ax_len.spines["top"].set_visible(False)
    ax_len.grid(False)
    l2 = ax_len.plot(
        steps,
        len_ma,
        color="#4C72B0",
        linewidth=2.0,
        linestyle="--",
        label=f"Mean Response Tokens (MA-{effective_window})",
    )
    ax_len.set_ylabel("Mean Response Length (tokens)", fontsize=10.5, color="#4C72B0")
    ax_len.tick_params(axis="y", labelcolor="#4C72B0")
    ax_len.set_ylim(200, 380)
    lines_l = l1 + l2
    ax_left.legend(
        lines_l,
        [ln.get_label() for ln in lines_l],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.6,
    )

    # 右图：无 KL 锚定下的策略熵收缩 vs Clip-Higher 触发率
    ent_ma = _moving_average(entropies, upd_window)
    clip_ma = _moving_average(clips_all, upd_window)
    clip_hi_ma = _moving_average(clips_high, upd_window)
    r1 = ax_right.plot(
        upd_steps,
        ent_ma,
        color="#C44E52",
        linewidth=2.2,
        label=f"Policy Entropy (kl_beta=0, MA-{upd_window})",
    )
    ax_right.set_xlabel("Rollout Step (Dynamic Mixed-Batch Updates)", fontsize=10.2)
    ax_right.set_ylabel("Response Token Entropy (nats)", fontsize=10.5, color="#C44E52")
    ax_right.tick_params(axis="y", labelcolor="#C44E52")
    ax_right.set_ylim(0.05, 0.35)
    ax_right.set_title(
        "Entropy Contraction (kl_beta=0) & Clip-Higher",
        fontsize=11.2,
        fontweight="bold",
    )

    ax_clip = ax_right.twinx()
    ax_clip.spines["top"].set_visible(False)
    ax_clip.grid(False)
    r2 = ax_clip.plot(
        upd_steps,
        clip_ma,
        color="#55A868",
        linewidth=1.9,
        linestyle="--",
        label=f"Total Clip % (MA-{upd_window})",
    )
    r3 = ax_clip.plot(
        upd_steps,
        clip_hi_ma,
        color="#8172B3",
        linewidth=1.8,
        linestyle=":",
        label=f"Clip-High (>1.28) % (MA-{upd_window})",
    )
    ax_clip.set_ylabel("Clipped Token Share (%)", fontsize=10.5, color="#2E6B40")
    ax_clip.tick_params(axis="y", labelcolor="#2E6B40")
    lines_r = r1 + r2 + r3
    ax_right.legend(
        lines_r,
        [ln.get_label() for ln in lines_r],
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        fontsize=8.3,
    )

    total_steps = steps[-1]
    total_gens = last_row.get("cost/rollout_generations")
    total_opt_steps = last_row.get("train/optimizer_step")
    subtitle_parts = [f"{total_steps:,} Rollout Chunks"]
    if isinstance(total_gens, (int, float)) and total_gens > 0:
        subtitle_parts.append(f"{int(total_gens):,} Gens")
    if isinstance(total_opt_steps, (int, float)) and total_opt_steps > 0:
        subtitle_parts.append(f"{int(total_opt_steps):,} Dynamic Opt Steps")
    fig.suptitle(
        f"E4 DAPO Dynamics ({', '.join(subtitle_parts)})",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.84, wspace=0.34)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_report_plots(
    entries: Sequence[tuple[dict[str, Any], EvaluationRecord]],
    plots_dir: Path,
    *,
    sampling_entry: dict[str, Any] | None = None,
    difficulty_map: dict[str, str] | None = None,
    dpo_metrics_jsonl: Path | None = None,
    grpo_metrics_jsonl: Path | None = None,
    ppo_metrics_jsonl: Path | None = None,
    dapo_metrics_jsonl: Path | None = None,
) -> dict[str, Path]:
    """一键生成当前已登记实验的全部 PNG 图表并返回文件路径字典。"""
    generated: dict[str, Path] = {}
    pass_at_8_pct: float | None = None
    if sampling_entry is not None:
        pass_map = sampling_entry.get("sampling_metrics", {}).get("pass_at_k", {})
        if "8" in pass_map:
            pass_at_8_pct = 100.0 * float(pass_map["8"])

    generated["overall_accuracy"] = plot_overall_accuracy(
        entries,
        plots_dir / "overall_accuracy_vs_passk.png",
        initial_pass_at_8_pct=pass_at_8_pct,
    )
    generated["outcomes_and_length"] = plot_outcomes_and_length(
        entries,
        plots_dir / "outcomes_and_length.png",
    )

    if difficulty_map is not None:
        generated["difficulty_stratification"] = plot_difficulty_stratification(
            entries,
            difficulty_map,
            plots_dir / "difficulty_stratified_accuracy.png",
        )

    if sampling_entry is not None:
        initial_greedy = next(
            (
                100.0 * rec.statistics["greedy_accuracy"]
                for entry, rec in entries
                if entry["algorithm"] == "Initial"
            ),
            None,
        )
        generated["initial_pass_at_k"] = plot_initial_pass_at_k(
            sampling_entry,
            plots_dir / "initial_pass_at_k.png",
            greedy_accuracy_pct=initial_greedy,
        )

    if dpo_metrics_jsonl is not None and dpo_metrics_jsonl.exists():
        generated["dpo_training_dynamics"] = plot_dpo_training_dynamics(
            dpo_metrics_jsonl,
            plots_dir / "dpo_training_dynamics.png",
        )

    if grpo_metrics_jsonl is not None and grpo_metrics_jsonl.exists():
        generated["grpo_training_dynamics"] = plot_grpo_training_dynamics(
            grpo_metrics_jsonl,
            plots_dir / "grpo_training_dynamics.png",
        )

    if ppo_metrics_jsonl is not None and ppo_metrics_jsonl.exists():
        generated["ppo_training_dynamics"] = plot_ppo_training_dynamics(
            ppo_metrics_jsonl,
            plots_dir / "ppo_training_dynamics.png",
        )

    if dapo_metrics_jsonl is not None and dapo_metrics_jsonl.exists():
        generated["dapo_training_dynamics"] = plot_dapo_training_dynamics(
            dapo_metrics_jsonl,
            plots_dir / "dapo_training_dynamics.png",
        )

    return generated
