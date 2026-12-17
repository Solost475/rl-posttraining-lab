"""E6 最终盲测（GSM8K test 1,319 题 + MATH-500）统计检验与高清 PNG 出图模块。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from monitor.experiments import EvaluationRecord
from monitor.plots import METHOD_COLORS, METHOD_ORDER


def mcnemar_exact_two_sided(improved: int, regressed: int) -> float:
    """精确双侧 McNemar 检验（二项分布），基于对数阶乘避免 n 较大时整数溢出。"""
    n = improved + regressed
    if n <= 0:
        return 1.0
    k = min(improved, regressed)
    log_denom = n * math.log(2.0)
    tail = sum(
        math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        )
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * tail)


def paired_test_comparison(
    reference: EvaluationRecord, candidate: EvaluationRecord
) -> dict[str, Any]:
    """按唯一题号配对比较两次同基准最终测试结果，并附精确双侧 McNemar p 值。"""
    ref_map = {
        str(s["id"]): int(s["verification"]["reward"]) for s in reference.samples
    }
    cand_map = {
        str(s["id"]): int(s["verification"]["reward"]) for s in candidate.samples
    }
    if set(ref_map) != set(cand_map):
        raise ValueError("Paired test comparison requires identical question ID sets")
    improved = 0
    regressed = 0
    for qid, r_val in ref_map.items():
        c_val = cand_map[qid]
        if r_val == 0 and c_val == 1:
            improved += 1
        elif r_val == 1 and c_val == 0:
            regressed += 1
    total = len(ref_map)
    delta_pp = 100.0 * (improved - regressed) / total if total else 0.0
    return {
        "examples": total,
        "improved": improved,
        "regressed": regressed,
        "unchanged": total - improved - regressed,
        "delta_pp": delta_pp,
        "mcnemar_p": mcnemar_exact_two_sided(improved, regressed),
    }


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[order[pos]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom == 0.0:
        return None
    return float((xc * yc).sum() / denom)


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def _apply_style() -> None:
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


def _method_color(algorithm: str, fallback_idx: int) -> str:
    if algorithm in METHOD_COLORS:
        return METHOD_COLORS[algorithm]
    palette = ("#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974", "#64B5CD")
    return palette[fallback_idx % len(palette)]


def sort_algorithms(algorithms: Sequence[str]) -> list[str]:
    order = {name: idx for idx, name in enumerate(METHOD_ORDER)}
    return sorted(algorithms, key=lambda a: (order.get(a, len(METHOD_ORDER)), a))


def plot_gsm8k_val_vs_test(
    rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """图 E6-1：10 组方法在冻结验证集（500 题）与封存测试集（1,319 题）上的并排柱状图。"""
    _apply_style()
    ordered = [r for r in rows if r.get("gsm8k_test_pct") is not None]
    labels = [str(r["algorithm"]) for r in ordered]
    val_vals = [float(r["gsm8k_val_pct"]) for r in ordered]
    test_vals = [float(r["gsm8k_test_pct"]) for r in ordered]
    test_low = [
        max(0.0, float(r["gsm8k_test_pct"]) - float(r["gsm8k_test_ci_low_pct"]))
        for r in ordered
    ]
    test_high = [
        max(0.0, float(r["gsm8k_test_ci_high_pct"]) - float(r["gsm8k_test_pct"]))
        for r in ordered
    ]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(11.0, 1.25 * len(labels)), 5.6), dpi=200)
    b_val = ax.bar(
        x - width / 2,
        val_vals,
        width=width,
        color="#9EB9E3",
        edgecolor="#222222",
        linewidth=0.75,
        label="GSM8K Val (n=500, bs=1 greedy)",
        zorder=3,
    )
    b_test = ax.bar(
        x + width / 2,
        test_vals,
        width=width,
        color=[_method_color(lbl, i) for i, lbl in enumerate(labels)],
        edgecolor="#222222",
        linewidth=0.85,
        yerr=[test_low, test_high],
        capsize=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        label="GSM8K Final Test (n=1,319, sealed --final)",
        zorder=3,
    )

    init_test = next(
        (float(r["gsm8k_test_pct"]) for r in ordered if r["algorithm"] == "Initial"),
        None,
    )
    if init_test is not None:
        ax.axhline(
            init_test,
            color="#4C72B0",
            linestyle=":",
            linewidth=1.3,
            alpha=0.85,
            label=f"Initial Test Baseline ({init_test:.2f}%)",
            zorder=2,
        )

    for bar, val in zip(b_val, val_vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#444444",
        )
    for idx, (bar, val) in enumerate(zip(b_test, test_vals, strict=True)):
        top = val + test_high[idx]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.9,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold", rotation=18)
    ax.set_ylabel("Greedy Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 88)
    ax.set_title(
        "E6 Final Blind Evaluation: GSM8K Val (500) vs Sealed Test (1,319)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.0)
    fig.text(
        0.5,
        0.01,
        "Test error bars: 95% Wilson CI (n=1,319). Shared Initial: Qwen2.5-0.5B-Instruct (max_new_tokens=512).",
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


def plot_math500_accuracy(
    rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """图 E6-2：10 组方法在跨域 MATH-500（竞赛数学）上的零样本迁移准确率。"""
    _apply_style()
    ordered = [r for r in rows if r.get("math500_pct") is not None]
    labels = [str(r["algorithm"]) for r in ordered]
    accs = [float(r["math500_pct"]) for r in ordered]
    yerr_low = [
        max(0.0, float(r["math500_pct"]) - float(r["math500_ci_low_pct"]))
        for r in ordered
    ]
    yerr_high = [
        max(0.0, float(r["math500_ci_high_pct"]) - float(r["math500_pct"]))
        for r in ordered
    ]
    init_acc = next(
        (float(r["math500_pct"]) for r in ordered if r["algorithm"] == "Initial"),
        None,
    )

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(10.5, 1.15 * len(labels)), 5.3), dpi=200)
    bars = ax.bar(
        x,
        accs,
        width=0.58,
        color=[_method_color(lbl, i) for i, lbl in enumerate(labels)],
        edgecolor="#222222",
        linewidth=0.85,
        yerr=[yerr_low, yerr_high],
        capsize=3.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
        zorder=3,
    )
    if init_acc is not None:
        ax.axhline(
            init_acc,
            color="#4C72B0",
            linestyle=":",
            linewidth=1.4,
            label=f"Initial MATH-500 Baseline ({init_acc:.1f}%)",
            zorder=2,
        )
    ymax = max(accs) + max(yerr_high) + 12.0 if accs else 60.0
    for idx, (bar, acc, lbl) in enumerate(zip(bars, accs, labels, strict=True)):
        top = acc + yerr_high[idx]
        delta_txt = ""
        if init_acc is not None and lbl != "Initial":
            delta_txt = f"\n({acc - init_acc:+.1f} pp)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.9,
            f"{acc:.1f}%{delta_txt}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold", rotation=18)
    ax.set_ylabel("Greedy Accuracy (%)", fontsize=11)
    ax.set_ylim(0, min(100.0, max(50.0, ymax)))
    ax.set_title(
        "E6 Cross-Domain Transfer: MATH-500 (Trained Only on GSM8K)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    if init_acc is not None:
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=9.2)
    fig.text(
        0.5,
        0.01,
        "Symbolic grading via math-verify; max_new_tokens=1,024; 95% Wilson CI (n=500).",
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


def plot_math500_level_heatmap(
    level_matrix: dict[str, dict[str, float]],
    level_counts: dict[str, int],
    output_path: Path,
) -> Path:
    """图 E6-3：MATH-500 Level 1–5 跨方法准确率热力图。"""
    _apply_style()
    algos = sort_algorithms(list(level_matrix.keys()))
    levels = sorted(level_counts.keys(), key=int)
    data = np.array(
        [[level_matrix[a].get(lvl, 0.0) for lvl in levels] for a in algos],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(8.6, max(4.8, 0.52 * len(algos) + 1.8)), dpi=200)
    ax.grid(False)
    im = ax.imshow(
        data, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(70.0, float(data.max()))
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Accuracy (%)", fontsize=10)

    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels(
        [f"Level {lvl}\n(n={level_counts[lvl]})" for lvl in levels],
        fontsize=9.8,
        fontweight="bold",
    )
    ax.set_yticks(np.arange(len(algos)))
    ax.set_yticklabels(algos, fontsize=10.0, fontweight="bold")

    threshold = 0.55 * float(im.norm.vmax)
    for r_idx in range(len(algos)):
        for c_idx in range(len(levels)):
            val = data[r_idx, c_idx]
            ax.text(
                c_idx,
                r_idx,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=9.0,
                fontweight="bold",
                color="white" if val >= threshold else "#1A1A1A",
            )

    ax.set_title(
        "MATH-500 Accuracy by Difficulty Level (Level 1 = Easiest, Level 5 = Hardest)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_generalization_scatter(
    rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> Path:
    """图 E6-4：双联泛化散点图（左：GSM8K Val vs Test；右：GSM8K Test vs MATH-500）。"""
    _apply_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200)
    leader = {
        "arrowstyle": "-",
        "color": "#777777",
        "lw": 0.75,
        "shrinkA": 0,
        "shrinkB": 4,
    }

    # 为密集聚类点显式配置偏移与对齐方向，避免 13 个方法标签互相遮挡。
    left_offsets: dict[str, tuple[float, float, str]] = {
        "SFT": (10, -2, "left"),
        "RSFT-Matched": (-12, -16, "right"),
        "RSFT": (-12, 16, "right"),
        "Initial": (-2, -24, "center"),
        "DPO": (4, -24, "center"),
        "RLOO": (-18, 6, "right"),
        "Dr.GRPO": (20, -24, "left"),
        "DAPO": (-12, 22, "right"),
        "DAPO v2": (-22, -16, "right"),
        "DAPO-KL": (12, -22, "left"),
        "DAPO-KL v2": (20, -2, "left"),
        "GRPO": (-2, 26, "center"),
        "PPO": (14, 18, "left"),
    }
    right_offsets: dict[str, tuple[float, float, str]] = {
        "SFT": (10, -2, "left"),
        "RSFT-Matched": (-12, -16, "right"),
        "RSFT": (-22, -6, "right"),
        "Initial": (-14, 14, "right"),
        "DPO": (-6, 18, "center"),
        "RLOO": (0, -20, "center"),
        "Dr.GRPO": (-12, -16, "right"),
        "DAPO": (-4, -22, "center"),
        "DAPO v2": (-18, 12, "right"),
        "DAPO-KL": (-14, 16, "right"),
        "DAPO-KL v2": (14, 16, "left"),
        "PPO": (16, 10, "left"),
        "GRPO": (16, -8, "left"),
    }

    # 左图：GSM8K Val-500 vs Test-1319
    both_gsm = [
        r
        for r in rows
        if r.get("gsm8k_val_pct") is not None and r.get("gsm8k_test_pct") is not None
    ]
    if both_gsm:
        xs = [float(r["gsm8k_val_pct"]) for r in both_gsm]
        ys = [float(r["gsm8k_test_pct"]) for r in both_gsm]
        lo = min(min(xs), min(ys)) - 4.0
        hi = max(max(xs), max(ys)) + 7.5
        ax_l.plot(
            [lo, hi],
            [lo, hi],
            linestyle="--",
            color="#888888",
            linewidth=1.2,
            label="y = x (no shift)",
            zorder=1,
        )
        init_row = next((r for r in both_gsm if r["algorithm"] == "Initial"), None)
        if init_row is not None:
            shift = float(init_row["gsm8k_test_pct"]) - float(init_row["gsm8k_val_pct"])
            ax_l.plot(
                [lo, hi],
                [lo + shift, hi + shift],
                linestyle=":",
                color="#4C72B0",
                linewidth=1.2,
                label=f"y = x {shift:+.1f} pp (Initial shift)",
                zorder=1,
            )
        for idx, r in enumerate(both_gsm):
            algo = str(r["algorithm"])
            xv = float(r["gsm8k_val_pct"])
            yv = float(r["gsm8k_test_pct"])
            ax_l.scatter(
                xv,
                yv,
                s=95,
                color=_method_color(algo, idx),
                edgecolors="#222222",
                linewidth=0.9,
                zorder=4,
            )
            dx, dy, ha = left_offsets.get(algo, (8, 8 if idx % 2 == 0 else -12, "left"))
            ax_l.annotate(
                algo,
                (xv, yv),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va="center",
                fontsize=8.1,
                fontweight="bold",
                arrowprops=leader,
                zorder=5,
            )
        rho = spearman_rho(xs, ys)
        pr = pearson_r(xs, ys)
        stat_str = (
            f"Spearman ρ = {rho:.3f}, Pearson r = {pr:.3f}"
            if rho is not None and pr is not None
            else ""
        )
        ax_l.set_xlim(lo, hi)
        ax_l.set_ylim(lo, hi)
        ax_l.set_xlabel("GSM8K Validation Accuracy (%, n=500)", fontsize=10.5)
        ax_l.set_ylabel("GSM8K Final Test Accuracy (%, n=1,319)", fontsize=10.5)
        ax_l.set_title(
            f"In-Domain Generalization: Val vs Test\n{stat_str}",
            fontsize=11.0,
            fontweight="bold",
        )
        ax_l.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)

    # 右图：GSM8K Test-1319 vs MATH-500
    both_xd = [
        r
        for r in rows
        if r.get("gsm8k_test_pct") is not None and r.get("math500_pct") is not None
    ]
    if both_xd:
        xs2 = [float(r["gsm8k_test_pct"]) for r in both_xd]
        ys2 = [float(r["math500_pct"]) for r in both_xd]
        for idx, r in enumerate(both_xd):
            algo = str(r["algorithm"])
            xv = float(r["gsm8k_test_pct"])
            yv = float(r["math500_pct"])
            ax_r.scatter(
                xv,
                yv,
                s=95,
                color=_method_color(algo, idx),
                edgecolors="#222222",
                linewidth=0.9,
                zorder=4,
            )
            dx, dy, ha = right_offsets.get(
                algo, (8, 8 if idx % 2 == 0 else -12, "left")
            )
            ax_r.annotate(
                algo,
                (xv, yv),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va="center",
                fontsize=8.1,
                fontweight="bold",
                arrowprops=leader,
                zorder=5,
            )
        rho2 = spearman_rho(xs2, ys2)
        pr2 = pearson_r(xs2, ys2)
        stat2 = (
            f"Spearman ρ = {rho2:.3f}, Pearson r = {pr2:.3f}"
            if rho2 is not None and pr2 is not None
            else ""
        )
        ax_r.set_xlim(min(xs2) - 2.5, max(xs2) + 4.8)
        ax_r.set_ylim(min(ys2) - 2.5, max(ys2) + 3.6)
        ax_r.set_xlabel("GSM8K Final Test Accuracy (%, n=1,319)", fontsize=10.5)
        ax_r.set_ylabel("MATH-500 Cross-Domain Accuracy (%, n=500)", fontsize=10.5)
        ax_r.set_title(
            f"Out-of-Domain Transfer: GSM8K Test vs MATH-500\n{stat2}",
            fontsize=11.0,
            fontweight="bold",
        )

    fig.suptitle(
        "E6 Generalization Analysis: Ranking Consistency & Cross-Domain Transfer",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.82, wspace=0.25)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path
