"""Generate visual charts for Suites 2, 3, 4A, and 4B of the Qwen4-35B-A3B Reference Pack.

Outputs:
  - charts/long_context_scaling.png  (24K -> 755K TTFT, Decode TPS, Accuracy, Cost)
  - charts/cache_and_agent.png       (Explicit/Implicit Cache 94% savings + Multimodal/Suite cost breakdown)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PROJECT_ROOT

plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = PROJECT_ROOT / "charts"


def plot_long_context(lc_data: dict[str, Any], out_png: Path) -> None:
    runs = [r for r in lc_data.get("runs", []) if not r.get("error")]
    if not runs:
        return

    toks_k = [r["actual_prompt_tokens"] / 1000.0 for r in runs]
    labels = [f"{t:.0f}K" for t in toks_k]
    ttft_s = [r["ttft_any_ms"] / 1000.0 for r in runs]
    tps = [r["decode_tps"] for r in runs]
    costs_krw = [r["cost_usd"] * 1400.0 for r in runs]
    accs = [r["score"] * 100.0 for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Qwen4-35B-A3B (Gated DeltaNet + QSA) — 24K to 755K Long-Context Stress Test",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: TTFT Prefill Scaling + 7/7 Accuracy badges
    x = np.arange(len(runs))
    bars = ax1.bar(x, ttft_s, width=0.52, color="#3B82F6", edgecolor="#1E3A8A", alpha=0.88, label="TTFT / Prefill (s)")
    ax1.plot(x, ttft_s, color="#0F172A", marker="o", linewidth=2, markersize=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_xlabel("Actual Prompt Context Length (tokens)")
    ax1.set_ylabel("Time to First Token / Prefill (s)")
    ax1.set_ylim(0, max(ttft_s) * 1.28)
    ax1.set_title("1. Prefill Latency & Multi-Needle Accuracy (10%/50%/90% + Sum)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, t_val, acc in zip(bars, ttft_s, accs):
        badge = "7/7 PASS" if acc >= 99.9 else f"{acc:.0f}%"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            t_val + max(ttft_s) * 0.03,
            f"{t_val:.1f}s\n({badge})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065F46" if acc >= 99.9 else "#991B1B",
        )

    # Panel 2: Decode TPS stability (flat!) + Cost in KRW
    color_tps = "#10B981"
    color_cost = "#F59E0B"
    ax2.plot(x, tps, color=color_tps, marker="s", linewidth=2.6, markersize=8, label="Decode Speed (tok/s)")
    ax2.fill_between(x, [min(tps) * 0.85] * len(x), tps, color=color_tps, alpha=0.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_xlabel("Actual Prompt Context Length (tokens)")
    ax2.set_ylabel("Decode Speed (tokens/sec)", color="#047857", fontweight="bold")
    ax2.set_ylim(0, max(tps) * 1.38)
    ax2.set_title("2. Flat Decode Speed (QSA 2K Budget) vs Cost per Call")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(tps):
        ax2.text(i, v + 8, f"{v:.1f} tok/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#047857")

    ax2_r = ax2.twinx()
    ax2_r.bar(x, costs_krw, width=0.36, color=color_cost, alpha=0.45, edgecolor="#B45309", label="Cost per Call (KRW)")
    ax2_r.set_ylabel("Cost per Call (KRW, 1 USD = 1,400 KRW)", color="#B45309", fontweight="bold")
    ax2_r.set_ylim(0, max(costs_krw) * 2.15)
    for i, c in enumerate(costs_krw):
        ax2_r.text(i, c + max(costs_krw) * 0.035, f"{c:.1f}원", ha="center", va="bottom", fontsize=8.5, color="#92400E", fontweight="bold")

    lines1, labs1 = ax2.get_legend_handles_labels()
    lines2, labs2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labs1 + labs2, loc="upper left", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_cache_and_suites(ac_data: dict[str, Any], mm_data: dict[str, Any], out_png: Path) -> None:
    exp_runs = ac_data["explicit_cache"]["runs"]
    imp_runs = ac_data["implicit_cache"]["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Qwen4-35B-A3B — Context Caching (93.8% Cost Cut) & Full Reference Pack Economics",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Explicit Cache Call 1..4 Cost vs Uncached Baseline
    x = np.arange(len(exp_runs))
    actual_milli = [r["cost_actual_usd"] * 1000.0 for r in exp_runs]
    uncached_milli = [r["cost_uncached_equiv_usd"] * 1000.0 for r in exp_runs]
    w = 0.36
    b1 = ax1.bar(x - w / 2, uncached_milli, width=w, color="#CBD5E1", edgecolor="#475569", label="Without Cache (milli-USD)")
    b2 = ax1.bar(x + w / 2, actual_milli, width=w, color=["#F97316", "#10B981", "#10B981", "#10B981"], edgecolor="#0F172A", label="Explicit Cache Actual (5m TTL)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Call #{i+1}\n({'Write' if i==0 else 'Hit 99.8%'})" for i in range(len(exp_runs))], fontweight="bold")
    ax1.set_ylabel("Cost per 18.3K-Token Query (milli-USD = $0.001)")
    ax1.set_ylim(0, max(actual_milli + uncached_milli) * 1.28)
    ax1.set_title("1. Explicit Context Cache (18.3K Prefix): Write vs 99.8% Hit")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)
    for i, bar in enumerate(b2):
        h = bar.get_height()
        lbl = f"${exp_runs[i]['cost_actual_usd']:.5f}\n({'+25% write' if i==0 else '-' + str(exp_runs[i]['savings_pct']) + '%'})"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.04, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Multimodal + Agentic + Effort Benchmark Unit Costs (KRW)
    items = [
        ("JSON Schema\n(strict)", 0.00002 * 1400, "#38BDF8"),
        ("Base64 차트\n12/12 OCR", 0.00027 * 1400, "#38BDF8"),
        ("기하학 비전\n(high 정답)", 0.00031 * 1400, "#3B82F6"),
        ("고해상도 차트\n(16K img tok)", 0.00130 * 1400, "#3B82F6"),
        ("비디오 이해\n(25.5K vid tok)", 0.00216 * 1400, "#6366F1"),
        ("6턴 에이전트\n(preserve=True)", ac_data["agent_tool_calling"]["preserve_true"]["total_cost_usd"] * 1400, "#8B5CF6"),
        ("189K 초장문\n(7/7 PASS)", 0.01141 * 1400, "#10B981"),
        ("755K 초장문\n(7/7 PASS)", 0.04533 * 1400, "#059669"),
    ]
    y_pos = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars2 = ax2.barh(y_pos, vals, color=cols, edgecolor="#1E293B", height=0.62)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Actual Measured Cost per Run (KRW, 1 USD = 1,400 KRW)")
    ax2.set_xlim(0, max(vals) * 1.28)
    ax2.set_title("2. Real-World Workload Cost on QwenCloud (KRW)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, v in zip(bars2, vals):
        ax2.text(v + max(vals) * 0.018, bar.get_y() + bar.get_height() / 2, f"{v:.2f}원", va="center", ha="left", fontsize=8.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    lc = json.loads((RESULTS_DIR / "suite_long_context.json").read_text(encoding="utf-8"))
    ac = json.loads((RESULTS_DIR / "suite_agent_cache.json").read_text(encoding="utf-8"))
    mm = json.loads((RESULTS_DIR / "suite_multimodal.json").read_text(encoding="utf-8"))
    plot_long_context(lc, CHARTS_DIR / "long_context_scaling.png")
    plot_cache_and_suites(ac, mm, CHARTS_DIR / "cache_and_agent.png")
    print("Generated charts/long_context_scaling.png and charts/cache_and_agent.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
