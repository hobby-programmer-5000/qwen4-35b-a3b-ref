"""Generate visual comparison chart for Suite 5 (qwen4-35b-a3b vs qwen4-max) and Suite 6 (Responses API Built-in Tools).

Outputs:
  - charts/head_to_head_max_vs_a3b.png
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


def plot_head_to_head(h2h: dict[str, Any], out_png: Path) -> None:
    s_a3b = h2h["summary"]["qwen4-35b-a3b"]
    s_max = h2h["summary"]["qwen4-max"]
    a3b_map = {r["task_id"]: r for r in h2h["qwen4_35b_a3b_runs"]}
    max_map = {r["task_id"]: r for r in h2h["qwen4_max_runs"]}
    task_ids = [r["task_id"] for r in h2h["qwen4_35b_a3b_runs"]]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ratio = h2h["summary"].get("max_to_a3b_cost_ratio")
    fig.suptitle(
        f"Head-to-Head Arena (effort=high, 10 Tasks) — qwen4-35b-a3b vs qwen4-max (List Cost Ratio: {ratio}x)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Key Metrics Normalized Bar Comparison (Pass Rate %, Avg Speed TPS, Cost in KRW)
    ax = axes[0]
    metrics = ["Pass Rate (%)", "Decode Speed\n(tok/s)", "Avg Latency\n(s, lower=better)", "Script Leaks\n(/10, lower=better)"]
    v_a3b = [s_a3b["pass_rate_pct"], s_a3b["avg_tps"], s_a3b["avg_total_s"], s_a3b["script_leak_runs"] * 10]
    v_max = [s_max["pass_rate_pct"], s_max["avg_tps"], s_max["avg_total_s"], s_max["script_leak_runs"] * 10]
    y = np.arange(len(metrics))
    h = 0.35
    b1 = ax.barh(y - h / 2, v_a3b, height=h, color="#3B82F6", label="qwen4-35b-a3b (3B active)")
    b2 = ax.barh(y + h / 2, v_max, height=h, color="#8B5CF6", label="qwen4-max (Flagship)")
    ax.set_yticks(y)
    ax.set_yticklabels(metrics, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(v_a3b + v_max) * 1.32)
    ax.set_title("1. Accuracy, Speed, Latency & Language Purity")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    a3b_labels = [f"{s_a3b['pass_cnt']}/10 ({s_a3b['pass_rate_pct']:.0f}%)", f"{s_a3b['avg_tps']:.1f} tok/s", f"{s_a3b['avg_total_s']:.1f}s", f"{s_a3b['script_leak_runs']}/10"]
    max_labels = [f"{s_max['pass_cnt']}/10 ({s_max['pass_rate_pct']:.0f}%)", f"{s_max['avg_tps']:.1f} tok/s", f"{s_max['avg_total_s']:.1f}s", f"{s_max['script_leak_runs']}/10"]
    for bar, lbl in zip(b1, a3b_labels):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")
    for bar, lbl in zip(b2, max_labels):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.5, fontweight="bold", color="#6D28D9")

    # Panel 2: Cost Showdown (10-Task Suite List Price in KRW & Cost per Correct Answer)
    ax2 = axes[1]
    c_labels = ["10-Task Total\nList Cost (KRW)", "Cost per PASS\n(KRW / correct)"]
    a3b_krw = [s_a3b["total_list_cost_usd"] * 1400, (s_a3b["cost_per_pass_usd"] or 0) * 1400]
    max_krw = [s_max["total_list_cost_usd"] * 1400, (s_max["cost_per_pass_usd"] or 0) * 1400]
    x = np.arange(len(c_labels))
    w = 0.34
    bb1 = ax2.bar(x - w / 2, a3b_krw, width=w, color="#10B981", edgecolor="#065F46", label="qwen4-35b-a3b ($0.06/$0.36)")
    bb2 = ax2.bar(x + w / 2, max_krw, width=w, color="#F59E0B", edgecolor="#92400E", label="qwen4-max ($1.50/$4.50)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(c_labels, fontweight="bold", fontsize=9)
    ax2.set_ylabel("List Cost (KRW, 1 USD = 1,400 KRW)")
    ax2.set_ylim(0, max(a3b_krw + max_krw) * 1.28)
    ax2.set_title(f"2. Economics: {ratio}x Lower List Cost")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)
    for bar, val in zip(bb1, a3b_krw):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(max_krw) * 0.02, f"{val:.1f}원\n(${val/1400:.4f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")
    for bar, val in zip(bb2, max_krw):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(max_krw) * 0.02, f"{val:.1f}원\n(${val/1400:.4f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#92400E")

    # Panel 3: 10-Task Side-by-Side Pass/Fail Heatmap
    ax3 = axes[2]
    mat = np.zeros((len(task_ids), 2))
    cell_txt = []
    for i, tid in enumerate(task_ids):
        r1 = a3b_map.get(tid, {})
        r2 = max_map.get(tid, {})
        mat[i, 0] = 1.0 if r1.get("passed") else 0.0
        mat[i, 1] = 1.0 if r2.get("passed") else 0.0
        t1 = f"{'PASS' if r1.get('passed') else 'FAIL'} ({r1.get('total_time_s', 0):.1f}s)"
        t2 = f"{'PASS' if r2.get('passed') else 'FAIL'} ({r2.get('total_time_s', 0):.1f}s)"
        cell_txt.append((t1, t2))

    ax3.imshow(mat, cmap=plt.cm.RdYlGn, vmin=0.0, vmax=1.0, aspect="auto")
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["qwen4-35b-a3b", "qwen4-max"], fontweight="bold", fontsize=9.5)
    ax3.set_yticks(np.arange(len(task_ids)))
    ax3.set_yticklabels([tid.split("_", 1)[0] + "_" + tid.split("_", 1)[1][:14] for tid in task_ids], fontsize=8)
    ax3.set_title("3. Task-by-Task Outcome (10 Tasks)")
    for i in range(len(task_ids)):
        for j in range(2):
            ax3.text(j, i, cell_txt[i][j], ha="center", va="center", color="#FFFFFF", fontsize=8, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    h2h = json.loads((RESULTS_DIR / "suite_head_to_head.json").read_text(encoding="utf-8"))
    plot_head_to_head(h2h, CHARTS_DIR / "head_to_head_max_vs_a3b.png")
    print("Generated charts/head_to_head_max_vs_a3b.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
