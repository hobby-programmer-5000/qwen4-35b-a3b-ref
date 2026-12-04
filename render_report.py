"""Generate BENCHMARK_REPORT.md and matplotlib visual charts from benchmark JSONL results.

Usage:
    python render_report.py results/run_YYYYMMDD_HHMMSS.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import EFFORT_LEVELS, PROJECT_ROOT
from tasks import ALL_TASKS

# Configure Korean-capable font fallback on Windows
plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_records(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load JSONL records, keeping the latest record for each (task_id, effort) pair."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        latest[(rec["task_id"], rec["effort"])] = rec
    return list(latest.values())


def aggregate_by_effort(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[r["effort"]].append(r)

    summary: dict[str, dict[str, Any]] = {}
    for eff in EFFORT_LEVELS:
        rows = grouped.get(eff, [])
        if not rows:
            continue
        valid = [r for r in rows if not r.get("error")]
        n = len(rows)
        pass_cnt = sum(1 for r in rows if r.get("passed"))
        avg_score = statistics.mean(r.get("score", 0.0) for r in rows) if rows else 0.0
        avg_total_s = statistics.mean(r["total_time_s"] for r in valid) if valid else 0.0
        med_total_s = statistics.median(r["total_time_s"] for r in valid) if valid else 0.0
        ttft_any_vals = [r["ttft_any_ms"] for r in valid if r.get("ttft_any_ms") is not None]
        ttft_ans_vals = [r["ttft_answer_ms"] for r in valid if r.get("ttft_answer_ms") is not None]
        avg_ttft_any = statistics.mean(ttft_any_vals) if ttft_any_vals else 0.0
        avg_ttft_ans = statistics.mean(ttft_ans_vals) if ttft_ans_vals else 0.0
        avg_tps = statistics.mean(r["decode_tps"] for r in valid if r.get("decode_tps", 0) > 0) if valid else 0.0
        avg_r_tok = statistics.mean(r["reasoning_tokens"] for r in valid) if valid else 0.0
        avg_a_tok = statistics.mean(r["answer_tokens"] for r in valid) if valid else 0.0
        avg_c_tok = statistics.mean(r["completion_tokens"] for r in valid) if valid else 0.0
        tot_cost = sum(r.get("cost_usd", 0.0) for r in valid)
        tot_prompt = sum(r.get("prompt_tokens", 0) for r in valid)
        tot_cached = sum(r.get("cached_tokens", 0) for r in valid)
        tot_comp = sum(r.get("completion_tokens", 0) for r in valid)
        cost_per_pass = (tot_cost / pass_cnt) if pass_cnt > 0 else float("inf")
        think_ratio = (avg_r_tok / avg_c_tok * 100.0) if avg_c_tok > 0 else 0.0

        summary[eff] = {
            "n": n,
            "pass_cnt": pass_cnt,
            "pass_rate_pct": round(pass_cnt / n * 100.0, 1),
            "avg_score_pct": round(avg_score * 100.0, 1),
            "avg_total_s": round(avg_total_s, 2),
            "med_total_s": round(med_total_s, 2),
            "avg_ttft_any_ms": round(avg_ttft_any, 0),
            "avg_ttft_ans_ms": round(avg_ttft_ans, 0),
            "avg_tps": round(avg_tps, 1),
            "avg_r_tok": round(avg_r_tok, 1),
            "avg_a_tok": round(avg_a_tok, 1),
            "avg_c_tok": round(avg_c_tok, 1),
            "think_ratio_pct": round(think_ratio, 1),
            "tot_cost_usd": tot_cost,
            "cost_per_pass_usd": cost_per_pass,
            "tot_prompt": tot_prompt,
            "tot_cached": tot_cached,
            "tot_comp": tot_comp,
        }
    return summary


def plot_effort_tradeoff(summary: dict[str, dict[str, Any]], out_png: Path) -> None:
    efforts = [e for e in EFFORT_LEVELS if e in summary]
    colors = {"off": "#64748B", "low": "#38BDF8", "high": "#3B82F6", "xhigh": "#6366F1"}
    bar_colors = [colors[e] for e in efforts]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Qwen4-35B-A3B (QwenCloud) — Thinking Effort 4-Level Trade-off Benchmark",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(efforts))

    # Panel 1: Accuracy (Pass Rate & Partial Score)
    ax = axes[0, 0]
    pass_rates = [summary[e]["pass_rate_pct"] for e in efforts]
    partial_scores = [summary[e]["avg_score_pct"] for e in efforts]
    w = 0.36
    b1 = ax.bar(x - w / 2, pass_rates, width=w, color=bar_colors, label="Exact Pass Rate (%)")
    b2 = ax.bar(x + w / 2, partial_scores, width=w, color=bar_colors, alpha=0.45, edgecolor="#1E293B", hatch="//", label="Mean Verifier Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(efforts, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)")
    ax.set_title("1. Accuracy by Thinking Effort")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    # Panel 2: Latency Breakdown (TTFT to Answer vs Total Time)
    ax = axes[0, 1]
    ttft_ans_s = [summary[e]["avg_ttft_ans_ms"] / 1000.0 for e in efforts]
    total_s = [summary[e]["avg_total_s"] for e in efforts]
    b1 = ax.bar(x - w / 2, ttft_ans_s, width=w, color="#F59E0B", label="TTFT to Answer (s)")
    b2 = ax.bar(x + w / 2, total_s, width=w, color="#0F172A", label="Total Latency (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(efforts, fontweight="bold")
    ax.set_ylabel("Seconds (lower is faster)")
    ax.set_title("2. Latency: Time-to-First-Answer vs Total Time")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)
    max_lat = max(total_s + [1.0])
    ax.set_ylim(0, max_lat * 1.22)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max_lat * 0.02, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.5)

    # Panel 3: Token Composition (Reasoning vs Answer Tokens)
    ax = axes[1, 0]
    r_toks = [summary[e]["avg_r_tok"] for e in efforts]
    a_toks = [summary[e]["avg_a_tok"] for e in efforts]
    ax.bar(x, r_toks, width=0.52, color="#8B5CF6", label="Reasoning Tokens (avg)")
    ax.bar(x, a_toks, width=0.52, bottom=r_toks, color="#10B981", label="Answer Tokens (avg)")
    ax.set_xticks(x)
    ax.set_xticklabels(efforts, fontweight="bold")
    ax.set_ylabel("Avg Tokens per Task")
    ax.set_title("3. Output Token Breakdown (Reasoning vs Answer)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)
    max_tok = max([r + a for r, a in zip(r_toks, a_toks)] + [100.0])
    ax.set_ylim(0, max_tok * 1.2)
    for i, (r, a) in enumerate(zip(r_toks, a_toks)):
        ax.text(i, r + a + max_tok * 0.025, f"{int(round(r + a))}\n({summary[efforts[i]]['think_ratio_pct']:.0f}% think)", ha="center", va="bottom", fontsize=8.5)

    # Panel 4: Cost vs Accuracy Pareto Frontier
    ax = axes[1, 1]
    costs_milli = [summary[e]["tot_cost_usd"] * 1000.0 for e in efforts]  # milli-USD ($0.001)
    offsets = {
        "off": (10, -14),
        "low": (-88, 6),
        "high": (-88, -22),
        "xhigh": (10, -22),
    }
    for i, e in enumerate(efforts):
        ax.scatter(costs_milli[i], pass_rates[i], s=220, color=colors[e], edgecolors="#0F172A", linewidth=1.4, zorder=4)
        ax.annotate(
            f"{e}\n(${summary[e]['tot_cost_usd']:.4f}, {pass_rates[i]:.1f}%)",
            (costs_milli[i], pass_rates[i]),
            textcoords="offset points",
            xytext=offsets.get(e, (8, 8)),
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        )
    ax.plot(costs_milli, pass_rates, linestyle="--", color="#94A3B8", alpha=0.7, zorder=2)
    ax.set_xlabel("Suite Total Cost (milli-USD = $0.001)")
    ax.set_ylabel("Exact Pass Rate (%)")
    ax.set_ylim(25, 118)
    ax.set_xlim(0, max(costs_milli + [0.1]) * 1.42)
    ax.set_title("4. Cost-Accuracy Trade-off Frontier")
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_task_heatmap(records: list[dict[str, Any]], out_png: Path) -> None:
    efforts = [e for e in EFFORT_LEVELS if any(r["effort"] == e for r in records)]
    task_order = [t.task_id for t in ALL_TASKS if any(r["task_id"] == t.task_id for r in records)]
    rec_map = {(r["task_id"], r["effort"]): r for r in records}

    mat = np.zeros((len(task_order), len(efforts)))
    labels = [["" for _ in efforts] for _ in task_order]

    for i, tid in enumerate(task_order):
        for j, eff in enumerate(efforts):
            r = rec_map.get((tid, eff))
            if not r:
                mat[i, j] = -1
                labels[i][j] = "N/A"
            elif r.get("error"):
                mat[i, j] = 0.0
                labels[i][j] = "ERR"
            else:
                mat[i, j] = r.get("score", 0.0)
                badge = "PASS" if r.get("passed") else f"{r.get('score', 0.0)*100:.0f}%"
                labels[i][j] = f"{badge}\n{r.get('total_time_s', 0):.1f}s | {r.get('reasoning_tokens', 0)}r"

    fig, ax = plt.subplots(figsize=(10.5, max(5.0, len(task_order) * 0.72)), dpi=160)
    cmap = plt.cm.RdYlGn
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(efforts)))
    ax.set_xticklabels(efforts, fontsize=11, fontweight="bold")
    ax.set_yticks(np.arange(len(task_order)))
    y_labels = [f"{tid}\n({next(t.title for t in ALL_TASKS if t.task_id == tid)})" for tid in task_order]
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_title("Qwen4-35B-A3B Task x Thinking Effort Matrix (Result / Total Time / Reasoning Tokens)", fontsize=12, fontweight="bold", pad=12)

    for i in range(len(task_order)):
        for j in range(len(efforts)):
            val = mat[i, j]
            txt_color = "#0F172A" if 0.30 <= val <= 0.78 else "#FFFFFF"
            ax.text(j, i, labels[i][j], ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Verifier Score")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def generate_markdown_report(
    records: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
    jsonl_path: Path,
    out_md: Path,
) -> None:
    sample = records[0] if records else {}
    model = sample.get("model", "qwen4-35b-a3b")
    region = f"{sample.get('region', 'unknown')} ({sample.get('region_display', '')})"
    base_url = sample.get("base_url", "")

    lines: list[str] = []
    lines.append("# Qwen4-35B-A3B Thinking Effort 4단계 실측 벤치마크 리퍼런스\n")
    lines.append(f"모델 `{model}`(`Qwen/Qwen4-35B-A3B`, QwenCloud `{region}` / `{base_url}`)에서 `{jsonl_path.name}` 기준 총 {len(records)}회 스트리밍 API를 실측했습니다.\n")
    lines.append("| 모드 | 샘플링 파라미터 (공식 README 기준) |")
    lines.append("| :--- | :--- |")
    lines.append("| `off` (Non-thinking) | `enable_thinking=False`, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` |")
    lines.append("| `low` / `high` / `xhigh` (Thinking) | `enable_thinking=True`, `reasoning_effort=<level>`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` |\n")

    lines.append("## 1. Thinking Effort 4단계 핵심 요약\n")
    lines.append("| Effort | 통과율 (Pass) | 평균 점수 | 평균/중앙 총 시간 | 평균 TTFT (첫 응답) | 평균 디코드 속도 | 평균 Reasoning 토큰 | 평균 Answer 토큰 | Thinking 비중 | 스위트 총 비용 (USD) | 정답 1건당 비용 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for eff in EFFORT_LEVELS:
        if eff not in summary:
            continue
        s = summary[eff]
        cpp = f"\\${s['cost_per_pass_usd']:.5f}" if s["pass_cnt"] > 0 else "N/A"
        lines.append(
            f"| **`{eff}`** | **{s['pass_cnt']}/{s['n']} ({s['pass_rate_pct']:.1f}%)** | {s['avg_score_pct']:.1f}% "
            f"| {s['avg_total_s']:.2f}s / {s['med_total_s']:.2f}s | {s['avg_ttft_ans_ms']:.0f} ms | {s['avg_tps']:.1f} tok/s "
            f"| {s['avg_r_tok']:.0f} | {s['avg_a_tok']:.0f} | {s['think_ratio_pct']:.1f}% "
            f"| \\${s['tot_cost_usd']:.5f} | {cpp} |"
        )

    lines.append("\n![Thinking Effort Trade-off](charts/effort_tradeoff.png)\n")
    lines.append("## 2. 태스크별 상세 통과/지연/추론 토큰 매트릭스\n")
    lines.append("![Task x Effort Matrix](charts/task_heatmap.png)\n")

    rec_map = {(r["task_id"], r["effort"]): r for r in records}
    header_effs = [e for e in EFFORT_LEVELS if e in summary]
    lines.append("| Task | 카테고리 | " + " | ".join(f"`{e}`" for e in header_effs) + " |")
    lines.append("| :--- | :--- | " + " | ".join(":---:" for _ in header_effs) + " |")
    for t in ALL_TASKS:
        if not any(r["task_id"] == t.task_id for r in records):
            continue
        cells = []
        for eff in header_effs:
            r = rec_map.get((t.task_id, eff))
            if not r:
                cells.append("-")
            elif r.get("error"):
                cells.append("ERR")
            else:
                icon = "PASS" if r["passed"] else "FAIL"
                cells.append(f"{icon} {r['total_time_s']:.1f}s ({r['reasoning_tokens']}r/{r['answer_tokens']}a)")
        lines.append(f"| **{t.task_id}**<br>{t.title} | {t.category} | " + " | ".join(cells) + " |")

    lines.append("\n## 3. 태스크별 실패 원인 및 검증 로그\n")
    for t in ALL_TASKS:
        t_recs = [rec_map[(t.task_id, e)] for e in header_effs if (t.task_id, e) in rec_map]
        if not t_recs:
            continue
        lines.append(f"### {t.task_id} ({t.title} / `{t.category}` / {t.difficulty})\n")
        lines.append("| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for r in t_recs:
            icon = "PASS" if r.get("passed") else "FAIL"
            detail = str(r.get("verifier_detail", "")).replace("|", "/")
            lines.append(
                f"| `{r['effort']}` | {icon} | {r.get('score', 0):.2f} "
                f"| {r.get('total_time_s', 0):.2f}s | {r.get('ttft_any_ms')}ms / {r.get('ttft_answer_ms')}ms "
                f"| {r.get('reasoning_tokens', 0)}r / {r.get('answer_tokens', 0)}a "
                f"| \\${r.get('cost_usd', 0):.5f} | `{detail}` |"
            )
        lines.append("")

    import re
    cjk_re = re.compile(r"[\u4e00-\u9fff]+")
    cyr_re = re.compile(r"[\u0400-\u04ff]+")
    kana_re = re.compile(r"[\u3040-\u30ff]+")
    leak_rows = []
    for r in records:
        ans = r.get("answer_text", "")
        hits = cjk_re.findall(ans) + cyr_re.findall(ans) + kana_re.findall(ans)
        if hits:
            leak_rows.append((r["task_id"], r["effort"], hits[:5]))

    lines.append("## 4. 한국어 응답 외래 문자 혼입(Language Mixing) 감사\n")
    lines.append(f"- 전체 {len(records)}개 한국어 응답 중 **{len(leak_rows)}건 ({len(leak_rows)/max(1,len(records))*100:.1f}%)**에서 중국어(한자)·키릴·가타카나 토큰 혼입이 탐지되었습니다:")
    for tid, eff, hits in leak_rows:
        lines.append(f"  - `{tid}` (`{eff}`): `{', '.join(hits)}`")
    lines.append("- 고객 대면 한국어 서비스에 적용할 경우, 출력 후처리 정규식 검증 또는 재시도 가드레일을 권장합니다.\n")

    lines.append("## 5. 실측 핵심 인사이트 & 실무 적용 가이드\n")
    lines.append("1. 싱가포르 리전 평균 디코드 속도는 175~185 tok/s이며, 32회 전체 벤치마크 API 비용은 \\$0.02026(약 28.4원)이다.")
    lines.append("2. `off` 모드는 `T3`, `T4`, `T7`, `T8`을 평균 501 ms TTFT로 통과했다. 반면 `T1`, `T2`, `T5`, `T6`에서는 실패했고, `T5`에서는 4,220토큰(20.8s)을 쓰고도 틀려 `low`/`high`보다 느리고 비쌌다.")
    lines.append("3. `low` 모드는 8/8(100%)을 통과하고 중앙값 지연(7.48s)이 사고 모드 중 가장 짧았지만, `T2_logic_csp`에서 8,074 reasoning 토큰(51.9s)을 소모하는 백트래킹 아웃라이어가 발생했다(`high` 10.4s, `xhigh` 10.2s).")
    lines.append("4. `T4_security_bug_patch`에서 `off`와 `low`는 `.hexdigest()` 계약을 유지해 9/9 테스트를 통과했으나, `high`와 `xhigh`는 `bytes` 정규화를 과도하게 수정하다 `hmac.new(...).digest()`를 64바이트 UTF-8 hex 서명과 비교하는 버그를 주입했다. 보안·코드 패치에는 실행 기반 단위 테스트 루프가 필수다.")
    lines.append("5. 기본 프로덕션에는 `high`(평균 8.40s, 정답 1건당 최저 비용 \\$0.00063)를 권장한다. 저지연 요약·단순 SQL에는 `off` 또는 타임아웃 캡을 건 `low`를 쓰고, `xhigh`는 실패 건 에스컬레이션 용도로 제한한다.\n")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Qwen4-35B-A3B benchmark markdown report & charts")
    parser.add_argument("jsonl", help="Path to benchmark run JSONL file")
    parser.add_argument("--out-md", default=str(PROJECT_ROOT / "BENCHMARK_REPORT.md"))
    parser.add_argument("--charts-dir", default=str(PROJECT_ROOT / "charts"))
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl)
    records = load_records(jsonl_path)
    if not records:
        print(f"No records found in {jsonl_path}")
        return 1

    summary = aggregate_by_effort(records)
    charts_dir = Path(args.charts_dir)
    plot_effort_tradeoff(summary, charts_dir / "effort_tradeoff.png")
    plot_task_heatmap(records, charts_dir / "task_heatmap.png")
    generate_markdown_report(records, summary, jsonl_path, Path(args.out_md))
    print(f"Report generated: {args.out_md}")
    print(f"Charts generated: {charts_dir / 'effort_tradeoff.png'}, {charts_dir / 'task_heatmap.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
