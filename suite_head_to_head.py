"""Suite 5: Direct Head-to-Head Showdown — `qwen4-35b-a3b` vs `qwen4-max` (QwenCloud ap-southeast-1).

Compares the open-weight 3B-active `qwen4-35b-a3b` against flagship `qwen4-max` at `reasoning_effort="high"`
across 10 objectively auto-graded tasks:
  - T1..T8 from tasks.py (reusing Suite 1's verified qwen4-35b-a3b high runs for continuity, running fresh on qwen4-max)
  - H9_matrix_mod_exp: 3rd-order linear recurrence O(log N) matrix exponentiation up to N=10^18 (subprocess unit tests)
  - H10_binary_string_dp: Combinatorics / DP (count length-12 binary strings with no '111' and exactly 4 '01' transitions = 491)

Also compares:
  - Exact Pass Rate & Mean Verifier Score
  - TTFT, Total Latency, and Decode Speed (tok/s)
  - Official Singapore List Pricing ($0.06/$0.36 vs $1.50/$4.50 per 1M -> 25x input / 12.5x output cost gap!)
  - Korean foreign-script (CJK/Cyrillic/Kana) leakage rate

Results saved to results/suite_head_to_head.json.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, RegionPricing, build_chat_payload, calculate_cost_usd, load_runtime_config
from run_benchmark import auto_detect_region, stream_qwen4_completion
from tasks import ALL_TASKS, BenchmarkTask, VerificationResult, _extract_code, _extract_json, _run_python_tests

RESULTS_PATH = PROJECT_ROOT / "results" / "suite_head_to_head.json"

# Official QwenCloud Singapore (ap-southeast-1) list pricing from docs.qwencloud.com/developer-guides/getting-started/model-prices.md
QWEN4_MAX_PRICING = RegionPricing(
    region_id="ap-southeast-1",
    display_name="Singapore (qwen4-max)",
    base_url="https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1",
    input_per_1m_usd=Decimal("1.50"),
    output_per_1m_usd=Decimal("4.50"),
    cache_read_per_1m_usd=Decimal("0.075"),
)

# ---------------------------------------------------------------------------
# Extra Ultra-Hard Differentiator Tasks (H9 & H10)
# ---------------------------------------------------------------------------
H9_TESTS = r"""
MOD = 10**9 + 7
expected = {
    0: 1,
    1: 2,
    2: 4,
    3: 17,
    10: 138841,
    1000: 89462124,
    10**12: 823566946,
    10**18: 182671670,
}
for n, exp in expected.items():
    got = nth_term(n)
    assert got == exp, f"nth_term({n}) = {got}, expected {exp}"
print("All 8 O(log N) matrix exponentiation tests passed (up to n=10^18)")
"""


def _verify_h9(text: str) -> VerificationResult:
    code = _extract_code(text, "python", must_contain="def nth_term")
    if "def nth_term" not in code:
        return VerificationResult(False, 0.0, "Function nth_term not defined")
    return _run_python_tests(code, H9_TESTS, timeout_s=5)


H9_TASK = BenchmarkTask(
    task_id="H9_matrix_mod_exp",
    title="O(log N) 행렬 거듭제곱 점화식 (N=10^18)",
    category="Algo/Math",
    difficulty="Hard+",
    system_prompt="정확하고 O(log n) 시간복잡도를 만족하는 Python 표준 라이브러리 코드를 작성하세요.",
    user_prompt=(
        "다음 3차 선형 점화식으로 정의되는 수열 $a_n$의 $n$번째 항을 $10^9 + 7$로 나눈 나머지를 반환하는 "
        "Python 함수 `nth_term(n: int) -> int`를 작성하세요.\n\n"
        "- 초기값: $a_0 = 1,\\; a_1 = 2,\\; a_2 = 4$\n"
        "- 점화식 ($n \\ge 3$): $a_n = (3 a_{n-1} + 2 a_{n-2} + a_{n-3}) \\bmod (10^9 + 7)$\n"
        "- 입력 범위: $0 \\le n \\le 10^{18}$ (반드시 `O(log n)` 3×3 행렬 거듭제곱으로 구현)\n\n"
        "`python` 코드 블록 안에 함수 정의를 포함해 답하세요."
    ),
    reference_solution="",
    verifier=_verify_h9,
)


def _verify_h10(text: str) -> VerificationResult:
    data = _extract_json(text)
    if not isinstance(data, dict):
        return VerificationResult(False, 0.0, "Valid JSON object not found")
    got = data.get("count")
    try:
        ok = int(got) == 491
    except Exception:
        ok = False
    return VerificationResult(ok, 1.0 if ok else 0.0, "Exact combinatorics count=491" if ok else f"got={got}, expected=491")


H10_TASK = BenchmarkTask(
    task_id="H10_binary_string_dp",
    title="제한 조건 이진 문자열 조합론 (DP)",
    category="Math/Combo",
    difficulty="Hard+",
    system_prompt="정확한 점화식/DP 풀이를 거쳐 마지막에 지정된 JSON 형식으로 답하세요.",
    user_prompt=(
        "길이가 12인 이진 문자열(`'0'`과 `'1'`로만 구성, 총 $2^{12}=4096$개) 중에서 "
        "아래 두 조건을 **모두** 만족하는 문자열의 정확한 개수(`count`)를 구하세요.\n\n"
        "1. 부분 문자열 `'111'`이 **한 번도 등장하지 않는다** (연속된 `'1'`은 최대 2개).\n"
        "2. 인접한 두 문자가 `'0'` 다음에 `'1'`인 구간(즉, 부분 문자열 `'01'`)이 **정확히 4번** 등장한다.\n\n"
        "마지막에 반드시 아래 JSON 코드 블록으로 답하세요:\n"
        '```json\n{"count": 0}\n```'
    ),
    reference_solution="",
    verifier=_verify_h10,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
CYR_RE = re.compile(r"[\u0400-\u04ff]+")
KANA_RE = re.compile(r"[\u3040-\u30ff]+")


def detect_leaks(text: str) -> list[str]:
    return (CJK_RE.findall(text) + CYR_RE.findall(text) + KANA_RE.findall(text))[:6]


def run_task_for_model(
    *,
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    pricing: RegionPricing,
    task: BenchmarkTask,
    effort: str = "high",
    max_tokens: int = 16384,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": task.user_prompt},
    ]
    payload = build_chat_payload(
        model=model,
        messages=messages,
        effort=effort,
        max_tokens=max_tokens,
    )
    res = stream_qwen4_completion(
        client=client,
        base_url=base_url,
        api_key=api_key,
        payload=payload,
        timeout_s=300.0,
    )
    ver = task.verifier(res["answer_text"])
    cost = float(
        calculate_cost_usd(
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            cached_tokens=res["cached_tokens"],
            pricing=pricing,
        )
    )
    leaks = detect_leaks(res["answer_text"])
    rec = {
        "model": model,
        "task_id": task.task_id,
        "task_title": task.title,
        "category": task.category,
        "effort": effort,
        "passed": ver.passed,
        "score": ver.score,
        "verifier_detail": ver.detail,
        "total_time_s": res["total_time_s"],
        "ttft_any_ms": res["ttft_any_ms"],
        "ttft_answer_ms": res["ttft_answer_ms"],
        "decode_tps": res["decode_tps"],
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "reasoning_tokens": res["reasoning_tokens"],
        "answer_tokens": res["answer_tokens"],
        "cost_usd": cost,
        "script_leaks": leaks,
        "answer_preview": res["answer_text"][:300],
    }
    print(
        f"  [{model:<14} | {task.task_id:<26}] {'PASS' if ver.passed else 'FAIL'} "
        f"| {res['total_time_s']:>6.2f}s | ttft_ans={str(res['ttft_answer_ms']):>7}ms | tps={res['decode_tps']:>5.1f} "
        f"| r={res['reasoning_tokens']:>4} a={res['answer_tokens']:>4} | ${cost:.5f} | leaks={leaks}"
    )
    return rec


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    print(f"\n=== SUITE 5: HEAD-TO-HEAD — qwen4-35b-a3b vs qwen4-max (effort=high @ {cfg['region']}) ===")

    # Reuse already-verified T1..T8 high runs for qwen4-35b-a3b from Suite 1
    s1_path = PROJECT_ROOT / "results" / "qwen4_35b_a3b_effort_bench.jsonl"
    a3b_runs: list[dict[str, Any]] = []
    if s1_path.exists():
        for line in s1_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("effort") == "high":
                a3b_runs.append(
                    {
                        "model": "qwen4-35b-a3b",
                        "task_id": r["task_id"],
                        "task_title": r["task_title"],
                        "category": r["category"],
                        "effort": "high",
                        "passed": r["passed"],
                        "score": r["score"],
                        "verifier_detail": r["verifier_detail"],
                        "total_time_s": r["total_time_s"],
                        "ttft_any_ms": r["ttft_any_ms"],
                        "ttft_answer_ms": r["ttft_answer_ms"],
                        "decode_tps": r["decode_tps"],
                        "prompt_tokens": r["prompt_tokens"],
                        "completion_tokens": r["completion_tokens"],
                        "reasoning_tokens": r["reasoning_tokens"],
                        "answer_tokens": r["answer_tokens"],
                        "cost_usd": r["cost_usd"],
                        "script_leaks": detect_leaks(r.get("answer_text", "")),
                        "reused_from_suite1": True,
                    }
                )
    print(f"Loaded {len(a3b_runs)} verified qwen4-35b-a3b (high) T1..T8 records from Suite 1.")

    all_10_tasks = list(ALL_TASKS) + [H9_TASK, H10_TASK]
    max_runs: list[dict[str, Any]] = []

    with httpx.Client() as client:
        print("\n--- Running Extra Hard Tasks (H9, H10) on qwen4-35b-a3b (high) ---")
        for task in (H9_TASK, H10_TASK):
            a3b_runs.append(
                run_task_for_model(
                    client=client,
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    model="qwen4-35b-a3b",
                    pricing=cfg["pricing"],
                    task=task,
                    effort="high",
                )
            )

        print("\n--- Running All 10 Tasks (T1..T8, H9, H10) on qwen4-max (high) ---")
        for task in all_10_tasks:
            try:
                max_runs.append(
                    run_task_for_model(
                        client=client,
                        base_url=cfg["base_url"],
                        api_key=cfg["api_key"],
                        model="qwen4-max",
                        pricing=QWEN4_MAX_PRICING,
                        task=task,
                        effort="high",
                    )
                )
            except Exception as exc:
                print(f"  [qwen4-max      | {task.task_id:<26}] ERR: {exc}")
                max_runs.append(
                    {
                        "model": "qwen4-max",
                        "task_id": task.task_id,
                        "task_title": task.title,
                        "category": task.category,
                        "effort": "high",
                        "passed": False,
                        "score": 0.0,
                        "cost_usd": 0.0,
                        "error": str(exc)[:300],
                    }
                )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [r for r in rows if not r.get("error")]
        pass_cnt = sum(1 for r in rows if r.get("passed"))
        tot_cost = sum(r.get("cost_usd", 0.0) for r in valid)
        leaks_cnt = sum(1 for r in valid if r.get("script_leaks"))
        return {
            "n": len(rows),
            "pass_cnt": pass_cnt,
            "pass_rate_pct": round(pass_cnt / max(1, len(rows)) * 100.0, 1),
            "avg_score_pct": round(sum(r.get("score", 0.0) for r in rows) / max(1, len(rows)) * 100.0, 1),
            "avg_total_s": round(sum(r["total_time_s"] for r in valid) / max(1, len(valid)), 2),
            "avg_ttft_ans_ms": round(sum(r["ttft_answer_ms"] for r in valid if r.get("ttft_answer_ms")) / max(1, len(valid)), 0),
            "avg_tps": round(sum(r["decode_tps"] for r in valid) / max(1, len(valid)), 1),
            "avg_reasoning_tokens": round(sum(r["reasoning_tokens"] for r in valid) / max(1, len(valid)), 1),
            "avg_answer_tokens": round(sum(r["answer_tokens"] for r in valid) / max(1, len(valid)), 1),
            "total_list_cost_usd": round(tot_cost, 6),
            "cost_per_pass_usd": round(tot_cost / pass_cnt, 6) if pass_cnt else None,
            "script_leak_runs": leaks_cnt,
        }

    sum_a3b = summarize(a3b_runs)
    sum_max = summarize(max_runs)
    cost_ratio = round(sum_max["total_list_cost_usd"] / sum_a3b["total_list_cost_usd"], 2) if sum_a3b["total_list_cost_usd"] > 0 else None

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "region": cfg["region"],
        "summary": {
            "qwen4-35b-a3b": sum_a3b,
            "qwen4-max": sum_max,
            "max_to_a3b_cost_ratio": cost_ratio,
        },
        "qwen4_35b_a3b_runs": a3b_runs,
        "qwen4_max_runs": max_runs,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HEAD-TO-HEAD SUMMARY ===")
    print(f"  qwen4-35b-a3b : {sum_a3b['pass_cnt']}/10 ({sum_a3b['pass_rate_pct']}%) | avg={sum_a3b['avg_total_s']}s | tps={sum_a3b['avg_tps']} | list_cost=${sum_a3b['total_list_cost_usd']:.5f} | leaks={sum_a3b['script_leak_runs']}/10")
    print(f"  qwen4-max     : {sum_max['pass_cnt']}/10 ({sum_max['pass_rate_pct']}%) | avg={sum_max['avg_total_s']}s | tps={sum_max['avg_tps']} | list_cost=${sum_max['total_list_cost_usd']:.5f} | leaks={sum_max['script_leak_runs']}/10")
    print(f"  Cost Ratio    : qwen4-max is {cost_ratio}x the list price of qwen4-35b-a3b!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
