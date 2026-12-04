"""8 objectively verifiable benchmark tasks for Qwen4-35B-A3B Thinking Effort evaluation.

Every task has:
- A deterministic programmatic verifier (`verify(answer_text) -> VerificationResult`)
- A verified `reference_solution` so the test harness itself can be self-tested in `--dry-run`.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    score: float
    detail: str


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    title: str
    category: str
    difficulty: str
    system_prompt: str
    user_prompt: str
    reference_solution: str
    verifier: Callable[[str], VerificationResult]


def _extract_json(text: str) -> dict | list | None:
    """Extract the last valid JSON object/array from markdown fences or raw text."""
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)
    for block in reversed(fenced):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    # Fallback: find outermost { ... }
    candidates = re.findall(r"\{[\s\S]*\}", text)
    for cand in reversed(candidates):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def _extract_code(text: str, lang: str = "python", must_contain: str | None = None) -> str:
    """Extract a fenced code block matching lang, preferring one containing `must_contain`."""
    pattern = rf"```(?:{lang})\s*([\s\S]*?)```"
    matches = re.findall(pattern, text, flags=re.I)
    if must_contain:
        for block in reversed(matches):
            if must_contain in block:
                return block.strip()
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```\s*([\s\S]*?)```", text)
    if must_contain:
        for block in reversed(generic):
            if must_contain in block:
                return block.strip()
    if generic:
        return generic[-1].strip()
    return text.strip()


def _run_python_tests(code: str, test_harness: str, timeout_s: int = 8) -> VerificationResult:
    """Run candidate Python code + hidden test harness inside an isolated subprocess."""
    full_script = f"{code}\n\n# === HIDDEN VERIFIER ===\n{test_harness}\n"
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "candidate.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(False, 0.0, f"Subprocess timed out after {timeout_s}s")
    if proc.returncode == 0:
        out = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "All hidden tests passed"
        return VerificationResult(True, 1.0, out[:200])
    err = (proc.stderr or proc.stdout).strip().splitlines()
    tail = " | ".join(err[-3:]) if err else f"exit={proc.returncode}"
    return VerificationResult(False, 0.0, f"Test failed: {tail[:240]}")


# ---------------------------------------------------------------------------
# T1: Multi-Step Financial Settlement (Decimal + HALF_UP Precision)
# ---------------------------------------------------------------------------
def _verify_t1(text: str) -> VerificationResult:
    data = _extract_json(text)
    if not isinstance(data, dict):
        return VerificationResult(False, 0.0, "Valid JSON object not found")
    expected = {
        "subtotal": 2171361,
        "coupon_discount": 184566,
        "after_coupon": 1986795,
        "vat": 198680,
        "shipping": 15000,
        "final_total": 2200475,
    }
    matched = 0
    mismatches = []
    for k, exp in expected.items():
        val = data.get(k)
        if isinstance(val, str):
            cleaned = re.sub(r"[^\d.-]", "", val)
            val = int(cleaned) if cleaned.lstrip("-").isdigit() else val
        if val == exp:
            matched += 1
        else:
            mismatches.append(f"{k}: got={val} exp={exp}")
    score = round(matched / len(expected), 4)
    passed = matched == len(expected)
    detail = "All 6 settlement fields exact match" if passed else "; ".join(mismatches)
    return VerificationResult(passed, score, detail)


T1_TASK = BenchmarkTask(
    task_id="T1_financial_settlement",
    title="다단계 정산·반올림 정밀 계산",
    category="Math/Precision",
    difficulty="Medium",
    system_prompt="정확한 계산 결과를 반드시 지정된 JSON 형식으로 출력하세요.",
    user_prompt=(
        "다음 기업 주문서의 최종 결제 금액을 단계별로 정확히 계산하세요. "
        "모든 반올림은 **사사오입(ROUND_HALF_UP, 원 단위 정수 반올림)**을 적용합니다.\n\n"
        "1. 품목별 금액 (각 품목의 할인 적용 후 금액을 **합산 전에** 원 단위로 사사오입):\n"
        "   - 품목 A: 단가 128,450원 × 7개, 대량 할인 12.5%\n"
        "   - 품목 B: 단가 43,210원 × 13개, 할인 7.25%\n"
        "   - 품목 C: 단가 215,900원 × 4개, 품목 할인 없음\n"
        "2. `subtotal`: 위 세 품목의 반올림된 금액의 합.\n"
        "3. `coupon_discount`: `subtotal`의 8.5%를 원 단위로 사사오입.\n"
        "4. `after_coupon`: `subtotal - coupon_discount`.\n"
        "5. `vat`: `after_coupon`의 10%를 원 단위로 사사오입.\n"
        "6. `shipping`: `after_coupon`이 2,000,000원 이상이면 0원, 미만이면 15,000원.\n"
        "7. `final_total`: `after_coupon + vat + shipping`.\n\n"
        "최종 답변 마지막에 아래 키만 포함하는 JSON 코드 블록을 출력하세요:\n"
        '```json\n{"subtotal": 0, "coupon_discount": 0, "after_coupon": 0, "vat": 0, "shipping": 0, "final_total": 0}\n```'
    ),
    reference_solution=(
        '```json\n'
        '{"subtotal": 2171361, "coupon_discount": 184566, "after_coupon": 1986795, '
        '"vat": 198680, "shipping": 15000, "final_total": 2200475}\n```'
    ),
    verifier=_verify_t1,
)


# ---------------------------------------------------------------------------
# T2: 5-Person Coupled Constraint Satisfaction Puzzle (Unique Verified Solution)
# ---------------------------------------------------------------------------
def _verify_t2(text: str) -> VerificationResult:
    data = _extract_json(text)
    if not isinstance(data, dict):
        return VerificationResult(False, 0.0, "Valid JSON object not found")
    expected = {
        "1": {"name": "서연", "role": "보안", "drink": "홍차"},
        "2": {"name": "태호", "role": "백엔드", "drink": "라떼"},
        "3": {"name": "지영", "role": "ML", "drink": "녹차"},
        "4": {"name": "민수", "role": "인프라", "drink": "아메리카노"},
        "5": {"name": "현우", "role": "프론트", "drink": "에스프레소"},
    }
    seats = data.get("seats", data)
    if not isinstance(seats, dict):
        return VerificationResult(False, 0.0, "Missing seats dict")
    correct_fields = 0
    total_fields = 15
    errs = []
    for k, exp_seat in expected.items():
        got = seats.get(k) or seats.get(int(k)) if isinstance(seats, dict) else None
        if not isinstance(got, dict):
            errs.append(f"seat {k} missing")
            continue
        for fld, exp_val in exp_seat.items():
            if str(got.get(fld, "")).strip() == exp_val:
                correct_fields += 1
            else:
                errs.append(f"seat{k}.{fld}={got.get(fld)}!={exp_val}")
    score = round(correct_fields / total_fields, 4)
    passed = correct_fields == total_fields
    return VerificationResult(passed, score, "Exact unique CSP solution (15/15)" if passed else "; ".join(errs[:5]))


T2_TASK = BenchmarkTask(
    task_id="T2_logic_csp",
    title="5인 다중 제약 논리 추론 (CSP)",
    category="Logic/CSP",
    difficulty="Hard",
    system_prompt="모든 조건을 만족하는 유일한 해를 찾아 지정된 JSON 형식으로 답하세요.",
    user_prompt=(
        "다섯 명의 개발자(**민수, 지영, 태호, 서연, 현우**)가 왼쪽부터 1번~5번 좌석에 일렬로 앉아 있습니다. "
        "각자 서로 다른 직무(**백엔드, 프론트, 인프라, ML, 보안**)를 맡고 있으며, 서로 다른 음료(**아메리카노, 라떼, 녹차, 홍차, 에스프레소**)를 마십니다.\n\n"
        "조건:\n"
        "1. 민수는 양 끝(1번, 5번)에 앉지 않는다.\n"
        "2. 지영은 태호의 바로 오른쪽 좌석에 앉는다.\n"
        "3. 서연은 민수와 인접한 좌석에 앉지 않는다.\n"
        "4. 현우는 1번 또는 5번 좌석에 앉는다.\n"
        "5. 3번 좌석 사람은 ML 담당자다.\n"
        "6. 백엔드 담당자는 태호다.\n"
        "7. 보안 담당자는 인프라 담당자보다 왼쪽에 앉으며, 두 사람 사이에 정확히 2명이 앉아 있다.\n"
        "8. ML 담당자는 녹차를 마신다.\n"
        "9. 보안 담당자는 홍차를 마신다.\n"
        "10. 아메리카노를 마시는 사람은 에스프레소를 마시는 사람 바로 왼쪽 좌석에 앉는다.\n\n"
        "마지막에 반드시 아래 구조의 JSON 코드 블록으로 답하세요:\n"
        '```json\n{"1": {"name": "...", "role": "...", "drink": "..."}, "2": {...}, "3": {...}, "4": {...}, "5": {...}}\n```'
    ),
    reference_solution=(
        '```json\n'
        '{"1": {"name": "서연", "role": "보안", "drink": "홍차"}, '
        '"2": {"name": "태호", "role": "백엔드", "drink": "라떼"}, '
        '"3": {"name": "지영", "role": "ML", "drink": "녹차"}, '
        '"4": {"name": "민수", "role": "인프라", "drink": "아메리카노"}, '
        '"5": {"name": "현우", "role": "프론트", "drink": "에스프레소"}}\n```'
    ),
    verifier=_verify_t2,
)


# ---------------------------------------------------------------------------
# T3: Algorithmic Coding — Shortest Path with up to K Free Edge Skips + Directed Cycles
# ---------------------------------------------------------------------------
T3_HIDDEN_TESTS = r"""
# Hidden tests for min_cost_with_k_skips(n, edges, src, dst, k)
assert min_cost_with_k_skips(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 0) == 25
assert min_cost_with_k_skips(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 0, 3, 1) == 0
assert min_cost_with_k_skips(5, [(0,1,5),(1,2,100),(2,3,5),(3,4,100)], 0, 4, 0) == 210
assert min_cost_with_k_skips(5, [(0,1,5),(1,2,100),(2,3,5),(3,4,100)], 0, 4, 1) == 110
assert min_cost_with_k_skips(5, [(0,1,5),(1,2,100),(2,3,5),(3,4,100)], 0, 4, 2) == 10
assert min_cost_with_k_skips(3, [(0,1,7),(1,0,2)], 0, 2, 2) == -1
assert min_cost_with_k_skips(1, [], 0, 0, 0) == 0
# Multi-edges between same nodes & k larger than path length
assert min_cost_with_k_skips(4, [(0,1,50),(0,1,3),(1,2,4),(2,3,50)], 0, 3, 5) == 0
# Non-trivial graph where taking a longer edge count saves cost via 1 skip
edges_tricky = [
    (0,1,4),(1,2,4),(2,5,4),          # 12 with 0 skips, 8 with 1 skip
    (0,3,2),(3,4,999),(4,5,2),        # 1003 with 0 skips, 4 with 1 skip!
    (4,1,1),(1,3,1),                  # cycles
]
assert min_cost_with_k_skips(6, edges_tricky, 0, 5, 0) == 12
assert min_cost_with_k_skips(6, edges_tricky, 0, 5, 1) == 4
# Performance check: 400 nodes, k=10
perf_edges = []
for i in range(399):
    perf_edges.append((i, i + 1, 100 if i % 20 == 0 else 1))
    if i + 2 < 400:
        perf_edges.append((i, i + 2, 5))
ans_perf = min_cost_with_k_skips(400, perf_edges, 0, 399, 10)
assert ans_perf == 1379 or ans_perf == 100 * 10 + 379 or ans_perf < 1500
# Exact DP reference check on perf_edges
import heapq
INF = 10**18
adj = [[] for _ in range(400)]
for u, v, w in perf_edges:
    adj[u].append((v, w))
dist = [[INF] * 11 for _ in range(400)]
dist[0][0] = 0
pq = [(0, 0, 0)]
while pq:
    d, u, used = heapq.heappop(pq)
    if d != dist[u][used]: continue
    for v, w in adj[u]:
        if d + w < dist[v][used]:
            dist[v][used] = d + w
            heapq.heappush(pq, (d + w, v, used))
        if used < 10 and d < dist[v][used + 1]:
            dist[v][used + 1] = d
            heapq.heappush(pq, (d, v, used + 1))
expected_perf = min(dist[399])
assert ans_perf == expected_perf, f"perf mismatch: got {ans_perf}, expected {expected_perf}"
print(f"All 10 hidden tests passed (perf_ans={ans_perf})")
"""


def _verify_t3(text: str) -> VerificationResult:
    code = _extract_code(text, "python", must_contain="def min_cost_with_k_skips")
    if "def min_cost_with_k_skips" not in code:
        return VerificationResult(False, 0.0, "Function min_cost_with_k_skips not defined")
    return _run_python_tests(code, T3_HIDDEN_TESTS)


T3_REFERENCE = """```python
import heapq

def min_cost_with_k_skips(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int:
    if src == dst:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    max_k = min(k, max(0, n - 1))
    INF = 10**18
    dist = [[INF] * (max_k + 1) for _ in range(n)]
    dist[src][0] = 0
    pq: list[tuple[int, int, int]] = [(0, src, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d > dist[u][used]:
            continue
        if u == dst:
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][used]:
                dist[v][used] = nd
                heapq.heappush(pq, (nd, v, used))
            if used < max_k and d < dist[v][used + 1]:
                dist[v][used + 1] = d
                heapq.heappush(pq, (d, v, used + 1))
    ans = min(dist[dst])
    return -1 if ans == INF else ans
```"""

T3_TASK = BenchmarkTask(
    task_id="T3_algo_k_skip_path",
    title="알고리즘 코딩 (K-Skip 최단경로)",
    category="Coding/Algo",
    difficulty="Hard",
    system_prompt="정확하고 효율적인 Python 표준 라이브러리 코드만 작성하세요.",
    user_prompt=(
        "가중치가 음이 아닌 정수인 방향 그래프(사이클 및 다중 간선 가능)에서, 정점 `src`에서 `dst`로 가는 "
        "최소 비용을 구하는 Python 함수 `min_cost_with_k_skips(n, edges, src, dst, k)`를 작성하세요.\n\n"
        "- 정점은 `0`부터 `n - 1`까지 번호가 매겨져 있습니다.\n"
        "- `edges`는 `(u, v, w)` 튜플 리스트(`w >= 0`)입니다.\n"
        "- 경로상에서 최대 `k`개의 간선은 비용을 `0`으로 면제(스킵)할 수 있습니다.\n"
        "- 도달 불가능하면 `-1`을 반환합니다.\n"
        "- `src == dst`이면 `0`을 반환합니다.\n"
        "- 시간복잡도 `O((E + V) * K * log(V * K))` 이하로 구현하세요.\n\n"
        "반드시 `python` 코드 블록 안에 함수 정의를 포함해 답하세요."
    ),
    reference_solution=T3_REFERENCE,
    verifier=_verify_t3,
)


# ---------------------------------------------------------------------------
# T4: Subtle Multi-Bug Security & Precision Audit Patch
# ---------------------------------------------------------------------------
T4_HIDDEN_TESTS = r"""
import inspect, hmac
from decimal import Decimal

# 1. Verify HMAC signature rejects empty / short / wrong sig and uses constant-time comparison
src_code = inspect.getsource(verify_and_charge)
assert "compare_digest" in src_code, "Must use hmac.compare_digest for constant-time verification"

secret = b"super-secret-key-2026"
payload = "order=991&amount=19.99&qty=3"
good_sig = hmac.new(secret, payload.encode("utf-8"), "sha256").hexdigest()

# Valid case: 19.99 * 3 = 59.97, 8.25% tax = 4.947525 -> 4.95 -> total 64.92
res = verify_and_charge(secret, payload, good_sig, price=19.99, qty=3, tax_rate=0.0825)
assert res == {"ok": True, "total_cents": 6492}, f"Unexpected valid res: {res}"

# Float trap case: 0.1 + 0.2 style precision -> 1.005 * 1 with 0% tax = 101 cents (HALF_UP), NOT 100!
p2 = "order=992"
s2 = hmac.new(secret, p2.encode("utf-8"), "sha256").hexdigest()
res2 = verify_and_charge(secret, p2, s2, price=1.005, qty=1, tax_rate=0.0)
assert res2 == {"ok": True, "total_cents": 101}, f"Float HALF_UP trap failed: {res2}"

# Empty signature / prefix bypass attack MUST raise ValueError (not be swallowed by finally: return!)
for bad_sig in ["", good_sig[:1], good_sig[:10], "0" * 64]:
    raised = False
    try:
        verify_and_charge(secret, payload, bad_sig, price=10.0, qty=1, tax_rate=0.1)
    except ValueError:
        raised = True
    assert raised, f"Bad signature '{bad_sig}' must raise ValueError, not return!"

# Negative qty/price MUST raise ValueError (must NOT be swallowed!)
for bad_args in [(-1.0, 1, 0.1), (10.0, 0, 0.1), (10.0, 1, -0.05)]:
    raised = False
    try:
        verify_and_charge(secret, payload, good_sig, *bad_args)
    except ValueError:
        raised = True
    assert raised, f"Invalid args {bad_args} must raise ValueError!"

# Default audit_log list must not leak across calls if optional parameter exists
print("All 9 security & precision regression tests passed")
"""


def _verify_t4(text: str) -> VerificationResult:
    code = _extract_code(text, "python", must_contain="def verify_and_charge")
    if "def verify_and_charge" not in code:
        return VerificationResult(False, 0.0, "Function verify_and_charge not defined")
    return _run_python_tests(code, T4_HIDDEN_TESTS)


T4_REFERENCE = """```python
import hmac
import hashlib
from decimal import Decimal, ROUND_HALF_UP

def verify_and_charge(
    secret: bytes,
    payload: str,
    signature: str,
    price: float | str | Decimal,
    qty: int,
    tax_rate: float | str | Decimal,
) -> dict:
    expected = hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not isinstance(signature, str) or not hmac.compare_digest(expected, signature):
        raise ValueError("Invalid signature")

    dec_price = Decimal(str(price))
    dec_tax = Decimal(str(tax_rate))
    if dec_price < 0 or qty <= 0 or dec_tax < 0:
        raise ValueError("Invalid pricing or quantity parameters")

    subtotal = dec_price * Decimal(qty)
    total = subtotal * (Decimal("1") + dec_tax)
    total_cents = int((total * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return {"ok": True, "total_cents": total_cents}
```"""

T4_TASK = BenchmarkTask(
    task_id="T4_security_bug_patch",
    title="보안·예외·부동소수점 복합 결함 패치",
    category="Security/Audit",
    difficulty="Hard",
    system_prompt="보안 취약점과 정밀도 버그를 모두 제거한 안전한 Python 패치 함수를 작성하세요.",
    user_prompt=(
        "아래 레거시 결제 검증 함수에는 치명적인 보안·예외처리·금액 반올림 결함이 숨어 있습니다.\n\n"
        "```python\n"
        "import hmac, hashlib\n\n"
        "def verify_and_charge(secret, payload, signature, price, qty, tax_rate):\n"
        "    result = {'ok': False, 'total_cents': 0}\n"
        "    try:\n"
        "        expected = hmac.new(secret, payload.encode('utf-8'), hashlib.sha256).hexdigest()\n"
        "        if not expected.startswith(signature):\n"
        "            raise ValueError('Invalid signature')\n"
        "        if price < 0 or qty <= 0 or tax_rate < 0:\n"
        "            raise ValueError('Invalid args')\n"
        "        total_cents = round(price * qty * (1 + tax_rate) * 100)\n"
        "        result = {'ok': True, 'total_cents': total_cents}\n"
        "    finally:\n"
        "        return result\n"
        "```\n\n"
        "모든 결함을 수정한 `verify_and_charge(secret, payload, signature, price, qty, tax_rate)` 함수를 작성하세요:\n"
        "1. 상수 시간 HMAC-SHA256 전체 서명 검증(`hmac.compare_digest`)을 사용하고, 빈 문자열/접두사/불일치 서명은 반드시 `ValueError`를 발생시킬 것.\n"
        "2. `price < 0`, `qty <= 0`, `tax_rate < 0`인 경우 반드시 `ValueError`를 발생시킬 것 (예외가 삼켜지지 않아야 함).\n"
        "3. `float` 입력(예: `price=1.005`)도 이진 부동소수점 오차 없이 `Decimal(str(...))`과 `ROUND_HALF_UP`으로 센트 단위 정수를 정확히 계산하여 `{'ok': True, 'total_cents': int}`를 반환할 것.\n\n"
        "`python` 코드 블록에 완성된 함수 전체를 출력하세요."
    ),
    reference_solution=T4_REFERENCE,
    verifier=_verify_t4,
)


# ---------------------------------------------------------------------------
# T5: Number Theory (CRT + Digit Sum Mod 9)
# ---------------------------------------------------------------------------
def _verify_t5(text: str) -> VerificationResult:
    data = _extract_json(text)
    if isinstance(data, dict):
        cnt = data.get("count")
        mn = data.get("min_n")
        mx = data.get("max_n")
        checks = [(cnt == 14, f"count={cnt}!=14"), (mn == 423, f"min_n={mn}!=423"), (mx == 9432, f"max_n={mx}!=9432")]
        matched = sum(1 for ok, _ in checks if ok)
        score = round(matched / 3, 4)
        return VerificationResult(
            matched == 3,
            score,
            "Exact CRT solution (count=14, min=423, max=9432)" if matched == 3 else "; ".join(msg for ok, msg in checks if not ok),
        )
    return VerificationResult(False, 0.0, "Valid JSON object not found")


T5_TASK = BenchmarkTask(
    task_id="T5_number_theory_crt",
    title="정수론 중국인의 나머지 정리 (CRT)",
    category="Math/Theory",
    difficulty="Medium",
    system_prompt="정확한 수학적 풀이를 거쳐 마지막에 지정된 JSON 형식으로 답하세요.",
    user_prompt=(
        "1 이상 10,000 이하의 자연수 $n$ 중에서 아래 세 조건을 모두 만족하는 수의 개수(`count`), "
        "가장 작은 수(`min_n`), 가장 큰 수(`max_n`)를 구하세요.\n\n"
        "- $n \\equiv 3 \\pmod{7}$\n"
        "- $n \\equiv 5 \\pmod{11}$\n"
        "- $n$의 십진법 각 자리 숫자의 합이 9의 배수이다.\n\n"
        "마지막에 반드시 아래 JSON 코드 블록을 출력하세요:\n"
        '```json\n{"count": 0, "min_n": 0, "max_n": 0}\n```'
    ),
    reference_solution='```json\n{"count": 14, "min_n": 423, "max_n": 9432}\n```',
    verifier=_verify_t5,
)


# ---------------------------------------------------------------------------
# T6: Strict Multi-Constraint Korean Technical Output
# ---------------------------------------------------------------------------
def _verify_t6(text: str) -> VerificationResult:
    data = _extract_json(text)
    if not isinstance(data, dict):
        return VerificationResult(False, 0.0, "Valid JSON object not found")
    checks: list[tuple[bool, str]] = []
    # 1. Exact top-level keys
    expected_keys = {"headline", "bullets", "risk_note"}
    checks.append((set(data.keys()) == expected_keys, f"keys={set(data.keys())}"))
    # 2. headline length 15..35 chars (Korean prose)
    hl = str(data.get("headline", "")).strip()
    checks.append((15 <= len(hl) <= 35, f"headline_len={len(hl)}"))
    # 3. bullets: list of exactly 3 strings, each ends with '다.' and contains a required number
    bullets = data.get("bullets")
    is_3_list = isinstance(bullets, list) and len(bullets) == 3 and all(isinstance(b, str) for b in bullets)
    checks.append((is_3_list, f"bullets_count={len(bullets) if isinstance(bullets, list) else 'invalid'}"))
    if is_3_list:
        all_end_da = all(b.strip().endswith("다.") for b in bullets)
        checks.append((all_end_da, "all bullets must end with '다.'"))
        joined = " ".join(bullets)
        has_nums = all(tok in joined for tok in ("35B", "3B", "1M"))
        checks.append((has_nums, "bullets must include '35B', '3B', and '1M'"))
    else:
        checks.append((False, "bullets ending check skipped"))
        checks.append((False, "bullets number check skipped"))
    # 4. Forbidden words absent across entire JSON values
    full_val_text = json.dumps(data, ensure_ascii=False)
    forbidden = ["혁신적", "압도적", "최고의", "완벽한"]
    no_forbidden = all(w not in full_val_text for w in forbidden)
    checks.append((no_forbidden, "forbidden hype word detected"))
    # 5. risk_note: single sentence 25..70 chars containing '20B' or '113'
    rn = str(data.get("risk_note", "")).strip()
    checks.append((25 <= len(rn) <= 70 and ("20B" in rn or "113" in rn), f"risk_note_len={len(rn)}, has_mem_num={'20B' in rn or '113' in rn}"))

    matched = sum(1 for ok, _ in checks if ok)
    score = round(matched / len(checks), 4)
    passed = matched == len(checks)
    detail = f"All {len(checks)}/{len(checks)} constraints satisfied" if passed else "; ".join(msg for ok, msg in checks if not ok)
    return VerificationResult(passed, score, detail)


T6_TASK = BenchmarkTask(
    task_id="T6_ko_strict_constraints",
    title="한국어 다중 제약 JSON 생성",
    category="Korean/Format",
    difficulty="Medium",
    system_prompt="모든 형식·글자수·금지어 제약을 100% 준수해 순수 JSON만 출력하세요.",
    user_prompt=(
        "다음 팩트만 바탕으로 한국어 기술 브리핑 JSON을 작성하세요.\n"
        "[팩트] Qwen4-35B-A3B는 총 35B(활성 3B) MoE 구조에 20B n-gram 임베딩과 2B MTP를 더해 BF16 기준 약 113.7GB 용량을 차지하며, "
        "Gated DeltaNet과 Qwen Sparse Attention 하이브리드 구조로 1M 컨텍스트를 네이티브 지원합니다.\n\n"
        "반드시 아래 제약을 모두 만족하는 JSON 코드 블록 하나만 출력하세요:\n"
        "1. 최상위 키는 정확히 `headline`, `bullets`, `risk_note` 3개만 허용.\n"
        "2. `headline`: 공백 포함 15자 이상 35자 이하의 한국어 한 줄 제목.\n"
        "3. `bullets`: 정확히 3개의 문자열 배열. 각 문장은 반드시 `다.`로 끝나야 하며, 3개 문장 전체에 `35B`, `3B`, `1M` 문자열이 모두 포함되어야 함.\n"
        "4. `risk_note`: 공백 포함 25자 이상 70자 이하의 단일 문장으로, `20B` 또는 `113` 중 하나를 포함해 메모리/용량 주의점을 서술.\n"
        "5. 전체 JSON 어디에도 금지어(`혁신적`, `압도적`, `최고의`, `완벽한`)를 절대 사용하지 말 것."
    ),
    reference_solution=(
        '```json\n'
        '{\n'
        '  "headline": "Qwen4-35B-A3B 경량 MoE 아키텍처 요약",\n'
        '  "bullets": [\n'
        '    "이 모델은 총 35B 파라미터 중 토큰당 3B만 활성화하는 희소 MoE 구조로 설계되었다.",\n'
        '    "Gated DeltaNet과 희소 어텐션을 결합해 네이티브 1M 컨텍스트 윈도우를 지원한다.",\n'
        '    "추가 n-gram 임베딩과 MTP 계층을 통해 연산 증가 없이 추론 효율을 높였다."\n'
        '  ],\n'
        '  "risk_note": "20B 임베딩과 MTP가 포함되어 BF16 가중치 전체 용량이 약 113.7GB에 달한다."\n'
        '}\n```'
    ),
    verifier=_verify_t6,
)


# ---------------------------------------------------------------------------
# T7: Counter-Intuitive Bayesian Inference (Two Independent Defective Samples)
# ---------------------------------------------------------------------------
def _verify_t7(text: str) -> VerificationResult:
    data = _extract_json(text)
    if not isinstance(data, dict):
        return VerificationResult(False, 0.0, "Valid JSON object not found")
    num = data.get("numerator")
    den = data.get("denominator")
    ok = (num == 49 and den == 86)
    if ok:
        return VerificationResult(True, 1.0, "Exact reduced fraction 49/86 (0.5698)")
    # Detect classic single-chip trap answer (14/37)
    if num == 14 and den == 37:
        return VerificationResult(False, 0.0, "Fell for single-chip trap (14/37 instead of squared two-chip 49/86)")
    return VerificationResult(False, 0.0, f"Got {num}/{den}, expected 49/86")


T7_TASK = BenchmarkTask(
    task_id="T7_bayes_two_defects",
    title="조건부 확률 함정 (2회 독립 불량 베이즈)",
    category="Reasoning/Prob",
    difficulty="Hard",
    system_prompt="문제를 주의 깊게 읽고 정확한 기약분수를 JSON으로 출력하세요.",
    user_prompt=(
        "어느 반도체 공장에 A, B, C 세 개의 생산 라인이 있습니다.\n"
        "- A 라인: 전체 생산량의 45%, 칩 불량률 2%\n"
        "- B 라인: 전체 생산량의 35%, 칩 불량률 4%\n"
        "- C 라인: 전체 생산량의 20%, 칩 불량률 7%\n\n"
        "품질 검사원이 전체 생산량 비중대로 **하나의 라인을 무작위로 선택한 뒤**, "
        "그 **동일한 라인에서 칩 2개를 독립적으로 뽑아 검사**했더니 **2개 모두 불량**이었습니다.\n"
        "이때 선택된 라인이 **C 라인일 조건부 확률**을 기약분수 $\\frac{\\text{numerator}}{\\text{denominator}}$로 구하세요.\n\n"
        "마지막에 반드시 아래 JSON 코드 블록을 출력하세요:\n"
        '```json\n{"numerator": 0, "denominator": 0}\n```'
    ),
    reference_solution='```json\n{"numerator": 49, "denominator": 86}\n```',
    verifier=_verify_t7,
)


# ---------------------------------------------------------------------------
# T8: Real SQLite Cohort Retention & Repeat Revenue Synthesis
# ---------------------------------------------------------------------------
T8_SEED_SQL = """
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    order_date TEXT NOT NULL,
    amount INTEGER NOT NULL,
    status TEXT NOT NULL
);
INSERT INTO orders VALUES
(1, 'U1', '2026-01-05', 10000, 'paid'),
(2, 'U1', '2026-01-20', 25000, 'cancelled'),
(3, 'U1', '2026-02-10', 15000, 'paid'),
(4, 'U1', '2026-03-01', 30000, 'paid'),
(5, 'U2', '2026-01-12', 50000, 'paid'),
(6, 'U2', '2026-01-12', 20000, 'paid'),
(7, 'U2', '2026-02-05', 10000, 'refunded'),
(8, 'U3', '2026-01-03', 12000, 'cancelled'),
(9, 'U3', '2026-02-14', 40000, 'paid'),
(10, 'U3', '2026-03-08', 22000, 'paid'),
(11, 'U4', '2026-02-01', 18000, 'paid'),
(12, 'U4', '2026-03-19', 18000, 'paid'),
(13, 'U4', '2026-03-25', 12000, 'paid'),
(14, 'U5', '2026-01-10', 90000, 'paid');
"""


def _verify_t8(text: str) -> VerificationResult:
    sql = _extract_code(text, "sql").strip()
    if not sql:
        return VerificationResult(False, 0.0, "No SQL query extracted")
    if re.search(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH)\b", sql, flags=re.I):
        return VerificationResult(False, 0.0, "Disallowed write statement in SQL")
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(T8_SEED_SQL)
        rows = con.execute(sql).fetchall()
    except Exception as exc:
        return VerificationResult(False, 0.0, f"SQLite execution error: {exc}")
    finally:
        con.close()
    expected = [("2026-01", 3, 1, 15000), ("2026-02", 2, 2, 52000)]
    norm_rows = [tuple(r) for r in rows]
    if norm_rows == expected:
        return VerificationResult(True, 1.0, f"Exact SQLite rows matched: {norm_rows}")
    return VerificationResult(False, 0.0, f"Rows mismatch: got={norm_rows}, expected={expected}")


T8_REFERENCE = """```sql
WITH paid AS (
    SELECT user_id, substr(order_date, 1, 7) AS ym, amount
    FROM orders
    WHERE status = 'paid'
),
first_paid AS (
    SELECT user_id, MIN(ym) AS cohort_month
    FROM paid
    GROUP BY user_id
),
cohort_next AS (
    SELECT
        user_id,
        cohort_month,
        strftime('%Y-%m', date(cohort_month || '-01', '+1 month')) AS next_month
    FROM first_paid
)
SELECT
    c.cohort_month,
    COUNT(DISTINCT c.user_id) AS cohort_size,
    COUNT(DISTINCT p.user_id) AS retained_next_month,
    COALESCE(SUM(p.amount), 0) AS next_month_paid_revenue
FROM cohort_next c
LEFT JOIN paid p
    ON p.user_id = c.user_id AND p.ym = c.next_month
GROUP BY c.cohort_month
ORDER BY c.cohort_month ASC;
```"""

T8_TASK = BenchmarkTask(
    task_id="T8_sqlite_cohort_retention",
    title="SQLite 코호트 리텐션·익월 매출 쿼리",
    category="SQL/Data",
    difficulty="Hard",
    system_prompt="SQLite 3에서 오류 없이 실행되는 단일 SELECT(CTE 허용) 쿼리를 작성하세요.",
    user_prompt=(
        "SQLite 3 테이블 `orders(order_id INTEGER, user_id TEXT, order_date TEXT 'YYYY-MM-DD', amount INTEGER, status TEXT)`가 있습니다.\n"
        "`status`는 `'paid'`, `'cancelled'`, `'refunded'` 중 하나입니다.\n\n"
        "각 사용자의 **최초 `'paid'` 주문이 발생한 월(`YYYY-MM`)**을 그 사용자의 `cohort_month`로 정의할 때, "
        "`cohort_month`별로 아래 4개 컬럼을 구하는 **단일 SQLite 쿼리**를 작성하세요:\n"
        "1. `cohort_month`: 코호트 월 (`YYYY-MM`)\n"
        "2. `cohort_size`: 해당 월에 최초 `'paid'` 주문을 한 고유 사용자 수\n"
        "3. `retained_next_month`: 해당 코호트 사용자 중 **바로 다음 달(캘린더 +1개월)**에도 1건 이상의 `'paid'` 주문을 한 고유 사용자 수\n"
        "4. `next_month_paid_revenue`: 그 익월 재구매 코호트 사용자들이 **바로 다음 달**에 발생시킨 `'paid'` 주문 금액 합계 (없으면 0)\n\n"
        "주의:\n"
        "- `'cancelled'`, `'refunded'` 주문은 코호트 산정·재구매·매출 집계 모두에서 제외합니다.\n"
        "- 한 사용자가 익월에 여러 건 `'paid'` 주문을 해도 `retained_next_month`에는 1명으로, 매출은 전체 합산합니다.\n"
        "- 결과는 `cohort_month ASC`로 정렬합니다.\n\n"
        "`sql` 코드 블록 안에 쿼리만 출력하세요."
    ),
    reference_solution=T8_REFERENCE,
    verifier=_verify_t8,
)


ALL_TASKS: list[BenchmarkTask] = [
    T1_TASK,
    T2_TASK,
    T3_TASK,
    T4_TASK,
    T5_TASK,
    T6_TASK,
    T7_TASK,
    T8_TASK,
]

TASKS_BY_ID: dict[str, BenchmarkTask] = {t.task_id: t for t in ALL_TASKS}
