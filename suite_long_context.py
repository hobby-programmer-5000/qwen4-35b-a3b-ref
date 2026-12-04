"""Suite 4B: Qwen4-35B-A3B Long-Context Scaling Stress Test (16K -> 64K -> 128K -> 256K -> 512K).

Empirically tests Qwen4's Gated DeltaNet + Qwen Sparse Attention (QSA) hybrid 1M-context architecture:
  - Generates non-repetitive, uniquely seeded technical incident logs (no trivial string multiplication).
  - Plants 3 distinct Korean/numeric needles at 10% (Head), 50% (Dead Middle), and 90% (Tail).
  - Requires exact retrieval of ALL 3 needles PLUS cross-needle arithmetic sum in strict JSON.
  - Measures prompt_tokens, TTFT scaling, decode TPS scaling, 4/4 accuracy, and USD cost across 5 scales.

Results are saved to results/suite_long_context.json.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, calculate_cost_usd, load_runtime_config
from run_benchmark import auto_detect_region, stream_qwen4_completion

RESULTS_PATH = PROJECT_ROOT / "results" / "suite_long_context.json"

SERVICES = [
    "auth-gateway", "billing-ledger", "kv-router", "vector-indexer", "telemetry-ingest",
    "order-matcher", "media-transcoder", "edge-proxy", "feature-store", "scheduler-core",
    "cache-warmer", "policy-engine", "stream-broker", "audit-collector", "gpu-dispatcher",
]
REGIONS = ["ap-southeast-1", "ap-northeast-1", "eu-central-1", "us-east-1", "cn-hongkong"]
EVENTS = [
    "observed transient tail-latency spike during rolling canary swap; autoscaler held replica count steady",
    "completed checkpoint compaction across 16 shards with zero dropped messages and verified CRC32 checksum",
    "rebalanced gRPC connection pool after upstream DNS TTL rotation; p95 stabilized within 45 seconds",
    "throttled batch backfill worker to protect interactive inference SLO under peak afternoon load",
    "rotated TLS leaf certificate automatically via SPIFFE workload identity without active stream resets",
    "evicted cold KV cache pages from secondary NVMe tier while preserving active long-context sessions",
    "verified failover drill readiness across twin availability zones with synthetic read-only traffic",
    "applied hotfix patch to rate-limiter token bucket preventing burst starvation on tenant queues",
]


def build_haystack_with_needles(target_tokens: int, seed: int) -> tuple[str, dict[str, Any]]:
    """Generate unique log paragraphs totaling ~target_tokens with 3 needles at 10%, 50%, 90%."""
    rng = random.Random(seed)
    # ~1 token per ~3.4 chars for English+digit log text; each entry is ~58 tokens (~200 chars)
    est_tokens_per_entry = 62
    n_entries = max(120, target_tokens // est_tokens_per_entry)

    n1_code = f"ALPHA-{rng.randint(1000, 9999)}"
    n1_val = rng.randint(1100, 4900)
    n2_code = f"MID-{rng.randint(1000, 9999)}"
    n2_val = rng.randint(2100, 5900)
    n3_code = f"OMEGA-{rng.randint(1000, 9999)}"
    n3_val = rng.randint(3100, 6900)

    pos1 = int(n_entries * 0.10)
    pos2 = int(n_entries * 0.50)
    pos3 = int(n_entries * 0.90)

    lines: list[str] = [
        f"=== DISTRIBUTED CLUSTER TELEMETRY ARCHIVE (RUN_SEED={seed}, ENTRIES={n_entries}) ===\n"
    ]
    for i in range(n_entries):
        if i == pos1:
            lines.append(
                f"\n[CRITICAL-NEEDLE-HEAD | 2026-12-01T08:15:00Z] "
                f"초기 구간(10% 지점) 핵심 감사 기록: 프로젝트 코드명은 `{n1_code}`이며, "
                f"1차 승인 예산(budget_a)은 정확히 `{n1_val}` 입니다.\n\n"
            )
        elif i == pos2:
            lines.append(
                f"\n[CRITICAL-NEEDLE-MIDDLE | 2026-12-02T14:42:10Z] "
                f"중간 구간(50% 지점) 핵심 감사 기록: 백업 장애복구 코드는 `{n2_code}`이며, "
                f"2차 승인 예산(budget_b)은 정확히 `{n2_val}` 입니다.\n\n"
            )
        elif i == pos3:
            lines.append(
                f"\n[CRITICAL-NEEDLE-TAIL | 2026-12-03T22:09:55Z] "
                f"후반 구간(90% 지점) 핵심 감사 기록: 최종 카나리 토큰은 `{n3_code}`이며, "
                f"3차 승인 예산(budget_c)은 정확히 `{n3_val}` 입니다.\n\n"
            )

        svc = SERVICES[rng.randrange(len(SERVICES))]
        reg = REGIONS[rng.randrange(len(REGIONS))]
        ev = EVENTS[rng.randrange(len(EVENTS))]
        day = 1 + (i % 28)
        hr = (i * 7) % 24
        mn = (i * 13) % 60
        sc = (i * 29) % 60
        lat = rng.randint(18, 490)
        qps = rng.randint(120, 9800)
        req = f"req-{seed}-{i:06d}-{rng.randint(100,999)}"
        lines.append(
            f"[2026-11-{day:02d}T{hr:02d}:{mn:02d}:{sc:02d}Z] [{reg}] [{svc}] ({req}) "
            f"p99={lat}ms qps={qps} mem={rng.randint(35,88)}% — {ev}.\n"
        )

    gt = {
        "head_code": n1_code,
        "mid_code": n2_code,
        "tail_code": n3_code,
        "budget_a": n1_val,
        "budget_b": n2_val,
        "budget_c": n3_val,
        "total_budget": n1_val + n2_val + n3_val,
    }
    return "".join(lines), gt


def parse_json(text: str) -> dict | None:
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for b in reversed(re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)):
        try:
            obj = json.loads(b.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    print(f"\n=== SUITE 4B: LONG-CONTEXT SCALING TEST (16K -> 512K) ({cfg['model']} @ {cfg['region']}) ===")
    scales = [
        ("16K", 16000, 101),
        ("64K", 64000, 202),
        ("128K", 128000, 303),
        ("256K", 256000, 404),
        ("512K", 512000, 505),
    ]

    runs: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for label, target_tok, seed in scales:
            haystack, gt = build_haystack_with_needles(target_tok, seed)
            prompt_tail = (
                "\n\n=== 질문 ===\n"
                "위 전체 분산 클러스터 로그 아카이브 안에 숨겨진 3개의 `[CRITICAL-NEEDLE-*]` 감사 기록(초기 10%, 중간 50%, 후반 90%)을 모두 찾아내고, "
                "`budget_a + budget_b + budget_c` 합계(`total_budget`)까지 정확히 계산하여 순수 JSON으로만 답하세요:\n"
                '{"head_code": "", "mid_code": "", "tail_code": "", "budget_a": 0, "budget_b": 0, "budget_c": 0, "total_budget": 0}'
            )
            payload = {
                "model": cfg["model"],
                "messages": [
                    {"role": "system", "content": "You are a precise long-context log auditor. Respond with valid JSON only."},
                    {"role": "user", "content": haystack + prompt_tail},
                ],
                "enable_thinking": True,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": 2048,
                "stream": True,
                "stream_options": {"include_usage": True},
            }

            try:
                res = stream_qwen4_completion(
                    client=client,
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    payload=payload,
                    timeout_s=300.0,
                )
                parsed = parse_json(res["answer_text"])
                checks = {}
                if parsed:
                    for k, exp in gt.items():
                        got = parsed.get(k)
                        if isinstance(exp, int):
                            try:
                                checks[k] = int(got) == exp
                            except Exception:
                                checks[k] = False
                        else:
                            checks[k] = str(got).strip() == exp
                else:
                    checks = {k: False for k in gt}

                hits = sum(1 for v in checks.values() if v)
                passed = hits == len(gt)
                cost = float(
                    calculate_cost_usd(
                        prompt_tokens=res["prompt_tokens"],
                        completion_tokens=res["completion_tokens"],
                        cached_tokens=res["cached_tokens"],
                        pricing=cfg["pricing"],
                    )
                )
                rec = {
                    "scale_label": label,
                    "target_tokens": target_tok,
                    "actual_prompt_tokens": res["prompt_tokens"],
                    "ttft_any_ms": res["ttft_any_ms"],
                    "ttft_answer_ms": res["ttft_answer_ms"],
                    "total_time_s": res["total_time_s"],
                    "decode_tps": res["decode_tps"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "answer_tokens": res["answer_tokens"],
                    "cost_usd": cost,
                    "passed": passed,
                    "score": round(hits / len(gt), 4),
                    "checks": checks,
                    "ground_truth": gt,
                    "parsed": parsed,
                    "error": None,
                }
                print(
                    f"  [{label:<4} | actual={res['prompt_tokens']:>7} tok] {'PASS' if passed else 'FAIL'} ({hits}/{len(gt)}) "
                    f"| ttft_any={res['ttft_any_ms']:>7.0f}ms | ttft_ans={str(res['ttft_answer_ms']):>7}ms "
                    f"| total={res['total_time_s']:>6.2f}s | tps={res['decode_tps']:>5.1f} | ${cost:.5f}"
                )
            except Exception as exc:
                rec = {
                    "scale_label": label,
                    "target_tokens": target_tok,
                    "passed": False,
                    "score": 0.0,
                    "cost_usd": 0.0,
                    "error": str(exc)[:300],
                }
                print(f"  [{label:<4}] ERROR: {rec['error']}")
            runs.append(rec)

    total_cost = sum(r.get("cost_usd", 0.0) for r in runs)
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "region": cfg["region"],
        "total_cost_usd": round(total_cost, 6),
        "runs": runs,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSuite 4B done! Total cost: ${total_cost:.5f} (~{total_cost * 1400:.1f} KRW) -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
