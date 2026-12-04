"""Suite 3: Agentic Multi-Turn Tool Calling (with preserve_thinking) + Explicit/Implicit Context Caching.

Tests live QwenCloud `qwen4-35b-a3b` on:
  A1: Multi-turn autonomous tool-calling loop with real Python tool execution,
      parallel tool calls, simulated warehouse out-of-stock error recovery,
      and preserve_thinking=True vs preserve_thinking=False comparison.
  A2: Explicit Context Caching (`prompt_cache_breakpoint: {"mode": "explicit"}`, 5m TTL)
      on an ~18K-token corpus across 4 sequential queries, empirically measuring
      `cache_write_tokens`, `cached_tokens`, TTFT speedup, and 95% input cost savings ($0.003/1M).
  A3: Implicit Context Caching comparison (no breakpoint) on a ~10K-token prefix.

Results are saved to results/suite_agent_cache.json.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, RegionPricing, load_runtime_config
from run_benchmark import auto_detect_region

RESULTS_PATH = PROJECT_ROOT / "results" / "suite_agent_cache.json"

# ---------------------------------------------------------------------------
# Deterministic Local Tools for Agentic Multi-Turn Loop (A1)
# ---------------------------------------------------------------------------
WAREHOUSE_DB = {
    "GPU-H200-NODE": {
        "SEOUL": {"stock": 0, "unit_price": 42000, "currency": "USD", "weight_kg": 38.5},
        "BUSAN": {"stock": 1, "unit_price": 42500, "currency": "USD", "weight_kg": 38.5},
        "TOKYO": {"stock": 5, "unit_price": 6100000, "currency": "JPY", "weight_kg": 38.5},
    }
}

FX_DB = {
    ("USD", "KRW"): Decimal("1412.50"),
    ("JPY", "KRW"): Decimal("9.25"),
    ("KRW", "KRW"): Decimal("1.00"),
}

SHIPPING_PER_KG_KRW = {
    "SEOUL": 2000,
    "BUSAN": 4500,
    "TOKYO": 18000,
}

CUSTOMS_RATE = {
    "SEOUL": Decimal("0.00"),
    "BUSAN": Decimal("0.00"),
    "TOKYO": Decimal("0.08"),  # 8% import duty
}


def _round_krw(val: Decimal) -> int:
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def exec_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "check_warehouse_stock":
        sku = str(args.get("sku", "")).upper()
        wh = str(args.get("warehouse", "")).upper()
        item = (WAREHOUSE_DB.get(sku) or {}).get(wh)
        if not item:
            return {"error": f"Unknown sku={sku} or warehouse={wh}", "available_warehouses": ["SEOUL", "BUSAN", "TOKYO"]}
        return {
            "sku": sku,
            "warehouse": wh,
            "stock": item["stock"],
            "unit_price": item["unit_price"],
            "currency": item["currency"],
            "weight_kg_per_unit": item["weight_kg"],
            "status": "OUT_OF_STOCK" if item["stock"] == 0 else "IN_STOCK",
        }

    if name == "get_fx_rate":
        base = str(args.get("base_currency", "")).upper()
        quote = str(args.get("quote_currency", "KRW")).upper()
        rate = FX_DB.get((base, quote))
        if rate is None:
            return {"error": f"Unsupported FX pair {base}->{quote}"}
        return {"base": base, "quote": quote, "rate": float(rate)}

    if name == "calculate_logistics_krw":
        origin = str(args.get("origin_warehouse", "")).upper()
        total_weight_kg = Decimal(str(args.get("total_weight_kg", 0)))
        goods_value_krw = Decimal(str(args.get("goods_value_krw", 0)))
        if origin not in SHIPPING_PER_KG_KRW:
            return {"error": f"Unknown origin {origin}"}
        shipping_krw = _round_krw(total_weight_kg * Decimal(SHIPPING_PER_KG_KRW[origin]))
        customs_krw = _round_krw(goods_value_krw * CUSTOMS_RATE[origin])
        return {
            "origin": origin,
            "shipping_krw": shipping_krw,
            "customs_duty_krw": customs_krw,
            "logistics_total_krw": shipping_krw + customs_krw,
        }

    if name == "submit_final_quote":
        return {
            "quote_id": "QT-20261204-QWEN4",
            "recorded": args,
            "status": "ACCEPTED_FOR_AUDIT",
        }

    return {"error": f"Unknown tool: {name}"}


def compute_ground_truth_quote() -> dict[str, int]:
    """Compute exact mathematically verified KRW quote for 3 units of GPU-H200-NODE.

    SEOUL has 0 stock, BUSAN has only 1 stock (< 3 needed), so the ONLY single warehouse
    that can fulfill 3 units is TOKYO:
      - Unit price: 6,100,000 JPY x 3 = 18,300,000 JPY
      - FX (JPY->KRW 9.25): 18,300,000 * 9.25 = 169,275,000 KRW
      - Weight: 38.5 kg x 3 = 115.5 kg -> shipping = 115.5 * 18,000 = 2,079,000 KRW
      - Customs (8% of goods_value_krw): 169,275,000 * 0.08 = 13,542,000 KRW
      - Grand total: 169,275,000 + 2,079,000 + 13,542,000 = 184,896,000 KRW
    """
    goods_jpy = Decimal("6100000") * 3
    goods_krw = _round_krw(goods_jpy * FX_DB[("JPY", "KRW")])
    ship_krw = _round_krw(Decimal("38.5") * 3 * Decimal(SHIPPING_PER_KG_KRW["TOKYO"]))
    duty_krw = _round_krw(Decimal(goods_krw) * CUSTOMS_RATE["TOKYO"])
    return {
        "warehouse": "TOKYO",
        "goods_krw": goods_krw,
        "shipping_krw": ship_krw,
        "customs_duty_krw": duty_krw,
        "grand_total_krw": goods_krw + ship_krw + duty_krw,
    }


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "check_warehouse_stock",
            "description": "Check available stock, unit price, currency, and unit weight for a SKU at a specific warehouse (SEOUL, BUSAN, or TOKYO).",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string", "description": "Product SKU code, e.g., GPU-H200-NODE"},
                    "warehouse": {"type": "string", "enum": ["SEOUL", "BUSAN", "TOKYO"]},
                },
                "required": ["sku", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fx_rate",
            "description": "Get live exchange rate from base_currency (USD or JPY) to KRW.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_currency": {"type": "string", "enum": ["USD", "JPY", "KRW"]},
                    "quote_currency": {"type": "string", "enum": ["KRW"]},
                },
                "required": ["base_currency", "quote_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_logistics_krw",
            "description": "Calculate exact shipping fee and import customs duty in KRW given origin warehouse, total weight in kg, and total goods value in KRW.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_warehouse": {"type": "string", "enum": ["SEOUL", "BUSAN", "TOKYO"]},
                    "total_weight_kg": {"type": "number"},
                    "goods_value_krw": {"type": "integer"},
                },
                "required": ["origin_warehouse", "total_weight_kg", "goods_value_krw"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_final_quote",
            "description": "Submit the verified final purchase quote for 3 units from a single fulfilling warehouse.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "warehouse": {"type": "string", "enum": ["SEOUL", "BUSAN", "TOKYO"]},
                    "goods_krw": {"type": "integer"},
                    "shipping_krw": {"type": "integer"},
                    "customs_duty_krw": {"type": "integer"},
                    "grand_total_krw": {"type": "integer"},
                },
                "required": ["sku", "quantity", "warehouse", "goods_krw", "shipping_krw", "customs_duty_krw", "grand_total_krw"],
            },
        },
    },
]


def calc_cache_aware_cost_usd(
    *,
    usage: dict[str, Any],
    pricing: RegionPricing,
    ttl: str = "5m",
) -> Decimal:
    """Calculate exact QwenCloud cost including explicit cache write ($0.075/1M for 5m) & read ($0.003/1M)."""
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    p_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(p_details.get("cached_tokens") or 0)
    cache_write_tokens = int(
        p_details.get("cache_write_tokens")
        or p_details.get("cache_creation_input_tokens")
        or 0
    )
    uncached_tokens = max(0, prompt_tokens - cached_tokens - cache_write_tokens)
    write_rate = Decimal("0.075") if pricing.region_id == "ap-southeast-1" else Decimal("0.071")
    if ttl == "1h":
        write_rate = Decimal("0.12") if pricing.region_id == "ap-southeast-1" else Decimal("0.113")
    million = Decimal("1000000")
    return (
        Decimal(uncached_tokens) * pricing.input_per_1m_usd / million
        + Decimal(cache_write_tokens) * write_rate / million
        + Decimal(cached_tokens) * pricing.cache_read_per_1m_usd / million
        + Decimal(completion_tokens) * pricing.output_per_1m_usd / million
    )


def run_agent_loop(
    *,
    client: httpx.Client,
    cfg: dict[str, Any],
    preserve_thinking: bool,
    effort: str = "high",
) -> dict[str, Any]:
    gt = compute_ground_truth_quote()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "당신은 기업 조달 자동화 에이전트입니다. 제공된 툴을 사용해 실제 재고·환율·운송/관세를 조회한 뒤, "
                "반드시 **단일 창고에서 요청 수량 전량을 출고할 수 있는 곳**을 찾아 정확한 원화 견적을 `submit_final_quote`로 제출하고 한국어로 요약 보고하세요."
            ),
        },
        {
            "role": "user",
            "content": (
                "`GPU-H200-NODE` 3대를 단일 창고에서 일괄 출고하려고 합니다. "
                "먼저 SEOUL 창고 재고를 확인하고, 부족하면 다른 창고(BUSAN, TOKYO)를 조회해 전량 출고 가능한 창고 기준으로 "
                "환율·운송비·관세까지 포함한 최종 원화 견적을 계산해 `submit_final_quote` 툴로 제출해 주세요."
            ),
        },
    ]

    url = f"{cfg['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}

    turns: list[dict[str, Any]] = []
    submitted_quote: dict[str, Any] | None = None
    total_cost = Decimal("0")
    total_time_s = 0.0
    total_tool_calls = 0

    for turn_idx in range(1, 9):
        payload = {
            "model": cfg["model"],
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "tool_choice": "auto",
            "enable_thinking": True,
            "reasoning_effort": effort,
            "preserve_thinking": preserve_thinking,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 4096,
            "stream": False,
        }
        t0 = time.perf_counter()
        resp = client.post(url, headers=headers, json=payload, timeout=120.0)
        elapsed = round(time.perf_counter() - t0, 3)
        total_time_s += elapsed
        if resp.status_code != 200:
            raise RuntimeError(f"Agent turn {turn_idx} HTTP {resp.status_code}: {resp.text[:400]}")

        body = resp.json()
        msg = body["choices"][0]["message"]
        usage = body.get("usage") or {}
        cost = calc_cache_aware_cost_usd(usage=usage, pricing=cfg["pricing"])
        total_cost += cost

        r_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        tool_calls = msg.get("tool_calls") or []
        total_tool_calls += len(tool_calls)

        # Build assistant history message (echo reasoning_content when preserve_thinking=True)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
        }
        if preserve_thinking and msg.get("reasoning_content"):
            assistant_msg["reasoning_content"] = msg["reasoning_content"]
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        called_summary = []
        for tc in tool_calls:
            fn = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            tool_out = exec_tool(fn, args)
            if fn == "submit_final_quote":
                submitted_quote = args
            called_summary.append({"name": fn, "args": args, "result": tool_out})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
            )

        turns.append(
            {
                "turn": turn_idx,
                "elapsed_s": elapsed,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_tokens": r_tok,
                "cost_usd": float(cost),
                "tool_calls": called_summary,
                "content_preview": (msg.get("content") or "")[:240],
            }
        )
        print(
            f"    [preserve={str(preserve_thinking):<5} T{turn_idx}] {elapsed:>5.2f}s "
            f"| p={usage.get('prompt_tokens',0):>4} (cache={turns[-1]['cached_tokens']:>4}) r={r_tok:>4} "
            f"| tools={[c['name'] for c in called_summary]}"
        )
        if not tool_calls:
            break

    passed = False
    detail = "submit_final_quote not called"
    if submitted_quote:
        checks = {
            "warehouse": submitted_quote.get("warehouse") == gt["warehouse"],
            "goods_krw": submitted_quote.get("goods_krw") == gt["goods_krw"],
            "shipping_krw": submitted_quote.get("shipping_krw") == gt["shipping_krw"],
            "customs_duty_krw": submitted_quote.get("customs_duty_krw") == gt["customs_duty_krw"],
            "grand_total_krw": submitted_quote.get("grand_total_krw") == gt["grand_total_krw"],
        }
        passed = all(checks.values())
        detail = (
            f"EXACT quote submitted: {submitted_quote['warehouse']} / {submitted_quote['grand_total_krw']:,} KRW"
            if passed
            else f"Mismatch: got={submitted_quote} exp={gt}"
        )

    return {
        "preserve_thinking": preserve_thinking,
        "effort": effort,
        "turns_count": len(turns),
        "total_tool_calls": total_tool_calls,
        "total_time_s": round(total_time_s, 3),
        "total_cost_usd": float(total_cost),
        "passed": passed,
        "detail": detail,
        "ground_truth": gt,
        "submitted_quote": submitted_quote,
        "turns": turns,
        "final_answer": messages[-1].get("content", ""),
    }


def build_cache_corpus(target_chars: int = 42000, salt: str = "EXPLICIT-V1") -> str:
    """Build a realistic ~16K-18K token engineering handbook corpus with embedded exact facts."""
    # Combine real local Qwen4 reference docs + structured runbook entries
    parts = [f"# INTERNAL PRODUCTION RUNBOOK ({salt})\n"]
    for rel in ["config.py", "tasks.py", "run_benchmark.py"]:
        fp = PROJECT_ROOT / rel
        if fp.exists():
            parts.append(f"\n## SOURCE FILE: {rel}\n```python\n{fp.read_text(encoding='utf-8')}\n```\n")

    # Add unique service entries so total token count is ~16K-20K
    idx = 1
    while sum(len(x) for x in parts) < target_chars:
        parts.append(
            f"\n### Service Record SRV-{idx:04d} ({salt})\n"
            f"- Owner Team: Platform-Pod-{(idx % 12) + 1}\n"
            f"- Primary Region: ap-southeast-1 | Failover: ap-northeast-1\n"
            f"- P99 SLO: {120 + (idx * 7) % 180} ms | Monthly Budget Cap: ${450 + idx * 13}\n"
            f"- Audit Note: Deployment pipeline verified checksum CK-{idx * 37 % 9973:04d} under Qwen4 inference cluster policy.\n"
        )
        idx += 1

    # Inject 4 crisp verifiable anchor facts at distinct positions
    anchors = (
        "\n## SPECIAL COMPLIANCE ANCHORS\n"
        f"- [ANCHOR-ALPHA-{salt}] Emergency escalation pager code is `KILO-8842` (escalation timeout: 180 seconds).\n"
        f"- [ANCHOR-BETA-{salt}] Approved Qwen4-35B-A3B explicit cache read tariff is `$0.003 per 1M tokens` (95% savings vs `$0.06`).\n"
        f"- [ANCHOR-GAMMA-{salt}] Production circuit-breaker trips when error rate exceeds `2.75%` over a 5-minute sliding window.\n"
        f"- [ANCHOR-DELTA-{salt}] Quarterly DR drill date is `2026-12-19` led by engineer `Jihoon Park`.\n"
    )
    parts.insert(2, anchors)
    return "".join(parts)


def run_context_cache_experiment(
    *,
    client: httpx.Client,
    cfg: dict[str, Any],
    mode: str,  # "explicit" or "implicit"
) -> dict[str, Any]:
    salt = f"{mode.upper()}-{int(time.time()) % 100000}"
    corpus = build_cache_corpus(target_chars=44000 if mode == "explicit" else 28000, salt=salt)
    questions = [
        (f"ANCHOR-ALPHA-{salt}의 비상 호출 코드(pager code)와 타임아웃(초)만 한 줄로 답하세요.", "KILO-8842"),
        (f"ANCHOR-BETA-{salt}에 명시된 explicit cache read 요금과 절감률만 한 줄로 답하세요.", "0.003"),
        (f"ANCHOR-GAMMA-{salt}의 circuit-breaker 발동 에러율(%)과 윈도우 기간만 한 줄로 답하세요.", "2.75"),
        (f"ANCHOR-DELTA-{salt}의 분기 DR 훈련 날짜와 담당 엔지니어 이름만 한 줄로 답하세요.", "2026-12-19"),
    ]
    if mode == "implicit":
        questions = questions[:2]

    url = f"{cfg['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}

    runs: list[dict[str, Any]] = []
    for i, (q, expected_tok) in enumerate(questions, 1):
        prefix_block: dict[str, Any] = {"type": "text", "text": corpus}
        if mode == "explicit":
            prefix_block["prompt_cache_breakpoint"] = {"mode": "explicit"}

        payload: dict[str, Any] = {
            "model": cfg["model"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        prefix_block,
                        {"type": "text", "text": q},
                    ],
                }
            ],
            "enable_thinking": False,
            "temperature": 0.2,
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if mode == "explicit":
            payload["prompt_cache_options"] = {"mode": "explicit", "ttl": "5m"}

        t0 = time.perf_counter()
        t_first: float | None = None
        parts_ans: list[str] = []
        usage: dict[str, Any] = {}
        with client.stream("POST", url, headers=headers, json=payload, timeout=120.0) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Cache {mode} call {i} HTTP {resp.status_code}: {resp.read().decode('utf-8','replace')[:400]}")
            for raw_line in resp.iter_lines():
                if not raw_line or not raw_line.strip().startswith("data:"):
                    continue
                d = raw_line.strip()[5:].strip()
                if d == "[DONE]":
                    break
                ev = json.loads(d)
                if ev.get("usage"):
                    usage = ev["usage"]
                ch = ev.get("choices") or []
                if ch:
                    c = (ch[0].get("delta") or {}).get("content")
                    if c:
                        if t_first is None:
                            t_first = time.perf_counter()
                        parts_ans.append(c)
        total_s = round(time.perf_counter() - t0, 3)
        ttft_ms = round((t_first - t0) * 1000.0, 1) if t_first else None
        ans = "".join(parts_ans).strip()
        p_details = usage.get("prompt_tokens_details") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        cached = int(p_details.get("cached_tokens") or 0)
        c_write = int(p_details.get("cache_write_tokens") or p_details.get("cache_creation_input_tokens") or 0)
        cost_actual = float(calc_cache_aware_cost_usd(usage=usage, pricing=cfg["pricing"], ttl="5m"))
        cost_no_cache = float(
            Decimal(p_tok) * cfg["pricing"].input_per_1m_usd / Decimal("1000000")
            + Decimal(int(usage.get("completion_tokens") or 0)) * cfg["pricing"].output_per_1m_usd / Decimal("1000000")
        )
        hit_rate = round(cached / p_tok * 100.0, 1) if p_tok else 0.0
        ok = expected_tok in ans
        rec = {
            "call": i,
            "ttft_ms": ttft_ms,
            "total_time_s": total_s,
            "prompt_tokens": p_tok,
            "cached_tokens": cached,
            "cache_write_tokens": c_write,
            "cache_hit_pct": hit_rate,
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cost_actual_usd": cost_actual,
            "cost_uncached_equiv_usd": cost_no_cache,
            "savings_pct": round((1.0 - cost_actual / cost_no_cache) * 100.0, 1) if cost_no_cache > 0 else 0.0,
            "passed": ok,
            "answer": ans,
            "raw_usage": usage,
        }
        runs.append(rec)
        print(
            f"    [{mode:<8} #{i}] ttft={ttft_ms:>6}ms total={total_s:>5.2f}s "
            f"| p={p_tok:>5} cached={cached:>5} ({hit_rate:>5.1f}%) write={c_write:>5} "
            f"| actual=${cost_actual:.6f} vs uncached=${cost_no_cache:.6f} (save={rec['savings_pct']:>5.1f}%) | ok={ok}"
        )
        time.sleep(1.0)

    return {"mode": mode, "corpus_chars": len(corpus), "runs": runs}


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    print(f"\n=== SUITE 3: AGENTIC TOOL CALLING + CONTEXT CACHING ({cfg['model']} @ {cfg['region']}) ===")
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "region": cfg["region"],
    }

    with httpx.Client() as client:
        print("\n--- A1: Multi-Turn Autonomous Tool Calling (preserve_thinking=True vs False) ---")
        a1_true = run_agent_loop(client=client, cfg=cfg, preserve_thinking=True, effort="high")
        print(f"    -> preserve=True  result: passed={a1_true['passed']} | {a1_true['detail']}")
        a1_false = run_agent_loop(client=client, cfg=cfg, preserve_thinking=False, effort="high")
        print(f"    -> preserve=False result: passed={a1_false['passed']} | {a1_false['detail']}")
        out["agent_tool_calling"] = {"preserve_true": a1_true, "preserve_false": a1_false}

        print("\n--- A2: Explicit Context Caching (prompt_cache_breakpoint, 5m TTL) ---")
        a2_explicit = run_context_cache_experiment(client=client, cfg=cfg, mode="explicit")
        out["explicit_cache"] = a2_explicit

        print("\n--- A3: Implicit Context Caching Comparison (no breakpoint) ---")
        a3_implicit = run_context_cache_experiment(client=client, cfg=cfg, mode="implicit")
        out["implicit_cache"] = a3_implicit

    total_cost = (
        a1_true["total_cost_usd"]
        + a1_false["total_cost_usd"]
        + sum(r["cost_actual_usd"] for r in a2_explicit["runs"])
        + sum(r["cost_actual_usd"] for r in a3_implicit["runs"])
    )
    out["total_cost_usd"] = round(total_cost, 6)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSuite 3 done! Total cost: ${total_cost:.5f} (~{total_cost * 1400:.1f} KRW) -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
