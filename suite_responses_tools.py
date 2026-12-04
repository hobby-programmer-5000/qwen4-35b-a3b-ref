"""Suite 6: QwenCloud OpenAI-Compatible Responses API Built-in Tools on `qwen4-35b-a3b`.

Tests all official QwenCloud built-in tools for `qwen4-35b-a3b` on `/compatible-mode/v1/responses`
(plus Chat Completions PDF understanding):
  R1: `code_interpreter` — Sandboxed Python execution (exact primes <= 100,000 + Fib(50) mod 10^9+7)
  R2: `web_search`       — Live real-time web grounding (searching today's 2026-12-04 Qwen4-35B-A3B launch!)
  R3: `web_extractor`    — Live web page extraction from https://www.qwencloud.com/models/qwen4-35b-a3b
  R4: `pdf_parsing`      — Native 10-page CVPR YOLO paper PDF (1506.02640v5.pdf) analysis + structured extraction
  R5: Stateful multi-turn `previous_response_id` + `x-dashscope-session-cache: enable`

Results saved to results/suite_responses_tools.json.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, calculate_cost_usd, load_runtime_config
from run_benchmark import auto_detect_region

RESULTS_PATH = PROJECT_ROOT / "results" / "suite_responses_tools.json"


def extract_response_text(body: dict[str, Any]) -> str:
    if isinstance(body.get("output_text"), str) and body["output_text"]:
        return body["output_text"]
    parts: list[str] = []
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    parts.append(c["text"])
    return "\n".join(parts).strip()


def extract_tool_events(body: dict[str, Any]) -> list[dict[str, Any]]:
    events = []
    for item in body.get("output") or []:
        itype = item.get("type", "")
        if itype != "message" and itype != "reasoning":
            events.append(
                {
                    "type": itype,
                    "name": item.get("name"),
                    "status": item.get("status"),
                    "preview": str(item.get("arguments") or item.get("code") or item.get("action") or "")[:180],
                }
            )
    return events


def call_responses_api(
    *,
    client: httpx.Client,
    cfg: dict[str, Any],
    payload: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = f"{cfg['base_url']}/responses"
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    t0 = time.perf_counter()
    resp = client.post(url, headers=headers, json=payload, timeout=timeout_s)
    elapsed = round(time.perf_counter() - t0, 3)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    body = resp.json()
    usage = body.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    in_det = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached_tok = int(in_det.get("cached_tokens") or 0)
    out_det = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    r_tok = int(out_det.get("reasoning_tokens") or 0)
    token_cost = float(
        calculate_cost_usd(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            cached_tokens=cached_tok,
            pricing=cfg["pricing"],
        )
    )
    return {
        "response_id": body.get("id"),
        "status": body.get("status"),
        "elapsed_s": elapsed,
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": r_tok,
        "token_cost_usd": token_cost,
        "tool_usage": body.get("tool_usage") or {},
        "tool_events": extract_tool_events(body),
        "text": extract_response_text(body),
        "raw_usage": usage,
    }


def extract_json(text: str) -> dict | None:
    try:
        o = json.loads(text.strip())
        if isinstance(o, dict):
            return o
    except json.JSONDecodeError:
        pass
    for b in reversed(re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)):
        try:
            o = json.loads(b.strip())
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            continue
    m = re.findall(r"\{[\s\S]*\}", text)
    for c in reversed(m):
        try:
            o = json.loads(c)
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            continue
    return None


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    print(f"\n=== SUITE 6: RESPONSES API BUILT-IN TOOLS ({cfg['model']} @ {cfg['region']}) ===")
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "region": cfg["region"],
        "tests": [],
    }

    with httpx.Client() as client:
        # ------------------------------------------------------------------
        # R1: Built-in code_interpreter (Sandboxed Python execution)
        # Ground truth: primes <= 100,000 -> count=9592, sum=454396537, fib50_mod=586268941
        # ------------------------------------------------------------------
        print("\n--- R1: Built-in code_interpreter ---")
        try:
            r1 = call_responses_api(
                client=client,
                cfg=cfg,
                payload={
                    "model": cfg["model"],
                    "input": (
                        "반드시 내장 Python `code_interpreter` 툴을 실행해 다음 3개 값을 정확히 계산하고 JSON으로 답하세요:\n"
                        "1. `prime_count`: 100,000 이하의 소수 개수\n"
                        "2. `prime_sum`: 100,000 이하 모든 소수의 합\n"
                        "3. `fib50_mod`: 피보나치 수 $F_{50}$ ($F_0=0, F_1=1$)을 $10^9+7$로 나눈 나머지\n"
                        'JSON 형식: {"prime_count": 0, "prime_sum": 0, "fib50_mod": 0}'
                    ),
                    "tools": [{"type": "code_interpreter"}],
                    "reasoning": {"effort": "low"},
                },
            )
            p1 = extract_json(r1["text"])
            gt1 = {"prime_count": 9592, "prime_sum": 454396537, "fib50_mod": 586268941}
            ok1 = bool(p1 and all(int(p1.get(k, -1)) == v for k, v in gt1.items()))
            r1["name"] = "R1_code_interpreter"
            r1["passed"] = ok1
            r1["parsed"] = p1
            r1["ground_truth"] = gt1
            print(
                f"  [R1_code_interpreter] {'PASS' if ok1 else 'FAIL'} | {r1['elapsed_s']}s "
                f"| in={r1['input_tokens']} out={r1['output_tokens']} | tool_usage={r1['tool_usage']} "
                f"| parsed={p1} | ${r1['token_cost_usd']:.5f}"
            )
            results["tests"].append(r1)
        except Exception as exc:
            print(f"  [R1_code_interpreter] ERR: {exc}")
            results["tests"].append({"name": "R1_code_interpreter", "passed": False, "error": str(exc)[:300]})

        # ------------------------------------------------------------------
        # R2: Built-in web_search (Real-time search for today's Qwen4-35B-A3B launch)
        # ------------------------------------------------------------------
        print("\n--- R2: Built-in web_search ---")
        try:
            r2 = call_responses_api(
                client=client,
                cfg=cfg,
                payload={
                    "model": cfg["model"],
                    "input": (
                        "내장 `web_search` 툴을 사용해 최신 `Qwen/Qwen4-35B-A3B` 오픈웨이트 모델의 "
                        "라이선스, 총/활성 파라미터 수, 네이티브 컨텍스트 길이, 핵심 어텐션 구조를 조사해 한국어로 4줄 이내 요약하고 출처 URL을 함께 표기해 주세요."
                    ),
                    "tools": [{"type": "web_search"}],
                    "reasoning": {"effort": "low"},
                },
            )
            txt2 = r2["text"]
            ok2 = bool(r2["tool_usage"] or r2["tool_events"]) and any(k in txt2.lower() for k in ("apache", "deltanet", "1m", "1,048,576", "35b"))
            r2["name"] = "R2_web_search"
            r2["passed"] = ok2
            print(
                f"  [R2_web_search      ] {'PASS' if ok2 else 'FAIL'} | {r2['elapsed_s']}s "
                f"| in={r2['input_tokens']} out={r2['output_tokens']} | tool_usage={r2['tool_usage']} "
                f"| ${r2['token_cost_usd']:.5f}\n    -> {txt2[:240].replace(chr(10), ' ')}"
            )
            results["tests"].append(r2)
        except Exception as exc:
            print(f"  [R2_web_search      ] ERR: {exc}")
            results["tests"].append({"name": "R2_web_search", "passed": False, "error": str(exc)[:300]})

        # ------------------------------------------------------------------
        # R3: Built-in web_extractor (Live page scraping of QwenCloud model page)
        # ------------------------------------------------------------------
        print("\n--- R3: Built-in web_extractor ---")
        try:
            r3 = call_responses_api(
                client=client,
                cfg=cfg,
                payload={
                    "model": cfg["model"],
                    "input": (
                        "`web_extractor` 툴로 `https://huggingface.co/Qwen/Qwen4-35B-A3B` 페이지를 직접 읽어 "
                        "모델의 라이선스, 레이어 수(`num_layers`), MoE 총 엑스퍼트 수(`num_experts`), "
                        "활성 엑스퍼트 구성(`active_experts`)을 JSON으로 추출하세요:\n"
                        '{"license": "", "num_layers": 0, "num_experts": 0, "active_experts": ""}'
                    ),
                    # QwenCloud rule: web_extractor MUST be passed alongside web_search!
                    "tools": [{"type": "web_search"}, {"type": "web_extractor"}],
                    "reasoning": {"effort": "low"},
                },
            )
            p3 = extract_json(r3["text"])
            ok3 = bool(p3 and int(p3.get("num_layers", 0)) == 40 and int(p3.get("num_experts", 0)) == 256)
            r3["name"] = "R3_web_extractor"
            r3["passed"] = ok3
            r3["parsed"] = p3
            print(
                f"  [R3_web_extractor   ] {'PASS' if ok3 else 'FAIL'} | {r3['elapsed_s']}s "
                f"| in={r3['input_tokens']} out={r3['output_tokens']} | tool_usage={r3['tool_usage']} "
                f"| parsed={p3} | ${r3['token_cost_usd']:.5f}"
            )
            results["tests"].append(r3)
        except Exception as exc:
            print(f"  [R3_web_extractor   ] ERR: {exc}")
            results["tests"].append({"name": "R3_web_extractor", "passed": False, "error": str(exc)[:300]})

        # ------------------------------------------------------------------
        # R4: Native PDF Understanding (10-page YOLO paper 1506.02640v5.pdf) via Chat Completions
        # (Exact official QwenCloud PDF schema from pdf_understanding.md)
        # ------------------------------------------------------------------
        print("\n--- R4: Native PDF Parsing (10-page CVPR YOLO Paper) ---")
        try:
            url_cc = f"{cfg['base_url']}/chat/completions"
            headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
            pdf_payload = {
                "model": cfg["model"],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "file",
                                "file": {
                                    "file_url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20260616/qmycjl/1506.02640v5.pdf"
                                },
                            },
                            {
                                "type": "text",
                                "text": (
                                    "이 논문의 제목, 제1저자, Base YOLO의 초당 프레임(FPS), Fast YOLO의 FPS, "
                                    "그리고 PASCAL VOC 2007 기준 Base YOLO의 mAP(%)를 정확히 추출해 순수 JSON으로만 답하세요:\n"
                                    '{"title": "", "first_author": "", "base_yolo_fps": 0, "fast_yolo_fps": 0, "voc2007_map": 0.0}'
                                ),
                            },
                        ],
                    }
                ],
                "enable_thinking": True,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
                "include_tool_usage": True,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            t0 = time.perf_counter()
            ans_parts = []
            usage = {}
            tool_usage = {}
            with client.stream("POST", url_cc, headers=headers, json=pdf_payload, timeout=180.0) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.read().decode('utf-8','replace')[:400]}")
                for raw_line in resp.iter_lines():
                    if not raw_line or not raw_line.strip().startswith("data:"):
                        continue
                    d = raw_line.strip()[5:].strip()
                    if d == "[DONE]":
                        break
                    ev = json.loads(d)
                    if ev.get("usage"):
                        usage = ev["usage"]
                    if ev.get("tool_usage"):
                        tool_usage = ev["tool_usage"]
                    ch = ev.get("choices") or []
                    if ch:
                        c = (ch[0].get("delta") or {}).get("content")
                        if c:
                            ans_parts.append(c)
            elapsed = round(time.perf_counter() - t0, 3)
            txt4 = "".join(ans_parts).strip()
            p4 = extract_json(txt4)
            # Ground truth for YOLO v1 paper (Redmon et al., 1506.02640v5):
            # Base YOLO = 45 FPS, Fast YOLO = 155 FPS, VOC 2007 mAP = 63.4%
            ok4 = bool(
                p4
                and "redmon" in str(p4.get("first_author", "")).lower()
                and int(p4.get("base_yolo_fps", 0)) == 45
                and int(p4.get("fast_yolo_fps", 0)) == 155
                and abs(float(p4.get("voc2007_map", 0)) - 63.4) < 0.2
            )
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            cost4 = float(
                calculate_cost_usd(prompt_tokens=p_tok, completion_tokens=c_tok, cached_tokens=cached, pricing=cfg["pricing"])
            )
            r4 = {
                "name": "R4_pdf_parsing_yolo_10p",
                "passed": ok4,
                "elapsed_s": elapsed,
                "input_tokens": p_tok,
                "output_tokens": c_tok,
                "token_cost_usd": cost4,
                "tool_usage": tool_usage,
                "parsed": p4,
                "raw_usage": usage,
                "text": txt4,
            }
            print(
                f"  [R4_pdf_parsing     ] {'PASS' if ok4 else 'FAIL'} | {elapsed}s "
                f"| in={p_tok} out={c_tok} | tool_usage={tool_usage} | parsed={p4} | ${cost4:.5f}"
            )
            results["tests"].append(r4)
        except Exception as exc:
            print(f"  [R4_pdf_parsing     ] ERR: {exc}")
            results["tests"].append({"name": "R4_pdf_parsing_yolo_10p", "passed": False, "error": str(exc)[:300]})

        # ------------------------------------------------------------------
        # R5: Stateful Multi-Turn via `previous_response_id` + `x-dashscope-session-cache: enable`
        # ------------------------------------------------------------------
        print("\n--- R5: Stateful Responses API (`previous_response_id` + Session Cache) ---")
        try:
            ctx_blob = (
                "System Architecture Specification: "
                + " ".join(f"[SEC-{i:03d}] Cluster node-{i} runs Qwen4-35B-A3B with QSA budget=2048 and DeltaNet head_dim=128." for i in range(1, 90))
                + " [SECRET-SPEC] Project Orion launch code is `ORION-7741` and target SLA is `99.95%`."
            )
            t1 = call_responses_api(
                client=client,
                cfg=cfg,
                extra_headers={"x-dashscope-session-cache": "enable"},
                payload={
                    "model": cfg["model"],
                    "input": ctx_blob + "\n\n위 문서의 핵심 프로젝트명과 런치 코드만 한 줄로 답하세요.",
                    "reasoning": {"effort": "none"},
                },
            )
            t2 = call_responses_api(
                client=client,
                cfg=cfg,
                extra_headers={"x-dashscope-session-cache": "enable"},
                payload={
                    "model": cfg["model"],
                    "previous_response_id": t1["response_id"],
                    "input": "방금 전 문서에 적혀 있던 목표 SLA 수치와 QSA budget 값만 한 줄로 답하세요.",
                    "reasoning": {"effort": "none"},
                },
            )
            ok5 = ("ORION-7741" in t1["text"]) and ("99.95" in t2["text"]) and ("2048" in t2["text"])
            r5 = {
                "name": "R5_stateful_session_cache",
                "passed": ok5,
                "turn1": t1,
                "turn2": t2,
                "token_cost_usd": round(t1["token_cost_usd"] + t2["token_cost_usd"], 6),
            }
            print(
                f"  [R5_session_cache   ] {'PASS' if ok5 else 'FAIL'} "
                f"| T1: in={t1['input_tokens']} cached={t1['cached_tokens']} ({t1['elapsed_s']}s) "
                f"| T2(prev_id): in={t2['input_tokens']} cached={t2['cached_tokens']} ({t2['elapsed_s']}s) "
                f"| T2 ans={t2['text'][:80]!r}"
            )
            results["tests"].append(r5)
        except Exception as exc:
            print(f"  [R5_session_cache   ] ERR: {exc}")
            results["tests"].append({"name": "R5_stateful_session_cache", "passed": False, "error": str(exc)[:300]})

    total_token_cost = sum(t.get("token_cost_usd", 0.0) for t in results["tests"])
    results["total_token_cost_usd"] = round(total_token_cost, 6)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSuite 6 done! Total token cost: ${total_token_cost:.5f} (~{total_token_cost * 1400:.1f} KRW) -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
