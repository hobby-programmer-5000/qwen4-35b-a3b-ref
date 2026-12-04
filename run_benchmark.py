"""Qwen4-35B-A3B Thinking Effort 4-Level Benchmark Runner (QwenCloud OpenAI-Compatible SSE).

Usage:
    python run_benchmark.py --dry-run
    python run_benchmark.py --probe
    python run_benchmark.py
    python run_benchmark.py --efforts off,low,high,xhigh --tasks T1_financial_settlement,T2_logic_csp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config import (
    EFFORT_LEVELS,
    PROJECT_ROOT,
    REGION_CONFIGS,
    build_chat_payload,
    calculate_cost_usd,
    load_runtime_config,
)
from tasks import ALL_TASKS, TASKS_BY_ID, BenchmarkTask

RESULTS_DIR = PROJECT_ROOT / "results"
KRW_PER_USD = 1400.0


def stream_qwen4_completion(
    *,
    client: httpx.Client,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Execute a streaming Chat Completions request and collect precise timing & token metrics."""
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t_start = time.perf_counter()
    t_first_any: float | None = None
    t_first_reasoning: float | None = None
    t_first_answer: float | None = None
    t_last_reasoning: float | None = None

    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    request_id: str | None = None
    chunk_count = 0

    with client.stream(
        "POST",
        url,
        headers=headers,
        json=payload,
        timeout=timeout_s,
    ) as resp:
        request_id = resp.headers.get("x-request-id") or resp.headers.get("x-dashscope-request-id")
        if resp.status_code != 200:
            body_text = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status_code}: {body_text[:600]}")

        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            chunk_count += 1
            if not request_id and isinstance(event.get("id"), str):
                request_id = event["id"]

            if event.get("usage"):
                usage = event["usage"]

            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

            delta = choice.get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            content = delta.get("content")

            now = time.perf_counter()
            if rc:
                if t_first_any is None:
                    t_first_any = now
                if t_first_reasoning is None:
                    t_first_reasoning = now
                t_last_reasoning = now
                reasoning_parts.append(rc)

            if content:
                if t_first_any is None:
                    t_first_any = now
                if t_first_answer is None:
                    t_first_answer = now
                answer_parts.append(content)

    t_end = time.perf_counter()
    total_time_s = t_end - t_start
    ttft_any_ms = round((t_first_any - t_start) * 1000.0, 1) if t_first_any else None
    ttft_answer_ms = round((t_first_answer - t_start) * 1000.0, 1) if t_first_answer else None
    reasoning_time_s = (
        round(t_last_reasoning - t_first_reasoning, 3)
        if (t_first_reasoning and t_last_reasoning)
        else 0.0
    )

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(prompt_details.get("cached_tokens") or 0)

    comp_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens_api = comp_details.get("reasoning_tokens")
    reasoning_text = "".join(reasoning_parts)
    answer_text = "".join(answer_parts)

    if reasoning_tokens_api is not None:
        reasoning_tokens = int(reasoning_tokens_api)
        reasoning_tokens_source = "api_usage"
    elif reasoning_text and completion_tokens > 0:
        # Proportional fallback if provider omits completion_tokens_details.reasoning_tokens
        total_chars = len(reasoning_text) + len(answer_text)
        reasoning_tokens = int(round(completion_tokens * (len(reasoning_text) / total_chars))) if total_chars else 0
        reasoning_tokens_source = "char_ratio_est"
    else:
        reasoning_tokens = 0
        reasoning_tokens_source = "none"

    answer_tokens = max(0, completion_tokens - reasoning_tokens)
    gen_window_s = (t_end - t_first_any) if t_first_any and t_end > t_first_any else total_time_s
    decode_tps = round(completion_tokens / gen_window_s, 2) if gen_window_s > 0 and completion_tokens > 0 else 0.0
    e2e_tps = round(completion_tokens / total_time_s, 2) if total_time_s > 0 and completion_tokens > 0 else 0.0

    return {
        "request_id": request_id,
        "finish_reason": finish_reason,
        "chunk_count": chunk_count,
        "total_time_s": round(total_time_s, 3),
        "ttft_any_ms": ttft_any_ms,
        "ttft_answer_ms": ttft_answer_ms,
        "reasoning_time_s": reasoning_time_s,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_tokens_source": reasoning_tokens_source,
        "answer_tokens": answer_tokens,
        "total_tokens": total_tokens,
        "raw_usage": usage,
        "reasoning_chars": len(reasoning_text),
        "answer_chars": len(answer_text),
        "reasoning_text": reasoning_text,
        "answer_text": answer_text,
    }


def auto_detect_region(cfg: dict[str, Any]) -> dict[str, Any]:
    """Detect which QwenCloud region/endpoint accepts the configured API key."""
    api_key = cfg["api_key"]
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is missing.")

    if api_key.startswith("sk-sp-"):
        candidates = ["token-plan"]
    else:
        candidates = [
            "ap-southeast-1",
            "ap-northeast-1",
            "cn-hongkong",
            "us-east-1",
            "eu-central-1",
            "cn-beijing",
        ]

    print(f"=== AUTO-DETECTING QWENCLOUD REGION (key prefix: {api_key[:6]}...) ===")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    probe_body = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "enable_thinking": False,
        "stream": False,
    }
    with httpx.Client(timeout=15.0) as client:
        for rid in candidates:
            rcfg = REGION_CONFIGS[rid]
            url = f"{rcfg.base_url}/chat/completions"
            try:
                resp = client.post(url, headers=headers, json=probe_body)
            except Exception as exc:
                print(f"  [{rid:<15}] network error: {exc}")
                continue
            if resp.status_code == 200:
                print(f"  [{rid:<15}] MATCH! (200 OK) -> {rcfg.display_name} ({rcfg.base_url})")
                updated = dict(cfg)
                updated["region"] = rcfg.region_id
                updated["region_display"] = rcfg.display_name
                updated["base_url"] = rcfg.base_url
                updated["pricing"] = rcfg
                return updated
            snippet = resp.text[:180].replace("\n", " ")
            print(f"  [{rid:<15}] HTTP {resp.status_code}: {snippet}")
            # If authenticated (not 401) on this region, e.g. 400/403 model or balance error, surface immediately
            if resp.status_code != 401:
                raise RuntimeError(
                    f"Key authenticated on region '{rid}' ({rcfg.display_name}), "
                    f"but request returned HTTP {resp.status_code}: {snippet}"
                )
    raise RuntimeError(
        "API key returned 401 Unauthorized on all QwenCloud regions. "
        "Please double-check that the key is valid, active, and copied completely."
    )


def run_dry_run(tasks: list[BenchmarkTask], efforts: list[str], cfg: dict[str, Any]) -> int:
    """Validate all task verifiers against reference solutions and inspect payloads (no API call)."""
    print("=== DRY-RUN: Verifying All Task Verifiers Against Reference Solutions ===")
    all_ok = True
    for t in tasks:
        res = t.verifier(t.reference_solution)
        status = "PASS" if res.passed else "FAIL"
        print(f"  [{status}] {t.task_id:<28} score={res.score:.2f} | {res.detail}")
        if not res.passed:
            all_ok = False

    print("\n=== DRY-RUN: Payload Preview by Effort Level ===")
    sample_msgs = [
        {"role": "system", "content": tasks[0].system_prompt},
        {"role": "user", "content": tasks[0].user_prompt[:80] + "..."},
    ]
    for eff in efforts:
        p = build_chat_payload(model=cfg["model"], messages=sample_msgs, effort=eff)
        p_compact = {k: v for k, v in p.items() if k != "messages"}
        print(f"  effort={eff:<5} -> {json.dumps(p_compact, ensure_ascii=False)}")

    print("\n=== DRY-RUN: Runtime Configuration ===")
    print(f"  Region    : {cfg['region']} ({cfg['region_display']})")
    print(f"  Base URL  : {cfg['base_url']}")
    print(f"  Model     : {cfg['model']}")
    print(f"  API Key   : {'SET' if cfg['api_key'] else 'MISSING (set DASHSCOPE_API_KEY in .env or env)'}")
    pr = cfg["pricing"]
    print(
        f"  Pricing   : Input ${pr.input_per_1m_usd}/1M | Output ${pr.output_per_1m_usd}/1M "
        f"| Cache Read ${pr.cache_read_per_1m_usd}/1M"
    )
    print(f"  Grid Size : {len(tasks)} tasks x {len(efforts)} efforts = {len(tasks) * len(efforts)} API calls")
    return 0 if all_ok else 1


def run_probe(efforts: list[str], cfg: dict[str, Any]) -> int:
    """Run a 1-prompt lightweight smoke test across all effort levels to verify live API params."""
    if not cfg["api_key"]:
        print("ERROR: DASHSCOPE_API_KEY is not set. Create .env from .env.example or export DASHSCOPE_API_KEY.")
        return 2

    print(f"=== LIVE PROBE: {cfg['model']} @ {cfg['base_url']} ===")
    msgs = [
        {"role": "system", "content": "간결하게 답하세요."},
        {"role": "user", "content": "17 * 23 + 19는 얼마인가요? 숫자만 답하세요."},
    ]
    with httpx.Client() as client:
        for eff in efforts:
            payload = build_chat_payload(
                model=cfg["model"],
                messages=msgs,
                effort=eff,
                max_tokens=1024,
            )
            try:
                res = stream_qwen4_completion(
                    client=client,
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    payload=payload,
                    timeout_s=90.0,
                )
                cost = calculate_cost_usd(
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    cached_tokens=res["cached_tokens"],
                    pricing=cfg["pricing"],
                )
                print(
                    f"  [OK] effort={eff:<5} | ttft_any={res['ttft_any_ms']}ms "
                    f"| ttft_ans={res['ttft_answer_ms']}ms | total={res['total_time_s']}s "
                    f"| r_tok={res['reasoning_tokens']}({res['reasoning_tokens_source']}) "
                    f"| a_tok={res['answer_tokens']} | cost=${cost:.6f} "
                    f"| ans={res['answer_text'].strip()[:40]!r}"
                )
            except Exception as exc:
                print(f"  [ERR] effort={eff:<5} -> {exc}")
                return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 4-Level Thinking Effort Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Validate tasks & print payloads without API calls")
    parser.add_argument("--detect-region", action="store_true", help="Auto-detect which QwenCloud region matches your API key")
    parser.add_argument("--probe", action="store_true", help="Run a lightweight 1-prompt probe across efforts")
    parser.add_argument("--efforts", default=",".join(EFFORT_LEVELS), help="Comma-separated efforts: off,low,high,xhigh")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs (default: all 8 tasks)")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Max output tokens per call (default: 8192)")
    parser.add_argument("--resume", default="", help="Path to existing JSONL file to resume incomplete (task, effort) pairs")
    parser.add_argument("--out", default="", help="Output JSONL path (default: results/run_<timestamp>.jsonl)")
    args = parser.parse_args()

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    for e in efforts:
        if e not in EFFORT_LEVELS:
            print(f"ERROR: invalid effort '{e}'. Valid: {EFFORT_LEVELS}")
            return 2

    if args.tasks:
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        tasks = [TASKS_BY_ID[tid] for tid in task_ids]
    else:
        tasks = list(ALL_TASKS)

    cfg = load_runtime_config()

    if args.dry_run:
        return run_dry_run(tasks, efforts, cfg)

    if not cfg["api_key"]:
        print("ERROR: DASHSCOPE_API_KEY is missing! Set it in .env or environment before running live benchmark.")
        return 2

    if args.detect_region or (cfg.get("region_requested") == "auto" and not os.getenv("QWENCLOUD_BASE_URL")):
        cfg = auto_detect_region(cfg)
        if args.detect_region:
            return 0

    if args.probe:
        return run_probe(efforts, cfg)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.resume:
        out_path = Path(args.resume)
    elif args.out:
        out_path = Path(args.out)
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = RESULTS_DIR / f"run_{ts}.jsonl"

    completed_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("error"):
                completed_keys.add((rec["task_id"], rec["effort"]))

    print(
        f"=== Qwen4-35B-A3B Live Benchmark ===\n"
        f"  Model   : {cfg['model']}\n"
        f"  Region  : {cfg['region']} ({cfg['region_display']}) -> {cfg['base_url']}\n"
        f"  Grid    : {len(tasks)} tasks x {len(efforts)} efforts ({len(completed_keys)} already done)\n"
        f"  Output  : {out_path}\n"
    )

    total_cost_usd = 0.0
    total_calls = len(tasks) * len(efforts)
    idx = 0

    with httpx.Client() as client, out_path.open("a", encoding="utf-8") as fout:
        for task in tasks:
            for effort in efforts:
                idx += 1
                if (task.task_id, effort) in completed_keys:
                    print(f"[{idx:02d}/{total_calls:02d}] SKIP {task.task_id} ({effort}) - already recorded")
                    continue

                messages = [
                    {"role": "system", "content": task.system_prompt},
                    {"role": "user", "content": task.user_prompt},
                ]
                payload = build_chat_payload(
                    model=cfg["model"],
                    messages=messages,
                    effort=effort,
                    max_tokens=args.max_tokens,
                )

                record: dict[str, Any] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model": cfg["model"],
                    "region": cfg["region"],
                    "region_display": cfg["region_display"],
                    "base_url": cfg["base_url"],
                    "task_id": task.task_id,
                    "task_title": task.title,
                    "category": task.category,
                    "difficulty": task.difficulty,
                    "effort": effort,
                    "sampling": {
                        k: payload.get(k)
                        for k in ("enable_thinking", "reasoning_effort", "temperature", "top_p", "top_k", "presence_penalty", "max_tokens")
                    },
                }

                # Simple retry on transient network/429/5xx errors
                last_err: str | None = None
                api_res: dict[str, Any] | None = None
                for attempt in range(1, 4):
                    try:
                        api_res = stream_qwen4_completion(
                            client=client,
                            base_url=cfg["base_url"],
                            api_key=cfg["api_key"],
                            payload=payload,
                            timeout_s=360.0,
                        )
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = str(exc)
                        if "HTTP 400" in last_err or "HTTP 401" in last_err or "HTTP 403" in last_err:
                            break
                        if attempt < 3:
                            wait_s = 3 * attempt
                            print(f"    retry {attempt}/3 in {wait_s}s after error: {last_err[:120]}")
                            time.sleep(wait_s)

                if api_res is None:
                    record["error"] = last_err
                    record["passed"] = False
                    record["score"] = 0.0
                    record["verifier_detail"] = f"API Error: {last_err}"
                    print(f"[{idx:02d}/{total_calls:02d}] ERR  {task.task_id:<26} effort={effort:<5} | {last_err[:120]}")
                else:
                    ver = task.verifier(api_res["answer_text"])
                    cost_usd = calculate_cost_usd(
                        prompt_tokens=api_res["prompt_tokens"],
                        completion_tokens=api_res["completion_tokens"],
                        cached_tokens=api_res["cached_tokens"],
                        pricing=cfg["pricing"],
                    )
                    total_cost_usd += float(cost_usd)
                    record.update(api_res)
                    record["cost_usd"] = float(cost_usd)
                    record["cost_krw"] = round(float(cost_usd) * KRW_PER_USD, 4)
                    record["passed"] = ver.passed
                    record["score"] = ver.score
                    record["verifier_detail"] = ver.detail
                    record["error"] = None

                    badge = "PASS" if ver.passed else "FAIL"
                    print(
                        f"[{idx:02d}/{total_calls:02d}] {badge} {task.task_id:<26} effort={effort:<5} "
                        f"| score={ver.score:.2f} | total={api_res['total_time_s']:>6.2f}s "
                        f"| ttft_ans={str(api_res['ttft_answer_ms']):>7}ms | tps={api_res['decode_tps']:>5.1f} "
                        f"| r_tok={api_res['reasoning_tokens']:>5} a_tok={api_res['answer_tokens']:>4} "
                        f"| ${float(cost_usd):.5f} | {ver.detail[:60]}"
                    )

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

    print(f"\nDone! Results saved to: {out_path}")
    print(f"Total measured API cost: ${total_cost_usd:.5f} (~{total_cost_usd * KRW_PER_USD:.1f} KRW)")
    print(f"Next step: python render_report.py {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
