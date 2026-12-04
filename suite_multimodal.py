"""Suite 2: Qwen4-35B-A3B Multimodal (Image URL, Local Base64 Chart, Video URL) & Structured Output Reference.

Tests live QwenCloud `qwen4-35b-a3b` on:
  M1: Local Base64 Chart OCR & Data Extraction (our own effort_tradeoff.png) + json_object mode
  M2: Remote Official Benchmark Chart Extraction (score.png URL) + exact numerical grading (12 benchmarks)
  M3: Visual Math Reasoning (official README mathv-1327.jpg) — off vs high comparison
  M4: Video Understanding (official Qwen3.5/4 demo video URL + QwenCloud demo video, fps=2)
  M5: Structured Output Capability Probe (json_object vs json_schema strict mode)

Results are saved to results/suite_multimodal.json.
"""

from __future__ import annotations

import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, calculate_cost_usd, load_runtime_config
from run_benchmark import auto_detect_region, stream_qwen4_completion

RESULTS_PATH = PROJECT_ROOT / "results" / "suite_multimodal.json"


def encode_image_data_uri(img_path: Path) -> str:
    raw = img_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def extract_json_obj(text: str) -> dict | None:
    text_s = text.strip()
    try:
        obj = json.loads(text_s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for block in reversed(re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.I)):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def run_call(
    *,
    client: httpx.Client,
    cfg: dict[str, Any],
    name: str,
    messages: list[dict[str, Any]],
    effort: str = "high",
    max_tokens: int = 4096,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": cfg["model"],
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    if effort == "off":
        payload["enable_thinking"] = False
        payload.update({"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5})
    else:
        payload["enable_thinking"] = True
        payload["reasoning_effort"] = effort
        payload.update({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0})

    if response_format is not None:
        payload["response_format"] = response_format

    res = stream_qwen4_completion(
        client=client,
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        payload=payload,
        timeout_s=240.0,
    )
    cost = float(
        calculate_cost_usd(
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            cached_tokens=res["cached_tokens"],
            pricing=cfg["pricing"],
        )
    )
    p_details = res["raw_usage"].get("prompt_tokens_details") or {}
    out = {
        "name": name,
        "effort": effort,
        "response_format": response_format.get("type") if response_format else None,
        "total_time_s": res["total_time_s"],
        "ttft_any_ms": res["ttft_any_ms"],
        "ttft_answer_ms": res["ttft_answer_ms"],
        "decode_tps": res["decode_tps"],
        "prompt_tokens": res["prompt_tokens"],
        "image_tokens": p_details.get("image_tokens", 0),
        "video_tokens": p_details.get("video_tokens", 0),
        "text_tokens": p_details.get("text_tokens", 0),
        "reasoning_tokens": res["reasoning_tokens"],
        "answer_tokens": res["answer_tokens"],
        "cost_usd": cost,
        "raw_usage": res["raw_usage"],
        "answer_text": res["answer_text"],
        "reasoning_preview": res["reasoning_text"][:400],
    }
    print(
        f"  [{name:<28}] effort={effort:<4} | {res['total_time_s']:>5.2f}s "
        f"| p_tok={res['prompt_tokens']:>5} (img={out['image_tokens']}, vid={out['video_tokens']}) "
        f"| r={res['reasoning_tokens']:>4} a={res['answer_tokens']:>4} | tps={res['decode_tps']:>5.1f} | ${cost:.5f}"
    )
    return out


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    print(f"\n=== SUITE 2: MULTIMODAL & STRUCTURED OUTPUT ({cfg['model']} @ {cfg['region']}) ===")
    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "region": cfg["region"],
        "tests": [],
    }

    with httpx.Client() as client:
        # ------------------------------------------------------------------
        # M1: Local Base64 PNG Chart Extraction + response_format=json_object
        # ------------------------------------------------------------------
        local_chart = PROJECT_ROOT / "charts" / "effort_tradeoff.png"
        m1 = run_call(
            client=client,
            cfg=cfg,
            name="M1_base64_chart_json",
            effort="low",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise chart OCR analyst. Always respond with valid JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": encode_image_data_uri(local_chart)}},
                        {
                            "type": "text",
                            "text": (
                                "이 4패널 벤치마크 차트에서 다음 수치를 정확히 읽어 순수 JSON으로만 반환하세요.\n"
                                '키 형식: {"pass_rate_pct": {"off": 0, "low": 0, "high": 0, "xhigh": 0}, '
                                '"total_latency_s": {"off": 0, "low": 0, "high": 0, "xhigh": 0}, '
                                '"avg_total_tokens": {"off": 0, "low": 0, "high": 0, "xhigh": 0}}'
                            ),
                        },
                    ],
                },
            ],
        )
        m1_json = extract_json_obj(m1["answer_text"])
        m1_gt = {
            "pass_rate_pct": {"off": 50.0, "low": 100.0, "high": 87.5, "xhigh": 87.5},
            "total_latency_s": {"off": 6.3, "low": 12.5, "high": 8.4, "xhigh": 12.5},
            "avg_total_tokens": {"off": 1099, "low": 2138, "high": 1473, "xhigh": 2102},
        }
        m1_hits, m1_tot = 0, 12
        m1_diffs = []
        if m1_json:
            for grp, kv in m1_gt.items():
                got_grp = m1_json.get(grp) or {}
                for k, exp in kv.items():
                    got = got_grp.get(k)
                    try:
                        ok = abs(float(got) - float(exp)) < 0.05
                    except Exception:
                        ok = False
                    if ok:
                        m1_hits += 1
                    else:
                        m1_diffs.append(f"{grp}.{k}: got={got} exp={exp}")
        m1["grade"] = {
            "passed": m1_hits == m1_tot,
            "score": round(m1_hits / m1_tot, 4),
            "detail": f"{m1_hits}/{m1_tot} chart values exact" + ("" if not m1_diffs else " | " + "; ".join(m1_diffs[:4])),
            "parsed": m1_json,
        }
        print(f"    -> M1 Grade: {m1['grade']['detail']}")
        results["tests"].append(m1)

        # ------------------------------------------------------------------
        # M2: Remote Official Qwen4 Benchmark Chart (score.png) Extraction
        # ------------------------------------------------------------------
        m2 = run_call(
            client=client,
            cfg=cfg,
            name="M2_url_qwen4_score_chart",
            effort="high",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Extract exact benchmark scores into valid JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png"},
                        },
                        {
                            "type": "text",
                            "text": (
                                "이 공식 Qwen4-35B-A3B 벤치마크 이미지에서 **Qwen4-35B-A3B**(가장 왼쪽 진한 파란색 막대)의 "
                                "12개 벤치마크 점수를 모두 정확히 추출해 JSON으로 출력하세요.\n"
                                '키: {"DeepSWE_v1.1": 0, "Terminal_Bench_4.1": 0, "FrontierCode_AA_2.0": 0, "NL2Repo": 0, '
                                '"Work360": 0, "APEX_Agents_v1.1": 0, "AA_Briefcase_v1.1": 0, "AutomationBench_AA": 0, '
                                '"HealthBench_Professional": 0, "GPQA": 0, "Chartography": 0, "VideoIndex": 0}'
                            ),
                        },
                    ],
                },
            ],
        )
        m2_json = extract_json_obj(m2["answer_text"])
        m2_gt = {
            "DeepSWE_v1.1": 61.8,
            "Terminal_Bench_4.1": 21.2,
            "FrontierCode_AA_2.0": 16.1,
            "NL2Repo": 51.7,
            "Work360": 42.9,
            "APEX_Agents_v1.1": 59.0,
            "AA_Briefcase_v1.1": 1486,
            "AutomationBench_AA": 57.9,
            "HealthBench_Professional": 47.4,
            "GPQA": 86.9,
            "Chartography": 27.8,
            "VideoIndex": 52.9,
        }
        m2_hits = 0
        m2_diffs = []
        if m2_json:
            for k, exp in m2_gt.items():
                got = m2_json.get(k)
                try:
                    ok = abs(float(got) - float(exp)) < 0.05
                except Exception:
                    ok = False
                if ok:
                    m2_hits += 1
                else:
                    m2_diffs.append(f"{k}: got={got} exp={exp}")
        m2["grade"] = {
            "passed": m2_hits == len(m2_gt),
            "score": round(m2_hits / len(m2_gt), 4),
            "detail": f"{m2_hits}/{len(m2_gt)} official benchmark bars exact" + ("" if not m2_diffs else " | " + "; ".join(m2_diffs[:4])),
            "parsed": m2_json,
        }
        print(f"    -> M2 Grade: {m2['grade']['detail']}")
        results["tests"].append(m2)

        # ------------------------------------------------------------------
        # M3: Visual Geometry Math Puzzle (Official README mathv-1327.jpg) off vs high
        # Correct geometric ratio: square side = R + r, diagonal between big centers = 2R = sqrt(2)*side => wait let's verify!
        # Actually let's check both off and high answers + math!
        # ------------------------------------------------------------------
        mathv_prompt = (
            "The centres of the four illustrated circles are in the corners of the square. "
            "The two big circles touch each other and also the two little circles. "
            "With which factor do you have to multiply the radii of the little circles to obtain the radius of the big circles?\n"
            "Choices:\n(A) 2/9\n(B) sqrt(5)\n(C) 0.8 * pi\n(D) 2.5\n(E) 1 + sqrt(2)\n\n"
            'Solve carefully and end with JSON: {"choice": "A|B|C|D|E", "explanation_ko": "..."}'
        )
        for eff in ("off", "high"):
            m3 = run_call(
                client=client,
                cfg=cfg,
                name=f"M3_visual_math_{eff}",
                effort=eff,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/CI_Demo/mathv-1327.jpg"
                                },
                            },
                            {"type": "text", "text": mathv_prompt},
                        ],
                    }
                ],
            )
            parsed = extract_json_obj(m3["answer_text"])
            choice = str((parsed or {}).get("choice", "")).strip().upper()
            # Geometry: Big circles at opposite corners of square of side s: diagonal = s*sqrt(2) = 2R => s = R*sqrt(2).
            # Adjacent big & small circles touch along edge of length s: R + r = s = R*sqrt(2) => r = R*(sqrt(2)-1)
            # => R/r = 1/(sqrt(2)-1) = sqrt(2)+1 = (E)!
            ok = choice == "E"
            m3["grade"] = {
                "passed": ok,
                "score": 1.0 if ok else 0.0,
                "detail": f"choice={choice} (expected E: 1+sqrt(2))",
                "parsed": parsed,
            }
            print(f"    -> M3 ({eff}) Grade: {m3['grade']['detail']}")
            results["tests"].append(m3)

        # ------------------------------------------------------------------
        # M4: Video Understanding (URL, fps=2) — 2 official videos!
        # ------------------------------------------------------------------
        m4a = run_call(
            client=client,
            cfg=cfg,
            name="M4a_video_qwencloud_demo",
            effort="low",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {
                                "url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241115/cqqkru/1.mp4"
                            },
                            "fps": 2,
                        },
                        {
                            "type": "text",
                            "text": (
                                "이 영상에서 벌어지는 장면을 시간순으로 분석하고 한국어 JSON으로 답하세요:\n"
                                '{"summary_ko": "...", "key_objects": ["..."], "timeline": [{"phase": "...", "event": "..."}]}'
                            ),
                        },
                    ],
                }
            ],
        )
        m4a_parsed = extract_json_obj(m4a["answer_text"])
        m4a["grade"] = {
            "passed": bool(m4a_parsed and m4a_parsed.get("summary_ko") and m4a_parsed.get("timeline")),
            "score": 1.0 if (m4a_parsed and m4a_parsed.get("summary_ko")) else 0.0,
            "detail": f"valid_json={bool(m4a_parsed)} | summary={str((m4a_parsed or {}).get('summary_ko', ''))[:90]}",
            "parsed": m4a_parsed,
        }
        print(f"    -> M4a Video: {m4a['grade']['detail']}")
        results["tests"].append(m4a)

        m4b = run_call(
            client=client,
            cfg=cfg,
            name="M4b_video_readme_tomb",
            effort="high",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {
                                "url": "https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3.5/demo/video/N1cdUjctpG8.mp4"
                            },
                            "fps": 1,
                        },
                        {
                            "type": "text",
                            "text": (
                                "How many porcelain jars were discovered in the niches located in the primary chamber of the tomb? "
                                'Respond in JSON: {"porcelain_jars_count": 0, "evidence_ko": "..."}'
                            ),
                        },
                    ],
                }
            ],
        )
        m4b_parsed = extract_json_obj(m4b["answer_text"])
        m4b["grade"] = {
            "passed": bool(m4b_parsed and "porcelain_jars_count" in m4b_parsed),
            "score": 1.0 if (m4b_parsed and "porcelain_jars_count" in m4b_parsed) else 0.0,
            "detail": f"count={(m4b_parsed or {}).get('porcelain_jars_count')} | {str((m4b_parsed or {}).get('evidence_ko', ''))[:90]}",
            "parsed": m4b_parsed,
        }
        print(f"    -> M4b Video: {m4b['grade']['detail']}")
        results["tests"].append(m4b)

        # ------------------------------------------------------------------
        # M5: Structured Output Capability Probe: json_schema strict mode
        # ------------------------------------------------------------------
        schema_probe: dict[str, Any] = {"name": "M5_json_schema_probe"}
        try:
            m5 = run_call(
                client=client,
                cfg=cfg,
                name="M5_json_schema_strict",
                effort="off",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "model_card",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "model": {"type": "string"},
                                "active_params_b": {"type": "number"},
                                "context_k": {"type": "integer"},
                            },
                            "required": ["model", "active_params_b", "context_k"],
                            "additionalProperties": False,
                        },
                    },
                },
                messages=[
                    {"role": "user", "content": "Qwen4-35B-A3B has 3B active params and 1024K context. Extract."}
                ],
            )
            m5_parsed = extract_json_obj(m5["answer_text"])
            m5["grade"] = {
                "passed": bool(m5_parsed and m5_parsed.get("active_params_b") == 3),
                "score": 1.0 if m5_parsed else 0.0,
                "detail": f"json_schema SUPPORTED live! parsed={m5_parsed}",
                "parsed": m5_parsed,
            }
            print(f"    -> M5 json_schema: {m5['grade']['detail']}")
            results["tests"].append(m5)
        except Exception as exc:
            schema_probe["error"] = str(exc)
            schema_probe["grade"] = {
                "passed": False,
                "score": 0.0,
                "detail": f"json_schema NOT supported (matches docs): {str(exc)[:180]}",
            }
            print(f"    -> M5 json_schema: {schema_probe['grade']['detail']}")
            results["tests"].append(schema_probe)

    total_cost = sum(t.get("cost_usd", 0.0) for t in results["tests"])
    results["total_cost_usd"] = round(total_cost, 6)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSuite 2 done! Total cost: ${total_cost:.5f} (~{total_cost * 1400:.1f} KRW) -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
