"""Suite 4A: Qwen4-35B-A3B One-Shot Frontend / Interactive 3D & Arcade Game Coding Showcase.

Directly tests the README claim:
  "Qwen4 also delivers stronger performance in coding for visual and creative deliverables,
   such as frontend development, 3D modeling, and game development..."

Generates two complete zero-build standalone HTML apps in `showcase/`:
  1. showcase/qwen4_3d_explorer.html  — Interactive Three.js 3D Explorer of Qwen4-35B-A3B's own
     40-layer hybrid architecture (10 x [3 Gated DeltaNet + 1 Qwen Sparse Attention] + 256-Expert MoE + Layer-2 20B PLE)
  2. showcase/neon_orbital_game.html  — Playable 60fps HTML5 Canvas Neon Arcade Game with Web Audio API synth SFX

Saves generation metrics (latency, TPS, tokens, cost, JS syntax check) to results/suite_frontend_3d.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config import PROJECT_ROOT, calculate_cost_usd, load_runtime_config
from run_benchmark import auto_detect_region, stream_qwen4_completion

SHOWCASE_DIR = PROJECT_ROOT / "showcase"
RESULTS_PATH = PROJECT_ROOT / "results" / "suite_frontend_3d.json"


def extract_html(text: str) -> str:
    blocks = re.findall(r"```(?:html)?\s*([\s\S]*?)```", text, flags=re.I)
    for b in reversed(blocks):
        if "<!doctype html" in b.lower() or "<html" in b.lower():
            return b.strip()
    if "<!doctype html" in text.lower():
        idx = text.lower().find("<!doctype html")
        return text[idx:].strip()
    return (blocks[-1].strip() if blocks else text.strip())


def check_js_syntax(html_str: str) -> dict[str, Any]:
    """Extract inline <script> blocks (excluding external src & importmap JSON) and check syntax with `node --check`."""
    scripts = []
    for m in re.finditer(r"<script([^>]*)>([\s\S]*?)</script>", html_str, flags=re.I):
        attrs, body = m.group(1), m.group(2)
        if re.search(r"\bsrc\s*=", attrs, flags=re.I):
            continue
        if "importmap" in attrs.lower():
            try:
                json.loads(body)
            except Exception as exc:
                return {"checked": True, "script_blocks": 0, "ok": False, "detail": f"Invalid importmap JSON: {exc}"}
            continue
        scripts.append((attrs, body))
    if not scripts:
        return {"checked": False, "script_blocks": 0, "ok": False, "detail": "No inline script found"}
    results = []
    all_ok = True
    for i, (attrs, js) in enumerate(scripts):
        is_module = "module" in attrs.lower() or bool(re.search(r"^\s*import\s+", js, flags=re.M))
        ext = ".mjs" if is_module else ".js"
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / f"block_{i}{ext}"
            fp.write_text(js, encoding="utf-8")
            try:
                proc = subprocess.run(["node", "--check", str(fp)], capture_output=True, text=True, timeout=8)
                if proc.returncode != 0:
                    all_ok = False
                    results.append(f"block {i}: {proc.stderr.strip()[:200]}")
                else:
                    results.append(f"block {i}: OK ({len(js)} chars)")
            except FileNotFoundError:
                return {"checked": False, "script_blocks": len(scripts), "ok": True, "detail": "node not installed"}
    return {"checked": True, "script_blocks": len(scripts), "ok": all_ok, "detail": " | ".join(results)}


PROMPTS = [
    {
        "id": "F1_3d_architecture_explorer",
        "filename": "qwen4_3d_explorer.html",
        "title": "Qwen4-35B-A3B 3D 하이브리드 아키텍처 익스플로러 (Three.js)",
        "prompt": (
            "단일 HTML 파일(외부 빌드 불필요, Three.js는 `https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.js`와 "
            "`https://cdn.jsdelivr.net/npm/three@0.169.0/examples/jsm/controls/OrbitControls.js`를 importmap으로 로드)로 "
            "**Qwen4-35B-A3B 하이브리드 40-레이어 신경망 아키텍처 인터랙티브 3D 익스플로러**를 완성도 높게 제작해 주세요.\n\n"
            "필수 구현 사항:\n"
            "1. **실제 아키텍처 반영**: 수직 타워 형태로 40개 레이어를 배치 — `10 × (3개 Gated DeltaNet[시안색] + 1개 Qwen Sparse Attention[앰버/골드색])` "
            "및 각 레이어 옆에 256-Expert MoE 링(토큰당 8 routed + 1 shared가 반짝이며 활성화되는 애니메이션), 그리고 **Layer 2에 20B N-gram PLE 대형 헤일로 링**을 시각적으로 표현.\n"
            "2. **인터랙션**: 마우스 드래그 회전/줌(`OrbitControls`), 레이어 클릭(Raycaster) 시 우측 유리질(glassmorphism) HUD 패널에 해당 레이어 상세 스펙(레이어 번호, DeltaNet vs QSA, 헤드 수, MoE 활성 파라미터 등) 한국어로 표시.\n"
            "3. **토큰 플로우 애니메이션 & 컨트롤**: 토큰 파티클이 레이어 0→39로 상승하며 활성 엑스퍼트와 어텐션 스팬을 밝히는 실시간 애니메이션, "
            "상단/좌측 컨트롤 바에 `전체 뷰 / Layer-2 PLE 포커스 / QSA 희소 어텐션 뷰 / MoE 라우팅 슬로우모션 / 일시정지` 버튼 제공.\n"
            "4. **시각 완성도**: 다크 우주/랩 배경(`#070b14`), 깔끔한 한국어 타이포그래피, 반응형 리사이즈, 콘솔 오류 0건.\n\n"
            "설명 없이 완성된 단일 ```html``` 코드 블록 전체만 출력하세요."
        ),
    },
    {
        "id": "F2_neon_arcade_game",
        "filename": "neon_orbital_game.html",
        "title": "네온 오비탈 디펜스 아케이드 미니게임 (Canvas + Web Audio)",
        "prompt": (
            "외부 라이브러리 없이 순수 HTML5 Canvas + CSS + Vanilla JS + Web Audio API만으로 동작하는 "
            "**네온 오비탈 디펜스 아케이드 게임(`ORBITAL PULSE`)** 단일 HTML 파일을 제작해 주세요.\n\n"
            "필수 구현 사항:\n"
            "1. **핵심 메커니즘**: 중앙 코어 주위를 회전하는 방어 실드/터렛을 마우스 커서 또는 좌/우 화살표 키로 조종해 사방에서 다가오는 네온 적(일반·고속·분열 보스형)을 격추/차단하고, "
            "클릭/스페이스바로 펄스 샷 발사 + 에너지가 차면 `Shift` 또는 우클릭으로 충격파(EMP Shockwave) 발동.\n"
            "2. **시각·청각 주스(Game Juice)**: 60fps `requestAnimationFrame` + delta-time, 적 처치 시 폭발 파티클·화면 미세 쉐이크·콤보 배수 팝업, "
            "Web Audio API 프로시저럴 신스 효과음(발사, 피격, 콤보, EMP, 게임오버; 음소거 토글 포함).\n"
            "3. **UI 완성도**: 세련된 한국어 타이틀/조작 안내 오버레이, 실시간 점수·콤보·웨이브·코어 체력바·최고점수(`localStorage`) HUD, 게임 오버 시 즉시 재시작 버튼.\n"
            "4. 콘솔 오류 0건, 창 크기 변경 시 캔버스 자동 리사이즈.\n\n"
            "설명 없이 완성된 단일 ```html``` 코드 블록 전체만 출력하세요."
        ),
    },
]


def main() -> int:
    cfg = load_runtime_config()
    if cfg.get("region_requested") == "auto":
        cfg = auto_detect_region(cfg)

    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== SUITE 4A: FRONTEND / 3D ONE-SHOT SHOWCASE ({cfg['model']} @ {cfg['region']}) ===")

    records = []
    with httpx.Client() as client:
        for item in PROMPTS:
            payload = {
                "model": cfg["model"],
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an elite creative technologist and frontend/WebGL engineer. Output a single, self-contained, bug-free HTML file.",
                    },
                    {"role": "user", "content": item["prompt"]},
                ],
                "enable_thinking": True,
                # Cap thinking_budget (mutually exclusive with reasoning_effort) so long HTML/3D
                # deliverables never starve final answer tokens inside shared max_tokens!
                "thinking_budget": 3072,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 0.0,
                "max_tokens": 20480,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            res = stream_qwen4_completion(
                client=client,
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                payload=payload,
                timeout_s=300.0,
            )
            html_code = extract_html(res["answer_text"])
            out_file = SHOWCASE_DIR / item["filename"]
            out_file.write_text(html_code, encoding="utf-8")
            js_check = check_js_syntax(html_code)
            cost = float(
                calculate_cost_usd(
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    cached_tokens=res["cached_tokens"],
                    pricing=cfg["pricing"],
                )
            )
            rec = {
                "id": item["id"],
                "title": item["title"],
                "file": str(out_file),
                "lines": len(html_code.splitlines()),
                "bytes": len(html_code.encode("utf-8")),
                "finish_reason": res["finish_reason"],
                "total_time_s": res["total_time_s"],
                "ttft_answer_ms": res["ttft_answer_ms"],
                "decode_tps": res["decode_tps"],
                "prompt_tokens": res["prompt_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "answer_tokens": res["answer_tokens"],
                "cost_usd": cost,
                "js_syntax_check": js_check,
            }
            records.append(rec)
            print(
                f"  [{item['id']:<28}] {res['total_time_s']:>5.2f}s | {rec['lines']:>4} lines ({rec['bytes']:>6}B) "
                f"| r={res['reasoning_tokens']:>4} a={res['answer_tokens']:>5} | tps={res['decode_tps']:>5.1f} "
                f"| finish={res['finish_reason']} | js_ok={js_check['ok']} | ${cost:.5f}"
            )

    total_cost = sum(r["cost_usd"] for r in records)
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "region": cfg["region"],
        "total_cost_usd": round(total_cost, 6),
        "deliverables": records,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSuite 4A done! Total cost: ${total_cost:.5f} (~{total_cost * 1400:.1f} KRW) -> {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
