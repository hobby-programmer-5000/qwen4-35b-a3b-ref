# Qwen4-35B-A3B Cloud Reference

[![Live Playground](https://img.shields.io/badge/GitHub%20Pages-Live%20Playground-0284c7?style=flat-square)](https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/)
[![Demo Video](https://img.shields.io/badge/Demo%20Video-1m33s%20KO%2030fps-059669?style=flat-square)](https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/)
[![Model](https://img.shields.io/badge/Model-Qwen%2FQwen4--35B--A3B-6366f1?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Total Cost](https://img.shields.io/badge/84%20Live%20Calls-%240.23014%20(~322%20KRW)-10b981?style=flat-square)](#3-전체-실측-비용-명세-84회-호출--누락-0건)
[![License](https://img.shields.io/badge/License-Apache--2.0-f59e0b?style=flat-square)](LICENSE)

`Qwen/Qwen4-35B-A3B`(Apache-2.0, 35B 총 파라미터 / 3B 활성, 1M 네이티브 컨텍스트; Qwen Team, 2026)을 **QwenCloud Singapore(`ap-southeast-1`)** API(QwenCloud Documentation, 2026)로 84회 직접 호출해 측정한 실증 리퍼런스 저장소입니다. 추론 강도(Thinking Effort) 4단계, 멀티모달(이미지·차트·비디오), 6턴 자율 Tool Calling, 93.8% 컨텍스트 캐싱, 755K 초장문, `qwen4-max` 10종 맞대결, Responses API 내장 툴 5종, 원샷 생성 3D·게임 산출물까지 자동 채점 코드와 원본 로그를 함께 제공합니다.

- 라이브 플레이그라운드 & 데모 영상 (GitHub Pages): https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/
  - [3D 40-레이어 하이브리드 아키텍처 익스플로러 바로 실행](https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/showcase/qwen4_3d_explorer.html) (원샷 생성 비용 \$0.00394 / 5.5원)
  - [ORBITAL PULSE 네온 아케이드 게임 바로 플레이](https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/showcase/neon_orbital_game.html) (원샷 생성 비용 \$0.00414 / 5.8원)
- 상세 기술 리포트: [FULL_REFERENCE_REPORT.md](FULL_REFERENCE_REPORT.md) · [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)

[![Qwen4-35B-A3B Demo Video Poster](docs/assets/demo_poster.png)](https://hobby-programmer-5000.github.io/qwen4-35b-a3b-ref/)

> 위 포스터를 클릭하면 GitHub Pages에서 1분 33초 한국어 내레이션 요약 데모 영상(`docs/assets/demo.mp4`, 실제 30fps Edge WebGL 3D 익스플로러·네온 아케이드 라이브 녹화 포함)을 재생할 수 있습니다.

---

## 1. 모델 아키텍처 핵심 스펙 (`Qwen/Qwen4-35B-A3B`)

공식 모델 카드와 `config.json`(2026-12-04 공개본; Qwen Team, 2026)에서 확인한 구조입니다.

| 항목 | 사양 |
| :--- | :--- |
| 파라미터 구성 | 본체 35B MoE(토큰당 3B 활성, 256 routed experts 중 8 routed + 1 shared) + Layer 2 N-gram PLE(20B, 1,000만 vocab) + 1-layer MTP(2B). BF16 전체 용량 약 113.7 GB(33개 safetensors) |
| 40개 레이어 어텐션 | `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`. QSA는 MQA 인덱서 기반 512블록(2,048토큰) 희소 예산으로 1,048,576(1M) 컨텍스트를 네이티브 지원 |
| 멀티모달 인코더 | 27-layer ViT(`patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`)로 텍스트·이미지·비디오를 입력받고 텍스트를 출력 |
| `qwen4-35b-a3b` 정가 (`ap-southeast-1`) | Input **\$0.06** / Output **\$0.36** / Cache Read **\$0.003** / 5분 Explicit Cache Write **\$0.075** (1M 토큰 기준, 무료 쿼터 제외; QwenCloud Documentation, 2026) |
| `qwen4-max` 정가 (`ap-southeast-1`) | Input **\$1.50** / Output **\$4.50** (1M 토큰 기준, 싱가포르 1M 무료 쿼터 제공 — 입력 25배, 출력 12.5배 단가 차이) |

---

## 2. 7대 실측 스위트 핵심 요약

| 스위트 | 검증 항목 | 호출 수 | 핵심 실측 결과 | 실측 비용 (USD / KRW) |
| :--- | :--- | :---: | :--- | :---: |
| **Suite 1** | Thinking Effort 4단계 (`off`/`low`/`high`/`xhigh` × 8태스크) | 32 | `off` 50.0% / `low` 100.0% / `high` 87.5% / `xhigh` 87.5%, 평균 175.5~185.2 tok/s | \$0.02026 (28.4원) |
| **Suite 2** | 멀티모달(Base64·URL 차트, 기하학, 비디오) + Structured Output | 7 | 차트 OCR 24/24(100%), 기하학 `high` 정답, 25.5K 비디오 판독, `json_schema` strict 라이브 지원 | \$0.00481 (6.7원) |
| **Suite 3** | 6턴 자율 Tool Calling (`preserve_thinking` A/B) + 18.3K 캐싱 | 18 | `preserve=True` PASS vs `False` 10배 자릿수 오차 FAIL; Explicit Cache 99.8% 히트(93.8% 절감) | \$0.00399 (5.6원) |
| **Suite 4A** | 3D·아케이드 원샷 코딩 (`high` 함정 + `thinking_budget=3072` 해법) | 4 | 무제한 `high` 예산 고갈 실증; `thinking_budget=3072`로 3D·게임 2종 구문 통과 및 WebGL 렌더 | \$0.01993 (27.9원) |
| **Suite 4B** | 초장문 스트레스 테스트 (24K → 95K → 189K → 378K → 755K) | 5 | 총 1,440,330 입력 토큰, 전 구간 7/7 PASS, 755K에서도 디코드 171.0 tok/s 유지 | \$0.08670 (121.4원) |
| **Suite 5** | `qwen4-35b-a3b` vs `qwen4-max` 10종 맞대결 (`effort=high`) | 12 | `35b-a3b` 8/10(180.6 tok/s, \$0.01089) vs `max` 9/10(116.3 tok/s, \$0.08425, 누수 0/10) | \$0.09074 (127.0원) |
| **Suite 6** | Responses API 내장 툴 5종 (Python·웹검색·스크래핑·10p PDF·세션캐시) | 6 | 5/5 PASS (YOLO 10p PDF 3.35원, 세션캐시 98.3% 히트, `web_extractor` 병행 규칙 실증) | \$0.00371 (5.2원) |
| **합계** | **7대 영역 풀스택 검증** | **84** | **`qwen4-35b-a3b` \$0.14589(204.2원) + `qwen4-max` 정가 \$0.08425(118.0원)** | **\$0.23014 (322.2원)** |

*원화 환산은 1 USD = 1,400 KRW 고정 기준입니다. Suite 5의 `qwen4-35b-a3b` T1~T8 기록은 Suite 1 실측치를 재사용해 신규 호출은 12회(A3B H9·H10 2회 + Max 10회)로 집계했습니다.*

---

## 3. 전체 실측 비용 명세 (84회 호출 · 누락 0건)

### 3.1 Suite 1 — Thinking Effort 4단계 (`run_benchmark.py`, 32회 · \$0.02026 / 28.4원)

| Effort | 통과율 | 평균 / 중앙 시간 | 평균 TTFT (답변) | 디코드 속도 | 평균 Reasoning / Answer 토큰 | 스위트 비용 | 정답 1건당 비용 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | 4/8 (50.0%) | 6.27s / 4.25s | 501 ms | 182.3 tok/s | 0 / 1,099 | \$0.00333 (4.7원) | \$0.00083 (1.2원) |
| `low` | 8/8 (100.0%) | 12.52s / 7.48s | 9,595 ms | 184.7 tok/s | 1,558 / 580 | \$0.00632 (8.8원) | \$0.00079 (1.1원) |
| `high` | 7/8 (87.5%) | 8.40s / 8.15s | 4,872 ms | 185.2 tok/s | 793 / 680 | \$0.00440 (6.2원) | \$0.00063 (0.9원) |
| `xhigh` | 7/8 (87.5%) | 12.48s / 10.35s | 8,241 ms | 175.5 tok/s | 1,335 / 766 | \$0.00621 (8.7원) | \$0.00089 (1.2원) |

![Thinking Effort 4-Level Trade-off](charts/effort_tradeoff.png)

### 3.2 Suite 2 — 멀티모달 & Structured Output (`suite_multimodal.py`, 7회 · \$0.00481 / 6.7원)

| 테스트 | 입력 / 옵션 | Effort | 입력 토큰 (미디어) | 지연 | 채점 결과 | 비용 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `M1` 로컬 Base64 차트 | `effort_tradeoff.png` Base64 + `json_object` | `low` | 3,043 (img 2,882) | 3.94s | 12/12 수치 일치 (PASS) | \$0.00027 (0.38원) |
| `M2` 공식 벤치마크 차트 | `score.png` URL + `json_object` | `high` | 16,447 (img 16,226) | 12.22s | 12/12 막대 일치 (PASS) | \$0.00130 (1.82원) |
| `M3a` 기하학 비전 | `mathv-1327.jpg` + `json_object` | `off` | 310 (img 158) | 8.52s | 오답 `B` (정답 `E`, FAIL) | \$0.00035 (0.49원) |
| `M3b` 기하학 비전 | `mathv-1327.jpg` + `json_object` | `high` | 307 (img 158) | 6.55s | 정답 `E: 1+sqrt(2)` (PASS) | \$0.00031 (0.43원) |
| `M4a` 데모 비디오 | `1.mp4` (`fps=2`) + `json_object` | `low` | 3,655 (vid 3,586) | 5.92s | JSON 정상, 단 중국어 출력 | \$0.00039 (0.55원) |
| `M4b` 공식 고분 비디오 | `N1cdUjctpG8.mp4` (`fps=1`) + `json_object` | `high` | 25,607 (vid 25,544) | 19.44s | 항아리 5개 한국어 판독 (PASS) | \$0.00216 (3.02원) |
| `M5` JSON Schema 프로브 | `json_schema` (`strict: true`) | `off` | 139 | 0.69s | 라이브 지원 확인 (PASS) | \$0.00002 (0.03원) |

### 3.3 Suite 3 — 6턴 자율 에이전트 & 18.3K Context Caching (`suite_agent_cache.py`, 18회 · \$0.00399 / 5.6원)

| 세부 항목 | 호출 수 | 핵심 지표 | 비용 |
| :--- | :---: | :--- | :---: |
| `A1` Tool Calling (`preserve_thinking=True`) | 6턴 | `TOKYO / 184,896,000 KRW` 정확 제출 (PASS), 턴 간 캐시 최대 83.6% | \$0.00067 (0.94원) |
| `A1` Tool Calling (`preserve_thinking=False`) | 6턴 | 4턴 추론 유실로 10배 자릿수 오차(`1,861,434,000 KRW`, FAIL) | \$0.00054 (0.76원) |
| `A2` Explicit Cache Write (#1, 5m TTL) | 1 | 18,295 prompt / 18,253 write (+25% 할증), TTFT 1,449 ms | \$0.00138 (1.93원) |
| `A2` Explicit Cache Hits (#2~#4) | 3 | 매 회 18,253/18,292 (99.8% 히트), TTFT 847 ms, **93.6~93.8% 절감** | \$0.00021 (0.29원, 회당 0.10원) |
| `A3` Implicit Cache (#1 Write / #2 Auto Hit) | 2 | #2 자동 18,176/18,291 (99.4% 히트), TTFT 3,227→1,406 ms (93.2% 절감) | \$0.00118 (1.65원) |

![Context Caching and Workload Economics](charts/cache_and_agent.png)

### 3.4 Suite 4A — 3D·아케이드 원샷 코딩 (`suite_frontend_3d.py`, 4회 · \$0.01993 / 27.9원)

| 실행 조건 / 산출물 | 토큰 (`reasoning + answer`) | 소요 시간 | 구문·렌더 검증 | 비용 |
| :--- | :---: | :---: | :--- | :---: |
| 무제한 `high` (`max_tokens=16384`) — `F1` 3D 익스플로러 | `16,384 + 0` | 123.36s | FAIL (`finish=length`, 코드 0B) | \$0.00593 (8.3원) |
| 무제한 `high` (`max_tokens=16384`) — `F2` 네온 아케이드 | `10,452 + 5,932` | 119.73s | FAIL (`finish=length`, 중간 잘림) | \$0.00592 (8.3원) |
| **`thinking_budget=3072`** — [qwen4_3d_explorer.html](showcase/qwen4_3d_explorer.html) | `3,072 + 7,786` | 80.50s | PASS (473줄, `node --check` OK, WebGL 렌더) | **\$0.00394 (5.5원)** |
| **`thinking_budget=3072`** — [neon_orbital_game.html](showcase/neon_orbital_game.html) | `3,071 + 8,361` | 79.36s | PASS (542줄, `node --check` OK, 60fps 렌더) | **\$0.00414 (5.8원)** |

### 3.5 Suite 4B — 24K → 755K 초장문 스트레스 (`suite_long_context.py`, 5회 · \$0.08670 / 121.4원)

| 구간 | 실제 Prompt 토큰 | 7필드 정확도 (10%/50%/90% + 합계) | TTFT (Prefill) | 디코드 속도 | 총 시간 | 비용 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `24K` | 23,968 | 7/7 (100%) | 2.17s | 147.6 tok/s | 3.07s | \$0.00149 (2.1원) |
| `95K` | 94,726 | 7/7 (100%) | 5.85s | 180.0 tok/s | 6.73s | \$0.00574 (8.0원) |
| `189K` | 189,264 | 7/7 (100%) | 11.13s | 169.7 tok/s | 12.09s | \$0.01141 (16.0원) |
| `378K` | 377,800 | 7/7 (100%) | 55.93s | 156.7 tok/s | 56.98s | \$0.02273 (31.8원) |
| `755K` | 754,572 | 7/7 (100%) | 60.18s | 171.0 tok/s | 61.14s | \$0.04533 (63.5원) |

![24K to 755K Long-Context Scaling](charts/long_context_scaling.png)

### 3.6 Suite 5 — `qwen4-35b-a3b` vs `qwen4-max` 10종 맞대결 (`suite_head_to_head.py`, 신규 12회 · \$0.09074 / 127.0원)

| 지표 (`effort=high`, 10종) | `qwen4-35b-a3b` | `qwen4-max` | 비교 |
| :--- | :---: | :---: | :--- |
| 통과율 | 8/10 (80.0%) | 9/10 (90.0%) | `max`가 `T4`·`H10` 우위, `35b-a3b`가 `T3` 우위 |
| 평균 디코드 속도 | 180.6 tok/s | 116.3 tok/s | `35b-a3b`가 1.55배 빠름 |
| 평균 총 시간 (10종 / H10 제외 9종) | 17.39s / 8.70s | 17.20s / 15.73s | 일반 9종 기준 `35b-a3b`가 1.8배 빠름 |
| 10종 정가 비용 (T1~T8만 비교) | \$0.01089 (\$0.00440) | \$0.08425 (\$0.05825) | 10종 기준 **7.74배**, T1~T8 기준 **13.23배 저렴** |
| 한국어 외래 문자 혼입 | 1/10 (`H9: 朴素`) | 0/10 | 한국어 순수도는 `qwen4-max` 우위 |

![qwen4-35b-a3b vs qwen4-max Head-to-Head](charts/head_to_head_max_vs_a3b.png)

### 3.7 Suite 6 — Responses API 내장 툴 5종 (`suite_responses_tools.py`, 6회 · \$0.00371 / 5.2원)

| 테스트 | 내장 툴 | 지연 | 토큰 (입력/출력) | 검증 결과 | 토큰 비용 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `R1` 샌드박스 Python | `code_interpreter` | 17.6s | 1,090 / 586 | 소수 개수(9592)·합(454396537)·Fib50(586268941) 일치 (PASS) | \$0.00026 (0.36원) |
| `R2` 실시간 웹 검색 | `web_search` | 17.3s | 8,111 / 493 | 2026-12-04 출시 스펙·출처 URL 요약 (PASS) | \$0.00049 (0.69원) |
| `R3` 웹페이지 추출 | `web_search` + `web_extractor` | 26.3s | 3,153 / 327 | HF 모델 카드 직접 파싱(`40 layers / 256 experts`, PASS) | \$0.00031 (0.43원) |
| `R4` 10p 학술 PDF | `type: "file"` (`1506.02640v5.pdf`) | 17.1s | 38,460 / 220 | YOLO 논문(Redmon et al., 2016) 저자·45/155 FPS·63.4% mAP 일치 (PASS) | \$0.00239 (3.35원) |
| `R5` 서버 세션 캐시 | `previous_response_id` + `session-cache` | 0.99s → 0.86s | T1 3,841 → T2 3,900 | 3,834토큰(98.3%) 자동 캐시 히트 + 정확 회수 (PASS) | \$0.00026 (0.36원) |

---

## 4. 실측에서 확인한 실무 함정 5가지와 대응

1. **공유 `max_tokens` 추론 예산 고갈**: 긴 코드·HTML 생성 시 `reasoning_effort="high"`와 `max_tokens=16384`를 함께 쓰면 추론 토큰이 출력 한도를 모두 채워 최종 코드가 잘립니다. `reasoning_effort`를 빼고 `thinking_budget=2048~4096`과 `max_tokens>=20480`을 지정하세요.
2. **멀티턴 `preserve_thinking=False` 계산 붕괴**: 6턴 툴콜에서 이전 턴 `reasoning_content`를 돌려보내지 않으면 중간 계산에서 10배 자릿수 오차가 발생했습니다. 멀티턴 에이전트에서는 `preserve_thinking=True`를 유지하고 어시스턴트 메시지에 `reasoning_content`를 그대로 포함하세요.
3. **고강도 추론의 과잉 리팩토링 회귀**: `T4` 보안 패치에서 `off`/`low`는 9/9 테스트를 통과했지만, `high`/`xhigh`는 `bytes` 정규화를 과도하게 수정하다 `.hexdigest()`를 `.digest()`로 바꿔 정상 서명 검증까지 깨뜨렸습니다. 코드 패치 파이프라인에는 실행 기반 단위 테스트를 반드시 붙이세요.
4. **한국어 응답 외래 문자 혼입**: `qwen4-35b-a3b` 한국어 응답 32건 중 7건(21.9%)과 중국어 영상 입력(`M4a`)에서 중국어·키릴 문자가 섞였습니다. 대고객 한국어 서비스에는 정규식 검출·재시도 가드레일을 두거나 `qwen4-max`로 에스컬레이션하세요.
5. **`web_extractor` 단독 선언 오류**: Responses API에서 `web_extractor`만 넘기면 `HTTP 400` 오류가 발생합니다. `[{"type": "web_search"}, {"type": "web_extractor"}]` 조합으로 함께 선언하세요.

---

## 5. 로컬 재현 방법

```bash
git clone https://github.com/hobby-programmer-5000/qwen4-35b-a3b-ref.git
cd qwen4-35b-a3b-ref
pip install httpx python-dotenv matplotlib openai

cp .env.example .env
# .env에 DASHSCOPE_API_KEY만 입력하면 QWENCLOUD_REGION=auto가 리전을 자동 탐지합니다.

python run_benchmark.py --dry-run          # API 호출 없이 8종 채점기 자체 검증
python run_benchmark.py --detect-region    # 발급 키에 맞는 QwenCloud 리전 자동 확인
python run_benchmark.py --probe            # 4단계 effort 경량 스모크 테스트
python run_benchmark.py                    # Suite 1: 32회 Effort 벤치마크
python suite_multimodal.py                 # Suite 2: 멀티모달 & Structured Output
python suite_agent_cache.py                # Suite 3: 6턴 에이전트 & Context Caching
python suite_frontend_3d.py                # Suite 4A: 3D & 게임 원샷 생성
python suite_long_context.py               # Suite 4B: 24K -> 755K 스트레스 테스트
python suite_head_to_head.py               # Suite 5: 35B-A3B vs Qwen4-Max 맞대결
python suite_responses_tools.py            # Suite 6: Responses API 내장 툴 5종
```

---

## 6. Contributors & License

| Contributor | Role | Responsibilities |
| :--- | :--- | :--- |
| HobbyProgrammer5000 (`@hobby-programmer-5000`, `hobbyprogrammer5000@gmail.com`) | Project Owner & Maintainer | 프로젝트 기획, QwenCloud API 환경·과금 승인, 7대 평가 범위 및 GitHub Pages 배포 결정, 최종 검수 |
| Antigravity (Gemini 4 Neon) | Implementation & Evaluation Agent | 공식 스펙 대조, Python 벤치마크 하네스·자동 채점기 구현, 84회 실측 실행, 차트·데모 영상·문서·Pages 허브 제작 |

세부 역할은 [CONTRIBUTORS.md](CONTRIBUTORS.md)에 정리했습니다. 본 저장소의 코드와 문서는 [Apache License 2.0](LICENSE)으로 배포하며, `showcase/` 내 HTML 2종은 `Qwen/Qwen4-35B-A3B`(Apache-2.0)의 원샷 생성물입니다.

## 7. References

- Qwen Team. (2026). *Qwen4-35B-A3B* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen4-35B-A3B
- QwenCloud Documentation. (2026). *qwen4-35b-a3b model reference, Regions, Explicit Cache, and OpenAI Responses API*. https://docs.qwencloud.com/models/qwen4-35b-a3b
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788. https://doi.org/10.1109/CVPR.2016.91
