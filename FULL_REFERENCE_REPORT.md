# Qwen4-35B-A3B 풀스택 실측 리퍼런스 보고서 (QwenCloud `ap-southeast-1`)

총 84회 실시간 API 호출(7대 스위트 완주)의 정가 합산 비용은 **\$0.23014(약 322.2원)**이며, `qwen4-35b-a3b` 실측치 **\$0.14589(204.2원)**와 비교군 `qwen4-max` 정가 **\$0.08425(118.0원, 싱가포르 1M 무료 쿼터 대상)**으로 나뉩니다.

대상 모델은 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)(Apache-2.0, 35B 총 / 3B 활성 + 20B PLE + 2B MTP, 1M 네이티브 컨텍스트; Qwen Team, 2026)와 플래그십 `qwen4-max`입니다. 모든 호출은 QwenCloud Singapore 엔드포인트(`https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1`; QwenCloud Documentation, 2026)에서 실행했습니다.

| 구분 | 싱가포르 공식 정가 (1M 토큰 기준) | 비고 |
| :--- | :--- | :--- |
| `qwen4-35b-a3b` | Input \$0.06 / Output \$0.36 / Cache Read \$0.003 / 5m Cache Write \$0.075 | 무료 쿼터 제외 |
| `qwen4-max` | Input \$1.50 / Output \$4.50 | 입력 25배·출력 12.5배 단가, 싱가포르 1M 무료 쿼터 제공 |

재현 스크립트: [config.py](config.py), [tasks.py](tasks.py), [run_benchmark.py](run_benchmark.py), [render_report.py](render_report.py), [suite_multimodal.py](suite_multimodal.py), [suite_agent_cache.py](suite_agent_cache.py), [suite_frontend_3d.py](suite_frontend_3d.py), [suite_long_context.py](suite_long_context.py), [suite_head_to_head.py](suite_head_to_head.py), [suite_responses_tools.py](suite_responses_tools.py), [examples/openai_sdk_quickstart.py](examples/openai_sdk_quickstart.py).

---

## 0. 전체 7대 스위트 실측 총괄표

| 스위트 | 테스트 항목 | 호출 수 | 핵심 실측 결과 | 실측 비용 (USD / KRW) |
| :--- | :--- | :---: | :--- | :---: |
| Suite 1 | Thinking Effort 4단계 (`off`/`low`/`high`/`xhigh` × 8태스크) | 32 | `off` 50.0% / `low` 100.0% / `high` 87.5% / `xhigh` 87.5%, 평균 175.5~185.2 tok/s | \$0.02026 (28.4원) |
| Suite 2 | 멀티모달(Base64/URL 차트·기하학·비디오) + Structured Output | 7 | 차트 OCR 24/24(100%), 기하학 `high` 정답, 25.5K 비디오 이해, `json_schema` strict 라이브 지원 | \$0.00481 (6.7원) |
| Suite 3 | 6턴 자율 Tool Calling (`preserve_thinking` A/B) + Explicit/Implicit Cache | 18 | `preserve=True` PASS vs `False` 10배 자릿수 오차 FAIL; Explicit Cache 99.8% 히트(93.8% 절감) | \$0.00399 (5.6원) |
| Suite 4A | 프론트엔드/3D·아케이드 원샷 코딩 (`high` 함정 + `thinking_budget=3072` 해법) | 4 | 무제한 `high` 추론 예산 고갈(`length`); `thinking_budget=3072`로 3D·게임 2종 구문 통과·WebGL 렌더 | \$0.01993 (27.9원) |
| Suite 4B | 초장문 24K → 95K → 189K → 378K → 755K 다중 니들+합산 스트레스 | 5 | 전 구간 7/7(100%), 755K에서도 디코드 171.0 tok/s 유지 (총 입력 1,440,330 tok) | \$0.08670 (121.4원) |
| Suite 5 | `qwen4-35b-a3b` vs `qwen4-max` 10종 맞대결 (`effort=high`, T1~T8+H9~H10) | 12 | `35b-a3b` 8/10(180.6 tok/s, \$0.01089) vs `max` 9/10(116.3 tok/s, \$0.08425, 누수 0/10) | \$0.09074 (127.0원) |
| Suite 6 | QwenCloud Responses API 내장 툴 5종 (`code_interpreter`·`web_search`·`web_extractor`·PDF·세션캐시) | 6 | 5/5 PASS (10p YOLO PDF 3.35원, 세션캐시 98.3% 히트, `web_extractor` 병행 규칙 실증) | \$0.00371 (5.2원) |
| **합계** | **7대 영역 풀스택 검증** | **84** | **`qwen4-35b-a3b` \$0.14589(204.2원) + `qwen4-max` 정가 \$0.08425(118.0원)** | **\$0.23014 (322.2원)** |

*Suite 5 신규 호출은 `qwen4-35b-a3b` H9·H10 2회(\$0.00649)와 `qwen4-max` 10회(\$0.08425 정가)이며, T1~T8 `35b-a3b` 기록은 Suite 1 실측치를 재사용했습니다. 환율은 1 USD = 1,400 KRW 기준입니다.*

---

## 1. Suite 1 — Thinking Effort 4단계 트레이드오프

상세 태스크 로그는 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)에 있습니다.

| Effort | 통과율 | 평균 / 중앙 총 시간 | TTFT (답변) | 디코드 속도 | Reasoning / Answer 토큰 | 스위트 비용 | 정답 1건당 비용 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `off` | 4/8 (50.0%) | 6.27s / 4.25s | 501 ms | 182.3 tok/s | 0 / 1,099 | \$0.00333 (4.7원) | \$0.00083 (1.2원) |
| `low` | 8/8 (100.0%) | 12.52s / 7.48s | 9,595 ms | 184.7 tok/s | 1,558 / 580 | \$0.00632 (8.8원) | \$0.00079 (1.1원) |
| `high` | 7/8 (87.5%) | 8.40s / 8.15s | 4,872 ms | 185.2 tok/s | 793 / 680 | \$0.00440 (6.2원) | \$0.00063 (0.9원) |
| `xhigh` | 7/8 (87.5%) | 12.48s / 10.35s | 8,241 ms | 175.5 tok/s | 1,335 / 766 | \$0.00621 (8.7원) | \$0.00089 (1.2원) |

![Thinking Effort Trade-off](charts/effort_tradeoff.png)

---

## 2. Suite 2 — 멀티모달(이미지·차트·비디오) & Structured Output

원본 로그: [results/suite_multimodal.json](results/suite_multimodal.json)

| 테스트 | 입력 형태 | Effort | 입력 토큰 (이미지/비디오) | 지연 시간 | 채점 결과 | 비용 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `M1` 로컬 Base64 차트 OCR | `data:image/png;base64` (`effort_tradeoff.png`) + `json_object` | `low` | 3,043 (img 2,882) | 3.94s | PASS — 12/12 수치 100% 일치 | \$0.00027 (0.38원) |
| `M2` 공식 고해상도 차트 OCR | URL (`score.png`) + `json_object` | `high` | 16,447 (img 16,226) | 12.22s | PASS — 12/12 벤치마크 막대 100% 일치 | \$0.00130 (1.82원) |
| `M3a` 비전 기하학 (`off`) | URL (`mathv-1327.jpg`) + `json_object` | `off` | 310 (img 158) | 8.52s | FAIL — 오답 `B` (정답 `E`) | \$0.00035 (0.49원) |
| `M3b` 비전 기하학 (`high`) | URL (`mathv-1327.jpg`) + `json_object` | `high` | 307 (img 158) | 6.55s | PASS — 정답 `E (1+sqrt(2))`, `off`보다 빠르고 저렴 | \$0.00031 (0.43원) |
| `M4a` 데모 비디오 (`1.mp4`) | `video_url` (`fps=2`) + `json_object` | `low` | 3,655 (vid 3,586) | 5.92s | JSON 정상, 단 한국어 지시에도 중국어 출력 | \$0.00039 (0.55원) |
| `M4b` 공식 고분 비디오 | `N1cdUjctpG8.mp4` (`fps=1`) + `json_object` | `high` | 25,607 (vid 25,544) | 19.44s | PASS — 도자기 항아리 5개 위치·색상 한국어 판독 | \$0.00216 (3.02원) |
| `M5` `json_schema` strict 프로브 | `response_format={"type":"json_schema","strict":true}` | `off` | 139 | 0.69s | PASS — 문서에는 `json_object`만 표기됐으나 라이브 지원 확인 | \$0.00002 (0.03원) |

---

## 3. Suite 3 — 자율 Tool Calling (`preserve_thinking` A/B) + Context Caching

원본 로그: [results/suite_agent_cache.json](results/suite_agent_cache.json)

### A1. 6턴 자율 조달 에이전트 (`SEOUL` 품절 → `BUSAN`/`TOKYO` 병렬 조회 → 환율 → 관세/운송 → 견적 제출)

| 설정 | 턴 수 / 총 시간 | 비용 | 결과 | 핵심 차이 |
| :--- | :---: | :---: | :---: | :--- |
| `preserve_thinking=True` | 6턴 / 12.16s | \$0.00067 (0.94원) | PASS | `TOKYO / 184,896,000 KRW` 정확 제출, 턴 간 암시적 캐시 최대 83.6%(1,792/2,144) 자동 히트 |
| `preserve_thinking=False` | 6턴 / 11.46s | \$0.00054 (0.76원) | FAIL | 4턴 추론 유실(`r=0`)로 상품가에 10배 자릿수 오차(`1,721,625,000 KRW`) 주입, 총액 `1,861,434,000 KRW` 오답 |

### A2 & A3. Context Caching 실측 (18,295 토큰 런북 프리픽스)

| 모드 / 호출 | TTFT | Prompt / Cached / Write | 실제 비용 | 미캐시 대비 절감률 |
| :--- | :---: | :---: | :---: | :---: |
| Explicit #1 (Write, 5m TTL) | 1,449 ms | 18,295 / 0 / 18,253 | \$0.001382 (1.93원) | -24.7% (Write 할증) |
| Explicit #2 (Hit) | 2,289 ms | 18,291 / 18,253 (99.8%) / 0 | \$0.000071 (0.10원) | 93.6% 절감 |
| Explicit #3 (Hit) | 1,322 ms | 18,295 / 18,253 (99.8%) / 0 | \$0.000068 (0.10원) | 93.8% 절감 |
| Explicit #4 (Hit) | 847 ms | 18,292 / 18,253 (99.8%) / 0 | \$0.000069 (0.10원) | 93.8% 절감 |
| Implicit #1 (No breakpoint) | 3,227 ms | 18,295 / 0 / 0 | \$0.001103 (1.54원) | 0.0% (할증 없음) |
| Implicit #2 (Auto Hit) | 1,406 ms | 18,291 / 18,176 (99.4%) / 0 | \$0.000076 (0.11원) | 93.2% 절감 |

![Context Caching & Cost Economics](charts/cache_and_agent.png)

---

## 4. Suite 4A — 프론트엔드/3D & 아케이드 원샷 코딩 쇼케이스

원본 로그: [results/suite_frontend_3d_uncapped_high.json](results/suite_frontend_3d_uncapped_high.json)(함정 실증), [results/suite_frontend_3d.json](results/suite_frontend_3d.json)(해법 완성본).

QwenCloud Chat Completions API에서는 `reasoning_tokens`와 `answer_tokens`가 `max_tokens`를 공유합니다. `reasoning_effort="high"`와 `max_tokens=16384` 조합으로 단일 파일 3D 앱(`F1`)을 요청하면 16,384토큰 전부가 사고 과정에 쓰여 최종 코드가 0바이트로 잘렸습니다(`finish_reason="length"`). 게임(`F2`)도 10,452토큰을 사고에 소진해 385줄에서 중간이 잘렸습니다.

`reasoning_effort`를 빼고 `enable_thinking=True, thinking_budget=3072, max_tokens=20480`으로 실행하면 추론이 3,071~3,072토큰에서 정확히 멈추고 두 앱 모두 완전한 코드(`finish_reason="stop"`)를 출력합니다.

| 산출물 | 줄 수 / 크기 | 토큰 (`r + a`) | 생성 시간 / 속도 | 검증 결과 | 비용 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [showcase/qwen4_3d_explorer.html](showcase/qwen4_3d_explorer.html) | 473줄 / 21 KB | `3,072 + 7,786` | 80.50s / 136.2 tok/s | Importmap JSON + ESM `node --check` 통과, WebGL 라이브 렌더 | \$0.00394 (5.5원) |
| [showcase/neon_orbital_game.html](showcase/neon_orbital_game.html) | 542줄 / 22 KB | `3,071 + 8,361` | 79.36s / 145.1 tok/s | Vanilla JS `node --check` 통과, Canvas 60fps 라이브 렌더 | \$0.00414 (5.8원) |

![Qwen4 3D Architecture Explorer Live Render](charts/showcase_3d_explorer.png)
![Neon Orbital Pulse Game Live Render](charts/showcase_neon_game.png)

---

## 5. Suite 4B — 초장문 24K → 755K 스트레스 테스트

원본 로그: [results/suite_long_context.json](results/suite_long_context.json)

비반복 분산 로그 아카이브의 10%(초반), 50%(정중앙), 90%(후반) 지점에 감사 코드 3개와 예산 3개를 심고, 코드 추출과 합산(`total_budget`)까지 7개 필드를 동시 채점했습니다(`effort="low"`, `json_object`).

| 구간 | 실제 Prompt 토큰 | 정확도 (7필드) | TTFT (Prefill) | 디코드 속도 (TPS) | 총 시간 | 비용 (USD / KRW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 24K | 23,968 | 7/7 (100%) | 2.17s | 147.6 tok/s | 3.07s | \$0.00149 (2.1원) |
| 95K | 94,726 | 7/7 (100%) | 5.85s | 180.0 tok/s | 6.73s | \$0.00574 (8.0원) |
| 189K | 189,264 | 7/7 (100%) | 11.13s | 169.7 tok/s | 12.09s | \$0.01141 (16.0원) |
| 378K | 377,800 | 7/7 (100%) | 55.93s | 156.7 tok/s | 56.98s | \$0.02273 (31.8원) |
| 755K | 754,572 | 7/7 (100%) | 60.18s | 171.0 tok/s | 61.14s | \$0.04533 (63.5원) |

![24K to 755K Long-Context Scaling](charts/long_context_scaling.png)

---

## 6. Suite 5 — `qwen4-35b-a3b` vs `qwen4-max` 10종 직접 맞대결 (`effort=high`)

원본 로그: [results/suite_head_to_head.json](results/suite_head_to_head.json)

| 지표 (10종 태스크, `effort=high`) | `qwen4-35b-a3b` (3B 활성) | `qwen4-max` (플래그십) | 격차 / 시사점 |
| :--- | :---: | :---: | :--- |
| 정확도 (Pass Rate) | 8/10 (80.0%) | 9/10 (90.0%) | `max`가 `T4`·`H10` 우위, `35b-a3b`가 `T3` 우위 |
| 평균 디코드 속도 | 180.6 tok/s | 116.3 tok/s | `35b-a3b`가 1.55배 빠름 |
| 평균 지연 (전체 10종 / H10 제외 9종) | 17.39s / 8.70s | 17.20s / 15.73s | 일반 9종에서 `35b-a3b`가 1.8배 빠름 |
| 10종 총 정가 비용 (USD / KRW) | \$0.01089 (15.2원) | \$0.08425 (118.0원) | `35b-a3b`가 7.74배 저렴 (T1~T8 기준 13.23배 저렴) |
| 정답 1건당 비용 | \$0.00136 (1.9원) | \$0.00936 (13.1원) | 6.88배 높은 비용 효율 |
| 한국어 외래 문자 혼입 | 1/10 (`H9: 朴素`) | 0/10 | 한국어 순수도는 `qwen4-max` 우위 |

고난도 이진 문자열 조합론(`H10`, 정답 491)에서 `qwen4-35b-a3b`는 15,623토큰을 소모해 출력 한도(16,384)에 걸려 실패했지만, `qwen4-max`는 2,885토큰(5.4배 압축 추론)과 30.4초 만에 정답을 구했습니다. 반대로 K-Skip 최단경로(`T3`)에서는 `qwen4-35b-a3b`가 4단계 모두 통과했고 `qwen4-max`는 `k=1` 엣지 케이스 assertion에서 실패했습니다.

![qwen4-35b-a3b vs qwen4-max Head-to-Head](charts/head_to_head_max_vs_a3b.png)

---

## 7. Suite 6 — QwenCloud `Responses API` 내장 툴 5종 실측 (`qwen4-35b-a3b`)

원본 로그: [results/suite_responses_tools.json](results/suite_responses_tools.json)

| 테스트 | API / 내장 툴 | 지연 | 입력 / 출력 토큰 | `tool_usage` 실측 | 결과 | 토큰 비용 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `R1` 샌드박스 파이썬 | `code_interpreter` | 17.6s | 1,090 / 586 | `code_interpreter: 1` | PASS — 9592 / 454396537 / 586268941 일치 | \$0.00026 (0.36원) |
| `R2` 실시간 웹 검색 | `web_search` | 17.3s | 8,111 / 493 | `web_search: 2` | PASS — 2026-12-04 Qwen4 출시·vLLM 블로그 출처 요약 | \$0.00049 (0.69원) |
| `R3` 웹페이지 스크래핑 | `web_search` + `web_extractor` | 26.3s | 3,153 / 327 | `web_extractor: 2` | PASS — HF 모델 카드 파싱(`40 layers / 256 experts / 8 routed + 1 shared`) | \$0.00031 (0.43원) |
| `R4` 10p 학술 PDF 파싱 | `type: "file"` (`1506.02640v5.pdf`) | 17.1s | 38,460 / 220 | 네이티브 파싱 | PASS — YOLO 논문(Redmon et al., 2016) 저자·45/155 FPS·63.4% mAP 일치 | \$0.00239 (3.35원) |
| `R5` 서버 상태 세션 캐시 | `previous_response_id` + `x-dashscope-session-cache: enable` | 0.99s → 0.86s | T1 3,841 → T2 3,900 | 캐시 3,834 (98.3% 히트) | PASS — 히스토리 재전송 없이 SLA 99.95%·QSA 2048 회수 | \$0.00026 (0.36원) |

`web_extractor`만 단독으로 전달하면 `HTTP 400: The web_extractor tool must be executed with web_search tool` 오류가 발생합니다. `tools: [{"type": "web_search"}, {"type": "web_extractor"}]` 조합으로 함께 선언해야 합니다.

---

## 8. 프로덕션 하이브리드 라우팅 기준

1. 일반 트래픽의 90%는 `qwen4-35b-a3b`로 라우팅한다. `qwen4-max` 대비 7.7~13.2배 저렴하고 디코드가 1.55배 빠르며(180 tok/s), 755K 초장문과 내장 툴까지 0.3~63원대에 처리한다.
2. 초고난도 조합론·수학(`H10`), 외래 문자 혼입 0%가 필요한 대고객 한국어 문구, 또는 `35b-a3b` 자동 테스트 실패 건만 `qwen4-max`로 에스컬레이션한다.
3. 긴 코드·HTML·리포트를 생성할 때는 `reasoning_effort` 대신 `thinking_budget=2048~4096`과 `max_tokens>=20480`을 지정해 추론 예산 고갈을 막는다.
4. 멀티턴 Tool Calling에서는 `preserve_thinking=True`를 유지하고 어시스턴트 히스토리에 `reasoning_content`를 그대로 돌려보낸다.
5. 반복 대용량 프롬프트는 `prompt_cache_breakpoint: {"mode": "explicit"}`(93.8% 절감) 또는 Responses API `x-dashscope-session-cache: enable`(98.3% 히트)을 활성화한다.
6. 보안·정밀 코드 패치는 effort 상향 대신 실행 기반 단위 테스트 루프를 붙여 `.hexdigest()` → `.digest()` 같은 과잉 리팩토링 회귀를 차단한다.

## 9. References

- Qwen Team. (2026). *Qwen4-35B-A3B* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen4-35B-A3B
- QwenCloud Documentation. (2026). *qwen4-35b-a3b model reference, Regions, Explicit Cache, and OpenAI Responses API*. https://docs.qwencloud.com/models/qwen4-35b-a3b
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 779–788. https://doi.org/10.1109/CVPR.2016.91
