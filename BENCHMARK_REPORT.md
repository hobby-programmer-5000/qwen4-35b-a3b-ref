# Qwen4-35B-A3B Thinking Effort 4단계 실측 벤치마크 리퍼런스

모델 `qwen4-35b-a3b`(`Qwen/Qwen4-35B-A3B`, QwenCloud `ap-southeast-1 (Singapore)` / `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1`)에서 `qwen4_35b_a3b_effort_bench.jsonl` 기준 총 32회 스트리밍 API를 실측했습니다.

| 모드 | 샘플링 파라미터 (공식 README 기준) |
| :--- | :--- |
| `off` (Non-thinking) | `enable_thinking=False`, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5` |
| `low` / `high` / `xhigh` (Thinking) | `enable_thinking=True`, `reasoning_effort=<level>`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` |

## 1. Thinking Effort 4단계 핵심 요약

| Effort | 통과율 (Pass) | 평균 점수 | 평균/중앙 총 시간 | 평균 TTFT (첫 응답) | 평균 디코드 속도 | 평균 Reasoning 토큰 | 평균 Answer 토큰 | Thinking 비중 | 스위트 총 비용 (USD) | 정답 1건당 비용 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`off`** | **4/8 (50.0%)** | 73.6% | 6.27s / 4.25s | 501 ms | 182.3 tok/s | 0 | 1099 | 0.0% | \$0.00333 | \$0.00083 |
| **`low`** | **8/8 (100.0%)** | 100.0% | 12.52s / 7.48s | 9595 ms | 184.7 tok/s | 1558 | 580 | 72.9% | \$0.00632 | \$0.00079 |
| **`high`** | **7/8 (87.5%)** | 87.5% | 8.40s / 8.15s | 4872 ms | 185.2 tok/s | 793 | 680 | 53.8% | \$0.00440 | \$0.00063 |
| **`xhigh`** | **7/8 (87.5%)** | 87.5% | 12.48s / 10.35s | 8241 ms | 175.5 tok/s | 1335 | 766 | 63.5% | \$0.00621 | \$0.00089 |

![Thinking Effort Trade-off](charts/effort_tradeoff.png)

## 2. 태스크별 상세 통과/지연/추론 토큰 매트릭스

![Task x Effort Matrix](charts/task_heatmap.png)

| Task | 카테고리 | `off` | `low` | `high` | `xhigh` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **T1_financial_settlement**<br>다단계 정산·반올림 정밀 계산 | Math/Precision | FAIL 4.2s (0r/707a) | PASS 7.2s (661r/619a) | PASS 7.5s (813r/635a) | PASS 7.9s (860r/603a) |
| **T2_logic_csp**<br>5인 다중 제약 논리 추론 (CSP) | Logic/CSP | FAIL 4.8s (0r/874a) | PASS 51.9s (8074r/659a) | PASS 10.4s (1106r/640a) | PASS 10.2s (1277r/525a) |
| **T3_algo_k_skip_path**<br>알고리즘 코딩 (K-Skip 최단경로) | Coding/Algo | PASS 4.3s (0r/596a) | PASS 7.8s (399r/966a) | PASS 11.5s (865r/1139a) | PASS 17.5s (1782r/1231a) |
| **T4_security_bug_patch**<br>보안·예외·부동소수점 복합 결함 패치 | Security/Audit | PASS 6.1s (0r/917a) | PASS 7.1s (526r/814a) | FAIL 8.7s (243r/1120a) | FAIL 30.7s (3374r/1913a) |
| **T5_number_theory_crt**<br>정수론 중국인의 나머지 정리 (CRT) | Math/Theory | FAIL 20.8s (0r/4220a) | PASS 9.3s (933r/776a) | PASS 11.6s (1538r/793a) | PASS 12.0s (1111r/834a) |
| **T6_ko_strict_constraints**<br>한국어 다중 제약 JSON 생성 | Korean/Format | FAIL 1.7s (0r/207a) | PASS 5.3s (635r/185a) | PASS 7.6s (906r/239a) | PASS 10.5s (1389r/191a) |
| **T7_bayes_two_defects**<br>조건부 확률 함정 (2회 독립 불량 베이즈) | Reasoning/Prob | PASS 4.0s (0r/641a) | PASS 3.2s (223r/329a) | PASS 4.3s (268r/488a) | PASS 4.1s (233r/427a) |
| **T8_sqlite_cohort_retention**<br>SQLite 코호트 리텐션·익월 매출 쿼리 | SQL/Data | PASS 4.2s (0r/633a) | PASS 8.5s (1016r/291a) | PASS 5.5s (605r/387a) | PASS 7.0s (656r/407a) |

## 3. 태스크별 실패 원인 및 검증 로그

### T1_financial_settlement (다단계 정산·반올림 정밀 계산 / `Math/Precision` / Medium)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | FAIL | 0.50 | 4.16s | 758.5ms / 758.5ms | 0r / 707a | \$0.00028 | `subtotal: got=2171366 exp=2171361; after_coupon: got=1986800 exp=1986795; final_total: got=2200480 exp=2200475` |
| `low` | PASS | 1.00 | 7.21s | 582.0ms / 4038.4ms | 661r / 619a | \$0.00048 | `All 6 settlement fields exact match` |
| `high` | PASS | 1.00 | 7.50s | 390.1ms / 4292.1ms | 813r / 635a | \$0.00055 | `All 6 settlement fields exact match` |
| `xhigh` | PASS | 1.00 | 7.89s | 565.4ms / 4891.6ms | 860r / 603a | \$0.00055 | `All 6 settlement fields exact match` |

### T2_logic_csp (5인 다중 제약 논리 추론 (CSP) / `Logic/CSP` / Hard)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | FAIL | 0.20 | 4.84s | 391.2ms / 391.2ms | 0r / 874a | \$0.00034 | `seat1.name=현우!=서연; seat1.role=프론트!=보안; seat1.drink=아메리카노!=홍차; seat2.name=서연!=태호; seat2.role=보안!=백엔드` |
| `low` | PASS | 1.00 | 51.88s | 631.2ms / 48437.8ms | 8074r / 659a | \$0.00317 | `Exact unique CSP solution (15/15)` |
| `high` | PASS | 1.00 | 10.39s | 409.2ms / 6919.0ms | 1106r / 640a | \$0.00065 | `Exact unique CSP solution (15/15)` |
| `xhigh` | PASS | 1.00 | 10.20s | 393.2ms / 7292.4ms | 1277r / 525a | \$0.00067 | `Exact unique CSP solution (15/15)` |

### T3_algo_k_skip_path (알고리즘 코딩 (K-Skip 최단경로) / `Coding/Algo` / Hard)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | PASS | 1.00 | 4.29s | 597.5ms / 597.5ms | 0r / 596a | \$0.00023 | `All 10 hidden tests passed (perf_ans=409)` |
| `low` | PASS | 1.00 | 7.76s | 606.2ms / 2724.8ms | 399r / 966a | \$0.00051 | `All 10 hidden tests passed (perf_ans=409)` |
| `high` | PASS | 1.00 | 11.55s | 614.9ms / 5643.0ms | 865r / 1139a | \$0.00074 | `All 10 hidden tests passed (perf_ans=409)` |
| `xhigh` | PASS | 1.00 | 17.46s | 420.5ms / 11004.8ms | 1782r / 1231a | \$0.00110 | `All 10 hidden tests passed (perf_ans=409)` |

### T4_security_bug_patch (보안·예외·부동소수점 복합 결함 패치 / `Security/Audit` / Hard)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | PASS | 1.00 | 6.12s | 375.1ms / 375.1ms | 0r / 917a | \$0.00036 | `All 9 security & precision regression tests passed` |
| `low` | PASS | 1.00 | 7.07s | 364.7ms / 3116.5ms | 526r / 814a | \$0.00051 | `All 9 security & precision regression tests passed` |
| `high` | FAIL | 0.00 | 8.73s | 396.8ms / 2546.4ms | 243r / 1120a | \$0.00052 | `Test failed:   File "<TEMP>/candidate.py", line 64, in verify_and_charge /     raise ValueError('Invalid signature') / ValueError: Invalid signature` |
| `xhigh` | FAIL | 0.00 | 30.73s | 420.0ms / 19917.3ms | 3374r / 1913a | \$0.00193 | `Test failed:   File "<TEMP>/candidate.py", line 83, in verify_and_charge /     raise ValueError("Invalid signature") / ValueError: Invalid signature` |

### T5_number_theory_crt (정수론 중국인의 나머지 정리 (CRT) / `Math/Theory` / Medium)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | FAIL | 0.33 | 20.84s | 439.7ms / 439.7ms | 0r / 4220a | \$0.00153 | `count=15!=14; max_n=9894!=9432` |
| `low` | PASS | 1.00 | 9.30s | 539.0ms / 5481.6ms | 933r / 776a | \$0.00063 | `Exact CRT solution (count=14, min=423, max=9432)` |
| `high` | PASS | 1.00 | 11.62s | 373.0ms / 7789.5ms | 1538r / 793a | \$0.00085 | `Exact CRT solution (count=14, min=423, max=9432)` |
| `xhigh` | PASS | 1.00 | 12.00s | 448.2ms / 7059.4ms | 1111r / 834a | \$0.00071 | `Exact CRT solution (count=14, min=423, max=9432)` |

### T6_ko_strict_constraints (한국어 다중 제약 JSON 생성 / `Korean/Format` / Medium)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | FAIL | 0.86 | 1.65s | 452.3ms / 452.3ms | 0r / 207a | \$0.00010 | `headline_len=37` |
| `low` | PASS | 1.00 | 5.33s | 377.9ms / 4349.8ms | 635r / 185a | \$0.00032 | `All 7/7 constraints satisfied` |
| `high` | PASS | 1.00 | 7.57s | 435.0ms / 6216.6ms | 906r / 239a | \$0.00043 | `All 7/7 constraints satisfied` |
| `xhigh` | PASS | 1.00 | 10.50s | 434.2ms / 9404.1ms | 1389r / 191a | \$0.00059 | `All 7/7 constraints satisfied` |

### T7_bayes_two_defects (조건부 확률 함정 (2회 독립 불량 베이즈) / `Reasoning/Prob` / Hard)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | PASS | 1.00 | 4.01s | 584.6ms / 584.6ms | 0r / 641a | \$0.00025 | `Exact reduced fraction 49/86 (0.5698)` |
| `low` | PASS | 1.00 | 3.15s | 404.8ms / 1617.4ms | 223r / 329a | \$0.00021 | `Exact reduced fraction 49/86 (0.5698)` |
| `high` | PASS | 1.00 | 4.29s | 416.4ms / 1768.9ms | 268r / 488a | \$0.00029 | `Exact reduced fraction 49/86 (0.5698)` |
| `xhigh` | PASS | 1.00 | 4.06s | 428.1ms / 1776.4ms | 233r / 427a | \$0.00025 | `Exact reduced fraction 49/86 (0.5698)` |

### T8_sqlite_cohort_retention (SQLite 코호트 리텐션·익월 매출 쿼리 / `SQL/Data` / Hard)

| Effort | 결과 | Score | 총 시간 | TTFT (첫토큰/답변) | 토큰 (r/a) | 비용 | 검증 로그 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `off` | PASS | 1.00 | 4.21s | 407.9ms / 407.9ms | 0r / 633a | \$0.00025 | `Exact SQLite rows matched: [('2026-01', 3, 1, 15000), ('2026-02', 2, 2, 52000)]` |
| `low` | PASS | 1.00 | 8.48s | 382.0ms / 6992.9ms | 1016r / 291a | \$0.00049 | `Exact SQLite rows matched: [('2026-01', 3, 1, 15000), ('2026-02', 2, 2, 52000)]` |
| `high` | PASS | 1.00 | 5.54s | 401.6ms / 3797.4ms | 605r / 387a | \$0.00038 | `Exact SQLite rows matched: [('2026-01', 3, 1, 15000), ('2026-02', 2, 2, 52000)]` |
| `xhigh` | PASS | 1.00 | 6.96s | 400.4ms / 4581.5ms | 656r / 407a | \$0.00041 | `Exact SQLite rows matched: [('2026-01', 3, 1, 15000), ('2026-02', 2, 2, 52000)]` |

## 4. 한국어 응답 외래 문자 혼입(Language Mixing) 감사

- 전체 32개 한국어 응답 중 **7건 (21.9%)**에서 중국어(한자)·키릴·가타카나 토큰 혼입이 탐지되었습니다:
  - `T2_logic_csp` (`off`): `的问题`
  - `T2_logic_csp` (`low`): `只能是`
  - `T2_logic_csp` (`xhigh`): `这时`
  - `T3_algo_k_skip_path` (`low`): `корре, クト`
  - `T3_algo_k_skip_path` (`xhigh`): `陈旧`
  - `T4_security_bug_patch` (`xhigh`): `时代的`
  - `T8_sqlite_cohort_retention` (`off`): `跨年`
- 고객 대면 한국어 서비스에 적용할 경우, 출력 후처리 정규식 검증 또는 재시도 가드레일을 권장합니다.

## 5. 실측 핵심 인사이트 & 실무 적용 가이드

1. 싱가포르 리전 평균 디코드 속도는 175~185 tok/s이며, 32회 전체 벤치마크 API 비용은 \$0.02026(약 28.4원)이다.
2. `off` 모드는 `T3`, `T4`, `T7`, `T8`을 평균 501 ms TTFT로 통과했다. 반면 `T1`, `T2`, `T5`, `T6`에서는 실패했고, `T5`에서는 4,220토큰(20.8s)을 쓰고도 틀려 `low`/`high`보다 느리고 비쌌다.
3. `low` 모드는 8/8(100%)을 통과하고 중앙값 지연(7.48s)이 사고 모드 중 가장 짧았지만, `T2_logic_csp`에서 8,074 reasoning 토큰(51.9s)을 소모하는 백트래킹 아웃라이어가 발생했다(`high` 10.4s, `xhigh` 10.2s).
4. `T4_security_bug_patch`에서 `off`와 `low`는 `.hexdigest()` 계약을 유지해 9/9 테스트를 통과했으나, `high`와 `xhigh`는 `bytes` 정규화를 과도하게 수정하다 `hmac.new(...).digest()`를 64바이트 UTF-8 hex 서명과 비교하는 버그를 주입했다. 보안·코드 패치에는 실행 기반 단위 테스트 루프가 필수다.
5. 기본 프로덕션에는 `high`(평균 8.40s, 정답 1건당 최저 비용 \$0.00063)를 권장한다. 저지연 요약·단순 SQL에는 `off` 또는 타임아웃 캡을 건 `low`를 쓰고, `xhigh`는 실패 건 에스컬레이션 용도로 제한한다.
