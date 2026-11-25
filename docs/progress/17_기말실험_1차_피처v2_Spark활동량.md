# 17. 기말 실험 1차: 피처 v2와 Spark 3층 활동량

날짜: 2026-11-24

전제: 16에서 시스템 1주차(실데이터 연결)를 마쳤다. 이번 단계는 기말 실험(B 트랙) 1차로, 모델 단계 비교에 필요한 피처 표를 만들었다. 시스템 2주차(도로망·경로·스트림)는 아직 시작하지 않았다.

## 1. 끝낸 것

### 1.1 결정 (DECISIONS·명세 반영)
- **D-014 확정, 5번**: 피처를 하나씩 더하는 단계로 비교한다(G0 → R(+강수) → G1(+도시 활동량) → G2a(+구, RQ1-a) → G2b(+센터, RQ1-b) / G3(G1+정체, RQ2) → G4). **G6(route_eta)은 제외**하고 향후 과제로 둔다.
- **D-015 확정**: 안전센터만 코호트로 쓴다. 학습 2019–22, 보정 2024 전체. 변형은 민감도 분석에서만 쓴다.
- **D-019**: `/compare` 후보는 도로 최단거리 기준 5곳 + 관할 센터로 고른다. 구현은 시스템 2주차에 한다.
- **D-020**
  - 활동량에서 출동은 신고 후 0~180분인 것만 센다.
  - 누락 구간과 창이 겹치면 활동량을 NaN으로 둔다.
  - 서비스 모델은 G4 D+로 미리 정했다.
  - LR C 탐색 범위를 1e-5~10(8개)으로 넓혔다.
  - Spark는 원래 건수만 내고, 누락 마스크는 로컬에서 적용한다.
  - 2018-12-31은 데이터 시작 경계로 NaN 처리한다.
  - 시스템도 2019~2024 전체 이벤트를 읽는다.
  - 누락 구간을 확정했다(2021-08-10 17~21시 부분 누락 포함).
- 명세 반영: 3.4(활동량 세부 규칙), 4절(R 추가, `unit_type` 제외, 검정 방법), FR-M-02·06, 5.2(후보 기준).

### 1.2 구현
| 영역 | 파일 |
| --- | --- |
| 피처 v2 | `src/models/dynamic_features.py`(신규), `features.py`(`dclr_ts`), `make_splits.py`(`--feature-set v2`), `check_features_v2.py`(신규) |
| 활동량 공용 함수 | `src/stream/activity.py`: 0~180분 필터, 누락 구간(날짜·시각 구간 둘 다), `gap_overlap`. 배치와 시스템이 같은 함수를 쓴다 |
| 서버 스크립트 | `src/stream/export_events.py`(2025 가드 강화), `src/pipeline/activity_spark.py`(신규: Spark 윈도 활동량, `--self-check`, 일별·시간별·이상 집계, pandas 없이 동작), `src/benchmark/pandas_vs_spark.py`(신규, 아직 실행 안 함) |
| 설정 | `configs/data.yaml`(activity·features_v2·activity_spark), `configs/server/*.yaml`, `configs/system.yaml`(replay.events → 전체 이벤트) |
| 테스트 | `test_activity_batch.py`, `test_dynamic_features.py`, `test_check_features_v2.py`, `test_benchmark.py` 등. **142 통과, 3 건너뜀**(Spark 테스트는 서버 자가 점검으로 대신 확인) |
| Git | `.gitignore`의 `models/`를 `/models/`로 고쳤다. 지금까지 `src/models`와 `configs/models`가 커밋에서 빠져 있었다 |

### 1.3 서버 실행 결과 (Spark, 단일 노드 `local[4]`)
- 전체 이벤트(2019~2024): 3,065,435행. 원천 3,613,740행 중 2025 행을 뺀 수다.
- 자가 점검 PASS. 합성 사례 불일치 0.
- 활동량: 코호트 2,827,060행에서 입력과 출력 행 수가 같았다. 23.1초.
- 누락: 0건인 날 30일, 0건인 시간 723개(+2021-08-10 18~20시).

### 1.4 로컬 결과
- v2 분할: train 1,275,974 / valid 421,592 / calib 528,744. v1과 행·순서·기존 열이 같다.
- **Spark 대 로컬 활동량: 전 분할 × 4층 불일치 0.** 시스템 재생 경로와도 calib에서 불일치 0.
- 피처 평균: `city_calls_60` 67.1, `sgg_calls_60` 2.86, `sgg_dspt_60` 2.86, `center_dspt_60` 0.45, `rain_3h_mm` 0.53, `cong_idx` 0.98(결측 0.8%). 활동량 NaN 비율 0.01%.
- 누락 영향: NaN 행 188개, 누락 직후 과소 계산 가능 행 502개(한계).
- 결과 파일: `results/activity_batch_check.csv`, `feature_v2_check.csv`, `feature_v2_summary.csv`, `activity_gap_impact.csv`, `ems_seoul_all_*_counts.csv`, `activity_event_anomalies.csv`.

### 1.5 문서·인계
- 새 문서 `docs/08_데이터_산출물_안내.md`: 내 PC·서버 폴더별 내용, 출처, 재생성 명령, 서버 실행 순서와 기대값. `CLAUDE.md`와 `docs/harness/규칙.md`에서 연결했다.
- 발표 캡처 목록 C01~C08(Notion 정리는 사용자가 한다).

## 2. 완료 기준 대비
| 항목 | 상태 |
| --- | --- |
| 피처 v2 + 일치 검증 | 완료 |
| Spark 3층 활동량(빅데이터 처리 근거) | 완료 |
| pandas vs Spark 벤치마크 | 스크립트만 있음, 미실행 |
| 단계 학습·비교(2차) | 미착수. `run_stages.py`, `compare_stages.py`, `configs/models/{r..g4,lr_*,stages}.yaml`은 11-23 PC가 꺼지기 전 1차 구현 에이전트가 설계안의 2차 부분까지 미리 만든 것이다(출처 확인). 검토 전에는 쓰지 않는다 |

## 3. 다음 단계에서 할 일
1. **커밋** (사용자): 이번 변경 전체. `src/models`와 `configs/models`가 처음 올라간다. 데이터와 `.env`는 제외 대상인지 확인한다.
2. **실험 2차** (design 산출물은 대화에 있고, 요지는 D-014 5번·D-020):
   - 2차 파일 검토와 수정. 방법론 검토에서 지적된 것: 시행 횟수가 섞일 수 있음, `compare_stages`에 튜닝 설정 동일성 검사가 없음, LR 활동량 NaN 처리.
   - G0~G4 × D± LightGBM과 LR을 같은 v2 분할·시드 42·같은 시행 수로 다시 학습한다. G0도 다시 학습한다. 이어서 보정(isotonic, 7일 블록 cross-fit)과 평가를 한다.
   - 날짜 블록 부트스트랩(일·주 블록, 1,000회)으로 바로 앞 단계 대비 Δ를 구해 `results/delta.csv`에 쓴다.
   - methodology-review를 받고 `docs/EXPERIMENTS.md`를 작성한다(새로 만듦).
   - freeze-v1: 사용자가 태그를 단다. 시험 1회, 이어서 시스템 모델을 G4 D+로 교체한다.
3. **벤치마크**: 서버에서 pandas vs Spark를 측정한다(`configs/server/benchmark.yaml`, speed 입력 스키마 확인 필요).
4. **시스템 2주차**: OSM 도로망, 도로 거리 후보(D-019), 긴급자동차 특례 경로, Spark 재생 스트림.
5. 일정: 12.10에 기능을 동결하고, 12.11~14에 발표자료를 만든다(실험·시스템을 마친 뒤).
