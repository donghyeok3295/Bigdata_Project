# 서울 119 구급 출동 8분 내 도착 확률 예측

서울 119 구급 출동 기록 361만 건(2019~2025)을 Spark로 정제하고, "이 안전센터가 지금 출동하면 신고 후 8분 안에 도착할 확률"을 보정된 확률로 예측해 주변 센터별로 비교해 보여 주는 연구용 시스템입니다.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/PySpark-3.5-E25A1C?style=flat-square&logo=apachespark&logoColor=white)
![Hadoop](https://img.shields.io/badge/Hadoop-HDFS-66CCFF?style=flat-square&logo=apachehadoop&logoColor=black)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Leaflet](https://img.shields.io/badge/Leaflet-199900?style=flat-square&logo=leaflet&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

![시연: 신고 한 건이 확률로 바뀌는 과정](docs/images/demo.gif)

> 연구용 참고 정보입니다. 실제 출동 결정에 쓰지 않으며, 도착이나 생존을 보장하지 않습니다.

## 핵심 결과

- **배치·스트림·서비스 피처 일치**: Spark 윈도 함수로 계산한 활동량 2,827,060행이 로컬 계산과 불일치 0건. Structured Streaming 7일 재생도 신고 10,873건에서 배치와 불일치 0건, 지연 p95 1.17초.
- **2025 시험 구간, 사전 계획 평가(동결 후 1회, 517,895건)**: 연 1회 보정 기준 Brier 0.2132. 기준률만 쓰는 예측(0.2497)보다 14.6% 낮음. 다만 평균 예측 47.6% 대 실제 51.8%로 4.2%p 어긋남.
- **사후 분석(시험 결과를 본 뒤 추가)**: 보정 주기를 2022~2024 자료로만 비교해 "매달 직전 3개월 재보정"을 고르고, 사전 등록 후 2025에 한 번 적용. Brier 0.2116, 평균 예측 51.2%로 차이 0.6%p. 근거: [results/test_recal_monthly/metrics.csv](results/test_recal_monthly/metrics.csv)의 `g5g` 행.
- **데이터 품질 문제 5건 이상을 발견해 규칙으로 처리**: 2024-01 중복 기록, 2024-02 조직 코드 변경, 기상 QC 코드 안내 오류 등.
- 이 내용을 정리한 소논문으로 한국정보기술학회 학술대회 동상 수상.

## 아키텍처

```mermaid
flowchart LR
    subgraph 원천
        A1[구급 출동 CSV<br/>7년 · 71컬럼 · 8.6GB]
        A2[TOPIS 도로 링크 속도]
        A3[기상청 ASOS 강수]
    end
    subgraph 배치["배치 (HDFS + Spark)"]
        B1[정제 · Parquet 연도 분할<br/>3,613,740 → 3,345,090건]
        B2[윈도 함수 활동량<br/>직전 60분 도시·구·센터]
        B3[정체 지수 · 강수 결합]
    end
    subgraph 모델
        C1[연도순 분할<br/>학습 19–22 / 검증 23 / 보정 24 / 시험 25]
        C2[LightGBM 무가중 학습]
        C3[isotonic 보정]
    end
    subgraph 서비스
        D1[FastAPI /compare]
        D2[Leaflet 웹<br/>센터별 확률 비교]
    end
    S1[Structured Streaming<br/>재생 스트림] -.배치와 전 행 대조.-> B2
    A1 --> B1 --> B2 --> C1
    A2 --> B3 --> C1
    A3 --> B3
    C1 --> C2 --> C3 --> D1 --> D2
    F[공용 피처 함수<br/>src/stream · src/traffic · src/weather] --- B2
    F --- D1
```

## 문제 정의

공개 통계는 지역별 **평균** 도착 시간만 알려 줍니다. 개별 신고가 기준 시간을 넘길 위험은 알 수 없습니다.
서울 2024년 구급 출동 55만 건 중 47.9%가 8분을 넘겼고, 센터에 따라 29~74%로 차이가 큽니다.
신고 시점에 알 수 있는 정보(센터, 구, 시간, 거리, 주변 출동 상황, 교통, 강수)만으로 건별 확률을 내고, 그 확률이 실제 비율과 맞는지(보정)를 주 평가 기준으로 삼았습니다.

## 기술 스택과 선택 이유

| 구분 | 기술 | 선택 이유 |
| --- | --- | --- |
| 저장 | HDFS, Parquet(연도 분할) | 8.6GB CSV를 컬럼 단위로 읽고, 시험 연도(2025) 파티션을 코드에서 차단하기 위해 |
| 배치 | PySpark 3.5 | 정제와 `[t−60분, t)` 범위 윈도 집계를 같은 코드로 서버에서 재계산·대조하기 위해 |
| 스트림 | Spark Structured Streaming (`foreachBatch`) | 배치와 같은 활동량 정의를 스트림에서 재현해 일치를 검증하기 위해 |
| 모델 | LightGBM, 로지스틱 회귀 | 범주·비선형 처리. LR은 같은 조건의 비교 기준 |
| 보정 | scikit-learn isotonic | 클래스 가중치 없이 학습하고 분리된 구간으로 확률을 맞추기 위해 |
| 공간 | OSMnx, NetworkX | 신고 지점 기준 도로 거리로 후보 센터를 고르기 위해 |
| 서비스 | FastAPI, Pydantic v2, Leaflet | 학습과 같은 피처 함수를 그대로 호출하는 가벼운 API |
| 품질 | pytest(합성 샘플), ruff | 원본 반출이 금지돼 합성 데이터로 계산 규칙을 검증 |

## 데이터와 모델

| 데이터 | 규모 | 용도 |
| --- | --- | --- |
| 소방청 구급 현황(서울) | 2019~2025, 3,613,740건 | 정답, 기본 피처, 활동량 |
| 서울시 TOPIS 링크 속도 | 월별 84개 파일, 약 3.1GB | 구 단위 정체 지수 |
| 기상청 ASOS(서울 108) | 61,368시간 | 3시간 누적 강수 |
| OpenStreetMap 도로망 | 노드 66,293 · 엣지 180,697 | 도로 거리, 경로선 |

| 항목 | 내용 |
| --- | --- |
| 정답 | 신고~현장 도착 8분 초과 여부 |
| 누출 방지 | 모든 피처는 신고 시각 이전 정보만. 활동량은 자기 자신 제외 |
| 평가 | Brier·log loss, 날짜 블록 부트스트랩 1,000회로 단계 간 차이의 95% 구간 |
| 시험 보호 | 설정·모델 해시를 `freeze-v1` 태그로 동결한 뒤 2025년을 1회 평가. 그 뒤의 추가 평가(월별 재보정 등)는 사후 분석으로 구분해 결정 기록에 남김 |
| 가장 큰 신호 | 신고 구의 "출동 중 기록 수" 추가 시 ΔBrier −19.7×10⁻⁴ (95% 구간 −21.8, −17.7) |

원본 데이터는 이용약관상 재배포가 금지돼 저장소에 없습니다. 집계 결과만 [results/](results/)에 있습니다.

## 내가 한 일

기획부터 구현까지 직접 진행했습니다.

| 영역 | 한 일 | 코드 |
| --- | --- | --- |
| 배치 정제 | 7년치 CSV 정제 규칙, HDFS 적재, 연도별 제외 건수 검증 | [src/pipeline/ems.py](src/pipeline/ems.py), [src/pipeline/audit.py](src/pipeline/audit.py) |
| 윈도 피처 | Spark 범위 윈도로 3층 활동량·복귀 전 출동 수 계산, 로컬과 전 행 대조 | [src/pipeline/activity_spark.py](src/pipeline/activity_spark.py), [src/stream/activity.py](src/stream/activity.py) |
| 스트리밍 | 재생 스트림과 배치 결과 대조, 지연 측정 | [src/stream/replay_stream.py](src/stream/replay_stream.py) |
| 교통·기상 | 링크 속도 병합, 정체 지수, 강수 결합(과거·실시간 공용 함수) | [src/traffic/congestion.py](src/traffic/congestion.py), [src/weather/asos.py](src/weather/asos.py) |
| 학습·평가 | 분할, 학습, 보정, 단계 비교, 동결과 시험 보호 장치 | [src/models/run_stages.py](src/models/run_stages.py), [src/models/calibrate.py](src/models/calibrate.py), [src/models/final_guard.py](src/models/final_guard.py) |
| API·웹 | 센터 비교 API, 도로망 경로, 화면 | [src/api/main.py](src/api/main.py), [src/api/features_service.py](src/api/features_service.py), [src/spatial/route.py](src/spatial/route.py) |
| 벤치마크 | pandas 대 Spark 같은 입력·같은 머신 비교 | [src/benchmark/pandas_vs_spark.py](src/benchmark/pandas_vs_spark.py) |

## 문제 해결 사례

**1. 한 달치 데이터가 부풀어 있었다**
- 문제: 2024년 비교에서 활동량 변수를 넣으면 오히려 점수가 나빠졌다.
- 원인: 월별 건수를 세어 보니 2024-01만 72,450건(앞뒤 달 41,000~52,000건). 1월 행의 61.6%가 식별자만 다른 중복 묶음이었다.
- 시도: 월별 중복 리포트를 만들고([src/models/dup_report.py](src/models/dup_report.py)), 보정·비교 구간을 2~12월로 고정했다.
- 결과: 2~12월 기준으로 단계 비교 방향이 2025 시험에서도 같게 나왔다.

**2. 조직 코드가 바뀌어 "처음 보는 센터"가 생겼다**
- 문제: 보정 구간의 17.3%가 학습에 없던 센터였다.
- 원인: 2024-02에 현장대응단 18곳이 신설 안전센터 코드로 바뀌었다(해당 기록 1월 21,251건 → 2월 54건).
- 시도: 정답을 보지 않는 기준(구 분포 겹침, 평균 거리, 월별 연속성)으로 옛 코드와 새 코드를 대조해 17곳을 연결했다.
- 결과: 2025 시험에서 학습에 없던 센터 비율 0.60%.

**3. 배치, 스트림, 서비스의 피처가 서로 달라질 위험**
- 문제: 같은 "직전 60분 출동 수"를 Spark 배치, 스트림, API 세 곳에서 계산한다.
- 원인: 경계 포함 여부, 자기 자신 제외, 원본 누락 구간 처리가 구현마다 달라지기 쉽다.
- 시도: 계산을 공용 함수 하나로 모으고, Spark 결과를 전 행 대조하는 점검을 단계에 넣었다.
- 결과: 학습·검증·보정 전 행 × 피처 5개 불일치 0건([results/activity_batch_check.csv](results/activity_batch_check.csv)), 스트림 10,873건 불일치 0건([results/stream/](results/stream/)).

## 실행 방법

```bash
git clone https://github.com/donghyeok3295/Bigdata_Project.git
cd Bigdata_Project
pip install -e ".[dev]"
ruff check .
pytest -q          # 합성 샘플 테스트, 원본 데이터 없이 실행됨
```

학습과 웹 실행에는 원본 데이터가 필요합니다. 데이터를 받는 곳과 재현 명령은 [docs/08_데이터_산출물_안내.md](docs/08_데이터_산출물_안내.md)에 있습니다.

```bash
pip install -e ".[app,geo]"
python -m src.models.run_stages --dist plus      # 단계별 학습·보정·비교
python -m src.api.main --mode replay             # http://localhost:8000/
```

API 키는 `.env`에만 둡니다(`KAKAO_REST_API_KEY` 등).

## 한계와 개선 방향

- **Spark가 더 느렸다**: 283만 행 활동량 계산에서 같은 머신 기준 pandas 12.8초, Spark `local[4]` 25.8초. 단일 서버에서만 돌렸고 분산 확장 효과는 확인하지 못했다.
- **재보정 결과는 사후 분석이다**: 3개월 재보정은 동결 평가에서 보정 오차를 본 뒤에 시작한 비교다. 주기 선택에 2025 자료는 쓰지 않았지만, 처음부터 계획한 평가는 아니다. 웹 시스템은 연 1회 보정(0.2132)을 그대로 쓴다.
- **개선 폭이 작다**: 변수 추가보다 보정의 효과가 더 컸다. 위치가 구 단위까지만 있어 AUC는 0.72 수준이다.
- **후보 센터 확률은 직접 검증할 수 없다**: 실제로 출동한 센터의 결과만 기록에 남는다.
- **배포 미구현**: Docker, CI, 실시간 수집기 상시 가동은 범위에서 뺐다.
- **거리 값**: 대원이 사후에 기재했을 수 있어 거리 포함·제외 두 설정을 모두 보고했다.

## 상세 문서

- [PROJECT_GUIDE.md](PROJECT_GUIDE.md): 정제 규칙, 피처 정의, 전체 결과표
- [docs/02_요구사항_명세서.md](docs/02_요구사항_명세서.md): 스키마와 계산 규칙
- [docs/04_개발_아키텍처.md](docs/04_개발_아키텍처.md): 흐름과 폴더 구조
- [docs/DECISIONS.md](docs/DECISIONS.md): 설계 결정 기록
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): 실험 기록
