import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.dynamic_features import NEW_COLUMNS, activity_for_rows, open_dspt_for_rows
from src.models.features import load_yaml
from src.models.splits import variant_name
from src.stream.activity import (
    LAYERS,
    OPEN_COL,
    ActivityIndex,
    dspt_status,
    gap_overlap,
    load_cbk_max_hours,
    load_rules,
)

log = logging.getLogger(__name__)

SPLITS = ("train", "valid", "calib")
SYSTEM_START = "2024-01-01 01:00:00"
TS_FORMAT = "%Y-%m-%d %H:%M:%S"
NS_PER_MIN = 60 * 10**9


def check_v1_v2(v1_dir: Path, v2_dir: Path) -> pd.DataFrame:
    """v1·v2 분할의 행 수, call_id 순서, 공통 기본 열 값이 같은지 분할별로 표로 만든다."""
    rows = []
    for name in SPLITS:
        a = pd.read_parquet(v1_dir / f"{name}.parquet")
        b = pd.read_parquet(v2_dir / f"{name}.parquet")
        common = [c for c in a.columns if c in b.columns]
        rows.append(
            {
                "split": name,
                "n_v1": len(a),
                "n_v2": len(b),
                "call_id_same_order": bool(a["call_id"].equals(b["call_id"])),
                "n_common_cols": len(common),
                "base_cols_equal": bool(len(a) == len(b) and a[common].equals(b[common])),
                "v1_only_cols": ";".join(c for c in a.columns if c not in b.columns),
                "v2_only_cols": ";".join(c for c in b.columns if c not in a.columns),
            }
        )
    return pd.DataFrame(rows)


def feature_summary(v2_dir: Path) -> pd.DataFrame:
    """연도별 v2 추가 피처의 평균·p50·p95·결측률(집계만)."""
    frames = [pd.read_parquet(v2_dir / f"{n}.parquet") for n in SPLITS]
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for year, g in df.groupby("year"):
        for col in NEW_COLUMNS:
            x = g[col].astype("float64")
            rows.append(
                {
                    "year": int(year),
                    "feature": col,
                    "n": len(x),
                    "mean": x.mean(),
                    "p50": x.quantile(0.5),
                    "p95": x.quantile(0.95),
                    "null_rate": float(x.isna().mean()),
                }
            )
    return pd.DataFrame(rows)


def compare_layers(
    local: pd.DataFrame,
    other: pd.DataFrame,
    label: str,
    n_other: int | None = None,
    layers: tuple[str, ...] = LAYERS,
) -> list[dict]:
    """call_id로 맞춘 두 활동량 표를 층별로 비교한다(NaN은 같은 위치끼리 같다고 본다)."""
    joined = local[["call_id", *layers]].merge(
        other[["call_id", *layers]], on="call_id", suffixes=("_l", "_o"), validate="one_to_one"
    )
    out = []
    for layer in layers:
        a, b = joined[f"{layer}_l"].astype(float), joined[f"{layer}_o"].astype(float)
        same = (a == b) | (a.isna() & b.isna())
        diff = (a - b).abs()
        out.append(
            {
                "comparison": label,
                "layer": layer,
                "n_other": len(other) if n_other is None else n_other,
                "n_local": len(local),
                "n_joined": len(joined),
                "n_mismatch": int((~same).sum()),
                "max_abs_diff": float(diff.max()) if diff.notna().any() else 0.0,
            }
        )
    return out


def _window_ns(dclr_ts: pd.Series, window_min: int) -> tuple[np.ndarray, np.ndarray]:
    """신고 시각 열의 활동량 창 [lo, hi)를 int64 ns 배열 쌍으로 돌려준다."""
    hi = pd.to_datetime(dclr_ts, format=TS_FORMAT).to_numpy(dtype="datetime64[ns]").astype("int64")
    return hi - window_min * NS_PER_MIN, hi


def mask_gaps(frame: pd.DataFrame, gaps: list[tuple[int, int]], window_min: int) -> pd.DataFrame:
    """원래 건수 표(dclr_ts 포함)에 로컬과 같은 누락일 마스크(gap_overlap)를 씌워 층 4개를 NaN으로 만든다."""
    lo, hi = _window_ns(frame["dclr_ts"], window_min)
    out = frame.copy()
    out.loc[gap_overlap(lo, hi, gaps), list(LAYERS)] = np.nan
    if OPEN_COL in out.columns:  # 복귀 전 출동기록 수는 최근 cbk_max_hours 창 기준
        lo_open, hi_open = _window_ns(frame["dclr_ts"], int(load_cbk_max_hours() * 60))
        out.loc[gap_overlap(lo_open, hi_open, gaps), OPEN_COL] = np.nan
    return out


def spark_vs_local(
    splits: dict[str, pd.DataFrame], spark_dir: Path, gaps: list[tuple[int, int]], window_min: int
) -> list[dict]:
    """서버 Spark 원래 건수에 로컬과 같은 누락일 마스크를 씌운 뒤 분할별로 층별 비교한다."""
    import pyarrow.dataset as pa_ds

    layers = (*LAYERS, OPEN_COL) if OPEN_COL in pa_ds.dataset(spark_dir).schema.names else LAYERS
    if len(layers) == len(LAYERS):
        log.warning("Spark 결과에 %s 없음: 복귀 전 출동기록 수 비교를 건너뛴다", OPEN_COL)
    spark = pd.read_parquet(spark_dir, columns=["call_id", *layers])
    spark["call_id"] = spark["call_id"].astype(str)
    out = []
    for name, local in splits.items():
        local = local.assign(call_id=local["call_id"].astype(str))
        raw = spark.merge(local[["call_id", "dclr_ts"]], on="call_id", how="inner")
        masked = mask_gaps(raw, gaps, window_min)
        use = tuple(c for c in layers if c in local.columns)
        out += compare_layers(local, masked, f"spark_vs_local:{name}", layers=use)
    return out


def system_vs_local(local: pd.DataFrame, replay_path: str, window_min: int) -> list:
    """보정 구간 전체(2024-01-01 01:00 이후) 행의 재생 이벤트 기준 값(시스템 정의)과 로컬 배치 값을 비교한다(T-14)."""
    index = ActivityIndex.from_events(pd.read_parquet(replay_path))
    ts = pd.to_datetime(local["dclr_ts"], format=TS_FORMAT)
    sub = local[(ts >= pd.Timestamp(SYSTEM_START)).to_numpy()].reset_index(drop=True)
    sys_vals = activity_for_rows(
        index,
        pd.to_datetime(sub["dclr_ts"], format=TS_FORMAT),
        sub["sgg"],
        sub["center_id"],
        window_min,
    )
    other = pd.concat([sub[["call_id"]], sys_vals], axis=1)
    layers = LAYERS
    if OPEN_COL in sub.columns:
        other[OPEN_COL] = open_dspt_for_rows(
            index, pd.to_datetime(sub["dclr_ts"], format=TS_FORMAT), sub["center_id"]
        ).to_numpy()
        layers = (*LAYERS, OPEN_COL)
    return compare_layers(sub, other, f"system_vs_local t>={SYSTEM_START}", layers=layers)


def gap_impact(
    splits: dict[str, pd.DataFrame], gaps: list[tuple[int, int]], lag_min: int, window_min: int
) -> pd.DataFrame:
    """누락일(데이터 시작 포함) 직후의 행 수를 분할·누락일별로 센다(D-020 8번, 집계만).

    n_nan_rows는 창이 누락일과 겹쳐 NaN이 된 행, n_within_lag는 누락일 끝 뒤 lag분 안의 행,
    n_within_lag_plus_window는 끝 뒤 lag+창분 안의 행(누락 신고의 출동이 창에 들어올 수 있는 최대 범위),
    n_at_risk_not_nan은 그중 NaN이 아닌데 출동 층이 과소일 수 있는 행이다.
    """
    lag, window = lag_min * NS_PER_MIN, window_min * NS_PER_MIN
    rows = []
    for name, df in splits.items():
        lo, hi = _window_ns(df["dclr_ts"], window_min)
        for start, end in gaps:
            nan = gap_overlap(lo, hi, [(start, end)])
            near = (hi >= end) & (hi < end + lag + window)
            rows.append(
                {
                    "split": name,
                    "gap_start": pd.Timestamp(start).strftime("%Y-%m-%d"),
                    "gap_end_exclusive": pd.Timestamp(end).strftime("%Y-%m-%d"),
                    "n_nan_rows": int(nan.sum()),
                    "n_within_lag": int(((hi >= end) & (hi < end + lag)).sum()),
                    "n_within_lag_plus_window": int(near.sum()),
                    "n_at_risk_not_nan": int((near & ~nan).sum()),
                }
            )
    return pd.DataFrame(rows)


def event_anomalies(events: pd.DataFrame, max_lag_min: int) -> pd.DataFrame:
    """신고 연도별로 출동 시각 분류(ok / 결측 / 변환불가 / 앞섬 / 초과) 건수를 센다."""
    status = dspt_status(events["call_ts"], events["dspt_ts"], max_lag_min)
    year = pd.to_datetime(events["call_ts"], errors="coerce").dt.year
    table = pd.crosstab(year, status)
    for name in ("ok", "missing", "unparsable", "no_call", "before_call", "over_lag"):
        if name not in table:
            table[name] = 0
    out = table.reset_index().rename(columns={"call_ts": "year"})
    out.insert(1, "n_events", table.sum(axis=1).to_numpy())
    return out[
        ["year", "n_events", "ok", "missing", "unparsable", "no_call", "before_call", "over_lag"]
    ]


def run(
    data_cfg: dict, feat_cfg: dict, events_path: str | None = None, replay_path: str | None = None
) -> None:
    """검증 표를 results/ 아래에 집계로만 쓴다. 입력이 없는 단계는 건너뛰고 경고를 남긴다."""
    results = Path(data_cfg["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    v2 = data_cfg["features_v2"]
    name = variant_name(data_cfg["split_years"], (1, 12))
    v1_dir, v2_dir = Path(data_cfg["splits_dir"]) / name, Path(v2["splits_dir"]) / name
    lag_min, _ = load_rules()
    window = int(feat_cfg["activity_window_min"])
    replay = replay_path or load_yaml("configs/system.yaml")["replay"]["events"]

    if (v2_dir / "calib.parquet").exists():
        check = check_v1_v2(v1_dir, v2_dir)
        check.to_csv(results / "feature_v2_check.csv", index=False)
        feature_summary(v2_dir).to_csv(results / "feature_v2_summary.csv", index=False)
        log.info("v1 vs v2\n%s", check.to_string(index=False))
        import pyarrow.parquet as pq

        has_open = OPEN_COL in pq.ParquetFile(v2_dir / "calib.parquet").schema_arrow.names
        base_cols = ["call_id", "dclr_ts", *LAYERS, *([OPEN_COL] if has_open else [])]
        splits = {
            n: pd.read_parquet(
                v2_dir / f"{n}.parquet",
                columns=[*base_cols, "sgg", "center_id"] if n == "calib" else base_cols,
            )
            for n in SPLITS
        }
        _, gaps = load_rules()
        impact = gap_impact(splits, gaps, lag_min, window)
        impact.to_csv(results / "activity_gap_impact.csv", index=False)
        log.info("gap impact\n%s", impact.to_string(index=False))
        rows = []
        if Path(v2["spark_activity"]).exists():
            rows += spark_vs_local(splits, Path(v2["spark_activity"]), gaps, window)
        else:
            log.warning("Spark 활동량 결과 없음(%s): 비교를 건너뛴다", v2["spark_activity"])
        if Path(replay).exists():
            rows += system_vs_local(splits["calib"], replay, window)
        else:
            log.warning("재생 이벤트 없음(%s): 시스템 대비 비교를 건너뛴다", replay)
        if rows:
            table = pd.DataFrame(rows)
            table.to_csv(results / "activity_batch_check.csv", index=False)
            log.info("activity check\n%s", table.to_string(index=False))
    else:
        log.warning("v2 분할 없음(%s): 분할 비교를 건너뛴다", v2_dir)

    ev_path = events_path or v2["events"]
    if Path(ev_path).exists():
        ev = pd.read_parquet(ev_path, columns=["call_ts", "dspt_ts"])
        anomalies = event_anomalies(ev, lag_min)
        anomalies.to_csv(results / "activity_event_anomalies_local.csv", index=False)
        log.info("event anomalies (%s)\n%s", ev_path, anomalies.to_string(index=False))
    else:
        log.warning("이벤트 없음(%s): 이상 출동 집계를 건너뛴다", ev_path)


def main() -> None:
    """CLI: v2 분할 검증과 활동량 이상값 집계."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-path", help="이상 출동 집계용 이벤트(기본: features_v2.events)")
    parser.add_argument("--replay-path", help="시스템 재생 이벤트(기본: configs/system.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(
        load_yaml("configs/data.yaml"),
        load_yaml("configs/features.yaml"),
        args.events_path,
        args.replay_path,
    )


if __name__ == "__main__":
    main()
