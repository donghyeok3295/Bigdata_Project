import logging
from datetime import date

import pandas as pd
import yaml

log = logging.getLogger(__name__)

BASE_COLUMNS = [
    "call_id",
    "date",
    "dclr_ts",
    "year",
    "center_id",
    "sgg",
    "unit_type",
    "out_of_jur",
    "hour",
    "dow",
    "month",
    "is_holiday",
    "dist_km",
    "out_of_range",
    "resp_min",
    "y_late",
]


def load_yaml(path: str) -> dict:
    """YAML 설정 파일을 읽는다."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_holidays(path: str) -> set[date]:
    """holidays_kr.yaml의 공휴일 날짜 집합을 읽는다."""
    raw = load_yaml(path)["holidays"]
    return {pd.Timestamp(str(d)).date() for days in raw.values() for d in days}


def make_label(resp_min: pd.Series, late_min: float) -> pd.Series:
    """도착까지 걸린 분이 기준을 넘으면(> late_min) 1."""
    return (resp_min > late_min).astype("int8")


def clean_dist(dist_raw: pd.Series, max_km: float) -> pd.Series:
    """음수와 max_km 초과 거리는 NaN으로 바꾼다(행은 유지, D-009)."""
    dist = pd.to_numeric(dist_raw, errors="coerce").astype(float)
    return dist.where((dist >= 0) & (dist <= max_km))


def unit_type_of(cntr_nm: pd.Series, keywords: dict) -> pd.Series:
    """cntr_nm 키워드로 center / field_unit / rescue / other를 정한다."""
    out = pd.Series(keywords["default"], index=cntr_nm.index, dtype=object)
    names = cntr_nm.fillna("")
    for unit in ("rescue", "field_unit", "center"):
        out[names.str.contains(keywords[unit], regex=False)] = unit
    return out


def add_out_of_jur(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """신고 구와 센터 소재 구가 다르면 1. 안전센터가 아니거나 센터 매핑이 없으면 NaN."""
    out = df.copy()
    center_sgg = out["center_id"].map(ref.set_index("center_id")["center_sgg"])
    flag = (out["sgg"] != center_sgg).astype(float)
    out["out_of_jur"] = flag.where((out["unit_type"] == "center") & center_sgg.notna())
    return out


def add_time_features(df: pd.DataFrame, ts_col: str, holidays: set[date]) -> pd.DataFrame:
    """신고 시각 문자열에서 hour, dow(월=0), month, is_holiday를 만든다."""
    out = df.copy()
    ts = pd.to_datetime(out[ts_col], format="%Y-%m-%d %H:%M:%S")
    out["hour"] = ts.dt.hour.astype("int8")
    out["dow"] = ts.dt.dayofweek.astype("int8")
    out["month"] = ts.dt.month.astype("int8")
    out["is_holiday"] = ts.dt.date.isin(holidays).astype("int8")
    return out


def filter_safety_center(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """안전센터(unit_type == center)만 남기고 연도별 제외 건수표를 함께 돌려준다(D-015)."""
    counts = pd.crosstab(df["year"], df["unit_type"])
    for unit in ("center", "field_unit", "rescue", "other"):
        if unit not in counts:
            counts[unit] = 0
    excl = pd.DataFrame(
        {
            "year": counts.index.astype(int),
            "n_total": counts.sum(axis=1).to_numpy(),
            "n_center": counts["center"].to_numpy(),
            "n_field_unit": counts["field_unit"].to_numpy(),
            "n_rescue": counts["rescue"].to_numpy(),
            "n_other": counts["other"].to_numpy(),
        }
    )
    excl["n_excluded"] = excl["n_total"] - excl["n_center"]
    kept = df[df["unit_type"] == "center"].reset_index(drop=True)
    log.info(
        "safety-center filter rows in=%d out=%d excluded=%d (field_unit=%d rescue=%d other=%d)",
        len(df),
        len(kept),
        len(df) - len(kept),
        int(excl["n_field_unit"].sum()),
        int(excl["n_rescue"].sum()),
        int(excl["n_other"].sum()),
    )
    return kept, excl


def build_base_table(raw: pd.DataFrame, data_cfg: dict, feat_cfg: dict) -> pd.DataFrame:
    """서버 내보내기 표(최소 열)에서 라벨·기본 피처 표를 만든다."""
    holidays = load_holidays(data_cfg["holidays"])
    ref = pd.read_parquet(data_cfg["ref_center_sgg"])
    df = raw.copy()
    df["y_late"] = make_label(df["resp_min"], data_cfg["late_threshold_min"])
    df["dist_km"] = clean_dist(df["dist_raw"], data_cfg["dist_error_max_km"])
    df["out_of_range"] = (df["dist_km"] > data_cfg["dist_out_of_range_km"]).astype("int8")
    df["unit_type"] = unit_type_of(df["cntr_nm"], feat_cfg["unit_type_keywords"])
    df = add_out_of_jur(df, ref)
    df = add_time_features(df, "dclr_str", holidays)
    df["dclr_ts"] = df["dclr_str"]
    df["date"] = df["dclr_str"].str[:10]
    df["year"] = df["date"].str[:4].astype("int16")
    log.info(
        "base table rows in=%d out=%d dist_nan=%d out_of_jur_nan=%d",
        len(raw),
        len(df),
        int(df["dist_km"].isna().sum()),
        int(df["out_of_jur"].isna().sum()),
    )
    return df[BASE_COLUMNS]
