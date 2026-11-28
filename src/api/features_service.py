import logging
from datetime import date

import numpy as np
import pandas as pd

from src.models.features import add_out_of_jur, add_time_features, clean_dist

log = logging.getLogger(__name__)

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
ACTIVITY_COLS = ["city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60"]
OPEN_COLS = ["open_dspt_at_t", "gu_open_ctr"]
CONDITION_COLS = ["cong_idx", "cong_missing", "rain_3h_mm", "rain_3h_missing"]
ROUTE_COLS = ["route_eta_min", "route_eta_spread", "route_missing"]
BASE_COLS = [
    "center_id", "sgg", "unit_type", "out_of_jur", "hour", "dow", "month", "is_holiday",
    "dist_km", "out_of_range",
]  # fmt: skip
SERVICE_COLUMNS = BASE_COLS + ACTIVITY_COLS + OPEN_COLS + CONDITION_COLS + ROUTE_COLS


def round_half_up_km(x: float | None) -> float | None:
    """거리(km)를 floor(x + 0.5)로 정수화한다. NaN·None은 그대로 둔다(학습 dist_km은 정수 km)."""
    if x is None or pd.isna(x) or x < 0:
        return x
    return float(np.floor(x + 0.5))


def assert_features_available(required: list[str]) -> None:
    """모델 입력 피처가 서비스 피처 표에 모두 있는지 확인한다. 없으면 ValueError(시작 실패)."""
    missing = [c for c in required if c not in SERVICE_COLUMNS]
    if missing:
        raise ValueError(f"서비스가 만들지 못하는 모델 입력 피처: {missing}")


def fill_route_columns(df: pd.DataFrame, ts: pd.Timestamp, route, route_src) -> pd.DataFrame:
    """후보 행마다 RouteEta.features_one(학습과 같은 함수)으로 경로 피처 3열을 채운다. 다른 열은 건드리지 않는다.

    route_src는 서비스 원천(재생 ReplaySpeedSource, 실시간 LiveSpeedSource)이다. 진단(miss_reason, link_applied)은 out.attrs['route_diag']에 행 순서대로 둔다.
    """
    out = df.copy()
    vals = [
        route.features_one(r.center_id, r.sgg, r.dist_km, r.out_of_jur, ts, route_src)
        for r in out.itertuples()
    ]
    for col in ROUTE_COLS:
        out[col] = [v[col] for v in vals]
    out["route_missing"] = out["route_missing"].astype("int8")
    out.attrs["route_diag"] = [
        {"miss_reason": v.get("miss_reason"), "link_applied": v.get("link_applied")} for v in vals
    ]
    return out


def build_rows(
    items: list[dict],
    ts: pd.Timestamp,
    holidays: set[date],
    ref: pd.DataFrame,
    data_cfg: dict,
    route=None,
    route_src=None,
) -> pd.DataFrame:
    """후보별 모델 입력 행. 배치와 같은 add_time_features·add_out_of_jur·clean_dist를 쓴다.

    items 항목: center_id, sgg, dist_km(정수 km 또는 None)와 선택 값(활동량 4개, open_dspt_at_t, gu_open_ctr, cong_idx,
    cong_missing, rain_3h_mm, rain_3h_missing). 없는 값은 null이며, 활동량·정체·강수·route 열은 슈퍼셋으로 만든다.
    route(features_one을 가진 RouteEta 또는 RouteService)를 주면 route 열을 학습과 같은 함수로 채운다(기본은 null, G6 이전 모델은 쓰지 않는다).
    """
    df = pd.DataFrame(
        {
            "center_id": [i["center_id"] for i in items],
            "sgg": [i["sgg"] for i in items],
            "dist_raw": [i.get("dist_km") for i in items],
        }
    )
    df["unit_type"] = "center"
    df["dclr_str"] = ts.strftime(TS_FORMAT)
    df["dist_km"] = clean_dist(df["dist_raw"], data_cfg["dist_error_max_km"])
    df["out_of_range"] = (df["dist_km"] > data_cfg["dist_out_of_range_km"]).astype("int8")
    df = add_out_of_jur(df, ref)
    df = add_time_features(df, "dclr_str", holidays)
    for col in ACTIVITY_COLS + OPEN_COLS + CONDITION_COLS:
        df[col] = pd.to_numeric(pd.Series([i.get(col) for i in items]), errors="coerce")
    for col in ROUTE_COLS:
        df[col] = np.nan
    df = df[SERVICE_COLUMNS]
    if route is not None:
        df = fill_route_columns(df, ts, route, route_src)
    return df
