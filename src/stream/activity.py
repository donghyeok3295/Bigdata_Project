import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

LAYERS = ("city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60")
OPEN_COL = "open_dspt_at_t"
ROOT = Path(__file__).resolve().parents[2]
NS_PER_MIN = 60 * 10**9
NS_PER_DAY = 24 * 60 * NS_PER_MIN
NS_PER_HOUR = 60 * NS_PER_MIN


def _naive(ts: pd.Series) -> pd.Series:
    """시각 열을 시간대 없는 datetime으로 바꾼다. 변환 불가는 NaT."""
    t = pd.to_datetime(ts, errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    return t


def _sorted_ns(ts: pd.Series) -> np.ndarray:
    """시각 열을 정렬된 int64(ns) 배열로 바꾼다. 결측은 버린다."""
    t = _naive(ts).dropna()
    return np.sort(t.to_numpy(dtype="datetime64[ns]").astype("int64"))


def parse_gap_days(items: list | None) -> list[tuple[int, int]]:
    """누락 설정을 [시작, 끝) ns 구간 목록으로 바꾼다.

    날짜만 쓰면 하루 단위(끝 날짜 포함), 시각까지 쓴 {start, end}는 그 시각 구간(끝 제외)이다.
    """
    out = []
    for item in items or []:
        first, last = (item, item) if isinstance(item, str | date) else (item["start"], item["end"])
        if len(str(first)) > 10 or len(str(last)) > 10:
            start, end = pd.Timestamp(str(first)), pd.Timestamp(str(last))
        else:
            start = pd.Timestamp(str(first)).normalize()
            end = pd.Timestamp(str(last)).normalize() + pd.Timedelta(days=1)
        out.append((int(start.value), int(end.value)))
    return out


def load_rules(root: Path = ROOT) -> tuple[int, list[tuple[int, int]]]:
    """configs에서 출동 층 허용 지연(분)과 누락일 구간을 읽는다(D-020)."""
    feat = yaml.safe_load((root / "configs/features.yaml").read_text(encoding="utf-8"))
    data = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    gaps = parse_gap_days((data.get("activity") or {}).get("gap_days"))
    return int(feat["activity_dspt_max_lag_min"]), gaps


def load_cbk_max_hours(root: Path = ROOT) -> float:
    """configs/data.yaml의 복귀 허용 최대 시간(cbk_max_hours). 복귀 전 출동기록 수의 누락 창 길이이기도 하다."""
    data = yaml.safe_load((root / "configs/data.yaml").read_text(encoding="utf-8"))
    return float(data["cbk_max_hours"])


def gap_overlap(lo: np.ndarray, hi: np.ndarray, gaps: list[tuple[int, int]]) -> np.ndarray:
    """창 [lo, hi)가 누락일 구간 중 하나와 겹치는지(행별 bool). lo, hi는 int64 ns."""
    hit = np.zeros(len(lo), dtype=bool)
    for start, end in gaps:
        hit |= (lo < end) & (hi > start)
    return hit


def dspt_status(call_ts: pd.Series, dspt_ts: pd.Series, max_lag_min: int) -> pd.Series:
    """출동 시각의 층 포함 여부 분류: ok / missing / unparsable / no_call / before_call / over_lag."""
    call = _naive(call_ts)
    dspt = _naive(dspt_ts)
    lag = dspt - call
    limit = pd.Timedelta(minutes=max_lag_min)
    conds = [
        dspt_ts.isna(),
        dspt.isna(),
        call.isna(),
        lag < pd.Timedelta(0),
        lag > limit,
    ]
    names = ["missing", "unparsable", "no_call", "before_call", "over_lag"]
    return pd.Series(np.select(conds, names, default="ok"), index=dspt_ts.index)


def open_intervals(df: pd.DataFrame, max_hours: float) -> tuple[dict, dict]:
    """유효 기록(dspt_ts가 0~180분 규칙을 통과하고 0 < cbk-dspt <= max_hours)의 센터별 시작·종료 정렬 배열.

    df는 dspt_ts를 규칙 통과 행만 남기고 나머지는 NaT로 만든 상태여야 한다. 센터 키가 null이면 뺀다.
    """
    cbk = _naive(df["cbk_ts"])
    dspt = df["dspt_ts"]
    ok = dspt.notna() & cbk.notna() & df["center_id"].notna()
    ok &= (cbk > dspt) & (cbk - dspt <= pd.Timedelta(hours=max_hours))
    frame = pd.DataFrame({"center_id": df.loc[ok, "center_id"], "s": dspt[ok], "e": cbk[ok]})
    starts = {k: _sorted_ns(g["s"]) for k, g in frame.groupby("center_id")}
    ends = {k: _sorted_ns(g["e"]) for k, g in frame.groupby("center_id")}
    return starts, ends


class ActivityIndex:
    """재생 이벤트로 3층 직전 60분 활동량을 센다. 구간은 [t-60분, t), ev_ts < t만 센다."""

    def __init__(
        self,
        city: np.ndarray,
        sgg_calls: dict,
        sgg_dspt: dict,
        center_dspt: dict,
        gaps: list[tuple[int, int]] | None = None,
        open_start: dict | None = None,
        open_end: dict | None = None,
        open_window_hours: float = 12.0,
    ):
        self.city = city
        self.sgg_calls = sgg_calls
        self.sgg_dspt = sgg_dspt
        self.center_dspt = center_dspt
        self.gaps = gaps or []
        self.open_start = open_start
        self.open_end = open_end
        self.open_window_ns = int(open_window_hours * NS_PER_HOUR)

    @classmethod
    def from_events(
        cls,
        df: pd.DataFrame,
        dspt_max_lag_min: int | None = None,
        gap_days: list | None = None,
    ) -> "ActivityIndex":
        """events 열: call_ts(신고), dspt_ts(출동), sgg, center_id. 신고는 전체 기록(취소 포함)이어야 한다.

        출동 층은 0 <= dspt-call <= dspt_max_lag_min분인 출동만 센다(D-020). 인자를 생략하면 configs 값.
        """
        default_lag, default_gaps = load_rules()
        lag_min = default_lag if dspt_max_lag_min is None else dspt_max_lag_min
        gaps = default_gaps if gap_days is None else parse_gap_days(gap_days)
        df = df.copy()
        status = dspt_status(df["call_ts"], df["dspt_ts"], lag_min)
        counts = status.value_counts()
        log.info(
            "activity: 출동 제외 변환불가=%d 신고시각없음=%d 신고보다앞섬=%d %d분초과=%d",
            counts.get("unparsable", 0),
            counts.get("no_call", 0),
            counts.get("before_call", 0),
            lag_min,
            counts.get("over_lag", 0),
        )
        df["call_ts"] = _naive(df["call_ts"])
        df["dspt_ts"] = _naive(df["dspt_ts"]).where(status == "ok")
        city = _sorted_ns(df["call_ts"])
        sgg_calls = {k: _sorted_ns(g["call_ts"]) for k, g in df.groupby("sgg")}
        has = df[df["dspt_ts"].notna()]
        sgg_dspt = {k: _sorted_ns(g["dspt_ts"]) for k, g in has.groupby("sgg")}
        center_dspt = {k: _sorted_ns(g["dspt_ts"]) for k, g in has.groupby("center_id")}
        log.info("activity index events=%d dspt=%d gap_ranges=%d", len(df), len(has), len(gaps))
        max_hours = load_cbk_max_hours()
        open_start = open_end = None
        if "cbk_ts" in df.columns:
            open_start, open_end = open_intervals(df, max_hours)
            n_open = sum(len(v) for v in open_start.values())
            log.info("activity open intervals=%d centers=%d", n_open, len(open_start))
        else:
            log.warning("events에 cbk_ts 없음(이전 파일): %s는 NaN", OPEN_COL)
        return cls(city, sgg_calls, sgg_dspt, center_dspt, gaps, open_start, open_end, max_hours)

    @staticmethod
    def _count(arr: np.ndarray | None, lo: int, hi: int) -> int:
        """정렬 배열에서 lo <= x < hi 개수."""
        if arr is None or len(arr) == 0:
            return 0
        return int(np.searchsorted(arr, hi, side="left") - np.searchsorted(arr, lo, side="left"))

    def at(
        self, t: pd.Timestamp, sgg: str, center_id: str, window_min: int = 60
    ) -> dict[str, float]:
        """시각 t의 활동량 4개와 open_dspt_at_t. 60분 창이 누락일과 겹치면 4개 NaN, 최근 12시간 창이 겹치거나 복귀 시각이 없으면 open_dspt_at_t만 NaN."""
        ts = pd.Timestamp(t)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
        hi = int(ts.value)
        lo = int((ts - pd.Timedelta(minutes=window_min)).value)
        open_val = float("nan")
        if self.open_start is not None:
            lo_open = hi - self.open_window_ns
            if not gap_overlap(np.array([lo_open]), np.array([hi]), self.gaps)[0]:
                open_val = float(self._open_count(center_id, hi))
        if gap_overlap(np.array([lo]), np.array([hi]), self.gaps)[0]:
            return {**{k: float("nan") for k in LAYERS}, OPEN_COL: open_val}
        return {
            "city_calls_60": self._count(self.city, lo, hi),
            "sgg_calls_60": self._count(self.sgg_calls.get(sgg), lo, hi),
            "sgg_dspt_60": self._count(self.sgg_dspt.get(sgg), lo, hi),
            "center_dspt_60": self._count(self.center_dspt.get(center_id), lo, hi),
            OPEN_COL: open_val,
        }

    def _open_count(self, center_id: str, t_ns: int) -> int:
        """같은 센터에서 dspt < t < cbk인 유효 기록 수 = count(dspt < t) - count(cbk <= t)."""
        starts = (self.open_start or {}).get(center_id)
        if starts is None or len(starts) == 0:
            return 0
        ends = self.open_end[center_id]
        return int(
            np.searchsorted(starts, t_ns, side="left") - np.searchsorted(ends, t_ns, side="right")
        )
