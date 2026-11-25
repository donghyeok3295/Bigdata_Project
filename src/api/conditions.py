import logging
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.traffic.congestion import cong_idx_at, hist_key, last_complete_hour, norm_key
from src.traffic.live import LiveTraffic
from src.weather.asos import latest_block_end
from src.weather.live import TTLCache, key_from_env, live_rain_3h

log = logging.getLogger(__name__)


def drop_after_year(df: pd.DataFrame, col: str, max_year: int, name: str) -> pd.DataFrame:
    """max_year 이후 행을 제외하고 제외 건수를 로그로 남긴다(규칙 3: 2025 자료 미사용)."""
    year = pd.to_datetime(df[col]).dt.year
    keep = df[year <= max_year]
    log.info("guard %s: rows in=%d out=%d excluded(>%d)=%d", name, len(df), len(keep), max_year,
             len(df) - len(keep))  # fmt: skip
    return keep


def read_parquet_upto(
    path: str | Path, col: str, max_year: int, name: str, columns: list[str] | None = None
) -> pd.DataFrame:
    """max_year 이후 행을 읽지 않고(parquet filters) 읽는다. 제외 건수는 로그로 남긴다(규칙 3)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    limit = pd.Timestamp(year=max_year + 1, month=1, day=1)
    kind = pf.schema_arrow.field(col).type
    if pa.types.is_date(kind):
        bound = limit.date()
    elif pa.types.is_string(kind) or pa.types.is_large_string(kind):
        bound = limit.strftime("%Y-%m-%d %H:%M:%S")
    else:
        bound = limit.tz_localize(kind.tz) if getattr(kind, "tz", None) else limit
    df = pd.read_parquet(path, columns=columns, filters=[(col, "<", bound)])
    log.info("guard %s: rows in=%d out=%d excluded(>%d)=%d", name, total, len(df), max_year,
             total - len(df))  # fmt: skip
    return df


def load_speed_hist(paths: dict, legacy_path: str, max_year: int) -> pd.DataFrame:
    """구 × 날짜 × 시간 속도. 새 speed_hist가 없으면 노트북 산출물(legacy)로 대체한다."""
    path = Path(paths["speed_hist"])
    if path.exists():
        return read_parquet_upto(path, "date", max_year, "speed_hist")
    log.warning("speed_hist 없음: 노트북 산출물 %s 사용", legacy_path)
    old = pd.read_parquet(legacy_path)
    old.columns = ["ymd", "dow", "sgg", "hour", "speed_kmh"]
    old["date"] = pd.to_datetime(old["ymd"].astype(str), format="%Y%m%d").dt.date
    return drop_after_year(
        old[["sgg", "date", "hour", "speed_kmh"]], "date", max_year, "speed_hist"
    )


def load_weather(path: str, max_year: int) -> pd.DataFrame:
    """ASOS 시간표. max_year 이후는 제외한다."""
    return read_parquet_upto(path, "ts", max_year, "weather")


class ConditionStore:
    """시각 t·구에서 쓸 정체 지수와 직전 완결 3시간 블록 강수를 돌려준다(과거 재생)."""

    def __init__(
        self,
        speed_hist: pd.DataFrame,
        speed_norm: pd.DataFrame,
        weather: pd.DataFrame,
        holidays: set[date],
        weather_cfg: dict,
        fill: float = 1.0,
    ):
        self.hist = hist_key(speed_hist)
        self.norm = norm_key(speed_norm)
        self.holidays = holidays
        self.weather_cfg = weather_cfg
        self.fill = fill
        blocks = weather[weather["rain_3h_missing"].notna()]
        self.blocks = dict(zip(blocks["ts"], zip(blocks["rain_3h_mm"], blocks["rain_3h_missing"])))

    @staticmethod
    def _naive(t: pd.Timestamp) -> pd.Timestamp:
        """서울 현지 시각으로 시간대를 떼어 낸다."""
        ts = pd.Timestamp(t)
        return ts.tz_convert("Asia/Seoul").tz_localize(None) if ts.tzinfo is not None else ts

    def cong(self, t: pd.Timestamp, sgg: str) -> tuple[float, int, list[str]]:
        """구 정체 지수 (cong_idx, cong_missing, 경고). 경로선 구별 계산에도 쓴다."""
        cong, cmiss = cong_idx_at(
            self._naive(t), sgg, self.hist, self.norm, self.holidays, self.fill
        )
        return float(cong), int(cmiss), []

    def at(self, t: pd.Timestamp, sgg: str) -> dict:
        """정체·강수·표시용 값 dict. 강수 결측이면 rain_3h_mm=0(표시용), rain_3h_missing=1."""
        ts = self._naive(t)
        warnings: list[str] = []
        cong, cmiss = cong_idx_at(ts, sgg, self.hist, self.norm, self.holidays, self.fill)
        _, h = last_complete_hour(ts)
        if cmiss:
            warnings.append("교통 자료 없음: cong_idx=1(평소값)로 계산")
        end = latest_block_end(ts, self.weather_cfg)
        rec = self.blocks.get(end)
        rain_missing = rec is None or int(rec[1]) == 1 or pd.isna(rec[0])
        rain = 0.0 if rain_missing else float(rec[0])
        if rain_missing:
            warnings.append("강수 자료 없음: 화면은 0mm로 표시하고 모델 입력은 결측으로 계산")
        return {
            "cong_idx": float(cong),
            "cong_missing": int(cmiss),
            "rain_3h_mm": rain,
            "rain_3h_missing": int(rain_missing),
            "speed_hour": f"{h - 1}시–{h}시",
            "source": "fallback" if cmiss or rain_missing else "replay",
            "warnings": warnings,
        }


class LiveConditionStore:
    """현재 시각의 교통(LiveTraffic)·강수(초단기실황)를 ConditionStore.at과 같은 형태로 돌려준다(D-022)."""

    def __init__(
        self,
        traffic: LiveTraffic,
        client: httpx.Client,
        cfg: dict,
        rain_cache: TTLCache | None = None,
        memo_ttl_s: float = 30.0,
    ):
        self.traffic = traffic
        self.client = client
        self.cfg = cfg
        self.rain_cache = rain_cache or TTLCache(cfg["weather"]["cache_ttl_s"])
        self.memo = TTLCache(memo_ttl_s)

    def _rain(self, t: pd.Timestamp) -> tuple[float, int, list[str]]:
        """강수 (mm 또는 NaN, 결측 여부, 경고). 실패도 짧게 기억해 요청마다 재호출하지 않는다."""
        mk = ("rain", t.floor("min"))
        hit = self.memo.get(mk)
        if hit is None:
            key = key_from_env(self.cfg["keys"]["data_go_kr_env"])
            hit = live_rain_3h(t, key, self.client, self.rain_cache, self.cfg)
            self.memo.put(mk, hit)
        return hit

    def cong(self, t: pd.Timestamp, sgg: str) -> tuple[float, int, list[str]]:
        """구 정체 지수 (cong_idx, cong_missing, 경고). 경로선 구별 계산에도 쓴다."""
        mk = ("cong", sgg, t.floor("min"))
        hit = self.memo.get(mk)
        if hit is None:
            hit = self.traffic.cong_idx(ConditionStore._naive(t), sgg)
            self.memo.put(mk, hit)
        return hit

    def at(self, t: pd.Timestamp, sgg: str) -> dict:
        """정체·강수·표시용 값 dict. 강수 결측이면 rain_3h_mm=0(표시용), rain_3h_missing=1."""
        ts = ConditionStore._naive(t)
        cong, cmiss, cw = self.cong(t, sgg)
        rain, rmiss, rw = self._rain(ts)
        rain_missing = bool(rmiss) or bool(np.isnan(rain))
        warnings = list(dict.fromkeys(cw + rw))
        _, h = last_complete_hour(ts)
        return {
            "cong_idx": float(cong),
            "cong_missing": int(cmiss),
            "rain_3h_mm": 0.0 if rain_missing else float(rain),
            "rain_3h_missing": int(rain_missing),
            "speed_hour": f"{h - 1}시–{h}시",
            "source": "fallback" if cmiss or rain_missing else "live",
            "warnings": warnings,
        }
