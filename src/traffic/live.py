import logging
from datetime import date, datetime
from pathlib import Path

import httpx
import pandas as pd

from src.traffic.congestion import cong_idx_at, gu_hour_speed, hist_key, last_complete_hour
from src.weather.live import TTLCache, key_from_env, load_config

log = logging.getLogger(__name__)

SAMPLE_COLUMNS = ["link_id", "speed_kmh", "obs_ts"]


class LiveFetchError(RuntimeError):
    """실시간 속도 조회 실패(키·URL은 메시지에 넣지 않는다)."""


def link_to_gu_table(path: str) -> pd.DataFrame:
    """학습 속도 parquet의 (링크아이디, 권역구분) 고유 쌍. 학습과 같은 도로 목록·구 매핑."""
    raw = pd.read_parquet(path, columns=["링크아이디", "권역구분"]).drop_duplicates()
    out = raw.rename(columns={"링크아이디": "link_id", "권역구분": "sgg"})
    out["link_id"] = out["link_id"].astype(str)
    return out.drop_duplicates("link_id").reset_index(drop=True)


def _get_json(client: httpx.Client, url: str, cfg: dict) -> dict:
    """GET 후 JSON. 타임아웃·재시도, 실패는 LiveFetchError(원인 형식 이름만)."""
    last = "unknown"
    for _ in range(int(cfg["retries"]) + 1):
        try:
            resp = client.get(url, timeout=cfg["timeout_s"])
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            last = type(exc).__name__
    raise LiveFetchError(f"서울 실시간 소통 조회 실패({last})")


def fetch_link_speeds(
    key: str | None, client: httpx.Client, cfg: dict | None = None, now: datetime | None = None
) -> pd.DataFrame:
    """서울시 실시간 도로 소통 정보를 페이지 단위로 모아 [link_id, speed_kmh, obs_ts]로 돌려준다."""
    cfg = cfg or load_config()
    c = cfg["traffic"]
    if not key:
        raise LiveFetchError(f"{cfg['keys']['seoul_openapi_env']} 없음")
    f = c["fields"]
    fetched_at = pd.Timestamp(now or datetime.now())
    rows: list[dict] = []
    size = int(c["page_size"])
    for page in range(int(c["max_pages"])):
        start, end = page * size + 1, (page + 1) * size
        url = f"{c['base_url']}/{key}/{c['response_type']}/{c['service']}/{start}/{end}/"
        body = _get_json(client, url, c).get(c["service"])
        if body is None:
            raise LiveFetchError("응답에 서비스 블록 없음")
        code = body.get("RESULT", {}).get("CODE")
        if code is not None and code not in c["ok_codes"]:
            raise LiveFetchError(f"응답 코드 {code}")
        page_rows = body.get("row", [])
        rows.extend(page_rows)
        total = int(body.get("list_total_count", 0))
        if len(page_rows) < size or end >= total:
            break
    if not rows:
        raise LiveFetchError("응답 행 없음")
    df = pd.DataFrame(rows)
    obs = pd.to_datetime(df[f["obs_ts"]]) if f.get("obs_ts") else fetched_at
    out = pd.DataFrame(
        {
            "link_id": df[f["link_id"]].astype(str),
            "speed_kmh": pd.to_numeric(df[f["speed"]], errors="coerce").astype("float32"),
            "obs_ts": obs,
        }
    )
    return out[SAMPLE_COLUMNS]


class SampleBuffer:
    """최근 N시간 관측 버퍼. path가 있으면 parquet로 보관해 재시작 후에도 이어 쓴다."""

    def __init__(self, hours: float, path: str | None = None):
        self.hours = hours
        self.path = path
        self.samples = pd.DataFrame({c: [] for c in SAMPLE_COLUMNS})
        if path and Path(path).exists():
            try:
                self.samples = pd.read_parquet(path)
            except (OSError, ValueError):
                log.warning("버퍼 파일을 읽지 못해 비운 채로 시작")

    def add(self, new: pd.DataFrame) -> None:
        """관측을 더하고 오래된 것을 버린다."""
        frames = [df for df in (self.samples, new) if not df.empty]
        both = pd.concat(frames, ignore_index=True)
        both = both.drop_duplicates(["link_id", "obs_ts"])
        cutoff = both["obs_ts"].max() - pd.Timedelta(hours=self.hours)
        self.samples = both[both["obs_ts"] >= cutoff].reset_index(drop=True)
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.samples.to_parquet(self.path, index=False)


def bin_range(t: datetime | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """t 직전 완결 시간 bin [시작, 끝). last_complete_hour와 같은 정의(hour=h는 [h-1시, h시))."""
    d, h = last_complete_hour(t)
    start = pd.Timestamp(d) + pd.Timedelta(hours=h - 1)
    return start, start + pd.Timedelta(hours=1)


def _link_long(samples: pd.DataFrame, link_gu: pd.DataFrame, d: date, h: int) -> pd.DataFrame:
    """링크별 평균 속도를 구 매핑과 붙여 gu_hour_speed 입력(긴 표)으로 만든다."""
    per_link = samples.groupby("link_id", as_index=False)["speed_kmh"].mean()
    long = per_link.merge(link_gu, on="link_id", how="inner")
    long["date"] = d
    long["hour"] = h
    return long


def live_gu_speed(
    samples: pd.DataFrame, link_gu: pd.DataFrame, t: datetime | pd.Timestamp
) -> pd.DataFrame:
    """직전 완결 시간 구간의 관측만 링크별 평균 후 gu_hour_speed로 구 평균(과거와 같은 집계)."""
    start, end = bin_range(t)
    d, h = last_complete_hour(t)
    inside = samples[(samples["obs_ts"] >= start) & (samples["obs_ts"] < end)]
    return gu_hour_speed(_link_long(inside, link_gu, d, h))


def latest_gu_speed(
    samples: pd.DataFrame, link_gu: pd.DataFrame, t: datetime | pd.Timestamp
) -> pd.DataFrame:
    """대체용: 링크별 가장 최근 관측을 t의 직전 완결 시간 bin으로 간주해 구 평균을 만든다."""
    d, h = last_complete_hour(t)
    latest = samples.sort_values("obs_ts").groupby("link_id", as_index=False).tail(1)
    return gu_hour_speed(_link_long(latest, link_gu, d, h))


def live_cong_idx(
    t: datetime | pd.Timestamp,
    sgg: str,
    gu_speed: pd.DataFrame,
    speed_norm: dict,
    holidays: set[date],
) -> tuple[float, int]:
    """구 평균 속도 표와 평소 속도 사전(norm_key)으로 cong_idx_at과 같은 계산. 자료 없음은 (1.0, 1)."""
    return cong_idx_at(t, sgg, hist_key(gu_speed), speed_norm, holidays, fill=1.0)


class LiveTraffic:
    """수집, 버퍼, 구 평균, cong_idx 흐름. 실패하면 (1.0, 1, 경고)."""

    def __init__(
        self,
        link_gu: pd.DataFrame,
        speed_norm: dict,
        holidays: set[date],
        client: httpx.Client,
        cfg: dict | None = None,
        key: str | None = None,
        buffer: SampleBuffer | None = None,
        auto_refresh: bool = True,
    ):
        self.cfg = cfg or load_config()
        c = self.cfg["traffic"]
        self.link_gu, self.speed_norm, self.holidays = link_gu, speed_norm, holidays
        self.client = client
        self.key = key if key is not None else key_from_env(self.cfg["keys"]["seoul_openapi_env"])
        self.buffer = buffer or SampleBuffer(c["buffer_hours"], c["buffer_path"])
        self.cache = TTLCache(c["cache_ttl_s"])
        self.auto_refresh = auto_refresh

    def refresh(self, force: bool = False) -> list[str]:
        """캐시가 만료됐으면(force면 무시) 새로 수집해 버퍼에 더한다. 실패 경고 목록을 돌려준다."""
        if not force and self.cache.get("fetched") is not None:
            return []
        try:
            self.buffer.add(fetch_link_speeds(self.key, self.client, self.cfg))
        except LiveFetchError as exc:
            return [f"{exc}: cong_idx=1, cong_missing=1(평소값)"]
        self.cache.put("fetched", True)
        return []

    def cong_idx(self, t: datetime | pd.Timestamp, sgg: str) -> tuple[float, int, list[str]]:
        """t·구의 (cong_idx, cong_missing, 경고). 키 없음·수집 실패·자료 없음은 (1.0, 1)."""
        if not self.key:
            env = self.cfg["keys"]["seoul_openapi_env"]
            return 1.0, 1, [f"{env} 없음: cong_idx=1, cong_missing=1"]
        warnings = self.refresh() if self.auto_refresh else []
        samples = self.buffer.samples
        if samples.empty:
            return 1.0, 1, warnings or ["실시간 속도 버퍼 비어 있음: cong_idx=1, cong_missing=1"]
        gu = live_gu_speed(samples, self.link_gu, t)
        if not (gu["sgg"] == sgg).any():
            gu = latest_gu_speed(samples, self.link_gu, t)
            warnings.append("직전 완결 시간 평균 아님: 최신 관측으로 대체(수집 버퍼 부족)")
        idx, missing = live_cong_idx(t, sgg, gu, self.speed_norm, self.holidays)
        if missing:
            warnings.append(f"{sgg} 속도·평소 속도 자료 없음: cong_idx=1, cong_missing=1")
        return idx, missing, warnings
