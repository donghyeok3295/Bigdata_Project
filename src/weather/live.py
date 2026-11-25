import logging
import os
import re
import time
from collections.abc import Callable

import httpx
import numpy as np
import pandas as pd
import yaml

from src.weather import asos

log = logging.getLogger(__name__)

NO_RAIN = "강수없음"
RANGE_RE = re.compile(r"^\s*([\d.]+)\s*~\s*([\d.]+)\s*mm\s*$")
LOWER_RE = re.compile(r"^\s*([\d.]+)\s*mm\s*이상\s*$")
BELOW_RE = re.compile(r"^\s*([\d.]+)\s*mm\s*미만\s*$")
NUM_RE = re.compile(r"^\s*([\d.]+)\s*(?:mm)?\s*$")


def load_config(path: str = "configs/live.yaml") -> dict:
    """live.yaml 전체를 읽는다."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def key_from_env(name: str) -> str | None:
    """환경변수 이름으로 키를 읽는다. 값은 로그에 남기지 않는다."""
    return os.environ.get(name) or None


class TTLCache:
    """만료 시간이 있는 간단한 메모리 캐시. clock은 테스트에서 바꿀 수 있다."""

    def __init__(self, ttl_s: float, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: dict = {}

    def get(self, key):
        """만료되지 않은 값을 돌려주고 없으면 None."""
        item = self._data.get(key)
        if item is None or self.clock() - item[0] > self.ttl_s:
            return None
        return item[1]

    def put(self, key, value) -> None:
        """값을 현재 시각과 함께 저장한다."""
        self._data[key] = (self.clock(), value)


def parse_rn1(text: str | float | None, below_one_mm: float = 0.5) -> float | None:
    """초단기실황 RN1 문자열을 mm로 바꾼다. 해석할 수 없으면 None."""
    if text is None:
        return None
    s = str(text).strip()
    if s == NO_RAIN:
        return 0.0
    if BELOW_RE.match(s):
        return below_one_mm
    if m := RANGE_RE.match(s):
        return (float(m.group(1)) + float(m.group(2))) / 2
    if m := LOWER_RE.match(s):
        return float(m.group(1))
    if m := NUM_RE.match(s):
        return float(m.group(1))
    return None


def base_date_time(base_dt: pd.Timestamp) -> tuple[str, str]:
    """초단기실황 base_date(YYYYMMDD), base_time(HH00). 정시로 내린다."""
    h = pd.Timestamp(base_dt).floor("h")
    return h.strftime("%Y%m%d"), h.strftime("%H00")


def block_hours(t: pd.Timestamp, data_cfg: dict) -> list[pd.Timestamp]:
    """t에 쓸 3시간 블록을 이루는 정시 관측 시각들. asos.latest_block_end와 같은 블록 끝을 쓴다."""
    end = asos.latest_block_end(pd.Timestamp(t), data_cfg)
    n = int(data_cfg["winter_interval_h"])
    return [end - pd.Timedelta(hours=i) for i in range(n - 1, -1, -1)]


def fetch_rn1(
    base_dt: pd.Timestamp, key: str | None, client: httpx.Client, cfg: dict | None = None
) -> float | None:
    """base_dt 정시의 1시간 강수(RN1, mm). 키 없음·타임아웃·응답 이상이면 None(경고 로그)."""
    if not key:
        return None
    cfg = cfg or load_config()
    w = cfg["weather"]
    date_s, time_s = base_date_time(base_dt)
    params = {
        "serviceKey": key,
        "pageNo": 1,
        "numOfRows": 60,
        "dataType": "JSON",
        "base_date": date_s,
        "base_time": time_s,
        "nx": w["nx"],
        "ny": w["ny"],
    }
    for attempt in range(int(w["retries"]) + 1):
        try:
            resp = client.get(w["endpoint"], params=params, timeout=w["timeout_s"])
            resp.raise_for_status()
            body = resp.json()["response"]
            if body["header"]["resultCode"] != "00":
                log.warning(
                    "RN1 resultCode=%s base=%s%s", body["header"]["resultCode"], date_s, time_s
                )
                return None
            for item in body["body"]["items"]["item"]:
                if item["category"] == w["category"]:
                    return parse_rn1(item["obsrValue"], w["below_one_mm"])
            return None
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            # 예외 메시지에 요청 URL(키 포함)이 들어갈 수 있어 형식 이름만 남긴다
            log.warning(
                "RN1 조회 실패(%s) 시도 %d base=%s%s",
                type(exc).__name__,
                attempt + 1,
                date_s,
                time_s,
            )
    return None


def live_rain_3h(
    t: pd.Timestamp,
    key: str | None,
    client: httpx.Client,
    cache: TTLCache,
    cfg: dict | None = None,
) -> tuple[float, int, list[str]]:
    """학습과 같은 3시간 블록의 RN1 3개를 합산한다. 실패하면 (NaN, 1, 경고)."""
    cfg = cfg or load_config()
    if not key:
        return np.nan, 1, [f"{cfg['keys']['data_go_kr_env']} 없음: 강수 결측(rain_3h_missing=1)"]
    data_cfg = asos.load_config(cfg["weather"]["data_config"])
    hours = block_hours(t, data_cfg)
    ck = ("rain", hours[-1])
    hit = cache.get(ck)
    if hit is not None:
        return hit
    vals = [fetch_rn1(h, key, client, cfg) for h in hours]
    if any(v is None for v in vals):
        failed = [h.strftime("%m-%d %H시") for h, v in zip(hours, vals, strict=True) if v is None]
        return np.nan, 1, [f"초단기실황 RN1 조회 실패({', '.join(failed)}): 강수 결측 처리"]
    result = (float(sum(vals)), 0, [])
    cache.put(ck, result)
    return result


def default_cache(cfg: dict | None = None) -> TTLCache:
    """설정의 캐시 시간으로 강수 캐시를 만든다."""
    return TTLCache((cfg or load_config())["weather"]["cache_ttl_s"])
