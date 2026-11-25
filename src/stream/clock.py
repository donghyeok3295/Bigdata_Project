import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class ReplayClock:
    """재생 시각. clock.json이 있고 허용 범위 안이면 그 시각, 아니면 기본 시각(Asia/Seoul)."""

    def __init__(self, sys_cfg: dict):
        replay = sys_cfg["replay"]
        self.tz = replay["timezone"]
        self.clock_file = Path(replay["clock_file"])
        self.start = self.localize(replay["window"][0])
        self.end = self.localize(replay["window"][1]) + pd.Timedelta(days=1)
        self.max_year = sys_cfg["guard"]["max_year"]
        self.default_ts = self.check(replay["default_ts"])

    def localize(self, value: str | pd.Timestamp) -> pd.Timestamp:
        """문자열·Timestamp를 Asia/Seoul 시각으로 바꾼다(시간대가 없으면 서울로 간주)."""
        ts = pd.Timestamp(value)
        return ts.tz_localize(self.tz) if ts.tzinfo is None else ts.tz_convert(self.tz)

    def now(self) -> pd.Timestamp:
        """현재 재생 시각. clock.json의 {"ts": ...}가 있고 허용 범위 안이면 우선한다."""
        if self.clock_file.exists():
            try:
                raw = json.loads(self.clock_file.read_text("utf-8"))["ts"]
                return self.check(raw)
            except (ValueError, KeyError, OSError):
                log.warning("clock.json을 읽지 못했거나 허용 범위 밖이라 기본 재생 시각을 쓴다")
        return self.default_ts

    def check(self, t: str | pd.Timestamp) -> pd.Timestamp:
        """2025년 이후거나 재생 범위 밖이면 ValueError. 통과하면 서울 시각을 돌려준다."""
        ts = self.localize(t)
        if ts.year > self.max_year:
            raise ValueError(f"{self.max_year}년까지만 재생할 수 있다: {ts}")
        if not self.start <= ts < self.end:
            raise ValueError(f"재생 범위({self.start.date()}~{self.end.date()}) 밖 시각: {ts}")
        return ts
