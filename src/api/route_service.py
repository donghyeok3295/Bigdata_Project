"""경로 피처 서비스 어댑터(D-010, D-026 3번). 학습과 같은 RouteEta.features_one을 앱 시작 시 한 번 로드해 쓴다.

계산 로직은 src/spatial/route_eta.py가 소유하고 여기는 속도 원천 선택(재생 ①②③ / 실시간 ② 이하)과 락만 맡는다.
"""

import logging
import threading
import time
from collections.abc import Callable

import pandas as pd

from src.spatial.route_eta import (
    MISS_BAND,
    MISS_CENTER,
    MISS_DIST,
    LiveSpeedSource,
    ReplaySpeedSource,
    RouteEta,
    SpeedSource,
)
from src.traffic.congestion import last_complete_hour

log = logging.getLogger(__name__)

MISS_TEXT = {
    MISS_DIST: "거리 없음",
    MISS_CENTER: "센터 좌표·도로망 없음",
    MISS_BAND: "거리 띠 안에 신고 구 도로 지점 없음",
}


class RouteService:
    """RouteEta + 모드별 속도 원천. features_one은 락으로 감싸 스레드풀 요청이 캐시를 동시에 건드리지 않게 한다."""

    def __init__(self, route: RouteEta, mode: str, replay_src: SpeedSource | None):
        self.route = route
        self.mode = mode
        self.replay_src = replay_src
        self._lock = threading.Lock()

    @classmethod
    def load(cls, mode: str, holidays: set) -> "RouteService":
        """RouteEta와(재생 모드면) ReplaySpeedSource를 읽는다. 실패는 호출자가 errors로 처리한다."""
        t0 = time.time()
        route = RouteEta.load()
        src = ReplaySpeedSource(route.cfg, holidays) if mode == "replay" else None
        log.info("route service loaded mode=%s in %.1fs", mode, time.time() - t0)
        return cls(route, mode, src)

    @property
    def link_applied(self) -> bool:
        """링크 속도(①)를 쓰는 모드인지. 실시간은 False(D6)."""
        return self.mode == "replay"

    @property
    def gu_names(self) -> list[str]:
        """정체 지수를 받을 구 목록."""
        return list(self.route.ctx.gu_names)

    def source_for(self, cong_fn: Callable[[str], float] | None) -> SpeedSource:
        """요청용 속도 원천. 재생은 과거 링크 속도, 실시간은 구별 정체 지수만 넣은 LiveSpeedSource."""
        if self.mode == "replay":
            assert self.replay_src is not None
            return self.replay_src
        cong = {g: float(cong_fn(g)) for g in self.gu_names} if cong_fn else {}
        return LiveSpeedSource(cong)

    def features_one(
        self, center_id, sgg, d, out_of_jur, t: pd.Timestamp, src: SpeedSource
    ) -> dict:
        """RouteEta.features_one(학습과 같은 함수). 시각은 서울 현지 시각(시간대 없음)으로 넘긴다."""
        ts = pd.Timestamp(t)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
        with self._lock:
            return self.route.features_one(center_id, sgg, d, out_of_jur, ts, src)

    def warm_up(self, t: pd.Timestamp) -> None:
        """재생 모드의 링크 속도·정체 지수 큐브를 미리 읽어 첫 요청 지연을 줄인다. 실패해도 시작은 계속한다."""
        if self.replay_src is None:
            return
        try:
            d, h = last_complete_hour(pd.Timestamp(t).tz_localize(None))
            self.replay_src.bind(self.route.ctx)
            self.replay_src.link_speed([d], h)
            self.replay_src.cong_gu([d], h)
        except (ValueError, KeyError, OSError) as e:
            log.warning("route warm-up 실패: %s", e)


def describe_miss(reason: int | None) -> str | None:
    """경로 피처 결측 사유 문구."""
    return MISS_TEXT.get(reason) if reason else None
