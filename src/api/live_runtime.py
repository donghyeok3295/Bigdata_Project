import logging
import os
import threading

import httpx
import pandas as pd

from src.api.conditions import LiveConditionStore
from src.api.live_links import LiveLinkTraffic, load_link_norm, load_links_table
from src.weather.live import load_config

log = logging.getLogger(__name__)

MODES = ("replay", "live")


def resolve_mode(sys_cfg: dict) -> str:
    """실행 모드. 환경변수 EMS_MODE가 있으면 system.yaml의 mode보다 우선한다."""
    mode = (os.environ.get("EMS_MODE") or sys_cfg.get("mode") or "replay").strip().lower()
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나여야 한다: {mode}")
    return mode


class LiveCollector:
    """LiveLinkTraffic.refresh()를 주기적으로 부르는 백그라운드 스레드. 키가 없으면 시작하지 않는다."""

    def __init__(self, traffic: LiveLinkTraffic, interval_s: float):
        self.traffic = traffic
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        """스레드가 돌고 있는지."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """스레드를 시작한다. 키가 없으면 경고 1회 후 False."""
        if not self.traffic.key:
            env = self.traffic.cfg["keys"]["seoul_openapi_env"]
            log.warning("%s 없음: 실시간 속도 수집 스레드를 시작하지 않는다(평소값 사용)", env)
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="live-collector", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        """멈출 때까지 interval마다 강제 수집(실패는 로그만)."""
        while not self._stop.is_set():
            for w in self.traffic.refresh(force=True):
                log.warning("실시간 수집: %s", w)
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        """스레드를 멈추고 합류한다."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
            self._thread = None


def build_live(
    sys_cfg: dict, holidays: set, client: httpx.Client | None = None
) -> tuple[LiveConditionStore, LiveCollector]:
    """live.yaml과 학습 평소 속도로 실시간 조건 저장소와 수집기를 만든다."""
    cfg = load_config()
    c = cfg["traffic"]
    try:
        links = load_links_table(c["links_path"])
        link_norm = load_link_norm(c["link_norm_path"], set(links["link_id"]))
    except (OSError, ValueError, KeyError) as exc:
        log.warning("대표 링크 표를 읽지 못함(%s): 실시간 교통은 평소값", type(exc).__name__)
        links = pd.DataFrame({"link_id": [], "sgg": []})
        link_norm = {}
    client = client or httpx.Client()
    traffic = LiveLinkTraffic(links, link_norm, holidays, client, cfg, auto_refresh=False)
    store = LiveConditionStore(traffic, client, cfg)
    return store, LiveCollector(traffic, float(c["collect_interval_s"]))
