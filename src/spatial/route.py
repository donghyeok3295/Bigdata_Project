import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.spatial.graph import RoadGraph
from src.traffic.congestion import last_complete_hour

log = logging.getLogger(__name__)


def bin_key(t: pd.Timestamp) -> tuple:
    """시간 bin 키: t 직전 완결 시간의 (날짜, 시). 시간 CSR 캐시 단위."""
    ts = pd.Timestamp(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
    return last_complete_hour(ts)


def road_distances_to_point(g: RoadGraph, lat: float, lon: float) -> dict[str, float]:
    """신고 지점에서 모든 센터까지 도로 거리(km). 역방향 그래프 dijkstra 1회, 진입 구간 포함.

    도로에서 너무 멀거나 닿지 못하는 센터는 결과에서 빠진다. 지점이 도로망 밖이면 ValueError.
    """
    node, access = g.nearest_node(lat, lon)
    if access > g.max_snap_m:
        raise ValueError(f"신고 지점이 도로망에서 {access:.0f}m 떨어져 있다")
    dist, _ = g.dist_tree(node)
    total = dist[g.center_node] + g.center_access_m + access
    return {c: float(d) / 1000.0 for c, d in zip(g.center_ids, total) if np.isfinite(d)}


def _speed_ratio(ratio: np.ndarray, length: np.ndarray) -> float:
    """길이 가중 평균 속도 비."""
    return round(float(np.average(ratio, weights=length)), 2)


def _segment_kmh(length_m: np.ndarray, seconds: np.ndarray) -> float | None:
    """구간 평균 속도(km/h) = 총 길이 / 총 시간. 시간이 0이면 None."""
    total = float(seconds.sum())
    return round(float(length_m.sum()) / total * 3.6, 1) if total > 0 else None


def slowest_segment(segs: list[dict], min_km: float) -> dict | None:
    """진입 구간을 뺀 구간 중 min_km 이상이면서 평균 속도가 가장 낮은 구간 {road, km, kmh}. 없으면 None."""
    cands = [s for s in segs if not s["access"] and s.get("kmh") is not None and s["km"] >= min_km]
    if not cands:
        return None
    s = min(cands, key=lambda x: x["kmh"])
    return {"road": s["road"], "km": s["km"], "kmh": s["kmh"]}


def _group_segments(
    g: RoadGraph, edges: np.ndarray, ratio: np.ndarray, seconds: np.ndarray | None = None
) -> list[dict]:
    """연속한 같은 도로명 엣지를 한 구간으로 묶는다(이름 없는 엣지끼리도 묶는다). seconds를 주면 구간 평균 속도 kmh도 넣는다."""
    segs: list[dict] = []
    cur: list[int] = []

    def flush() -> None:
        if not cur:
            return
        idx = np.asarray(cur)
        coords: list[list[float]] = []
        for e in cur:
            pts = g.edge_coords(int(e))
            coords.extend(pts if not coords else pts[1:])
        segs.append(
            {
                "road": str(g.road_name[cur[0]]) or "이름 없는 도로",
                "speed_ratio": _speed_ratio(ratio[idx], g.length_m[idx]),
                "km": round(float(g.length_m[idx].sum()) / 1000.0, 3),
                "kmh": None if seconds is None else _segment_kmh(g.length_m[idx], seconds[idx]),
                "access": False,
                "geometry": [[round(a, 6), round(b, 6)] for a, b in coords],
            }
        )
        cur.clear()

    for e in edges:
        if cur and g.road_name[e] != g.road_name[cur[0]]:
            flush()
        cur.append(int(e))
    flush()
    return segs


def ambulance_route(
    g: RoadGraph,
    center_id: str,
    lat: float,
    lon: float,
    t: pd.Timestamp,
    cong_fn: Callable[[str], float],
    turnout_min: float,
    slowest_min_km: float = 0.1,
) -> dict | None:
    """센터 → 신고 지점의 시간 최단경로(설명용, 순위·확률과 무관). 실패하면 None.

    eta_min = 출동 준비(turnout_min) + 도로 주행 + 진입 구간. 특례·우회·요인 분해는 아직 없다.
    """
    if center_id not in g.center_ids:
        return None
    ci = g.center_ids.index(center_id)
    node, access = g.nearest_node(lat, lon)
    if access > g.max_snap_m:
        return None
    key = bin_key(t)
    seconds, ratio = g.time_weights(key, cong_fn)
    dist, nxt = g.time_tree(node, key, cong_fn)
    start = int(g.center_node[ci])
    if not np.isfinite(dist[start]):
        return None
    path = [start]
    while path[-1] != node:
        path.append(int(nxt[path[-1]]))
    edges = g.edge_index(np.asarray(path[:-1], dtype="int64"), np.asarray(path[1:], dtype="int64"))
    acc_speed = g.access_speed_kmh / 3.6
    acc_c, acc_p = float(g.center_access_m[ci]), access
    segs = [
        {
            "road": "진입 구간",
            "speed_ratio": None,
            "km": round(acc_c / 1000.0, 3),
            "access": True,
            "geometry": [
                [float(g.center_lat[ci]), float(g.center_lon[ci])],
                [round(float(g.lat[start]), 6), round(float(g.lon[start]), 6)],
            ],
        }
    ]
    segs += _group_segments(g, edges, ratio, seconds)
    segs.append(
        {
            "road": "진입 구간",
            "speed_ratio": None,
            "km": round(acc_p / 1000.0, 3),
            "access": True,
            "geometry": [
                [round(float(g.lat[node]), 6), round(float(g.lon[node]), 6)],
                [float(lat), float(lon)],
            ],
        }
    )
    drive_s = float(seconds[edges].sum()) if len(edges) else 0.0
    eta = turnout_min + (drive_s + (acc_c + acc_p) / acc_speed) / 60.0
    km = (float(g.length_m[edges].sum()) + acc_c + acc_p) / 1000.0
    return {
        "eta_min": round(eta, 2),
        "turnout_min": turnout_min,
        "km": round(km, 2),
        "detour": False,
        "contraflow_used": False,
        "breakdown": None,
        "bottleneck": None,
        "general": None,
        "slowest": slowest_segment(segs, slowest_min_km),
        "segments": segs,
    }
