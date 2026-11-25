import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import CENTERS, _context, run_dir  # noqa: F401

from src.api import routes_api
from src.api.features_service import round_half_up_km
from src.api.main import create_app
from src.spatial.graph import RoadGraph, clean_network
from src.spatial.route import ambulance_route, road_distances_to_point

CFG = {
    "default_speed_kmh": {"residential": 20.0, "primary": 40.0, "other": 20.0},
    "road": {
        "max_snap_m": 1500,
        "access_speed_kmh": 15,
        "cong_clip": [0.3, 1.5],
        "cache": {"time_weights": 4, "trees": 16},
    },
}
T = pd.Timestamp("2024-06-12 18:30")
STEP = 0.0025


def _m(a_lat, a_lon, b_lat, b_lon) -> float:
    """합성 도로 길이(m): 평면 근사."""
    dy = (b_lat - a_lat) * 110540.0
    dx = (b_lon - a_lon) * 111320.0 * np.cos(np.radians(37.55))
    return float(np.hypot(dx, dy))


def build_graph(lats, lons, edge_list, names=None, gu="가구") -> RoadGraph:
    """lats·lons로 노드를 만들고 edge_list[(a, b, highway)] 방향 엣지만 둔 합성 도로망."""
    nodes = pd.DataFrame({"lat": lats, "lon": lons, "gu": gu})
    rows = []
    for a, b, hw in edge_list:
        nm = names.get((a, b), "") if names else ""
        length = _m(lats[a], lons[a], lats[b], lons[b])
        rows.append((a, b, length, hw, nm, False))
    cols = ["u", "v", "length_m", "highway", "road_name", "oneway"]
    edges = pd.DataFrame(rows, columns=cols).sort_values(["u", "v"]).reset_index(drop=True)
    return RoadGraph(nodes, edges, CFG)


def line_graph(n=5, oneway=True) -> RoadGraph:
    """남북으로 이어진 직선 도로. oneway면 0 → 1 → ... 방향만."""
    lats = [37.5 + STEP * i for i in range(n)]
    lons = [127.0] * n
    e = [(i, i + 1, "residential") for i in range(n - 1)]
    if not oneway:
        e += [(i + 1, i, "residential") for i in range(n - 1)]
    return build_graph(lats, lons, e)


def centers_df(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["center_id", "lat", "lon"])


def test_distance_has_no_reverse_travel():
    g = line_graph(5, oneway=True)
    g.register_centers(centers_df([("A", 37.5, 127.0), ("B", 37.5 + 4 * STEP, 127.0)]))
    d = road_distances_to_point(g, 37.5 + 2 * STEP, 127.0)
    assert "B" not in d  # B는 지점보다 하류에 있어 도달 불가(역방향 통행 없음)
    assert d["A"] == pytest.approx(2 * _m(37.5, 127, 37.5 + STEP, 127) / 1000, rel=1e-6)


def test_distance_includes_access_segments():
    g = line_graph(3, oneway=False)
    g.register_centers(centers_df([("A", 37.5, 127.0 + 0.0005)]))
    d = road_distances_to_point(g, 37.5 + STEP, 127.0 - 0.0005)
    access = _m(37.5, 127.0 + 0.0005, 37.5, 127.0)
    access += _m(37.5 + STEP, 127.0, 37.5 + STEP, 127.0 - 0.0005)
    road = _m(37.5, 127.0, 37.5 + STEP, 127.0)
    assert d["A"] == pytest.approx((road + access) / 1000, rel=1e-6)


def test_route_segments_access_and_grouping():
    lats = [37.5 + STEP * i for i in range(4)]
    names = {(0, 1): "가로", (1, 2): "가로", (2, 3): "나로"}
    e = [(i, i + 1, "residential") for i in range(3)]
    e += [(i + 1, i, "residential") for i in range(3)]
    g = build_graph(lats, [127.0] * 4, e, names)
    g.register_centers(centers_df([("A", 37.5, 127.0001)]))
    r = ambulance_route(g, "A", 37.5 + 3 * STEP, 127.0002, T, lambda gu: 0.5, 2.0)
    segs = r["segments"]
    assert segs[0]["access"] and segs[-1]["access"] and not any(s["access"] for s in segs[1:-1])
    assert [s["road"] for s in segs[1:-1]] == ["가로", "나로"]  # 같은 도로명 연속 엣지는 한 구간
    assert segs[1]["speed_ratio"] == pytest.approx(0.5)
    assert segs[0]["geometry"][0] == [37.5, 127.0001]  # [lat, lon] 순서, 센터에서 시작
    assert segs[-1]["geometry"][-1] == [37.5 + 3 * STEP, 127.0002]
    assert r["detour"] is False and r["contraflow_used"] is False
    assert r["breakdown"] is None and r["bottleneck"] is None and r["general"] is None
    # 정체 지수가 낮으면(속도 절반) 같은 경로가 더 오래 걸린다
    fast = ambulance_route(
        g, "A", 37.5 + 3 * STEP, 127.0002, T + pd.Timedelta(hours=1), lambda gu: 1.0, 2.0
    )
    assert r["eta_min"] > fast["eta_min"] > 2.0
    assert r["km"] == pytest.approx(fast["km"])


def test_route_none_when_unreachable_or_far():
    g = line_graph(5, oneway=True)
    g.register_centers(centers_df([("B", 37.5 + 4 * STEP, 127.0)]))
    assert ambulance_route(g, "B", 37.5, 127.0, T, lambda gu: 1.0, 2.0) is None
    assert ambulance_route(g, "없음", 37.5, 127.0, T, lambda gu: 1.0, 2.0) is None
    g2 = line_graph(3, oneway=False)
    g2.register_centers(centers_df([("A", 37.5, 127.0)]))
    assert ambulance_route(g2, "A", 38.5, 127.0, T, lambda gu: 1.0, 2.0) is None
    with pytest.raises(ValueError):
        road_distances_to_point(g2, 38.5, 127.0)


def test_excluded_roads_are_not_used():
    # 0-1-2 사이에 service 지름길(0-2)이 있다. 제외하면 쓰이지 않는다.
    e = [(0, 1, "residential"), (1, 2, "residential"), (0, 2, "service")]
    e += [(b, a, h) for a, b, h in e]
    rows = pd.DataFrame(
        [(a, b, 100.0 if h == "service" else 400.0, h) for a, b, h in e],
        columns=["u", "v", "length", "highway"],
    )
    keep, kept = clean_network(3, rows, {"service"})
    assert "service" not in set(kept["highway"]) and len(kept) == 4 and keep.all()
    # 제외 후 고립되는 노드는 최대 강연결 성분 밖이라 빠진다
    rows2 = pd.DataFrame(
        [
            (0, 1, 100.0, "residential"),
            (1, 0, 100.0, "residential"),
            (1, 2, 50.0, "service"),
            (2, 1, 50.0, "service"),
        ],
        columns=["u", "v", "length", "highway"],
    )
    keep2, kept2 = clean_network(3, rows2, {"service"})
    assert keep2.tolist() == [True, True, False] and len(kept2) == 2


def test_time_weights_cached_and_contra_placeholder():
    g = line_graph(3, oneway=False)
    calls = []

    def cong(gu):
        calls.append(gu)
        return 1.0

    g.time_weights((T.date(), 18), cong)
    g.time_weights((T.date(), 18), cong)
    assert len(calls) == 1  # 같은 시간 bin은 캐시
    with pytest.raises(NotImplementedError):
        g.time_weights((T.date(), 19), cong, contra_penalty=1.5)


# ---------- API: 합성 격자 위에서 /compare ----------
def road_for_api() -> RoadGraph:
    """lat 37.49~37.71, lon 126.995·127.0·127.005 격자(양방향). 센터는 lon 127.0 위."""
    n = 89
    lats, lons, idx = [], [], {}
    for r in range(n):
        for c, lon in enumerate((126.995, 127.0, 127.005)):
            idx[(r, c)] = len(lats)
            lats.append(37.49 + STEP * r)
            lons.append(lon)
    e = []
    for r in range(n):
        for c in range(3):
            a = idx[(r, c)]
            if r + 1 < n:
                b = idx[(r + 1, c)]
                e += [(a, b, "primary"), (b, a, "primary")]
            if c + 1 < 3:
                b = idx[(r, c + 1)]
                e += [(a, b, "residential"), (b, a, "residential")]
    return build_graph(lats, lons, e)


@pytest.fixture
def road_ctx(tmp_path, run_dir):  # noqa: F811
    ctx = _context(tmp_path, run_dir)
    ctx.road = road_for_api()
    ctx.road.register_centers(ctx.centers)
    ctx.sys_cfg["turnout_min"] = 2.0
    return ctx


def _compare(client, **kw):
    return client.post("/compare", json={"lat": 37.5003, "lon": 127.0, "timestamp": None, **kw})


def test_compare_uses_road_distance_and_route(road_ctx):
    client = TestClient(create_app(road_ctx))
    j = _compare(client).json()
    cands = j["candidates"]
    assert len(cands) == 6  # 도로 거리 5곳 + 5곳 밖 관할 센터
    assert not any("도로망 없음" in w for w in j["warnings"])
    raw = road_distances_to_point(road_ctx.road, 37.5003, 127.0)
    for c in cands:
        assert c["dist_km"] == round_half_up_km(raw[c["center_id"]])  # D-018 정수화
        assert c["route"] is not None and c["route"]["segments"][0]["access"] is True
        assert c["route"]["segments"][-1]["access"] is True
    near5 = sorted(raw, key=raw.get)[:5]
    assert {c["center_id"] for c in cands if not c["is_jurisdiction"]} == set(near5)
    assert j["nearest_center_id"] == near5[0]
    assert client.get("/health").json()["road_graph_loaded"] is True


def test_ranking_ignores_route_info(road_ctx, monkeypatch):
    client = TestClient(create_app(road_ctx))
    with_route = _compare(client).json()["candidates"]
    monkeypatch.setattr(routes_api, "route_for", lambda *a, **k: None)
    without = _compare(client).json()["candidates"]
    assert [(c["center_id"], c["rank"], c["p_ontime"]) for c in with_route] == [
        (c["center_id"], c["rank"], c["p_ontime"]) for c in without
    ]
    ps = [c["p_ontime"] for c in with_route if c["rank"] is not None]
    assert ps == sorted(ps, reverse=True)


def test_compare_falls_back_to_straight_without_road(tmp_path, run_dir):  # noqa: F811
    client = TestClient(create_app(_context(tmp_path, run_dir)))
    j = _compare(client).json()
    assert any("도로망 없음" in w for w in j["warnings"])
    assert all(c["route"] is None for c in j["candidates"])
    assert client.get("/health").json()["road_graph_loaded"] is False
    first = j["candidates"][0]
    lat = 37.5 + 0.005 * CENTERS.index(first["center_id"])
    straight = float(routes_api.haversine_km(37.5003, 127.0, lat, 127.0))
    assert first["dist_km"] == round_half_up_km(straight * 1.3)
