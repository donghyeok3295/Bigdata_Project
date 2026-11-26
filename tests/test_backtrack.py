from zlib import crc32

import numpy as np
import pandas as pd
import pytest

from src.spatial.backtrack import Backtracker, expressway_only_mask, sample_nodes, seed_key
from src.spatial.graph import RoadGraph

ROUTING = {
    "default_speed_kmh": {"residential": 20, "motorway": 70, "other": 20},
    "road": {
        "max_snap_m": 1500,
        "access_speed_kmh": 15,
        "cong_clip": [0.3, 1.5],
        "cache": {"time_weights": 2, "trees": 4},
    },
}
CFG = {
    "backtrack": {
        "k": 30,
        "seed": 42,
        "band_km": 0.5,
        "include_center_access": True,
        "expressway_only_highways": ["motorway", "motorway_link", "trunk_link"],
    }
}
N = 5
STEP = 0.009  # 위도 약 1km (좌표는 센터 붙이기용일 뿐, 거리는 length_m을 쓴다)
CENTER = pd.DataFrame({"center_id": ["C"], "lat": [37.5], "lon": [127.0]})
ALL_A = np.array(["A"] * (N * N))


def _grid(motorway_nodes=()):
    """5x5 격자, 이웃 사이 1000m 양방향. 노드 번호 = r*5+c, 센터(노드 0)에서 거리 = (r+c) km."""
    lat = [37.5 + r * STEP for r in range(N) for _ in range(N)]
    lon = [127.0 + c * STEP for _ in range(N) for c in range(N)]
    nodes = pd.DataFrame({"lat": lat, "lon": lon, "gu": ["A"] * (N * N)})
    rows = []
    for r in range(N):
        for c in range(N):
            a = r * N + c
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr < N and c + dc < N:
                    b = (r + dr) * N + c + dc
                    hw = "motorway" if a in motorway_nodes or b in motorway_nodes else "residential"
                    rows += [(a, b, 1000.0, hw), (b, a, 1000.0, hw)]
    e = pd.DataFrame(rows, columns=["u", "v", "length_m", "highway"])
    e["road_name"] = ""
    return nodes, e.sort_values(["u", "v"]).reset_index(drop=True)


def _bt(jur_nodes, motorway_nodes=()):
    nodes, e = _grid(motorway_nodes=motorway_nodes)
    g = RoadGraph(nodes, e, ROUTING)
    sgg = np.array(["A" if i // N <= 1 else "B" for i in range(N * N)])  # 행 0~1은 구 A
    return Backtracker(g, sgg, {"C": np.array(jur_nodes, dtype="int64")}, CENTER, CFG)


def test_band_sgg_and_jurisdiction_intersection():
    bt = _bt([6])  # 노드 6 = (1,1), 거리 2km
    cands, fb, eb = bt.candidates("C", "A", 2, 0)
    assert cands.tolist() == [6] and fb == 0 and eb == 0
    cands, fb, eb = bt.candidates("C", "A", 2, 1)  # 관외 출동은 관할로 좁히지 않는다
    assert cands.tolist() == [2, 6] and fb == 0  # (0,2)=2, (1,1)=6. (2,0)=10은 구 B
    assert bt.candidates("C", "B", 2, 1)[0].tolist() == [10]


def test_jurisdiction_fallback_to_sgg():
    bt = _bt([24])  # 관할이 거리 8km 노드뿐
    cands, fb, eb = bt.candidates("C", "A", 2, 0)
    assert cands.tolist() == [2, 6] and fb == 1 and eb == 0
    res = bt.backtrack("C", "A", 2, 0, "weekday", 8)
    assert res.jur_fallback == 1 and res.n_candidates == 2 and len(res.nodes) == 30


def test_empty_band():
    bt = _bt([6])
    res = bt.backtrack("C", "A", 9, 1, "weekday", 8)
    assert res.empty_band == 1 and res.n_candidates == 0 and len(res.nodes) == 0
    res = bt.backtrack("C", "B", 0, 1, "weekday", 8)  # d=0 띠는 센터 노드뿐이고 그 노드는 구 A
    assert res.empty_band == 1


def test_d_zero_band_is_zero_to_half_km():
    bt = _bt([0])
    cands, _, eb = bt.candidates("C", "A", 0, 1)
    assert cands.tolist() == [0] and eb == 0
    assert bt.candidates("C", "A", 1, 1)[0].tolist() == [1, 5]  # [0.5, 1.5)


def test_band_is_half_open_without_access():
    nodes, e = _grid()
    bt = Backtracker(
        RoadGraph(nodes, e, ROUTING),
        ALL_A,
        {},
        CENTER,
        {"backtrack": {**CFG["backtrack"], "include_center_access": False}},
    )
    assert set(bt.candidates("C", "A", 1, 1)[0]) == {1, 5}
    assert set(bt.candidates("C", "A", 2, 1)[0]) == {2, 6, 10}


def test_expressway_only_nodes_removed():
    nodes, e = _grid(motorway_nodes=(6,))
    g = RoadGraph(nodes, e, ROUTING)
    mask = expressway_only_mask(g, ["motorway", "motorway_link", "trunk_link"])
    assert mask[6] and mask.sum() == 1  # 6번 노드의 모든 엣지가 motorway
    bt = _bt([6], motorway_nodes=(6,))
    assert bt.candidates("C", "A", 2, 1)[0].tolist() == [2]


def test_oneway_direction_respected():
    nodes, e = _grid()
    out_of_center = (e["u"] == 0) & e["v"].isin([1, 5])
    g = RoadGraph(nodes, e[~out_of_center].reset_index(drop=True), ROUTING)
    bt = Backtracker(g, ALL_A, {}, CENTER, CFG)
    assert bt.candidates("C", "A", 1, 1)[0].tolist() == []  # 센터에서 나가는 길이 없다


def test_center_access_distance_added():
    nodes, e = _grid()
    g = RoadGraph(nodes, e, ROUTING)
    centers = pd.DataFrame({"center_id": ["C"], "lat": [37.5 + 0.0045], "lon": [127.0]})
    bt = Backtracker(g, ALL_A, {}, centers, CFG)
    assert 400 < bt.center_dist_m("C")[g.center_node[0]] < 600  # 약 500m 진입 거리


def test_missing_center_and_dist():
    bt = _bt([6])
    assert bt.backtrack("없음", "A", 2, 0, "weekday", 8).no_center == 1
    assert bt.backtrack("C", "A", float("nan"), 0, "weekday", 8).no_dist == 1


def test_seed_key_format_and_reproducibility():
    assert seed_key("C", "A", 2, 0, "weekday", 8) == "C|A|2|0|weekday|8"
    cands = np.array([2, 6, 10, 14])
    a = sample_nodes(cands, "C|A|2|0|weekday|8", 30, 42)
    b = sample_nodes(cands, "C|A|2|0|weekday|8", 30, 42)
    assert a.tolist() == b.tolist() and len(a) == 30
    rng = np.random.default_rng([42, crc32(b"C|A|2|0|weekday|8")])
    assert a.tolist() == cands[rng.integers(0, 4, size=30)].tolist()
    c = sample_nodes(cands, "C|A|2|0|weekday|9", 30, 42)
    assert a.tolist() != c.tolist()  # 시가 다르면 시드가 다르다
    assert set(a) <= set(cands)  # 복원추출


def test_backtrack_same_call_same_result_across_instances():
    r1 = _bt([6]).backtrack("C", "A", 2, 1, "offday", 3)
    r2 = _bt([6]).backtrack("C", "A", 2, 1, "offday", 3)
    assert r1.nodes.tolist() == r2.nodes.tolist()
    assert r1.n_candidates == 2


@pytest.mark.parametrize("d", [1, 2, 3])
def test_candidate_cache_returns_same(d):
    bt = _bt([6])
    a = bt.candidates("C", "A", d, 0)
    b = bt.candidates("C", "A", d, 0)
    assert a[0].tolist() == b[0].tolist() and a[1:] == b[1:]


def test_with_coord_alias_copies_current_coords():
    import pandas as pd
    import pytest

    from src.spatial.backtrack import with_coord_alias

    c = pd.DataFrame({"center_id": ["새"], "center_sgg": ["가구"], "lat": [37.0], "lon": [127.0]})
    out = with_coord_alias(c, {"옛": "새"})
    assert out.set_index("center_id").loc["옛", "lat"] == 37.0 and len(out) == 2
    assert len(with_coord_alias(out, {"옛": "새"})) == 2  # 이미 있으면 덮지 않는다
    with pytest.raises(ValueError):
        with_coord_alias(c, {"옛": "없음"})
