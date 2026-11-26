import numpy as np
import pandas as pd
import shapely

from src.spatial.linkmatch import (
    angle_diff_deg,
    match_links,
    pick_version,
    summarize,
    vertices_to_lines,
)


def _ls(*pts):
    return shapely.linestrings(np.asarray(pts, dtype="float64"))


def _match(link, edges, **kw):
    args = {"buffer_m": 20, "max_angle_deg": 30, "min_overlap": 0.6}
    args.update(kw)
    return match_links(np.array([7]), np.array([link]), np.array(edges, dtype=object), **args)


def test_parallel_same_direction_matches():
    link = _ls((0, 0), (100, 0))
    out = _match(link, [_ls((0, 5), (100, 5))])
    assert out["edge_idx"].tolist() == [0]
    assert out["link_id"].tolist() == [7]
    assert out["overlap"].iloc[0] > 0.99
    assert out["angle_deg"].iloc[0] < 1


def test_reverse_direction_rejected():
    link = _ls((0, 0), (100, 0))
    assert _match(link, [_ls((100, 5), (0, 5))]).empty


def test_far_edge_rejected():
    link = _ls((0, 0), (100, 0))
    assert _match(link, [_ls((0, 50), (100, 50))]).empty


def test_overlap_threshold():
    edge = _ls((0, 0), (100, 0))
    assert len(_match(_ls((0, 0), (45, 0)), [edge])) == 1  # 버퍼 안 0.65
    assert _match(_ls((0, 0), (35, 0)), [edge]).empty  # 버퍼 안 0.55


def test_angle_threshold():
    link = _ls((0, 0), (200, 0))
    ok = _ls((50, 0), (50 + 20 * np.cos(np.radians(25)), 20 * np.sin(np.radians(25))))
    bad = _ls((50, 0), (50 + 20 * np.cos(np.radians(35)), 20 * np.sin(np.radians(35))))
    out = _match(link, [ok, bad])
    assert out["edge_idx"].tolist() == [0]
    assert abs(out["angle_deg"].iloc[0] - 25) < 0.5


def test_angle_diff_deg():
    a = np.array([[1.0, 0.0], [1.0, 0.0]])
    b = np.array([[0.0, 1.0], [-1.0, 0.0]])
    assert np.allclose(angle_diff_deg(a, b), [90, 180])


def test_vertices_to_lines_and_version_preference():
    v = pd.DataFrame(
        {
            "LINK_ID": [1, 1, 1, 2, 2, 3],
            "VER_SEQ": [2, 1, 3, 1, 2, 1],
            "GRS80TM_X": [10.0, 0.0, 20.0, 0.0, 0.0, 5.0],
            "GRS80TM_Y": [0.0, 0.0, 0.0, 0.0, 30.0, 5.0],
            "version": [2022] * 6,
        }
    )
    d = vertices_to_lines(v)
    assert d["link_id"].tolist() == [1, 2]  # 점 1개짜리 링크 3은 뺀다
    assert shapely.length(d["geometry"].to_numpy()).tolist() == [20.0, 30.0]
    both = pd.DataFrame(
        {
            "LINK_ID": [1, 1, 2],
            "VER_SEQ": [1, 1, 1],
            "version": [2022, 2025, 2025],
        }
    )
    kept = pick_version(both, 2022)
    assert sorted(zip(kept["LINK_ID"], kept["version"])) == [(1, 2022), (2, 2025)]


def test_summarize_rates():
    links = pd.DataFrame({"link_id": [1, 2], "dist_m": [100.0, 300.0], "gu": ["가구", "나구"]})
    pairs = pd.DataFrame({"link_id": [1], "edge_idx": [0], "overlap": [1.0], "angle_deg": [0.0]})
    s = summarize(links, pairs, np.array([100.0]), {1})
    ov = s[s["section"] == "overall"].set_index("key")["value"]
    assert float(ov["link_rate"]) == 0.5
    assert abs(float(ov["dist_rate"]) - 0.25) < 1e-9
    un = s[s["section"] == "unmatched"]
    assert un["key"].tolist() == [2] and un["value"].tolist() == ["no_geometry"]
