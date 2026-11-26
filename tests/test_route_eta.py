"""경로 시간 피처(route_eta) 합성 도로망 테스트. 실제 데이터를 쓰지 않는다."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.spatial import route_eta as re_
from src.spatial.backtrack import Backtracker
from src.spatial.graph import RoadGraph
from src.spatial.route_eta import (
    LinkContext,
    RouteEta,
    SpeedSource,
    bin_coefficients,
    build_context,
    edge_gu_index,
    eta_seconds,
    load_edge_links,
    route_key,
    route_keys,
    summarize,
)
from src.traffic.congestion import cong_idx_at, hist_key, norm_key
from src.traffic.links import (
    link_speed_at,
    link_speed_year,
    read_link_norm_manifest,
    write_link_norm_manifest,
)

ROUTING = {
    "default_speed_kmh": {"residential": 20, "motorway": 70, "other": 20},
    "road": {
        "max_snap_m": 1500,
        "access_speed_kmh": 15,
        "cong_clip": [0.3, 1.5],
        "cache": {"time_weights": 2, "trees": 4},
    },
}
BT_CFG = {
    "backtrack": {
        "k": 30,
        "seed": 42,
        "band_km": 0.5,
        "include_center_access": True,
        "expressway_only_highways": ["motorway", "motorway_link", "trunk_link"],
    }
}
ROUTE_CFG = {
    "route": {
        "speed_clip_kmh": [3, 110],
        "tree_cache": 8,
        "eta_chunk_rows": 3,
        "unit_dtype": "float64",
        "grade_speed_kmh": {},
    }
}
N = 5
STEP = 0.009
CENTER = pd.DataFrame({"center_id": ["C"], "lat": [37.5 + 0.0001], "lon": [127.0]})
GUS = ["A", "B"]
HOL = {date(2024, 3, 1)}
D1 = date(2024, 3, 4)  # 월요일
D2 = date(2024, 3, 5)


def _grid():
    """5x5 격자, 이웃 사이 1000m 양방향, 노드 = r*5+c, 센터는 노드 0 근처."""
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
                    rows += [(a, b, 1000.0, "residential"), (b, a, 1000.0, "residential")]
    e = pd.DataFrame(rows, columns=["u", "v", "length_m", "highway"])
    e["road_name"] = ""
    return nodes, e.sort_values(["u", "v"]).reset_index(drop=True)


def _edge(g: RoadGraph, a: int, b: int) -> int:
    return int(g.edge_index(np.array([a]), np.array([b]))[0])


def make_re(norm_override: dict | None = None):
    """링크 100=행 0 가로 엣지(빠름), 200=열 0 세로 엣지(느림), 300=(1,1)~(1,2) 엣지(평소 속도 없음)."""
    nodes, e = _grid()
    g = RoadGraph(nodes, e, ROUTING)
    node_sgg = np.array(["A" if i // N <= 1 else "B" for i in range(N * N)])
    bt = Backtracker(g, node_sgg, {"C": np.arange(N * N, dtype="int64")}, CENTER, BT_CFG)
    link_of = np.full(len(g.u), -1, dtype="int64")
    for c in range(N - 1):
        for a, b in ((c, c + 1), (c + 1, c)):
            link_of[_edge(g, a, b)] = 100
    for r in range(N - 1):
        for a, b in ((r * N, (r + 1) * N), ((r + 1) * N, r * N)):
            link_of[_edge(g, a, b)] = 200
    for a, b in ((6, 7), (7, 6)):
        link_of[_edge(g, a, b)] = 300
    rows = []
    for dt in ("weekday", "offday"):
        for h in range(1, 25):
            rows.append((100, dt, h, 40.0))
            rows.append((200, dt, h, 10.0))
    norm = pd.DataFrame(rows, columns=["link_id", "day_type", "hour", "norm_kmh"])
    if norm_override:
        for k, v in norm_override.items():
            norm.loc[
                (norm["link_id"] == k[0]) & (norm["day_type"] == k[1]) & (norm["hour"] == k[2]),
                "norm_kmh",
            ] = v
    ctx = build_context(
        g,
        node_sgg,
        link_of,
        {100: "A", 200: "B", 300: "A"},
        norm,
        GUS,
        HOL,
        ROUTING,
        ROUTE_CFG["route"],
        [2019, 2022],
    )
    return RouteEta(bt, ctx, ROUTE_CFG, HOL)


class DictSource(SpeedSource):
    """{(날짜, 시): 링크 속도 배열(링크 순서 100,200,300)}와 {(날짜, 시): 구 지수 배열(A, B)}."""

    def __init__(self, link=None, cong=None):
        self.link, self.cong = link or {}, cong or {}

    def link_speed(self, dates, h):
        out = np.full((len(dates), len(self.link_ids)), np.nan, dtype="float32")
        for i, d in enumerate(dates):
            if (d, h) in self.link:
                out[i] = self.link[(d, h)]
        return out

    def cong_gu(self, dates, h):
        out = np.ones((len(dates), len(self.gu_names)))
        for i, d in enumerate(dates):
            if (d, h) in self.cong:
                out[i] = self.cong[(d, h)]
        return out


def ts(d: date, hh: int, mm: int = 30) -> pd.Timestamp:
    return pd.Timestamp(d.year, d.month, d.day, hh, mm)


def unit_of(ctx: LinkContext, g: RoadGraph, a: int, b: int) -> int:
    return int(ctx.edge_unit[_edge(g, a, b)])


# 1 ---------------------------------------------------------------------------
def test_speed_priority_and_clipping():
    r = make_re()
    ctx, g = r.ctx, r.bt.g
    src = DictSource(
        link={(D1, 8): [200.0, np.nan, np.nan]},  # 링크 100은 110으로 자름, 200·300은 ① 없음
        cong={(D1, 8): [0.1, 2.0]},  # A는 0.3으로, B는 1.5로 자른다
    )
    src.bind(ctx)
    c = bin_coefficients(ctx, src, [D1], 8)
    u100 = unit_of(ctx, g, 0, 1)  # 링크 100, 엣지 구 A
    u200 = unit_of(ctx, g, 0, 5)  # 링크 200(구 B), 엣지 구 A
    u300 = unit_of(ctx, g, 6, 7)  # 링크 300(평소 속도 없음), 엣지 구 A
    u_un = unit_of(ctx, g, 10, 11)  # 미매칭, 엣지 구 B
    assert c.KIND[0, u100] == 1 and c.A[0, u100] == pytest.approx(3.6 / 110) and c.B[0, u100] == 0
    # ②: 링크 평소 10km/h x clip(cong(B)=2.0 -> 1.5) = 15
    assert c.KIND[0, u200] == 2 and c.A[0, u200] == pytest.approx(3.6 / 15) and c.B[0, u200] == 0
    # ③: 평소 속도 없는 링크 -> 등급 기본 x clip(cong(A)) -> B = 1/0.3
    assert c.KIND[0, u300] == 3 and c.A[0, u300] == 0 and c.B[0, u300] == pytest.approx(1 / 0.3)
    assert c.KIND[0, u_un] == 3 and c.B[0, u_un] == pytest.approx(1 / 1.5)
    # D5: 평소 속도가 없는 링크도 ①이 있으면 ①
    src2 = DictSource(link={(D1, 8): [np.nan, np.nan, 2.0]})
    src2.bind(ctx)
    c2 = bin_coefficients(ctx, src2, [D1], 8)
    assert c2.KIND[0, u300] == 1 and c2.A[0, u300] == pytest.approx(3.6 / 3.0)  # 3으로 자른다


# 2 ---------------------------------------------------------------------------
def test_bin_boundaries_and_bin19_independence():
    assert route_key(ts(D1, 18), HOL)[:2] == (D1, 18)
    assert route_key(ts(D2, 0), HOL)[:2] == (D1, 24)  # 00:30 -> 전날 24시 bin
    assert route_key(ts(D1, 0), HOL)[2] == "offday"  # 월요일 00:30 -> 일요일 24시 bin
    assert route_key(ts(D1, 1), HOL)[2] == "weekday"
    assert route_key(ts(date(2024, 3, 2), 0), HOL)[2] == "offday"  # 3/1 공휴일의 24시 bin
    r = make_re()
    base = {(D1, 18): [30.0, 20.0, 25.0]}
    s1 = DictSource(link=dict(base))
    s2 = DictSource(link={**base, (D1, 19): [5.0, 5.0, 5.0]})
    t = ts(D1, 18)
    a = r.features_one("C", "A", 3, 0, t, s1)
    b = r.features_one("C", "A", 3, 0, t, s2)
    assert a["route_eta_min"] == b["route_eta_min"]
    s3 = DictSource(link={(D1, 17): [5.0, 5.0, 5.0], **base})
    assert r.features_one("C", "A", 3, 0, t, s3)["route_eta_min"] == a["route_eta_min"]
    s4 = DictSource(link={(D1, 18): [5.0, 5.0, 5.0]})
    assert r.features_one("C", "A", 3, 0, t, s4)["route_eta_min"] != a["route_eta_min"]


def test_route_keys_vector_matches_scalar():
    stamps = pd.Series(
        [ts(D1, 0, 0), ts(D1, 0, 59), ts(D1, 1, 0), ts(D1, 23, 59), ts(date(2024, 3, 2), 0)]
    )
    k = route_keys(stamps, HOL)
    for i, t in enumerate(stamps):
        d, h, dt = route_key(t, HOL)
        assert pd.Timestamp(k["date_b"].iat[i]).date() == d
        assert int(k["h_b"].iat[i]) == h
        assert ("weekday", "offday")[int(k["dt_b"].iat[i])] == dt


# 3 ---------------------------------------------------------------------------
def test_path_uses_typical_speed_and_ignores_actual_speed():
    r = make_re()
    nodes = np.array(
        [24]
    )  # (4,4): 행 0(40km/h)로 가서 열 4를 내려오는 길이 열 0(10km/h)보다 빠르다
    pred, pred_edge = r.units.tree("C", 0, 8)
    path = []
    cur = 24
    while cur != int(r.bt.g.center_node[0]):
        path.append(int(r.bt.g.u[pred_edge[cur]]))
        cur = int(pred[cur])
    assert 1 in path and 5 not in path  # 행 0을 지나고 열 0은 안 지난다
    pu1 = r.units.units_for("C", 0, 8, nodes)
    # 실제 속도가 열 0만 빠르게 바뀌어도 경로(트리)는 같고 시간만 다르다
    src_a = DictSource(link={(D1, 8): [40.0, 40.0, 40.0]})
    src_b = DictSource(link={(D1, 8): [5.0, 110.0, 40.0]})
    fa = r.features_one("C", "A", 8, 1, ts(D1, 8), src_a)
    fb = r.features_one("C", "A", 8, 1, ts(D1, 8), src_b)
    assert fa["route_eta_min"] != fb["route_eta_min"]
    pu2 = r.units.units_for("C", 0, 8, nodes)
    assert np.array_equal(pu1.unit, pu2.unit) and np.array_equal(pu1.len_m, pu2.len_m)
    assert r.units.tree("C", 0, 8)[0] is pred


# 4 ---------------------------------------------------------------------------
def direct_eta(
    r: RouteEta, src: DictSource, center: str, dt: int, h: int, d: date, node: int
) -> float:
    """엣지를 하나씩 따라가며 속도 우선순위를 직접 적용한 ETA(초). 단위 분해와 무관한 독립 구현."""
    ctx, g = r.ctx, r.bt.g
    pred, pred_edge = r.units.tree(center, dt, h)
    cong = np.clip(src.cong.get((d, h), np.ones(len(GUS))), 0.3, 1.5)
    cong = np.append(cong, 1.0)
    names = np.array(["A" if i // N <= 1 else "B" for i in range(N * N)])
    total = r.units.access_seconds(center)
    cur = node
    root = int(g.center_node[0])
    while cur != root:
        e = int(pred_edge[cur])
        lp = int(ctx.edge_link[e])
        gu_e = GUS.index(names[g.u[e]])
        base = g.length_m[e] / (ctx.base_kmh[e] * cong[gu_e] / 3.6)
        if lp < 0:
            sec = base
        else:
            v = src.link.get((d, h), [np.nan] * 3)[lp]
            nv = ctx.norm[dt, h - 1, lp]
            if np.isfinite(v):
                sec = g.length_m[e] / (np.clip(v, 3, 110) / 3.6)
            elif np.isfinite(nv):
                sec = g.length_m[e] / (np.clip(nv * cong[ctx.link_gu[lp]], 3, 110) / 3.6)
            else:
                sec = base
        total += sec
        cur = int(pred[cur])
    return float(total)


def test_unit_decomposition_equals_edge_sum():
    r = make_re()
    src = DictSource(
        link={(D1, 8): [30.0, np.nan, np.nan]},  # 100만 ①, 200은 ②, 300은 ③
        cong={(D1, 8): [0.7, 1.2]},
    )
    src.bind(r.ctx)
    nodes = np.arange(1, N * N)
    pu = r.units.units_for("C", 0, 8, nodes)
    coef = bin_coefficients(r.ctx, src, [D1], 8)
    eta, _ = eta_seconds(
        pu, np.arange(len(nodes))[:, None], coef, np.zeros(len(nodes), dtype="int64")
    )
    for i, n in enumerate(nodes):
        assert eta[i, 0] == pytest.approx(direct_eta(r, src, "C", 0, 8, D1, int(n)), abs=1e-9)


# 5 ---------------------------------------------------------------------------
def test_features_one_equals_features_batch_multiple_bins():
    r = make_re()
    rng = np.random.default_rng(1)
    link, cong = {}, {}
    for d in (D1, D2):
        for h in range(1, 25):
            link[(d, h)] = rng.uniform(5, 60, 3)
            cong[(d, h)] = rng.uniform(0.2, 1.8, 2)
    del link[(D2, 9)]  # 한 bin은 링크 자료 없음
    src = DictSource(link=link, cong=cong)
    stamps = [
        ts(D1, 0),
        ts(D1, 8),
        ts(D1, 8, 50),
        ts(D1, 18),
        ts(D2, 9, 10),
        ts(D2, 10),
        ts(D2, 23),
    ]
    rows = pd.DataFrame(
        {
            "center_id": "C",
            "sgg": ["A", "A", "B", "A", "B", "A", "A"],
            "dist_km": [2.0, 3.0, 2.0, 0.0, 4.0, 6.0, 1.0],
            "out_of_jur": [0, 1, 1, 0, 1, 0, np.nan],
            "dclr_ts": [t.strftime("%Y-%m-%d %H:%M:%S") for t in stamps],
        }
    )
    feat, diag = r.features_batch(rows, src)
    for i, row in rows.iterrows():
        one = r.features_one(
            row["center_id"],
            row["sgg"],
            row["dist_km"],
            row["out_of_jur"],
            pd.Timestamp(row["dclr_ts"]),
            src,
        )
        for c in ("route_eta_min", "route_eta_spread"):
            a, b = float(feat[c].iat[i]), one[c]
            assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9
        assert int(feat["route_missing"].iat[i]) == one["route_missing"]
        for c in ("share_live", "share_norm", "share_base", "eta_typ_min"):
            a, b = float(diag[c].iat[i]), one[c]
            assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9


# 6 ---------------------------------------------------------------------------
def test_missing_kinds_and_zero_distance_center_node():
    r = make_re()
    src = DictSource()
    t = ts(D1, 8)
    assert r.features_one("C", "A", None, 0, t, src)["miss_reason"] == 1
    assert r.features_one("C", "A", float("nan"), 0, t, src)["route_missing"] == 1
    assert r.features_one("X", "A", 2, 0, t, src)["miss_reason"] == 2
    band = r.features_one("C", "A", 9, 1, t, src)
    assert band["miss_reason"] == 3 and np.isnan(band["route_eta_min"])
    zero = r.features_one("C", "A", 0, 1, t, src)  # d=0 -> 후보는 센터 노드뿐, 진입 시간만
    access_min = r.units.access_seconds("C") / 60.0
    assert zero["route_missing"] == 0 and zero["route_eta_min"] == pytest.approx(access_min)
    assert zero["route_eta_spread"] == 0.0 and np.isnan(zero["share_live"])
    with pytest.raises(AssertionError):
        r.features_one("C", "A", 2.5, 0, t, src)
    # 관할 되돌림은 결측이 아니다
    nodes, _ = _grid()
    fb = r.features_one("C", "A", 2, 0, t, src)
    assert fb["route_missing"] == 0
    rows = pd.DataFrame(
        {"center_id": ["C", "Z", "C", "C"], "sgg": "A", "dist_km": [np.nan, 2.0, 9.0, 2.0],
         "out_of_jur": 0, "dclr_ts": ["2024-03-04 08:30:00"] * 4}
    )  # fmt: skip
    feat, diag = r.features_batch(rows, src)
    assert feat["route_missing"].tolist() == [1, 1, 1, 0]
    assert diag["miss_reason"].tolist() == [1, 2, 3, 0]
    assert feat["route_eta_min"].isna().tolist() == [True, True, True, False]
    assert len(nodes) == N * N


# 7, 8 ------------------------------------------------------------------------
def test_deterministic_and_spread():
    r = make_re()
    src = DictSource(link={(D1, 8): [30.0, 12.0, 20.0]})
    a = r.features_one("C", "A", 3, 1, ts(D1, 8), src)
    b = r.features_one("C", "A", 3, 1, ts(D1, 8), src)
    assert a == b
    r2 = make_re()
    assert r2.features_one("C", "A", 3, 1, ts(D1, 8), src) == a
    eta = np.full((2, 30), 600.0)
    mean, spread = summarize(eta)
    assert mean.tolist() == [10.0, 10.0] and spread.tolist() == [0.0, 0.0]
    eta = np.tile(np.arange(30, dtype=float) * 60, (1, 1))
    mean, spread = summarize(eta)
    assert mean[0] == pytest.approx(14.5)
    assert spread[0] == pytest.approx(
        np.percentile(np.arange(30), 90) - np.percentile(np.arange(30), 10)
    )


# 9 ---------------------------------------------------------------------------
def test_missing_day_uses_norm_times_one_and_base_times_one():
    r = make_re()
    src = DictSource()  # 링크 속도 없음, 구 지수 없음(=1)
    f = r.features_one("C", "A", 3, 1, ts(D1, 8), src)
    assert f["share_live"] == 0
    assert f["route_eta_min"] == pytest.approx(f["eta_typ_min"], abs=1e-9)  # 평소 ETA와 같다
    assert f["share_norm"] > 0 and f["share_base"] > 0


# 10 --------------------------------------------------------------------------
def test_guard_rejects_2025_and_link_norm_outside_train(tmp_path):
    cfg = {"paths": {"cache_dir": str(tmp_path)}}
    with pytest.raises(ValueError):
        re_.HistoricalSpeedSource(cfg, [2024, 2025])
    ok = re_.HistoricalSpeedSource(cfg, [2023, 2024])
    with pytest.raises(ValueError):
        ok.check_dates([date(2025, 1, 2)])
    r = make_re()
    rows = pd.DataFrame(
        {
            "center_id": "C",
            "sgg": "A",
            "dist_km": [2.0],
            "out_of_jur": 0,
            "dclr_ts": ["2025-02-01 08:30:00"],
        }
    )
    with pytest.raises(ValueError):
        r.features_batch(rows, ok)
    path = str(tmp_path / "link_norm.parquet")
    with pytest.raises(ValueError):
        write_link_norm_manifest(path, [2022, 2023], 10, (2019, 2022))
    (tmp_path / "link_norm.parquet.manifest.json").write_text(
        json.dumps({"years": [2021, 2022, 2023]}), "utf-8"
    )
    with pytest.raises(ValueError):
        read_link_norm_manifest(path, (2019, 2022))
    write_link_norm_manifest(path, [2019, 2020, 2021, 2022], 10, (2019, 2022))
    assert read_link_norm_manifest(path, (2019, 2022))["years"] == [2019, 2020, 2021, 2022]
    with pytest.raises(ValueError):
        read_link_norm_manifest(str(tmp_path / "none.parquet"), (2019, 2022))


# 11 --------------------------------------------------------------------------
def test_label_columns_never_read(tmp_path):
    p = tmp_path / "s.parquet"
    df = pd.DataFrame(
        {"call_id": ["a", "b"], "dclr_ts": ["2023-05-01 10:00:00"] * 2, "center_id": "C", "sgg": "A",
         "dist_km": [1.0, 2.0], "out_of_jur": 0.0, "resp_min": [5.0, 9.0], "y_late": [0, 1]}
    )  # fmt: skip
    df.to_parquet(p, index=False)
    cols = re_.load_yaml(re_.CFG_PATH)["route"]["inputs"]
    assert not set(cols) & re_.LABEL_COLS
    out = re_.read_route_inputs(p, cols, 2024)
    assert list(out.columns) == cols
    with pytest.raises(ValueError):
        re_.read_route_inputs(p, [*cols, "resp_min"])
    with pytest.raises(ValueError):
        re_.read_route_inputs(p, [*cols, "y_late"])
    df.assign(dclr_ts="2025-01-01 00:10:00").to_parquet(p, index=False)
    with pytest.raises(ValueError):
        re_.read_route_inputs(p, cols, 2024)


# 13 --------------------------------------------------------------------------
def test_edge_gu_follows_node_admin_and_best_tie(tmp_path):
    names = np.array(["A", "B", "", "서울밖시"], dtype=object)
    u, v = np.array([0, 2, 3, 1]), np.array([1, 1, 0, 3])
    assert edge_gu_index(u, v, names, GUS).tolist() == [0, 1, 2, 1]  # u가 비면 v, 서울 밖이면 G(=2)
    pairs = pd.DataFrame(
        {
            "edge_idx": [3, 3, 3, 5, 5, 7],
            "link_id": [900, 100, 50, 20, 10, 5],
            "angle_deg": [5.0, 5.0, 9.0, 3.0, 3.0, 1.0],
            "is_best": [True, True, True, True, True, False],
        }
    )
    p = tmp_path / "lm.parquet"
    pairs.to_parquet(p, index=False)
    out = load_edge_links(str(p), 9)
    # 엣지 3: 각도 5.0 동점(900, 100) 중 작은 link_id 100 / 엣지 5: 각도 같아 10 / 엣지 7: is_best 아님 -> -1
    assert out.tolist() == [-1, -1, -1, 100, -1, 10, -1, -1, -1]


# link_speed_year / 속도 원천 -------------------------------------------------
def _wide(rows):
    cols = {"일자": [], "링크아이디": []}
    hours = [f"{h:02d}시" for h in range(1, 25)]
    for h in hours:
        cols[h] = []
    for ymd, link, vals in rows:
        cols["일자"].append(ymd)
        cols["링크아이디"].append(link)
        for h, v in zip(hours, vals):
            cols[h].append(v)
    return pd.DataFrame(cols)


def test_link_speed_year_matches_link_speed_at():
    wide = _wide(
        [
            (20240304, 100, [float(h) for h in range(1, 25)]),
            (20240304, 200, [np.nan] * 12 + [float(h) * 2 for h in range(13, 25)]),
            (20240305, 100, [10.0] * 24),
        ]
    )
    bins, link_ids, mat = link_speed_year(wide)
    assert link_ids.tolist() == [100, 200] and mat.shape == (48, 2)
    day = {
        date(2024, 3, 4): wide[wide["일자"] == 20240304]
        .set_index("링크아이디")
        .drop(columns="일자"),
        date(2024, 3, 5): wide[wide["일자"] == 20240305]
        .set_index("링크아이디")
        .drop(columns="일자"),
    }
    for d in day.values():
        d.columns = range(1, 25)
    for t in (ts(D1, 0), ts(D1, 13), ts(D2, 1), ts(D2, 20)):
        d, h = re_.last_complete_hour(t)
        s = link_speed_at(t, day)
        if (d, h) not in bins:
            assert len(s) == 0
            continue
        row = mat[bins.index((d, h))]
        for lid, val in zip(link_ids, row):
            if lid in s.index:
                assert val == pytest.approx(float(s[lid]))
            else:
                assert np.isnan(val)
    with pytest.raises(ValueError):
        link_speed_year(pd.concat([wide, wide.iloc[:1]]))


def test_historical_source_cache_and_cong_matches_cong_idx_at(tmp_path):
    wide = _wide(
        [(20240304, 100, [20.0 + h for h in range(1, 25)]), (20240304, 300, [np.nan] * 24)]
    )
    wide.to_parquet(tmp_path / "speed_2024.parquet", index=False)
    cfg = {"paths": {"cache_dir": str(tmp_path / "cache")}}
    hist = pd.DataFrame(
        {
            "sgg": ["A", "A", "B"],
            "date": [D1, D1, D1],
            "hour": [18, 19, 18],
            "speed_kmh": [15.0, 30.0, 25.0],
            "n_links": 3,
        }
    )
    norm = pd.DataFrame(
        {"sgg": ["A", "A", "B", "B"], "day_type": ["weekday", "weekday", "weekday", "offday"],
         "hour": [18, 19, 18, 18], "norm_kmh": [30.0, 20.0, 0.0, 10.0]}
    )  # fmt: skip
    hist.to_parquet(tmp_path / "hist.parquet", index=False)
    norm.to_parquet(tmp_path / "norm.parquet", index=False)
    src = re_.HistoricalSpeedSource(cfg, [2024], False, HOL)
    src.data = {
        "traffic": {"speed_dir": str(tmp_path), "speed_file": "speed_{year}.parquet"},
        "ref": {
            "speed_hist": str(tmp_path / "hist.parquet"),
            "speed_norm": str(tmp_path / "norm.parquet"),
        },
    }
    ctx = make_re().ctx
    src.bind(ctx)  # 링크 순서 100, 200, 300
    v = src.link_speed([D1, D2], 18)
    assert (
        v[0, 0] == pytest.approx(38.0)
        and np.isnan(v[0, 1])
        and np.isnan(v[0, 2])
        and np.isnan(v[1]).all()
    )
    assert (tmp_path / "cache" / "link_speed_2024.npy").exists()
    v2 = re_.HistoricalSpeedSource(cfg, [2024], False, HOL)  # 캐시 재사용
    v2.data, v2.holidays = src.data, src.holidays
    v2.bind(ctx)
    assert np.array_equal(v2.link_speed([D1], 18), v[:1], equal_nan=True)
    cong = src.cong_gu([D1, D2], 18)
    sh, sn = hist_key(hist), norm_key(norm)
    for i, d in enumerate([D1, D2]):
        for j, g in enumerate(GUS):
            want, _ = cong_idx_at(ts(d, 18), g, sh, sn, HOL)  # 18:30 -> 18시 bin
            assert cong[i, j] == pytest.approx(want)


def test_live_source_has_no_link_speed():
    r = make_re()
    live = re_.LiveSpeedSource({"A": 0.5})
    assert live.link_applied is False
    f = r.features_one("C", "A", 3, 1, ts(D1, 8), live)
    g = r.features_one("C", "A", 3, 1, ts(D1, 8), DictSource(cong={(D1, 8): [0.5, 1.0]}))
    assert f["route_eta_min"] == pytest.approx(g["route_eta_min"]) and f["link_applied"] == 0
    assert f["share_live"] == 0


def test_unit_export_matches_eta(tmp_path):
    r = make_re()
    src = DictSource(link={(D1, 8): [30.0, 12.0, 20.0]}, cong={(D1, 8): [0.8, 1.1]})
    rows = pd.DataFrame(
        {"center_id": "C", "sgg": ["A", "B", "A"], "dist_km": [2.0, 3.0, 1.0], "out_of_jur": 1,
         "dclr_ts": ["2024-03-04 08:30:00"] * 3}
    )  # fmt: skip
    sink = re_.UnitSink(tmp_path, r.ctx)
    feat, diag = r.features_batch(rows, src, sink)
    counts = sink.close()
    assert counts["paths"] > 0 and counts["combos"] == diag["combo_id"].nunique() * r.k
    paths = pd.read_parquet(tmp_path / "paths.parquet")
    pus = pd.read_parquet(tmp_path / "path_units.parquet")
    combos = pd.read_parquet(tmp_path / "combos.parquet")
    defs = pd.read_parquet(tmp_path / "unit_defs.parquet")
    assert len(defs) == r.ctx.n_units
    coef = bin_coefficients(r.ctx, src, [D1], 8)
    j = pus.assign(
        sec=lambda x: x["len_m"] * coef.A[0, x["unit_id"]] + x["t0_s"] * coef.B[0, x["unit_id"]]
    )
    eta_path = j.groupby("path_id")["sec"].sum().reindex(paths["path_id"]).fillna(0).to_numpy()
    eta_path = eta_path + paths["access_s"].to_numpy()
    by_combo = (
        combos.assign(e=eta_path[combos["path_id"].to_numpy()])
        .groupby("combo_id")["e"]
        .apply(np.asarray)
    )
    for i, cid in enumerate(diag["combo_id"]):
        want = by_combo[cid].mean() / 60.0
        assert float(feat["route_eta_min"].iat[i]) == pytest.approx(want, abs=1e-9)


def test_grade_speed_table():
    from src.spatial.grade_speed import grade_table

    hw = np.array(["primary"] * 60 + ["motorway"] * 3 + ["residential"] * 2)
    el = np.concatenate([np.arange(60), np.arange(60, 63), np.array([-1, -1])])
    ln = pd.DataFrame(
        {"link_id": np.repeat(np.arange(63), 2), "day_type": ["weekday", "offday"] * 63,
         "hour": 1, "norm_kmh": np.tile([20.0, 30.0], 63)}
    )  # fmt: skip
    t = grade_table(
        hw, el, ln, {"primary": 40, "motorway": 70, "residential": 20, "other": 20}, 50, (3, 110)
    )
    p = t.set_index("highway")
    assert (
        p.loc["primary", "adopted_kmh"] == 25.0 and p.loc["primary", "source"] == "link_norm_median"
    )
    assert p.loc["motorway", "adopted_kmh"] == 70 and p.loc["motorway", "source"] == "routing_yaml"
    assert p.loc["residential", "matched_edges"] == 0 and p.loc["residential", "adopted_kmh"] == 20
    assert pa.__name__ and pq.__name__


def test_source_before_first_year_has_no_link_speed_and_replay_source(tmp_path):
    cfg = {"paths": {"cache_dir": str(tmp_path / "cache")}}
    ctx = make_re().ctx
    src = re_.HistoricalSpeedSource(cfg, [2018, 2019], False, HOL)
    src.data = {**src.data, "traffic": {**src.data["traffic"], "speed_dir": str(tmp_path / "none")}}
    src.bind(ctx)
    with pytest.raises(
        FileNotFoundError
    ):  # 2019년 파일이 없으면 오류(자료 시작 연도 이후는 조용히 건너뛰지 않는다)
        src.link_speed([date(2019, 1, 2)], 5)
    v = src.link_speed([date(2018, 12, 31)], 24)  # 2019-01-01 0시 신고의 전년 24시 bin
    assert v.shape == (1, 3) and np.isnan(v).all()
    # 재생 원천: link_replay 표의 날짜만 값이 있다
    rep = pd.DataFrame({"link_id": [100, 100], "sgg": "A", "date": [D1, D2]})
    for h in range(1, 25):
        rep[f"h{h:02d}"] = np.array([float(h), 99.0], dtype="float32")
    rep.to_parquet(tmp_path / "replay.parquet", index=False)
    rs = re_.ReplaySpeedSource({"paths": {"cache_dir": str(tmp_path)}}, HOL)
    rs.data = {
        **rs.data,
        "ref": {**rs.data["ref"], "link_replay": str(tmp_path / "replay.parquet")},
    }
    rs.bind(ctx)
    out = rs.link_speed([D1, D2, date(2024, 3, 6)], 7)
    assert (
        out[0, 0] == 7.0
        and out[1, 0] == 99.0
        and np.isnan(out[0, 1:]).all()
        and np.isnan(out[2]).all()
    )
