"""TOPIS 서비스링크(보간점 선)와 OSM 도로 엣지 매칭 (D-026 3번).

기준(configs/route_features.yaml)
- 버퍼: OSM 엣지가 TOPIS 선의 반경 buffer_m 안에 있어야 한다.
- 겹침 비율 = (엣지 선 중 TOPIS 선 버퍼 안에 든 길이) / (엣지 전체 길이), min_overlap 이상.
- 방향 차: 엣지 u -> v 방향과 TOPIS 선 방향(엣지 중간점에 가장 가까운 지점의 접선) 차, max_angle_deg 이하.
  OSM 엣지는 양방향 도로도 (u, v)와 (v, u) 두 행이라 진행 방향 하나씩 비교하며, 일방통행은 방향이 맞아야만 붙는다.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.strtree import STRtree

from src.models.features import load_yaml

log = logging.getLogger(__name__)

CFG_PATH = "configs/route_features.yaml"


def build_edge_lines(road_dir: str, crs_wgs: str, crs_metric: str) -> tuple[np.ndarray, np.ndarray]:
    """엣지 형상을 미터 좌표계 LineString 배열로 만든다. (선 배열, 형상 길이 m). 형상 점이 1개뿐이면 두 노드를 잇는다."""
    d = Path(road_dir)
    nodes = pd.read_parquet(d / "nodes.parquet")
    edges = pd.read_parquet(d / "edges.parquet", columns=["u", "v"])
    z = np.load(d / "edge_geom.npz")
    off, lat, lon = z["offsets"], z["lat"], z["lon"]
    tr = Transformer.from_crs(crs_wgs, crs_metric, always_xy=True)
    x, y = tr.transform(lon, lat)
    xy = np.column_stack([x, y])
    counts = np.diff(off)
    bad = np.flatnonzero(counts < 2)
    if len(bad):
        nx, ny = tr.transform(nodes["lon"].to_numpy(), nodes["lat"].to_numpy())
        extra, extra_idx = [], []
        for e in bad:
            u, v = int(edges["u"].iat[e]), int(edges["v"].iat[e])
            extra += [[nx[u], ny[u]], [nx[v], ny[v]]]
            extra_idx += [e, e]
        keep = np.ones(len(xy), dtype=bool)
        idx = np.repeat(np.arange(len(counts)), counts)
        keep[np.isin(idx, bad)] = False
        xy = np.vstack([xy[keep], np.asarray(extra)])
        idx = np.concatenate([idx[keep], np.asarray(extra_idx)])
        order = np.argsort(idx, kind="stable")
        xy, idx = xy[order], idx[order]
    else:
        idx = np.repeat(np.arange(len(counts)), counts)
    lines = shapely.linestrings(xy, indices=idx)
    return lines, shapely.length(lines)


def load_link_vertices(
    path_2022: str, path_2025: str, crs_vertex: str, crs_metric: str, prefer: int = 2022
) -> pd.DataFrame:
    """두 판 보간점 합집합 선. 같은 LINK_ID는 prefer 판 우선. 열: link_id, version, geometry(미터 좌표)."""
    tr = Transformer.from_crs(crs_vertex, crs_metric, always_xy=True)
    parts = []
    for ver, p in ((2022, path_2022), (2025, path_2025)):
        v = pd.read_excel(p).sort_values(["LINK_ID", "VER_SEQ"])
        v["version"] = ver
        parts.append(v)
    return vertices_to_lines(pick_version(pd.concat(parts, ignore_index=True), prefer), tr)


def pick_version(v: pd.DataFrame, prefer: int) -> pd.DataFrame:
    """같은 LINK_ID가 여러 판에 있으면 prefer 판 행만, prefer 판에 없으면 있는 판의 행을 남긴다."""
    flag = (v["version"] != prefer).astype(int)
    best = flag.groupby(v["LINK_ID"]).transform("min")
    return v[flag == best]


def vertices_to_lines(v: pd.DataFrame, tr: Transformer | None = None) -> pd.DataFrame:
    """보간점 표(LINK_ID, VER_SEQ, GRS80TM_X/Y, version)를 링크별 LineString 표로 바꾼다. 점이 2개 미만이면 뺀다."""
    v = v.sort_values(["LINK_ID", "VER_SEQ"]).reset_index(drop=True)
    x, y = v["GRS80TM_X"].to_numpy(), v["GRS80TM_Y"].to_numpy()
    if tr is not None:
        x, y = tr.transform(x, y)
    ids = v["LINK_ID"].to_numpy()
    uniq, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 2
    lines = shapely.linestrings(np.column_stack([x[ok], y[ok]]), indices=inv[ok])
    # indices가 비연속이어도 linestrings는 값별로 묶어 정렬 순서로 돌려준다
    present = np.unique(inv[ok])
    ver = v.groupby("LINK_ID")["version"].first().reindex(uniq[present]).to_numpy()
    return pd.DataFrame({"link_id": uniq[present], "version": ver, "geometry": lines})


def _tangent(lines: np.ndarray, pos: np.ndarray, win: float) -> np.ndarray:
    """선 위 pos(m) 지점의 진행 방향 단위 벡터. 창 +-win(m), 선 길이로 자른다."""
    length = shapely.length(lines)
    a = shapely.line_interpolate_point(lines, np.maximum(pos - win, 0.0))
    b = shapely.line_interpolate_point(lines, np.minimum(pos + win, length))
    dx = shapely.get_x(b) - shapely.get_x(a)
    dy = shapely.get_y(b) - shapely.get_y(a)
    n = np.hypot(dx, dy)
    n = np.where(n == 0, np.nan, n)
    return np.column_stack([dx / n, dy / n])


def angle_diff_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """두 방향 벡터 배열(n x 2)의 사이각(0~180도)."""
    cos = np.clip((v1 * v2).sum(axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def match_links(
    link_ids: np.ndarray,
    link_lines: np.ndarray,
    edge_lines: np.ndarray,
    buffer_m: float,
    max_angle_deg: float,
    min_overlap: float,
    window_m: float = 5.0,
) -> pd.DataFrame:
    """링크 선 x 엣지 선 매칭. 열: edge_idx, link_id, overlap, angle_deg. 한 엣지가 여러 링크에 붙을 수 있다."""
    t0 = time.time()
    buffers = shapely.buffer(link_lines, buffer_m)
    tree = STRtree(edge_lines)
    li, ei = tree.query(buffers, predicate="intersects")
    log.info("후보 쌍 %d (링크 %d, 엣지 %d) sec=%.1f", len(li), len(link_lines), len(edge_lines),
             time.time() - t0)  # fmt: skip
    e_geo = edge_lines[ei]
    e_len = shapely.length(e_geo)
    inside = shapely.length(shapely.intersection(e_geo, buffers[li]))
    overlap = np.divide(inside, e_len, out=np.zeros_like(inside), where=e_len > 0)
    keep = overlap >= min_overlap
    li, ei, overlap, e_geo, e_len = li[keep], ei[keep], overlap[keep], e_geo[keep], e_len[keep]
    l_geo = link_lines[li]
    mid = shapely.line_interpolate_point(e_geo, e_len / 2.0)
    e_dir = _tangent(e_geo, e_len / 2.0, window_m)
    l_dir = _tangent(l_geo, shapely.line_locate_point(l_geo, mid), window_m)
    ang = angle_diff_deg(e_dir, l_dir)
    ok = ang <= max_angle_deg  # NaN은 False
    out = pd.DataFrame(
        {
            "edge_idx": ei[ok].astype("int64"),
            "link_id": np.asarray(link_ids)[li[ok]].astype("int64"),
            "overlap": overlap[ok],
            "angle_deg": ang[ok],
        }
    )
    log.info("매칭 쌍 %d (겹침>=%.2f, 각도<=%.0f) sec=%.1f", len(out), min_overlap, max_angle_deg,
             time.time() - t0)  # fmt: skip
    return out


def load_speed_links(speed_dir: str, years: list[int]) -> pd.DataFrame:
    """속도 원본에서 링크 고유 목록(link_id, dist_m, gu)을 뽑는다. 필요한 열만 읽는다."""
    parts = []
    for y in years:
        p = Path(speed_dir) / f"speed_{y}.parquet"
        d = pd.read_parquet(p, columns=["링크아이디", "거리", "권역구분"]).drop_duplicates()
        parts.append(d)
        log.info("speed %d 링크 행 %d", y, len(d))
    d = pd.concat(parts, ignore_index=True)
    g = d.groupby("링크아이디").agg(
        dist_m=("거리", "median"),
        gu=("권역구분", lambda s: s.mode().iat[0] if len(s.mode()) else ""),
    )
    return g.reset_index().rename(columns={"링크아이디": "link_id"})


def summarize(
    links: pd.DataFrame, pairs: pd.DataFrame, edge_len: np.ndarray, has_geom: set
) -> pd.DataFrame:
    """링크 표(link_id, dist_m, gu)와 매칭 쌍으로 요약표(section, key, value, n_links, note)를 만든다."""
    matched_edges = pairs.drop_duplicates(["link_id", "edge_idx"])
    mlen = (
        matched_edges.assign(len_m=edge_len[matched_edges["edge_idx"].to_numpy()])
        .groupby("link_id")["len_m"]
        .sum()
    )
    t = links.copy()
    t["matched"] = t["link_id"].isin(set(pairs["link_id"]))
    t["edge_len_m"] = t["link_id"].map(mlen).fillna(0.0)
    t["len_ratio"] = t["edge_len_m"] / t["dist_m"]
    rows = []

    def add(section, key, value, n="", note=""):
        rows.append({"section": section, "key": key, "value": value, "n_links": n, "note": note})

    n = len(t)
    add("overall", "links_total", n)
    add("overall", "links_matched", int(t["matched"].sum()))
    add("overall", "link_rate", float(t["matched"].mean()))
    add("overall", "dist_rate", float(t.loc[t["matched"], "dist_m"].sum() / t["dist_m"].sum()),
        note="매칭 링크 거리 합 / 전체 링크 거리 합")  # fmt: skip
    add("overall", "links_no_geometry", int((~t["link_id"].isin(has_geom)).sum()),
        note="보간점 선 없음")  # fmt: skip
    m = t[t["matched"]]
    for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
        add("len_ratio_quantile", f"q{q:.2f}", float(m["len_ratio"].quantile(q)),
            note="매칭 엣지 길이 합 / TOPIS 거리")  # fmt: skip
    add("len_ratio_quantile", "share_0.5_to_1.5",
        float(m["len_ratio"].between(0.5, 1.5).mean()))  # fmt: skip
    for gu, g in t.groupby("gu"):
        add("by_gu", gu, float(g["matched"].mean()), len(g))
    for r in t[~t["matched"]].sort_values("link_id").itertuples():
        reason = "no_geometry" if r.link_id not in has_geom else "no_edge_passes_criteria"
        add("unmatched", int(r.link_id), reason, 1, f"gu={r.gu};dist_m={r.dist_m:.0f}")
    return pd.DataFrame(rows)


def run(cfg: dict | None = None) -> dict:
    """링크 매칭 전체 실행. 매칭표·요약표를 저장하고 핵심 수치를 돌려준다."""
    cfg = cfg or load_yaml(CFG_PATH)
    p, lc = cfg["paths"], cfg["linkmatch"]
    t0 = time.time()
    edge_lines, edge_len = build_edge_lines(p["road_dir"], lc["crs_wgs"], lc["crs_metric"])
    log.info("엣지 선 %d sec=%.1f", len(edge_lines), time.time() - t0)
    lv = load_link_vertices(
        p["link_vertex_2022"], p["link_vertex_2025"], lc["crs_vertex"], lc["crs_metric"],
        lc["prefer_version"],
    )  # fmt: skip
    wgs = Transformer.from_crs(lc["crs_metric"], lc["crs_wgs"], always_xy=True)
    c = shapely.centroid(lv["geometry"].to_numpy())
    lon, lat = wgs.transform(shapely.get_x(c), shapely.get_y(c))
    bb = lc["seoul_bbox"]
    ok = (
        (lat >= bb["lat"][0])
        & (lat <= bb["lat"][1])
        & (lon >= bb["lon"][0])
        & (lon <= bb["lon"][1])
    )
    if not ok.all():
        raise ValueError(f"보간점 좌표 변환 검증 실패: 서울 밖 링크 {int((~ok).sum())}개")
    log.info("보간점 링크 %d (2022 %d, 2025 %d) 좌표 서울 범위 확인", len(lv),
             int((lv["version"] == 2022).sum()), int((lv["version"] == 2025).sum()))  # fmt: skip

    links = load_speed_links(p["speed_glob_dir"], p["speed_years"])
    pairs = match_links(
        lv["link_id"].to_numpy(), lv["geometry"].to_numpy(), edge_lines,
        lc["buffer_m"], lc["max_angle_deg"], lc["min_overlap"], lc["tangent_window_m"],
    )  # fmt: skip
    pairs = pairs[pairs["link_id"].isin(set(links["link_id"]))]
    pairs["version"] = pairs["link_id"].map(dict(zip(lv["link_id"], lv["version"]))).astype("int16")
    pairs["is_best"] = pairs["overlap"].eq(pairs.groupby("edge_idx")["overlap"].transform("max"))
    Path(p["linkmatch"]).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(p["linkmatch"], index=False)
    summ = summarize(links, pairs, edge_len, set(lv["link_id"]))
    Path(p["linkmatch_summary"]).parent.mkdir(parents=True, exist_ok=True)
    summ.to_csv(p["linkmatch_summary"], index=False, encoding="utf-8-sig")
    ov = summ[summ["section"] == "overall"].set_index("key")["value"]
    res = {
        "links": len(links),
        "link_rate": float(ov["link_rate"]),
        "dist_rate": float(ov["dist_rate"]),
        "pairs": len(pairs),
        "sec": round(time.time() - t0, 1),
    }
    log.info("linkmatch %s", res)
    if res["link_rate"] < lc["min_link_rate"]:
        log.error("링크 개수 기준 매칭률 %.3f < %.2f: 중단 기준, 원인 분석 필요", res["link_rate"],
                  lc["min_link_rate"])  # fmt: skip
    return res


def main() -> None:
    """CLI: python -m src.spatial.linkmatch."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser().parse_args()
    run()


if __name__ == "__main__":
    main()
