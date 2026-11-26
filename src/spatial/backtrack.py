"""위치 역추적: (센터, 신고 구, 정수 거리) -> 후보 도로 지점 K개 (D-026 3번, 학습·서비스 공용).

후보 = 센터에서 도로 거리가 [d-0.5, d+0.5) km인 노드(d=0이면 [0, 0.5))
       ∩ 노드 구(sgg_b) == 신고 구
       ∩ (out_of_jur == 0이면 센터 관할 노드; 비면 구 조건으로 되돌리고 jur_fallback=1)
       - 고속도로 전용 노드(연결 엣지가 모두 설정의 expressway_only_highways)
도로 거리 = 센터 좌표 -> 가장 가까운 노드 진입 거리 + 센터 노드에서 forward Dijkstra(엣지 length_m, 일방통행 반영).
후보 중 균등 가중 복원추출 K개, 시드 = [seed, crc32("{center}|{sgg}|{d}|{jur}|{day_type}|{hour}")].
라벨은 쓰지 않는다. jur_fallback·empty_band는 진단용이며 피처가 아니다.
"""

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from src.models.features import load_yaml
from src.spatial.graph import RoadGraph
from src.spatial.node_jur import load_node_jur

log = logging.getLogger(__name__)

CFG_PATH = "configs/route_features.yaml"
ROUTING_PATH = "configs/routing.yaml"
CAND_CACHE_MAX = 200_000


@dataclass(frozen=True)
class BacktrackResult:
    """역추적 결과. nodes는 K개(복원추출), 후보가 없으면 빈 배열."""

    nodes: np.ndarray
    n_candidates: int
    jur_fallback: int
    empty_band: int
    no_center: int
    no_dist: int


def seed_key(center: str, sgg: str, d: int, jur: int, day_type: str, hour: int) -> str:
    """시드용 문자열. 형식을 바꾸면 학습·서비스가 어긋나므로 고정한다."""
    return f"{center}|{sgg}|{d}|{jur}|{day_type}|{hour}"


def sample_nodes(cands: np.ndarray, key: str, k: int, seed: int) -> np.ndarray:
    """후보 노드 배열(정렬됨)에서 균등 가중 복원추출 k개. 후보가 없으면 빈 배열."""
    if len(cands) == 0:
        return np.empty(0, dtype="int64")
    rng = np.random.default_rng([seed, crc32(key.encode("utf-8"))])
    return cands[rng.integers(0, len(cands), size=k)].astype("int64")


def expressway_only_mask(g: RoadGraph, highways: list[str]) -> np.ndarray:
    """연결 엣지(들어오는 것·나가는 것)가 모두 highways 등급인 노드 마스크."""
    non_expr = ~np.isin(g.highway, highways)
    deg_ok = np.bincount(g.u[non_expr], minlength=g.n) + np.bincount(g.v[non_expr], minlength=g.n)
    deg_all = np.bincount(g.u, minlength=g.n) + np.bincount(g.v, minlength=g.n)
    return (deg_all > 0) & (deg_ok == 0)


def with_coord_alias(centers: pd.DataFrame, alias: dict[str, str]) -> pd.DataFrame:
    """좌표가 없는 옛 center_id에 같은 센터의 현재 좌표 행을 복사해 붙인다(경로 계산 전용)."""
    rows = []
    for old, new in alias.items():
        if old in set(centers["center_id"]):
            continue
        src = centers[centers["center_id"] == new]
        if len(src) != 1:
            raise ValueError(f"좌표 별칭 대상 {new}이 center_coords에 하나가 아니다")
        rows.append(src.assign(center_id=old))
    return pd.concat([centers, *rows], ignore_index=True) if rows else centers


class Backtracker:
    """센터별 도로 거리 캐시를 가진 역추적기. 같은 입력은 항상 같은 결과를 낸다."""

    def __init__(
        self,
        g: RoadGraph,
        node_sgg: np.ndarray,
        node_jur: dict[str, np.ndarray],
        centers: pd.DataFrame,
        cfg: dict,
    ):
        bc = cfg["backtrack"]
        self.g = g
        self.k = int(bc["k"])
        self.seed = int(bc["seed"])
        self.band_m = float(bc["band_km"]) * 1000.0
        self.use_access = bool(bc["include_center_access"])
        if len(node_sgg) != g.n:
            raise ValueError("node_sgg 길이가 도로 노드 수와 다르다")
        self.node_sgg = np.asarray(node_sgg, dtype=object)
        self.expr_only = expressway_only_mask(g, list(bc["expressway_only_highways"]))
        self._fwd = csr_matrix((g.length_m, (g.u, g.v)), shape=(g.n, g.n))
        g.register_centers(centers)
        self._cidx = {c: i for i, c in enumerate(g.center_ids)}
        self._jur_idx = node_jur
        self._dist: dict[str, np.ndarray] = {}
        self._jur_mask: dict[str, np.ndarray] = {}
        self._sgg_mask: dict[str, np.ndarray] = {}
        self._cand: dict[tuple, tuple] = {}

    @classmethod
    def load(cls, cfg: dict | None = None, routing: dict | None = None) -> "Backtracker":
        """설정과 data/ref 산출물(도로망, node_admin, node_jur, 센터 좌표)로 만든다."""
        cfg = cfg or load_yaml(CFG_PATH)
        routing = routing or load_yaml(ROUTING_PATH)
        p = cfg["paths"]
        g = RoadGraph.load(p["road_dir"], routing)
        na = pd.read_parquet(p["node_admin"]).sort_values("node_idx")
        if not (na["node_idx"].to_numpy() == np.arange(g.n)).all():
            raise ValueError("node_admin의 node_idx가 도로 노드와 맞지 않는다")
        centers = with_coord_alias(
            pd.read_csv(p["center_coords"]), cfg["backtrack"].get("center_coord_alias") or {}
        )
        return cls(g, na["sgg_b"].to_numpy(), load_node_jur(p["node_jur"]), centers, cfg)

    def has_center(self, center_id: str) -> bool:
        """센터 좌표가 도로망에 붙어 있는지."""
        return center_id in self._cidx

    def center_dist_m(self, center_id: str) -> np.ndarray:
        """센터에서 모든 노드까지 도로 거리(m, 진입 거리 포함). 센터별 1회 계산 후 캐시."""
        hit = self._dist.get(center_id)
        if hit is not None:
            return hit
        i = self._cidx[center_id]
        dist = dijkstra(self._fwd, directed=True, indices=int(self.g.center_node[i]))
        if self.use_access:
            dist = dist + float(self.g.center_access_m[i])
        self._dist[center_id] = dist
        return dist

    def _sgg(self, sgg: str) -> np.ndarray:
        m = self._sgg_mask.get(sgg)
        if m is None:
            m = (self.node_sgg == sgg) & ~self.expr_only
            self._sgg_mask[sgg] = m
        return m

    def _jur(self, center_id: str) -> np.ndarray:
        m = self._jur_mask.get(center_id)
        if m is None:
            m = np.zeros(self.g.n, dtype=bool)
            m[self._jur_idx.get(center_id, np.empty(0, dtype="int64"))] = True
            self._jur_mask[center_id] = m
        return m

    def candidates(
        self, center_id: str, sgg: str, d: int, out_of_jur: int
    ) -> tuple[np.ndarray, int, int]:
        """후보 노드(정렬)와 (jur_fallback, empty_band). 센터 좌표가 있어야 한다."""
        key = (center_id, sgg, int(d), 0 if out_of_jur == 0 else 1)
        hit = self._cand.get(key)
        if hit is not None:
            return hit
        dist = self.center_dist_m(center_id)
        lo = 0.0 if d <= 0 else d * 1000.0 - self.band_m
        hi = d * 1000.0 + self.band_m
        band = (dist >= lo) & (dist < hi) & self._sgg(sgg)
        base = np.flatnonzero(band)
        fallback = 0
        cands = base
        if key[3] == 0 and len(base):
            narrowed = base[self._jur(center_id)[base]]
            if len(narrowed):
                cands = narrowed
            else:
                fallback = 1
        res = (cands.astype("int64"), fallback, int(len(cands) == 0))
        if len(self._cand) >= CAND_CACHE_MAX:
            self._cand.clear()
        self._cand[key] = res
        return res

    def backtrack(
        self,
        center_id: str,
        sgg: str,
        d: float,
        out_of_jur: int,
        day_type: str,
        hour: int,
    ) -> BacktrackResult:
        """(센터, 구, 정수 거리, 관외 여부, 요일유형, 시) -> 후보 지점 K개와 진단. 학습·서비스 공용."""
        empty = np.empty(0, dtype="int64")
        if d is None or not np.isfinite(d):
            return BacktrackResult(empty, 0, 0, 0, 0, 1)
        if not self.has_center(center_id):
            return BacktrackResult(empty, 0, 0, 0, 1, 0)
        di = int(d)
        cands, fallback, empty_band = self.candidates(center_id, sgg, di, out_of_jur)
        jur = 0 if out_of_jur == 0 else 1
        nodes = sample_nodes(
            cands, seed_key(center_id, sgg, di, jur, day_type, int(hour)), self.k, self.seed
        )
        return BacktrackResult(nodes, len(cands), fallback, empty_band, 0, 0)


def diagnose_valid(bt: Backtracker, valid: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """valid 분할의 (센터, 구, 거리, 관외) 조합별 역추적 진단표(section, key, value, note). 라벨은 쓰지 않는다."""
    t0 = time.time()
    combos = (
        valid.groupby(["center_id", "sgg", "dist_km", "out_of_jur"], dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    n_cand, fb, eb, nc, nd = [], [], [], [], []
    for r in combos.itertuples():
        if pd.isna(r.dist_km):
            n_cand.append(0), fb.append(0), eb.append(0), nc.append(0), nd.append(1)
        elif not bt.has_center(r.center_id):
            n_cand.append(0), fb.append(0), eb.append(0), nc.append(1), nd.append(0)
        else:
            c, f, e = bt.candidates(r.center_id, r.sgg, int(r.dist_km), r.out_of_jur)
            n_cand.append(len(c)), fb.append(f), eb.append(e), nc.append(0), nd.append(0)
    combos["n_cand"], combos["jur_fallback"], combos["empty_band"] = n_cand, fb, eb
    combos["no_center"], combos["no_dist"] = nc, nd
    log.info(
        "진단 조합 %d, 행 %d sec=%.1f", len(combos), int(combos["rows"].sum()), time.time() - t0
    )

    rows = []

    def add(section, key, value, note=""):
        rows.append({"section": section, "key": key, "value": value, "note": note})

    total = int(combos["rows"].sum())
    w = combos["rows"]
    ok = combos[(combos["no_dist"] == 0) & (combos["no_center"] == 0)]
    wok = int(ok["rows"].sum())
    add("rows", "rows_total", total)
    add("rows", "combos_total", len(combos))
    add("rows", "no_dist_rate", float(w[combos["no_dist"] == 1].sum() / total))
    add("rows", "no_center_coord_rate", float(w[combos["no_center"] == 1].sum() / total))
    add("rows", "rows_with_dist_and_center", wok)
    add("rows", "empty_band_rate_of_rows_with_dist_and_center",
        float(ok.loc[ok["empty_band"] == 1, "rows"].sum() / wok))  # fmt: skip
    miss = combos[
        (combos["no_dist"] == 1) | (combos["no_center"] == 1) | (combos["empty_band"] == 1)
    ]
    miss_rate = float(miss["rows"].sum() / total)
    add("rows", "route_missing_rate_all_rows", miss_rate,
        note="dist 결측 또는 센터 좌표 없음 또는 빈 띠")  # fmt: skip
    add("rows", "route_missing_over_limit", int(miss_rate > cfg["backtrack"]["max_empty_band_rate"]),
        note=f"기준 {cfg['backtrack']['max_empty_band_rate']}")  # fmt: skip
    add("rows", "empty_band_over_limit_rowwise", int(
        ok.loc[ok["empty_band"] == 1, "rows"].sum() / total > cfg["backtrack"]["max_empty_band_rate"]
    ))  # fmt: skip
    jf_rate = float(ok.loc[ok["jur_fallback"] == 1, "rows"].sum() / wok)
    add("rows", "jur_fallback_rate_of_rows_with_dist_and_center", jf_rate)
    inj = ok[ok["out_of_jur"] == 0]
    add("rows", "jur_fallback_rate_among_in_jur_rows",
        float(inj.loc[inj["jur_fallback"] == 1, "rows"].sum() / inj["rows"].sum()))  # fmt: skip
    nonempty = ok[ok["empty_band"] == 0]
    qs = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
    rep = np.repeat(nonempty["n_cand"].to_numpy(), nonempty["rows"].to_numpy())
    for q in qs:
        add("n_cand_quantile_rowwise", f"q{q:.2f}", float(np.quantile(rep, q)))
    for q in qs:
        add("n_cand_quantile_combos", f"q{q:.2f}", float(nonempty["n_cand"].quantile(q)))
    add("n_cand_share_rowwise", "lt_30", float((rep < 30).mean()), "후보 수 30 미만 비율")
    add("n_cand_share_rowwise", "lt_10", float((rep < 10).mean()))
    by_d = ok.groupby("dist_km").apply(
        lambda x: pd.Series(
            {
                "rows": x["rows"].sum(),
                "empty": x.loc[x["empty_band"] == 1, "rows"].sum() / x["rows"].sum(),
            }
        ),
        include_groups=False,
    )
    for d, r in by_d.iterrows():
        add("empty_band_by_dist", int(d), float(r["empty"]), f"rows={int(r['rows'])}")
    nc_c = combos[combos["no_center"] == 1].groupby("center_id")["rows"].sum()
    for c, n in nc_c.items():
        add("no_center_coord", c, int(n))
    return pd.DataFrame(rows)


def run(cfg: dict | None = None) -> dict:
    """valid 분할(라벨 열 미사용)로 역추적 진단을 내고 CSV로 저장한다."""
    cfg = cfg or load_yaml(CFG_PATH)
    p = cfg["paths"]
    t0 = time.time()
    bt = Backtracker.load(cfg)
    valid = pd.read_parquet(p["valid_split"], columns=["center_id", "sgg", "dist_km", "out_of_jur"])
    diag = diagnose_valid(bt, valid, cfg)
    Path(p["backtrack_diag"]).parent.mkdir(parents=True, exist_ok=True)
    diag.to_csv(p["backtrack_diag"], index=False, encoding="utf-8-sig")
    res = {"rows": len(valid), "sec": round(time.time() - t0, 1)}
    log.info("backtrack diag %s", res)
    return res


def main() -> None:
    """CLI: python -m src.spatial.backtrack (valid 분할 진단)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser().parse_args()
    run()


if __name__ == "__main__":
    main()
