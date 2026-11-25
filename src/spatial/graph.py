import argparse
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from src.models.features import load_yaml

log = logging.getLogger(__name__)

NODES_FILE = "nodes.parquet"
EDGES_FILE = "edges.parquet"
GEOM_FILE = "edge_geom.npz"
META_FILE = "meta.json"
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0
REF_LAT = 37.55
MIN_LENGTH_M = 0.1
DOWNLOAD_RETRIES = 4


def _first(value) -> str:
    """osmnx 속성이 리스트·NaN일 수 있어 첫 문자열만 쓴다."""
    if isinstance(value, (list, tuple)):
        return str(value[0]) if len(value) else ""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def download_drive_graph(
    out_dir: str, gus: list[dict], overpass_url: str | None = None, timeout_s: int = 900
) -> list[Path]:
    """osmnx로 서울 차량 도로망을 구 폴리곤별 graphml로 내려받는다(오프라인 준비, 이미 있으면 건너뜀).

    서울 전체를 한 번에 받으면 networkx 그래프 복사에서 메모리가 부족해, 구마다 받고 build에서 합친다.
    구 경계를 가로지르는 엣지는 한쪽 끝만 구 안이어도 남긴다(truncate_by_edge).
    """
    import osmnx as ox
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    ox.settings.requests_timeout = timeout_s
    if overpass_url:
        ox.settings.overpass_url = overpass_url
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for gu in gus:
        path = out / f"{gu['name']}.graphml"
        paths.append(path)
        if path.exists():
            log.info("skip %s (exists)", path.name)
            continue
        t0 = time.time()
        shape = unary_union([Polygon(p[0], p[1:]) for p in gu["polygons"]])
        G = None
        for attempt in range(1, DOWNLOAD_RETRIES + 1):
            try:
                G = ox.graph_from_polygon(shape, network_type="drive", truncate_by_edge=True)
                break
            except Exception as e:  # noqa: BLE001  (네트워크·Overpass 오류 종류가 다양하다)
                log.warning(
                    "%s 다운로드 실패 %d/%d: %s",
                    gu["name"],
                    attempt,
                    DOWNLOAD_RETRIES,
                    type(e).__name__,
                )
                time.sleep(10 * attempt)
        if G is None:
            raise RuntimeError(f"{gu['name']} 도로망 다운로드 실패")
        ox.save_graphml(G, path)
        log.info(
            "download %s nodes=%d edges=%d sec=%.1f", gu["name"], G.number_of_nodes(),
            G.number_of_edges(), time.time() - t0,
        )  # fmt: skip
    return paths


def _assign_gu(lat: np.ndarray, lon: np.ndarray, gus: list[dict]) -> np.ndarray:
    """노드마다 속한 구 이름(서울 25개 구 폴리곤). 어느 구에도 없으면 빈 문자열."""
    import shapely
    from shapely.geometry import Polygon

    out = np.full(len(lat), "", dtype=object)
    for gu in gus:
        for poly in gu["polygons"]:
            shape = Polygon(poly[0], poly[1:])
            inside = shapely.contains_xy(shape, lon, lat) & (out == "")
            out[inside] = gu["name"]
    return out


def _geometry_arrays(
    geoms: list, u_lat: np.ndarray, u_lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """엣지 형상을 (오프셋, lat, lon) 평탄 배열로 만든다. u 노드에서 시작하도록 방향을 맞춘다."""
    offsets = [0]
    lats: list[np.ndarray] = []
    lons: list[np.ndarray] = []
    for g, la, lo in zip(geoms, u_lat, u_lon):
        xy = np.asarray(g.coords, dtype="float64")
        if (
            len(xy) >= 2
            and (xy[0, 0] - lo) ** 2 + (xy[0, 1] - la) ** 2
            > (xy[-1, 0] - lo) ** 2 + (xy[-1, 1] - la) ** 2
        ):
            xy = xy[::-1]
        lons.append(xy[:, 0])
        lats.append(xy[:, 1])
        offsets.append(offsets[-1] + len(xy))
    return np.asarray(offsets, dtype="int64"), np.concatenate(lats), np.concatenate(lons)


def clean_network(
    n_nodes: int, edges: pd.DataFrame, excluded: set[str]
) -> tuple[np.ndarray, pd.DataFrame]:
    """제외 도로·자기 고리를 빼고 최대 강연결 성분만 남긴다. (남은 노드 마스크, 새 번호·(u,v) 정렬·병렬 엣지 제거한 엣지 표).

    edges는 u, v(노드 위치 번호), length, highway 열이 필요하고 나머지 열은 그대로 따라간다.
    """
    keep = ~edges["highway"].isin(excluded) & (edges["u"] != edges["v"])
    log.info("excluded highways=%s edges %d -> %d", sorted(excluded), len(edges), int(keep.sum()))
    edges = edges[keep]
    adj = csr_matrix(
        (np.ones(len(edges)), (edges["u"].to_numpy(), edges["v"].to_numpy())),
        shape=(n_nodes, n_nodes),
    )
    _, comp = connected_components(adj, directed=True, connection="strong")
    in_big = comp == np.bincount(comp).argmax()
    edges = edges[in_big[edges["u"]] & in_big[edges["v"]]].copy()
    log.info("strong component nodes %d -> %d edges=%d", n_nodes, int(in_big.sum()), len(edges))
    new_idx = np.cumsum(in_big) - 1
    edges["u"] = new_idx[edges["u"].to_numpy()]
    edges["v"] = new_idx[edges["v"].to_numpy()]
    edges = (
        edges.sort_values(["u", "v", "length"]).drop_duplicates(["u", "v"]).reset_index(drop=True)
    )
    log.info("dedup parallel edges -> %d", len(edges))
    return in_big, edges


def build_road_arrays(
    graphml_dir: str, out_dir: str, cfg: dict, gus: list[dict] | None = None
) -> dict:
    """구별 graphml → 서비스용 배열(nodes·edges parquet, 형상 npz). 제외 도로를 빼고 최대 강연결 성분만 둔다."""
    import osmnx as ox

    t0 = time.time()
    node_parts, edge_parts = [], []
    for f in sorted(Path(graphml_dir).glob("*.graphml")):
        G = ox.load_graphml(f)
        n, e = ox.graph_to_gdfs(G)
        node_parts.append(pd.DataFrame(n[["y", "x"]]))
        e = pd.DataFrame(e.reset_index())
        cols = ["u", "v", "length", "highway", "name", "oneway", "geometry"]
        edge_parts.append(e[[c for c in cols if c in e.columns]])
        log.info("load %s nodes=%d edges=%d", f.name, len(n), len(e))
        del G, n, e
    if not node_parts:
        raise FileNotFoundError(f"graphml 없음: {graphml_dir} (--download 먼저)")
    nodes = pd.concat(node_parts)
    nodes = nodes[~nodes.index.duplicated()]
    edges = pd.concat(edge_parts, ignore_index=True)
    log.info("merged nodes=%d edges=%d sec=%.1f", len(nodes), len(edges), time.time() - t0)

    edges["highway"] = edges["highway"].map(_first)
    osm_ids = nodes.index.to_numpy()
    pos = pd.Series(np.arange(len(osm_ids)), index=osm_ids)
    edges["u"] = pos.reindex(edges["u"]).to_numpy()
    edges["v"] = pos.reindex(edges["v"]).to_numpy()
    edges = edges.dropna(subset=["u", "v"])
    edges["u"] = edges["u"].astype("int64")
    edges["v"] = edges["v"].astype("int64")
    excluded = set(cfg["road"]["excluded_highways"])
    in_big, edges = clean_network(len(nodes), edges, excluded)
    nodes = nodes[in_big]

    lat = nodes["y"].to_numpy(dtype="float64")
    lon = nodes["x"].to_numpy(dtype="float64")
    node_df = pd.DataFrame(
        {
            "node_idx": np.arange(len(nodes)),
            "osm_id": nodes.index.to_numpy(),
            "lat": lat,
            "lon": lon,
        }
    )
    node_df["gu"] = _assign_gu(lat, lon, gus) if gus else ""
    u = edges["u"].to_numpy()
    edge_df = pd.DataFrame(
        {
            "u": u,
            "v": edges["v"].to_numpy(),
            "length_m": edges["length"].to_numpy(dtype="float64"),
            "highway": edges["highway"].to_numpy(),
            "road_name": edges["name"].map(_first).to_numpy(),
            "oneway": edges["oneway"].map(lambda x: str(x).lower() == "true").to_numpy(),
        }
    )
    off, glat, glon = _geometry_arrays(list(edges["geometry"]), lat[u], lon[u])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    node_df.to_parquet(out / NODES_FILE, index=False)
    edge_df.to_parquet(out / EDGES_FILE, index=False)
    np.savez_compressed(out / GEOM_FILE, offsets=off, lat=glat, lon=glon)
    meta = {
        "nodes": len(node_df),
        "edges": len(edge_df),
        "excluded_highways": sorted(excluded),
        "nodes_without_gu": int((node_df["gu"] == "").sum()),
        "source": str(graphml_dir),
    }
    (out / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    log.info("built %s sec=%.1f", meta, time.time() - t0)
    return meta


class RoadGraph:
    """서비스용 도로망(osmnx 없음): scipy CSR 거리·시간 그래프와 cKDTree 최근접 노드.

    엣지는 (u, v) 순으로 정렬돼 있어야 하며 같은 (u, v) 중복이 없어야 한다.
    """

    def __init__(
        self,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
        cfg: dict,
        geom: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ):
        self.cfg = cfg
        rcfg = cfg["road"]
        self.n = len(nodes)
        self.lat = nodes["lat"].to_numpy(dtype="float64")
        self.lon = nodes["lon"].to_numpy(dtype="float64")
        self.u = edges["u"].to_numpy(dtype="int64")
        self.v = edges["v"].to_numpy(dtype="int64")
        keys = self.u * self.n + self.v
        if len(keys) > 1 and not (np.diff(keys) > 0).all():
            raise ValueError("엣지가 (u, v) 순으로 정렬돼 있지 않거나 중복이 있다")
        self.keys = keys
        self.length_m = np.maximum(edges["length_m"].to_numpy(dtype="float64"), MIN_LENGTH_M)
        self.highway = edges["highway"].to_numpy()
        self.road_name = edges["road_name"].fillna("").to_numpy()
        speeds = cfg["default_speed_kmh"]
        self.base_kmh = np.array(
            [float(speeds.get(h, speeds["other"])) for h in self.highway], dtype="float64"
        )
        gu_node = nodes["gu"].fillna("").to_numpy() if "gu" in nodes else np.full(self.n, "")
        self.gu_names = sorted({g for g in gu_node if g})
        gu_pos = {g: i for i, g in enumerate(self.gu_names)}
        node_gu_idx = np.array([gu_pos.get(g, -1) for g in gu_node], dtype="int64")
        self.edge_gu = np.where(node_gu_idx[self.u] >= 0, node_gu_idx[self.u], node_gu_idx[self.v])
        self.geom = geom
        self.max_snap_m = float(rcfg["max_snap_m"])
        self.access_speed_kmh = float(rcfg["access_speed_kmh"])
        self.cong_clip = tuple(rcfg["cong_clip"])
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(self.u, minlength=self.n))])
        self.rev_perm = np.lexsort((self.u, self.v))
        self.rev_indptr = np.concatenate([[0], np.cumsum(np.bincount(self.v, minlength=self.n))])
        self._dist_rev = self._rev_csr(self.length_m)
        self._xy = self._project(self.lat, self.lon)
        self._tree = cKDTree(self._xy)
        self._w_cache: OrderedDict = OrderedDict()
        self._tree_cache: OrderedDict = OrderedDict()
        self._w_size = int(rcfg["cache"]["time_weights"])
        self._tree_size = int(rcfg["cache"]["trees"])
        self.center_ids: list[str] = []
        self.center_lat = np.zeros(0)
        self.center_lon = np.zeros(0)
        self.center_node = np.zeros(0, dtype="int64")
        self.center_access_m = np.zeros(0)

    @classmethod
    def load(cls, road_dir: str, cfg: dict) -> "RoadGraph":
        """build_road_arrays가 만든 디렉터리를 읽는다."""
        d = Path(road_dir)
        nodes = pd.read_parquet(d / NODES_FILE)
        edges = pd.read_parquet(d / EDGES_FILE)
        z = np.load(d / GEOM_FILE)
        g = cls(nodes, edges, cfg, (z["offsets"], z["lat"], z["lon"]))
        log.info("road graph loaded nodes=%d edges=%d", g.n, len(g.u))
        return g

    @staticmethod
    def _project(lat, lon) -> np.ndarray:
        """위경도 → 서울 기준 평면 근사(m). 최근접 탐색용."""
        lat = np.asarray(lat, dtype="float64")
        lon = np.asarray(lon, dtype="float64")
        return np.column_stack(
            [
                (lon - 127.0) * M_PER_DEG_LON * np.cos(np.radians(REF_LAT)),
                (lat - REF_LAT) * M_PER_DEG_LAT,
            ]
        )

    def _rev_csr(self, data: np.ndarray) -> csr_matrix:
        """엣지 값 배열로 역방향(전치) CSR을 만든다."""
        p = self.rev_perm
        return csr_matrix((data[p], self.u[p], self.rev_indptr), shape=(self.n, self.n))

    def nearest_node(self, lat: float, lon: float) -> tuple[int, float]:
        """가장 가까운 노드 번호와 진입 거리(m)."""
        d, i = self._tree.query(self._project([lat], [lon])[0])
        return int(i), float(d)

    def register_centers(self, centers: pd.DataFrame) -> list[str]:
        """센터 좌표표(center_id, lat, lon)를 노드에 붙인다. 허용 거리 밖 센터는 빼고 id를 돌려준다."""
        d, i = self._tree.query(self._project(centers["lat"].to_numpy(), centers["lon"].to_numpy()))
        ok = d <= self.max_snap_m
        dropped = centers.loc[~ok, "center_id"].tolist()
        if dropped:
            log.warning("도로망에서 %.0fm 넘게 떨어진 센터 제외: %s", self.max_snap_m, dropped)
        c = centers[ok]
        self.center_ids = c["center_id"].tolist()
        self.center_lat = c["lat"].to_numpy(dtype="float64")
        self.center_lon = c["lon"].to_numpy(dtype="float64")
        self.center_node = i[ok].astype("int64")
        self.center_access_m = d[ok].astype("float64")
        return dropped

    def time_weights(
        self,
        bin_key,
        cong_fn: Callable[[str], float],
        contra_penalty: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """시간 bin의 엣지별 (이동 초, 구 정체 지수). 같은 bin은 캐시한다.

        속도 = 도로 등급 기본 속도 × 엣지가 속한 구의 cong_idx(제한 범위 적용). 구 불명은 1.
        contra_penalty는 긴급자동차 특례(역방향 통행) 자리로, 아직 구현하지 않았다.
        """
        if contra_penalty is not None:
            raise NotImplementedError("긴급자동차 특례(역방향 페널티)는 이번 범위가 아니다")
        hit = self._w_cache.get(bin_key)
        if hit is not None:
            self._w_cache.move_to_end(bin_key)
            return hit
        lo, hi = self.cong_clip
        cong = np.array(
            [float(np.clip(cong_fn(g), lo, hi)) for g in self.gu_names] + [1.0], dtype="float64"
        )
        ratio = cong[self.edge_gu]  # -1 → 마지막(1.0)
        seconds = self.length_m / (self.base_kmh * ratio / 3.6)
        self._w_cache[bin_key] = (seconds, ratio)
        if len(self._w_cache) > self._w_size:
            self._w_cache.popitem(last=False)
        return seconds, ratio

    def _tree_from(
        self, key: tuple, make_csr: Callable[[], csr_matrix], node: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """역방향 그래프 단일 출발 dijkstra(LRU 캐시). 결과 (dist[x → node], 다음 노드)."""
        hit = self._tree_cache.get(key)
        if hit is not None:
            self._tree_cache.move_to_end(key)
            return hit
        dist, pred = dijkstra(make_csr(), directed=True, indices=node, return_predecessors=True)
        self._tree_cache[key] = (dist, pred)
        if len(self._tree_cache) > self._tree_size:
            self._tree_cache.popitem(last=False)
        return dist, pred

    def dist_tree(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """모든 노드에서 node까지 도로 거리(m)와 경로상 다음 노드."""
        return self._tree_from(("dist", node), lambda: self._dist_rev, node)

    def time_tree(self, node: int, bin_key, cong_fn: Callable[[str], float]):
        """모든 노드에서 node까지 이동 시간(초)과 경로상 다음 노드."""

        def make() -> csr_matrix:
            return self._rev_csr(self.time_weights(bin_key, cong_fn)[0])

        return self._tree_from(("time", bin_key, node), make, node)

    def edge_index(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(a → b) 엣지 번호 배열."""
        return np.searchsorted(self.keys, a * self.n + b)

    def edge_coords(self, e: int) -> list[list[float]]:
        """엣지 형상 [[lat, lon], ...]. 형상이 없으면 두 노드를 직선으로."""
        if self.geom is not None:
            off, glat, glon = self.geom
            s, t = off[e], off[e + 1]
            return [[float(a), float(b)] for a, b in zip(glat[s:t], glon[s:t])]
        a, b = self.u[e], self.v[e]
        return [[self.lat[a], self.lon[a]], [self.lat[b], self.lon[b]]]


def main() -> None:
    """CLI: python -m src.spatial.graph --download | --build."""
    from src.spatial.geocode import load_gu_polygons

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml("configs/routing.yaml")
    gus = load_gu_polygons(load_yaml("configs/system.yaml")["paths"]["gu_geojson_js"])
    if args.download:
        download_drive_graph(
            cfg["road"]["graphml_dir"],
            gus,
            cfg["road"].get("overpass_url"),
            cfg["road"]["overpass_timeout_s"],
        )
    if args.build:
        build_road_arrays(cfg["road"]["graphml_dir"], cfg["road"]["graph_dir"], cfg, gus)


if __name__ == "__main__":
    main()
