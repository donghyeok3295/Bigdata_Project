"""경로 기반 이동 시간 피처 route_eta_min / route_eta_spread / route_missing (D-026 3번, C단계).

학습(전 행 배치)과 서비스(한 건)가 같은 함수를 쓴다.

흐름: 신고 시각 t -> 시간 키 (date_b, h_b, dt_b) = route_key(t) -> 역추적 후보 K개(Backtracker)
      -> (센터, dt_b, h_b) 평소 속도 시간 최단 트리 -> 후보까지 경로 -> 단위(링크·구) 분해
      -> bin_coefficients(실제 시각 속도) -> ETA_k = access + sum(len*a + t0*b) -> 평균·p90-p10.

경로는 평소 속도로만 정하고, 실제 시각 속도는 그 경로 위에서 시간을 합하는 데만 쓴다(재탐색 없음).
라벨 열은 읽지 않는다(입력 열 화이트리스트). 평소 속도(link_norm·speed_norm)는 학습 기간만 쓴다.
"""

import argparse
import hashlib
import json
import logging
import subprocess
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from src.models.features import load_holidays, load_yaml
from src.spatial.backtrack import Backtracker
from src.spatial.graph import RoadGraph
from src.traffic.congestion import (
    HOUR_RE,
    OFFDAY,
    WEEKDAY,
    day_type,
    last_complete_hour,
)
from src.traffic.links import read_link_norm_manifest

log = logging.getLogger(__name__)

CFG_PATH = "configs/route_features.yaml"
ROUTING_PATH = "configs/routing.yaml"
DATA_PATH = "configs/data.yaml"
SYSTEM_PATH = "configs/system.yaml"
DT_NAMES = (WEEKDAY, OFFDAY)
KIND_LIVE, KIND_NORM, KIND_BASE = 1, 2, 3
MISS_OK, MISS_DIST, MISS_CENTER, MISS_BAND = 0, 1, 2, 3
FEATURE_COLS = ["route_eta_min", "route_eta_spread", "route_missing"]
DIAG_COLS = [
    "n_cand", "jur_fallback", "miss_reason", "share_live", "share_norm", "share_base",
    "eta_typ_min", "combo_id",
]  # fmt: skip
SPLITS = ("train", "valid", "calib")


# ---------------------------------------------------------------------------
# 시간 키
# ---------------------------------------------------------------------------
def route_key(t: pd.Timestamp, holidays: set[date]) -> tuple[date, int, str]:
    """신고 시각 t의 시간 키 (date_b, h_b, dt_b): 직전 완결 시간 bin과 그 날짜의 요일유형. 학습·서비스 공용."""
    d, h = last_complete_hour(t)
    return d, h, day_type(d, holidays)


def route_keys(ts: pd.Series, holidays: set[date]) -> pd.DataFrame:
    """route_key의 배치판. 열 date_b(datetime64[D]), h_b(int8, 1~24), dt_b(int8, 0=weekday 1=offday)."""
    t = pd.to_datetime(ts).reset_index(drop=True)
    mid = t.dt.hour == 0
    day = t.dt.normalize() - pd.to_timedelta(mid.astype(int), unit="D")
    off = (day.dt.weekday >= 5) | day.dt.date.isin(holidays)
    return pd.DataFrame(
        {
            "date_b": day.to_numpy().astype("datetime64[D]"),
            "h_b": t.dt.hour.where(~mid, 24).to_numpy().astype("int8"),
            "dt_b": off.to_numpy().astype("int8"),
        }
    )


# ---------------------------------------------------------------------------
# 도로망 위 링크·구 문맥
# ---------------------------------------------------------------------------
def load_edge_links(path: str, n_edges: int) -> np.ndarray:
    """엣지별 TOPIS 링크 id(없으면 -1). is_best 동점은 angle_deg 작은 쪽, 다음 link_id 작은 쪽."""
    pairs = pd.read_parquet(path, columns=["edge_idx", "link_id", "angle_deg", "is_best"])
    best = pairs[pairs["is_best"]].sort_values(["edge_idx", "angle_deg", "link_id"])
    best = best.drop_duplicates("edge_idx")
    out = np.full(n_edges, -1, dtype="int64")
    out[best["edge_idx"].to_numpy()] = best["link_id"].to_numpy()
    return out


def edge_gu_index(
    u: np.ndarray, v: np.ndarray, node_sgg: np.ndarray, gu_names: Sequence[str]
) -> np.ndarray:
    """엣지별 ③에 쓰는 구 번호. 시작 노드의 sgg_b, 비었으면 끝 노드. 서울 밖(이름이 목록에 없음)은 len(gu_names)."""
    pos = {g: i for i, g in enumerate(gu_names)}
    none = len(gu_names)

    def blank(x) -> bool:
        return x is None or (isinstance(x, float) and np.isnan(x)) or x == ""

    name = np.asarray(node_sgg, dtype=object)
    miss = np.array([blank(x) for x in name])
    idx = np.array([pos.get(x, none) for x in name], dtype="int64")
    return np.where(~miss[u], idx[u], idx[v])


def build_link_gu(speed_dir: str, years: Sequence[int]) -> pd.DataFrame:
    """링크별 TOPIS 권역구분 최빈값(학습 연도만). 열 link_id, gu."""
    parts = [
        pd.read_parquet(Path(speed_dir) / f"speed_{y}.parquet", columns=["링크아이디", "권역구분"])
        .drop_duplicates()
        .rename(columns={"링크아이디": "link_id", "권역구분": "gu"})
        for y in years
    ]
    d = pd.concat(parts, ignore_index=True)
    cnt = d.groupby(["link_id", "gu"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(["link_id", "n", "gu"], ascending=[True, False, True])
    return cnt.drop_duplicates("link_id")[["link_id", "gu"]].reset_index(drop=True)


@dataclass
class LinkContext:
    """경로 시간 계산에 필요한 정적 배열(도로망 엣지·링크·구·단위). 학습·서비스 공용."""

    link_ids: np.ndarray  # (Lp,) 링크 id, 정렬
    link_gu: np.ndarray  # (Lp,) ②에 쓰는 구 번호(없으면 G)
    norm: np.ndarray  # (2, 24, Lp) 링크 평소 속도(float32, 없으면 NaN)
    edge_link: np.ndarray  # (E,) 링크 위치(없으면 -1)
    edge_unit: np.ndarray  # (E,) 단위 번호
    unit_link: np.ndarray  # (U,) 단위의 링크 위치(미매칭 -1)
    unit_gu: np.ndarray  # (U,) 단위의 ③ 구 번호
    base_kmh: np.ndarray  # (E,) 등급 기본 속도
    gu_names: list[str]
    holidays: frozenset
    speed_clip: tuple[float, float]
    cong_clip: tuple[float, float]
    link_norm_years: list[int]

    @property
    def n_units(self) -> int:
        """단위 개수."""
        return len(self.unit_link)


def grade_speeds(g: RoadGraph, routing: dict, route_cfg: dict) -> np.ndarray:
    """엣지별 등급 기본 속도. route.grade_speed_kmh(D9)가 있는 등급은 그 값, 없으면 routing.yaml 제안값."""
    base = dict(routing["default_speed_kmh"])
    base.update({k: float(v) for k, v in (route_cfg.get("grade_speed_kmh") or {}).items()})
    return np.array([float(base.get(h, base["other"])) for h in g.highway], dtype="float64")


def build_context(
    g: RoadGraph,
    node_sgg: np.ndarray,
    edge_link_id: np.ndarray,
    link_gu: Mapping[int, str],
    link_norm: pd.DataFrame,
    gu_names: Sequence[str],
    holidays: set[date],
    routing: dict,
    route_cfg: dict,
    link_norm_years: Sequence[int] = (),
) -> LinkContext:
    """엣지·링크·구 배열과 단위 표를 만든다. 단위 = (링크 위치 또는 -1, ③ 구 번호) 쌍."""
    gu_names = list(gu_names)
    n_gu = len(gu_names)
    link_ids = np.unique(edge_link_id[edge_link_id >= 0])
    edge_link = np.where(edge_link_id >= 0, np.searchsorted(link_ids, edge_link_id), -1)
    pos = {gname: i for i, gname in enumerate(gu_names)}
    lgu = np.array([pos.get(link_gu.get(int(x)), n_gu) for x in link_ids], dtype="int64")
    norm = np.full((2, 24, len(link_ids)), np.nan, dtype="float32")
    ln = link_norm[link_norm["link_id"].isin(set(link_ids.tolist()))]
    code = ln["day_type"].map({n: i for i, n in enumerate(DT_NAMES)}).to_numpy()
    norm[code, ln["hour"].to_numpy() - 1, np.searchsorted(link_ids, ln["link_id"].to_numpy())] = ln[
        "norm_kmh"
    ].to_numpy(dtype="float32")
    e_gu = edge_gu_index(g.u, g.v, node_sgg, gu_names)
    key = (edge_link + 1) * (n_gu + 1) + e_gu
    uniq, edge_unit = np.unique(key, return_inverse=True)
    return LinkContext(
        link_ids=link_ids,
        link_gu=lgu,
        norm=norm,
        edge_link=edge_link,
        edge_unit=edge_unit.astype("int32"),
        unit_link=(uniq // (n_gu + 1) - 1).astype("int64"),
        unit_gu=(uniq % (n_gu + 1)).astype("int64"),
        base_kmh=grade_speeds(g, routing, route_cfg),
        gu_names=gu_names,
        holidays=frozenset(holidays),
        speed_clip=tuple(float(x) for x in route_cfg["speed_clip_kmh"]),
        cong_clip=tuple(float(x) for x in routing["road"]["cong_clip"]),
        link_norm_years=[int(y) for y in link_norm_years],
    )


def typical_edge_seconds(g: RoadGraph, ctx: LinkContext, dt: int, h: int) -> np.ndarray:
    """(요일유형 코드, 시)의 엣지별 평소 이동 초. 링크 평소 속도(자름)가 있으면 그 값, 없으면 등급 기본 속도."""
    kmh = ctx.base_kmh.copy()
    m = ctx.edge_link >= 0
    nv = ctx.norm[dt, h - 1, ctx.edge_link[m]].astype("float64")
    ok = np.isfinite(nv)
    sub = np.flatnonzero(m)[ok]
    kmh[sub] = np.clip(nv[ok], *ctx.speed_clip)
    return g.length_m / (kmh / 3.6)


# ---------------------------------------------------------------------------
# 속도 원천
# ---------------------------------------------------------------------------
class SpeedSource:
    """실제 시각 속도 원천 인터페이스. link_speed(dates, h)와 cong_gu(dates, h)는 모두 (날짜 수, ...) 배열."""

    link_applied = True

    def bind(self, ctx: LinkContext) -> None:
        """링크 순서·구 목록·공휴일을 알려준다."""
        self.link_ids = ctx.link_ids
        self.gu_names = ctx.gu_names
        self.holidays = ctx.holidays
        self._bound_key = (len(ctx.link_ids), len(ctx.gu_names))

    def check_dates(self, dates: Sequence[date]) -> None:
        """쓸 수 없는 날짜가 있으면 ValueError."""

    def link_speed(self, dates: Sequence[date], h: int) -> np.ndarray:
        """(n, Lp) float32 링크 속도, 없으면 NaN."""
        raise NotImplementedError

    def cong_gu(self, dates: Sequence[date], h: int) -> np.ndarray:
        """(n, G) float64 구 정체 지수 원값(hist/norm), 자료가 없으면 1.0."""
        raise NotImplementedError


def _hist_cube(hist: pd.DataFrame, gu_names: Sequence[str], start: date, n_days: int) -> np.ndarray:
    """speed_hist를 (일, 24, 구) float64 배열로 만든다. 없으면 NaN."""
    cube = np.full((n_days, 24, len(gu_names)), np.nan, dtype="float64")
    gi = pd.Index(list(gu_names)).get_indexer(hist["sgg"])
    di = (pd.to_datetime(hist["date"]) - pd.Timestamp(start)).dt.days.to_numpy()
    ok = (gi >= 0) & (di >= 0) & (di < n_days)
    cube[di[ok], hist["hour"].to_numpy()[ok].astype(int) - 1, gi[ok]] = hist[
        "speed_kmh"
    ].to_numpy()[ok]
    return cube


class HistoricalSpeedSource(SpeedSource):
    """학습·검증·보정 구간 원천: 링크 속도(연도별 캐시 행렬)와 구 정체 지수(speed_hist / speed_norm)."""

    def __init__(
        self,
        cfg: dict,
        years: Sequence[int],
        final_eval: bool = False,
        holidays: set[date] | None = None,
    ):
        system = load_yaml(SYSTEM_PATH)
        data = load_yaml(DATA_PATH)
        self.cfg, self.data, self.final_eval = cfg, data, final_eval
        self.years = sorted(int(y) for y in years)
        self.max_year = int(system["guard"]["max_year"])
        self._guard_years(self.years)
        self.start = date(self.years[0], 1, 1)
        self.n_days = (date(self.years[-1], 12, 31) - self.start).days + 1
        self._hist_src: pd.DataFrame | None = None
        self._cubes: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cong_ready = False
        if holidays is not None:
            self.holidays = frozenset(holidays)

    def _guard_years(self, years: Sequence[int]) -> None:
        bad = [y for y in years if y > self.max_year and not self.final_eval]
        if bad:
            raise ValueError(
                f"guard.max_year={self.max_year} 초과 연도 {bad}는 --final-eval에서만 쓴다"
            )

    def check_dates(self, dates: Sequence[date]) -> None:
        """원천이 담당하지 않는 연도나 guard를 넘는 연도가 있으면 ValueError."""
        ys = {d.year for d in dates}
        self._guard_years(sorted(ys))
        bad = sorted(ys - set(self.years))
        if bad:
            raise ValueError(f"속도 원천이 {self.years}만 담당한다. 요청 연도 {bad}")

    # -- 링크 속도
    def _cache_paths(self, year: int) -> tuple[Path, Path]:
        d = Path(self.cfg["paths"]["cache_dir"])
        return d / f"link_speed_{year}.npy", d / f"link_speed_{year}.json"

    def _src_file(self, year: int) -> Path:
        t = self.data["traffic"]
        return Path(t["speed_dir"]) / t["speed_file"].format(year=year)

    def _meta(self, year: int) -> dict:
        f = self._src_file(year)
        st = f.stat()
        h = hashlib.sha256(self.link_ids.tobytes()).hexdigest()[:16]
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "links": h, "year": year}

    def _year_cube(self, year: int) -> np.ndarray | None:
        hit = self._cubes.get(year)
        if hit is not None:
            self._cubes.move_to_end(year)
            return hit
        if not self._src_file(year).exists():
            if year < int(self.data["traffic"]["first_year"]):
                return None  # 속도 자료 시작(2019) 전 연도: 링크 속도 없음(2019-01-01 0시 신고의 전년 24시 bin)
            raise FileNotFoundError(self._src_file(year))
        npy, js = self._cache_paths(year)
        meta = self._meta(year)
        if npy.exists() and js.exists() and json.loads(js.read_text("utf-8")) == meta:
            cube = np.load(npy, mmap_mode="r")
        else:
            cube = self._build_year_cube(year, npy)
            js.write_text(json.dumps(meta), "utf-8")
        self._cubes[year] = cube
        while len(self._cubes) > 1:
            self._cubes.popitem(last=False)
        return cube

    def _build_year_cube(self, year: int, npy: Path) -> np.ndarray:
        """연도 wide 속도 파일 -> (일, 24, 링크) 캐시. 한 번에 한 시간 열씩 읽어 메모리를 아낀다."""
        t0 = time.time()
        f = self._src_file(year)
        names = pq.ParquetFile(f).schema_arrow.names
        hours = {c: int(HOUR_RE.match(c).group(1)) for c in names if HOUR_RE.match(c)}
        assert sorted(hours.values()) == list(range(1, 25)), "시간 컬럼이 01~24시 전부가 아니다"
        ids = pq.read_table(f, columns=["일자", "링크아이디"]).to_pandas()
        ymd = pd.to_datetime(ids["일자"].astype(str), format="%Y%m%d")
        li = np.searchsorted(self.link_ids, ids["링크아이디"].to_numpy())
        li = np.minimum(li, len(self.link_ids) - 1)
        keep = self.link_ids[li] == ids["링크아이디"].to_numpy()
        dup = pd.DataFrame({"l": li[keep], "d": ymd[keep].to_numpy()}).duplicated().any()
        if dup:
            raise ValueError(f"{f}: 같은 링크·날짜가 중복돼 있다")
        n_days = (date(year, 12, 31) - date(year, 1, 1)).days + 1
        npy.parent.mkdir(parents=True, exist_ok=True)
        cube = np.lib.format.open_memmap(
            npy, mode="w+", dtype="float32", shape=(n_days, 24, len(self.link_ids))
        )
        cube[:] = np.nan
        di = (ymd - pd.Timestamp(year, 1, 1)).dt.days.to_numpy()
        for col, h in hours.items():
            vals = pq.read_table(f, columns=[col]).column(0).to_numpy(zero_copy_only=False)
            cube[di[keep], h - 1, li[keep]] = vals[keep].astype("float32")
        cube.flush()
        log.info("link_speed cache %d rows=%d kept=%d sec=%.1f", year, len(ids), int(keep.sum()),
                 time.time() - t0)  # fmt: skip
        return np.load(npy, mmap_mode="r")

    def link_speed(self, dates: Sequence[date], h: int) -> np.ndarray:
        """(n, Lp) float32. 날짜가 파일에 없으면 그 행은 NaN."""
        self.check_dates(dates)
        out = np.empty((len(dates), len(self.link_ids)), dtype="float32")
        years = np.array([d.year for d in dates])
        for y in np.unique(years):
            sel = np.flatnonzero(years == y)
            cube = self._year_cube(int(y))
            if cube is None:
                out[sel] = np.nan
                continue
            di = np.array([(dates[i] - date(int(y), 1, 1)).days for i in sel])
            out[sel] = cube[di, h - 1, :]
        return out

    # -- 구 정체 지수
    def _prepare_cong(self) -> None:
        ref = self.data["ref"]
        hist = pd.read_parquet(ref["speed_hist"])
        if self.final_eval:
            test = pd.read_parquet(self.data["final"]["test_speed_hist"])
            hist = pd.concat([hist, test], ignore_index=True)
        years = pd.to_datetime(hist["date"]).dt.year
        hist = hist[years.isin(self.years)]
        self._hist = _hist_cube(hist, self.gu_names, self.start, self.n_days)
        norm = pd.read_parquet(ref["speed_norm"])
        n = np.full((2, 24, len(self.gu_names)), np.nan, dtype="float64")
        ci = norm["day_type"].map({k: i for i, k in enumerate(DT_NAMES)}).to_numpy()
        gi = pd.Index(self.gu_names).get_indexer(norm["sgg"])
        ok = gi >= 0
        n[ci[ok], norm["hour"].to_numpy()[ok].astype(int) - 1, gi[ok]] = norm[
            "norm_kmh"
        ].to_numpy()[ok]
        self._norm = n
        self._cong_ready = True

    def cong_gu(self, dates: Sequence[date], h: int) -> np.ndarray:
        """cong_idx_at과 같은 규칙(hist/norm, 자료 없거나 norm<=0이면 1)의 구별 지수."""
        self.check_dates(dates)
        if not self._cong_ready:
            self._prepare_cong()
        di = np.array([(d - self.start).days for d in dates])
        hol = set(self.holidays)
        dt = np.array([DT_NAMES.index(day_type(d, hol)) for d in dates])
        hist = self._hist[di, h - 1, :]
        norm = self._norm[dt, h - 1, :]
        ok = np.isfinite(hist) & (norm > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok, hist / norm, 1.0)


class ReplaySpeedSource(HistoricalSpeedSource):
    """재생 모드 원천: 링크 속도는 link_replay.parquet(재생 구간만), 구 정체 지수는 과거 원천과 같다."""

    def __init__(self, cfg: dict, holidays: set[date] | None = None):
        system = load_yaml(SYSTEM_PATH)
        start, end = (pd.Timestamp(s) for s in system["replay"]["window"])
        super().__init__(cfg, range(start.year, end.year + 1), False, holidays)
        self._replay: tuple[np.ndarray, np.ndarray] | None = None

    def _load_replay(self) -> tuple[np.ndarray, np.ndarray]:
        if self._replay is not None:
            return self._replay
        d = pd.read_parquet(self.data["ref"]["link_replay"])
        li = np.minimum(
            np.searchsorted(self.link_ids, d["link_id"].to_numpy()), len(self.link_ids) - 1
        )
        keep = self.link_ids[li] == d["link_id"].to_numpy()
        days = np.sort(pd.to_datetime(d["date"]).unique())
        di = np.searchsorted(days, pd.to_datetime(d["date"]).to_numpy())
        cube = np.full((len(days), 24, len(self.link_ids)), np.nan, dtype="float32")
        for h in range(1, 25):
            cube[di[keep], h - 1, li[keep]] = d[f"h{h:02d}"].to_numpy(dtype="float32")[keep]
        self._replay = (days.astype("datetime64[D]"), cube)
        return self._replay

    def link_speed(self, dates: Sequence[date], h: int) -> np.ndarray:
        """재생 파일의 링크 속도. 파일에 없는 날짜는 NaN."""
        self.check_dates(dates)
        days, cube = self._load_replay()
        out = np.full((len(dates), len(self.link_ids)), np.nan, dtype="float32")
        want = np.array(dates, dtype="datetime64[D]")
        pos = np.minimum(np.searchsorted(days, want), len(days) - 1)
        ok = days[pos] == want
        out[ok] = cube[pos[ok], h - 1, :]
        return out


class LiveSpeedSource(SpeedSource):
    """실시간 원천(D6): 링크 속도는 쓰지 않는다(② 이하). 구 정체 지수는 {구: 지수}로 받는다. link_applied=False."""

    link_applied = False

    def __init__(self, cong_by_gu: Mapping[str, float] | None = None):
        self.cong_by_gu = dict(cong_by_gu or {})

    def link_speed(self, dates: Sequence[date], h: int) -> np.ndarray:
        """링크 속도 없음(전부 NaN)."""
        return np.full((len(dates), len(self.link_ids)), np.nan, dtype="float32")

    def cong_gu(self, dates: Sequence[date], h: int) -> np.ndarray:
        """들어온 구별 지수, 없는 구는 1."""
        row = [float(self.cong_by_gu.get(g, 1.0)) for g in self.gu_names]
        return np.tile(np.array(row, dtype="float64"), (len(dates), 1))


# ---------------------------------------------------------------------------
# 단위 계수와 ETA
# ---------------------------------------------------------------------------
@dataclass
class BinCoef:
    """(날짜, 시) bin마다 단위별 계수. ETA(초) = sum(len_m*A + t0_s*B). KIND 1=①링크 속도 2=②평소×지수 3=③등급."""

    A: np.ndarray
    B: np.ndarray
    KIND: np.ndarray


def bin_coefficients(ctx: LinkContext, src: SpeedSource, dates: Sequence[date], h: int) -> BinCoef:
    """날짜 목록(시 h 고정)의 단위 계수 (A, B, KIND). 학습·서비스 공용 유일 구현.

    속도 우선순위: ① clip(v_L(date,h)) -> ② clip(link_norm(L,dt,h) x clip(cong(gu_L))) -> ③ 등급 기본 속도 x clip(cong(gu_e)).
    ①②는 길이 계수 A=3.6/속도, ③은 평소 초 계수 B=1/clip(cong)이다(평소 초 t0는 등급 기본 속도 기준).
    """
    nd = len(dates)
    smin, smax = ctx.speed_clip
    hol = set(ctx.holidays)
    dts = np.array([DT_NAMES.index(day_type(d, hol)) for d in dates])
    cong = np.clip(src.cong_gu(dates, h).astype("float64"), *ctx.cong_clip)
    cong = np.concatenate([cong, np.ones((nd, 1))], axis=1)  # 마지막 열 = 서울 밖·구 불명
    v1 = np.clip(src.link_speed(dates, h).astype("float64"), smin, smax)
    norm = ctx.norm[dts, h - 1, :].astype("float64")
    v2 = np.clip(norm * cong[:, ctx.link_gu], smin, smax)
    has1, has2 = np.isfinite(v1), np.isfinite(v2)
    speed = np.where(has1, v1, v2)
    kind = np.where(has1, KIND_LIVE, np.where(has2, KIND_NORM, KIND_BASE)).astype("int8")
    ul = ctx.unit_link
    m = ul >= 0
    n_u = ctx.n_units
    A = np.zeros((nd, n_u))
    KIND = np.full((nd, n_u), KIND_BASE, dtype="int8")
    sub, ksub = speed[:, ul[m]], kind[:, ul[m]]
    ok = ksub != KIND_BASE
    with np.errstate(invalid="ignore", divide="ignore"):
        A[:, m] = np.where(ok, 3.6 / sub, 0.0)
    KIND[:, m] = ksub
    B = np.where(KIND == KIND_BASE, 1.0 / cong[:, ctx.unit_gu], 0.0)
    return BinCoef(A, B, KIND)


@dataclass
class PathUnits:
    """경로 묶음의 단위 분해(CSR). 경로 i의 단위는 [ptr[i], ptr[i+1])."""

    ptr: np.ndarray
    unit: np.ndarray
    len_m: np.ndarray
    t0_s: np.ndarray
    access_s: np.ndarray  # (n,) 센터 진입 초
    t0_total: np.ndarray  # (n,) 경로 평소 이동 초(진입 제외)

    @property
    def n(self) -> int:
        """경로 개수."""
        return len(self.ptr) - 1

    @staticmethod
    def concat(parts: Sequence["PathUnits"]) -> "PathUnits":
        """여러 묶음을 이어 붙인다(경로 번호는 앞 묶음 뒤로 밀린다)."""
        ptrs, off = [np.zeros(1, dtype="int64")], 0
        for p in parts:
            ptrs.append(p.ptr[1:] + off)
            off += int(p.ptr[-1])
        cat = np.concatenate
        return PathUnits(
            cat(ptrs), cat([p.unit for p in parts]), cat([p.len_m for p in parts]),
            cat([p.t0_s for p in parts]), cat([p.access_s for p in parts]),
            cat([p.t0_total for p in parts]),
        )  # fmt: skip


def eta_seconds(
    pu: PathUnits, path_idx: np.ndarray, coef: BinCoef, bin_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """행(n) x 후보(K)의 ETA(초)와 행별 ①②③ 길이 합(n, 3).

    path_idx(n, K): 경로 번호, bin_idx(n): coef 행 번호. ETA = access + sum(len*A + t0*B).
    """
    n, k = path_idx.shape
    flat = path_idx.ravel()
    cnt = pu.ptr[flat + 1] - pu.ptr[flat]
    total = int(cnt.sum())
    seg = np.repeat(np.arange(n * k), cnt)
    start = np.cumsum(cnt) - cnt
    pos = np.arange(total) - np.repeat(start, cnt) + np.repeat(pu.ptr[flat], cnt)
    unit = pu.unit[pos]
    ln = pu.len_m[pos].astype("float64")
    t0 = pu.t0_s[pos].astype("float64")
    brow = np.repeat(bin_idx, k)[seg]
    val = ln * coef.A[brow, unit] + t0 * coef.B[brow, unit]
    eta = np.bincount(seg, weights=val, minlength=n * k) + pu.access_s[flat]
    kind = coef.KIND[brow, unit].astype("int64") - 1
    row = seg // k
    len_kind = np.bincount(row * 3 + kind, weights=ln, minlength=n * 3).reshape(n, 3)
    return eta.reshape(n, k), len_kind


def summarize(eta_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ETA(초, n x K) -> (평균 분, p90-p10 분). 백분위는 선형 보간(np.percentile 기본)."""
    m = np.asarray(eta_s, dtype="float64") / 60.0
    p10, p90 = np.percentile(m, [10, 90], axis=1)
    return m.mean(axis=1), p90 - p10


class RouteUnits:
    """(센터, 요일유형, 시)별 평소 속도 시간 최단 트리(LRU 캐시)와 경로 단위 분해."""

    def __init__(
        self, g: RoadGraph, ctx: LinkContext, tree_cache: int = 64, dtype: str = "float64"
    ):
        self.g, self.ctx, self.dtype = g, ctx, np.dtype(dtype)
        self._cidx = {c: i for i, c in enumerate(g.center_ids)}
        self._trees: OrderedDict = OrderedDict()
        self._w: OrderedDict = OrderedDict()
        self._size = int(tree_cache)
        self.access_mps = g.access_speed_kmh / 3.6

    def weights(self, dt: int, h: int) -> np.ndarray:
        """(dt, h)의 엣지별 평소 이동 초(캐시)."""
        hit = self._w.get((dt, h))
        if hit is None:
            hit = typical_edge_seconds(self.g, self.ctx, dt, h)
            self._w[(dt, h)] = hit
            while len(self._w) > 4:
                self._w.popitem(last=False)
        return hit

    def tree(self, center_id: str, dt: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """센터에서 모든 노드로 가는 시간 최단 트리 (predecessor, 노드로 들어오는 엣지 번호)."""
        key = (center_id, dt, h)
        hit = self._trees.get(key)
        if hit is not None:
            self._trees.move_to_end(key)
            return hit
        g = self.g
        i = self._cidx[center_id]
        mat = csr_matrix((self.weights(dt, h), g.v, g.indptr), shape=(g.n, g.n))
        _, pred = dijkstra(
            mat, directed=True, indices=int(g.center_node[i]), return_predecessors=True
        )
        pred_edge = np.full(g.n, -1, dtype="int64")
        ok = pred >= 0
        pred_edge[ok] = g.edge_index(pred[ok].astype("int64"), np.flatnonzero(ok))
        hit = (pred, pred_edge)
        self._trees[key] = hit
        while len(self._trees) > self._size:
            self._trees.popitem(last=False)
        return hit

    def access_seconds(self, center_id: str) -> float:
        """센터 좌표 -> 가장 가까운 도로 노드 진입 초."""
        return float(self.g.center_access_m[self._cidx[center_id]]) / self.access_mps

    def units_for(self, center_id: str, dt: int, h: int, nodes: np.ndarray) -> PathUnits:
        """센터에서 nodes(경로 i = nodes[i])까지 경로의 단위 분해. 같은 경로는 호출마다 같은 값이다."""
        g, ctx = self.g, self.ctx
        nodes = np.asarray(nodes, dtype="int64")
        pred, pred_edge = self.tree(center_id, dt, h)
        w = self.weights(dt, h)
        root = int(g.center_node[self._cidx[center_id]])
        cur = nodes.copy()
        pid = np.arange(len(nodes))
        pids, edges = [], []
        while True:
            act = cur != root
            if not act.any():
                break
            c = cur[act]
            e = pred_edge[c]
            if (e < 0).any():
                raise ValueError(f"센터 {center_id}에서 닿지 않는 노드가 있다")
            pids.append(pid[act])
            edges.append(e)
            cur[act] = pred[c]
        n_u = ctx.n_units
        access = self.access_seconds(center_id)
        n = len(nodes)
        if not pids:
            z = np.zeros(0, dtype=self.dtype)
            return PathUnits(np.zeros(n + 1, "int64"), np.zeros(0, "int32"), z, z,
                             np.full(n, access), np.zeros(n))  # fmt: skip
        p, e = np.concatenate(pids), np.concatenate(edges)
        key = p * n_u + ctx.edge_unit[e]
        uk, inv = np.unique(key, return_inverse=True)
        ln = np.bincount(inv, weights=g.length_m[e], minlength=len(uk))
        t0 = np.bincount(inv, weights=w[e], minlength=len(uk))
        ptr = np.zeros(n + 1, dtype="int64")
        np.cumsum(np.bincount(uk // n_u, minlength=n), out=ptr[1:])
        total = np.bincount(p, weights=w[e], minlength=n)
        return PathUnits(ptr, (uk % n_u).astype("int32"), ln.astype(self.dtype),
                         t0.astype(self.dtype), np.full(n, access), total)  # fmt: skip


# ---------------------------------------------------------------------------
# 단위 내보내기(서버 Spark 대조용)
# ---------------------------------------------------------------------------
class UnitSink:
    """경로·단위·후보 조합 표를 parquet에 이어 쓴다(units 폴더). 시(h)마다 한 번씩 write_hour."""

    def __init__(self, out_dir: str | Path, ctx: LinkContext):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.writers: dict[str, pq.ParquetWriter] = {}
        self.path_next = 0
        self.rows = {"paths": 0, "path_units": 0, "combos": 0}
        defs = pd.DataFrame(
            {
                "unit_id": np.arange(ctx.n_units, dtype="int32"),
                "link_id": np.where(ctx.unit_link >= 0, ctx.link_ids[np.maximum(ctx.unit_link, 0)], -1),
                "gu_e": [
                    ctx.gu_names[i] if i < len(ctx.gu_names) else "" for i in ctx.unit_gu
                ],
                "gu_link": [
                    (ctx.gu_names[ctx.link_gu[u]] if ctx.link_gu[u] < len(ctx.gu_names) else "")
                    if u >= 0 else ""
                    for u in ctx.unit_link
                ],
            }
        )  # fmt: skip
        defs.to_parquet(self.dir / "unit_defs.parquet", index=False)

    def _write(self, name: str, table: pa.Table) -> None:
        w = self.writers.get(name)
        if w is None:
            w = pq.ParquetWriter(self.dir / f"{name}.parquet", table.schema)
            self.writers[name] = w
        w.write_table(table)
        self.rows[name] += table.num_rows

    def write_hour(
        self,
        pu: PathUnits,
        meta: pd.DataFrame,
        combo_ids: np.ndarray,
        combo_paths: np.ndarray,
    ) -> int:
        """한 시간 대의 경로(meta: center_id, dt_b, h_b, node)·단위·후보 조합을 쓴다. 이 묶음의 경로 번호 시작값을 돌려준다."""
        base = self.path_next
        pid = base + np.arange(pu.n, dtype="int64")
        paths = meta.reset_index(drop=True).assign(
            path_id=pid, access_s=pu.access_s, t0_total_s=pu.t0_total
        )
        self._write("paths", pa.Table.from_pandas(paths, preserve_index=False))
        cnt = np.diff(pu.ptr)
        units = pd.DataFrame(
            {
                "path_id": np.repeat(pid, cnt),
                "unit_id": pu.unit,
                "len_m": pu.len_m.astype("float64"),
                "t0_s": pu.t0_s.astype("float64"),
            }
        )
        self._write("path_units", pa.Table.from_pandas(units, preserve_index=False))
        k = combo_paths.shape[1] if combo_paths.size else 0
        combos = pd.DataFrame(
            {
                "combo_id": np.repeat(combo_ids, k),
                "k": np.tile(np.arange(k, dtype="int16"), len(combo_ids)),
                "path_id": (base + combo_paths).ravel(),
            }
        )
        self._write("combos", pa.Table.from_pandas(combos, preserve_index=False))
        self.path_next += pu.n
        return base

    def close(self) -> dict:
        """파일을 닫고 표별 행 수를 돌려준다."""
        for w in self.writers.values():
            w.close()
        return dict(self.rows)


# ---------------------------------------------------------------------------
# 피처 계산기
# ---------------------------------------------------------------------------
def _is_int(d: float) -> bool:
    return float(d) == float(np.floor(d))


class RouteEta:
    """역추적 + 경로 단위 분해 + 속도 계수로 경로 피처를 만든다(학습 배치·서비스 한 건 공용)."""

    def __init__(
        self,
        bt: Backtracker,
        ctx: LinkContext,
        cfg: dict,
        holidays: set[date],
        final_eval: bool = False,
    ):
        rc = cfg["route"]
        self.bt, self.ctx, self.cfg, self.holidays = bt, ctx, cfg, set(holidays)
        self.final_eval = final_eval
        self.k = bt.k
        self.chunk_rows = int(rc["eta_chunk_rows"])
        self.units = RouteUnits(bt.g, ctx, int(rc["tree_cache"]), rc["unit_dtype"])
        self._combo_next = 0

    @classmethod
    def load(cls, cfg: dict | None = None, final_eval: bool = False) -> "RouteEta":
        """설정과 data/ref 산출물로 만든다. link_norm 연도가 학습 기간 밖이면 ValueError."""
        cfg = cfg or load_yaml(CFG_PATH)
        routing, data = load_yaml(ROUTING_PATH), load_yaml(DATA_PATH)
        p, rc = cfg["paths"], cfg["route"]
        train = tuple(data["split_years"]["train"])
        manifest = read_link_norm_manifest(p["link_norm"], train)
        bt = Backtracker.load(cfg, routing)
        g = bt.g
        gu_names = sorted(pd.read_parquet(p["speed_norm"], columns=["sgg"])["sgg"].unique())
        edge_link_id = load_edge_links(p["linkmatch"], len(g.u))
        gpath = Path(p["link_gu"])
        if not gpath.exists():
            gpath.parent.mkdir(parents=True, exist_ok=True)
            years = range(train[0], train[1] + 1)
            build_link_gu(data["traffic"]["speed_dir"], years).to_parquet(gpath, index=False)
        lg = pd.read_parquet(gpath)
        link_norm = pd.read_parquet(p["link_norm"])
        holidays = load_holidays(data["holidays"])
        ctx = build_context(
            g, bt.node_sgg, edge_link_id, dict(zip(lg["link_id"], lg["gu"])), link_norm,
            gu_names, holidays, routing, rc, manifest["years"],
        )  # fmt: skip
        return cls(bt, ctx, cfg, holidays, final_eval)

    def default_source(self, years: Sequence[int]) -> HistoricalSpeedSource:
        """학습·검증·보정(또는 final_eval이면 시험) 구간용 과거 속도 원천."""
        return HistoricalSpeedSource(self.cfg, years, self.final_eval, self.holidays)

    # -- 한 건
    def _empty(self, reason: int, n_cand: int = 0, fb: int = 0) -> dict:
        nan = float("nan")
        return {
            "route_eta_min": nan, "route_eta_spread": nan, "route_missing": 1, "n_cand": n_cand,
            "jur_fallback": fb, "miss_reason": reason, "share_live": nan, "share_norm": nan,
            "share_base": nan, "eta_typ_min": nan, "link_applied": 0,
        }  # fmt: skip

    def features_one(
        self,
        center_id: str,
        sgg: str,
        d: float | None,
        out_of_jur: float | None,
        t: pd.Timestamp,
        src: SpeedSource,
    ) -> dict:
        """한 건의 경로 피처(route_eta_min, route_eta_spread, route_missing)와 진단. 서비스 공용."""
        src.bind(self.ctx)
        if d is None or not np.isfinite(d):
            return self._empty(MISS_DIST)
        assert _is_int(d), f"역추적 거리는 정수 km여야 한다: {d}"
        if not self.bt.has_center(center_id):
            return self._empty(MISS_CENTER)
        date_b, h_b, dt_name = route_key(t, self.holidays)
        src.check_dates([date_b])
        oj = 0 if out_of_jur == 0 else 1
        res = self.bt.backtrack(center_id, sgg, int(d), oj, dt_name, h_b)
        if len(res.nodes) == 0:
            return self._empty(MISS_BAND, res.n_candidates, res.jur_fallback)
        pu = self.units.units_for(center_id, DT_NAMES.index(dt_name), h_b, res.nodes)
        coef = bin_coefficients(self.ctx, src, [date_b], h_b)
        idx = np.arange(len(res.nodes))[None, :]
        eta, len_kind = eta_seconds(pu, idx, coef, np.zeros(1, dtype="int64"))
        mean, spread = summarize(eta)
        tot = float(len_kind.sum())
        sh = len_kind[0] / tot if tot > 0 else np.full(3, np.nan)
        return {
            "route_eta_min": float(mean[0]), "route_eta_spread": float(spread[0]),
            "route_missing": 0, "n_cand": res.n_candidates, "jur_fallback": res.jur_fallback,
            "miss_reason": MISS_OK, "share_live": float(sh[0]), "share_norm": float(sh[1]),
            "share_base": float(sh[2]),
            "eta_typ_min": float(((pu.access_s + pu.t0_total) / 60.0).mean()),
            "link_applied": int(src.link_applied),
        }  # fmt: skip

    # -- 배치
    def features_batch(
        self,
        rows: pd.DataFrame,
        src: SpeedSource,
        sink: UnitSink | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """행 전체의 경로 피처 표와 진단 표(입력 행 순서). rows 열: center_id, sgg, dist_km, out_of_jur, dclr_ts.

        시(h)를 바깥 루프로 돌려 한 번에 한 시간 대의 경로 단위만 메모리에 둔다.
        """
        t_all = time.time()
        src.bind(self.ctx)
        n = len(rows)
        keys = route_keys(rows["dclr_ts"], self.holidays)
        date_b = keys["date_b"].to_numpy()
        h_b = keys["h_b"].to_numpy().astype("int64")
        dt_b = keys["dt_b"].to_numpy().astype("int64")
        uniq_dates = [pd.Timestamp(x).date() for x in np.unique(date_b)]
        src.check_dates(uniq_dates)
        dist = rows["dist_km"].to_numpy(dtype="float64")
        fin = np.isfinite(dist)
        if not (dist[fin] == np.floor(dist[fin])).all():
            raise AssertionError("역추적 거리는 정수 km여야 한다(floor(x+0.5) 적용 후 값)")
        jur = (rows["out_of_jur"].to_numpy(dtype="float64") != 0).astype("int64")
        ccode, cnames = pd.factorize(rows["center_id"], sort=True)
        scode, snames = pd.factorize(rows["sgg"], sort=True)
        has_center = np.array([self.bt.has_center(c) for c in cnames], dtype=bool)
        reason = np.zeros(n, dtype="int8")
        reason[~fin] = MISS_DIST
        reason[(reason == 0) & ~has_center[ccode]] = MISS_CENTER
        n_cand = np.zeros(n, dtype="int64")
        fallback = np.zeros(n, dtype="int8")
        combo_id = np.full(n, -1, dtype="int64")
        out = {c: np.full(n, np.nan) for c in ("eta", "spread", "sh_l", "sh_n", "sh_b", "typ")}
        n_trees = 0
        for h in range(1, 25):
            sel_h = np.flatnonzero((reason == 0) & (h_b == h))
            if len(sel_h) == 0:
                continue
            pu_parts: list[PathUnits] = []
            metas: list[pd.DataFrame] = []
            combo_paths: list[np.ndarray] = []  # 시 안 경로 번호
            row_combo = np.full(n, -1, dtype="int64")  # 시 안 조합 번호
            path_off = 0
            n_combo_h = 0
            for dt in (0, 1):
                sel_d = sel_h[dt_b[sel_h] == dt]
                if len(sel_d) == 0:
                    continue
                order = np.argsort(ccode[sel_d], kind="stable")
                sel_d = sel_d[order]
                cuts = np.flatnonzero(np.diff(ccode[sel_d])) + 1
                for grp in np.split(sel_d, cuts):
                    cid = cnames[ccode[grp[0]]]
                    ck = np.stack([scode[grp], dist[grp].astype("int64"), jur[grp]], axis=1)
                    uk, first, inv = np.unique(ck, axis=0, return_index=True, return_inverse=True)
                    inv = inv.ravel()
                    node_lists, keep_c = [], []
                    for j in range(len(first)):
                        res = self.bt.backtrack(
                            cid, snames[uk[j, 0]], int(uk[j, 1]), int(uk[j, 2]), DT_NAMES[dt], h
                        )
                        members = grp[inv == j]
                        n_cand[members] = res.n_candidates
                        fallback[members] = res.jur_fallback
                        if len(res.nodes) == 0:
                            reason[members] = MISS_BAND
                            node_lists.append(None)
                        else:
                            node_lists.append(res.nodes)
                            keep_c.append(j)
                    if not keep_c:
                        continue
                    allnodes = np.concatenate([node_lists[j] for j in keep_c])
                    un, back = np.unique(allnodes, return_inverse=True)
                    pu = self.units.units_for(cid, dt, h, un)
                    n_trees += 1
                    pu_parts.append(pu)
                    metas.append(
                        pd.DataFrame({"center_id": cid, "dt_b": np.int8(dt), "h_b": np.int8(h),
                                      "node": un.astype("int32")})
                    )  # fmt: skip
                    cp = back.reshape(len(keep_c), self.k) + path_off
                    cmap = {j: (n_combo_h + i) for i, j in enumerate(keep_c)}
                    for j in keep_c:
                        m = grp[inv == j]
                        row_combo[m] = cmap[j]
                    combo_paths.append(cp)
                    n_combo_h += len(keep_c)
                    path_off += pu.n
            sel_ok = sel_h[(reason[sel_h] == 0)]
            if len(sel_ok) == 0:
                continue
            pu_h = PathUnits.concat(pu_parts)
            cpaths = np.concatenate(combo_paths)
            ids = self._combo_next + np.arange(len(cpaths), dtype="int64")
            self._combo_next += len(cpaths)
            combo_id[sel_ok] = ids[row_combo[sel_ok]]
            if sink is not None:
                sink.write_hour(pu_h, pd.concat(metas, ignore_index=True), ids, cpaths)
            self._eta_hour(h, sel_ok, date_b, row_combo, cpaths, pu_h, src, out)
            log.info("route h=%02d rows=%d paths=%d unit_rows=%d trees=%d", h, len(sel_ok), pu_h.n,
                     len(pu_h.unit), n_trees)  # fmt: skip
        miss = (reason != 0).astype("int8")
        feat = pd.DataFrame(
            {"route_eta_min": out["eta"], "route_eta_spread": out["spread"], "route_missing": miss}
        )
        diag = pd.DataFrame(
            {
                "n_cand": n_cand.astype("int32"),
                "jur_fallback": fallback,
                "miss_reason": reason,
                "share_live": out["sh_l"],
                "share_norm": out["sh_n"],
                "share_base": out["sh_b"],
                "eta_typ_min": out["typ"],
                "combo_id": combo_id,
            }
        )
        diag["date_b"], diag["h_b"], diag["dt_b"] = date_b, keys["h_b"], keys["dt_b"]
        log.info("features_batch rows in=%d out=%d missing=%.4f sec=%.1f", n, len(feat),
                 float(miss.mean()) if n else 0.0, time.time() - t_all)  # fmt: skip
        return feat, diag

    def _eta_hour(
        self,
        h: int,
        sel: np.ndarray,
        date_b: np.ndarray,
        row_combo: np.ndarray,
        cpaths: np.ndarray,
        pu: PathUnits,
        src: SpeedSource,
        out: dict,
    ) -> None:
        """한 시간 대 행들의 ETA·요약·진단을 out 배열에 채운다. 연도·행 묶음 단위로 계수를 만든다."""
        years = date_b[sel].astype("datetime64[Y]").astype(int) + 1970
        for y in np.unique(years):
            rows_y = sel[years == y]
            days = np.unique(date_b[rows_y])
            coef = bin_coefficients(self.ctx, src, [pd.Timestamp(x).date() for x in days], h)
            for s in range(0, len(rows_y), self.chunk_rows):
                r = rows_y[s : s + self.chunk_rows]
                pidx = cpaths[row_combo[r]]
                bidx = np.searchsorted(days, date_b[r])
                eta, len_kind = eta_seconds(pu, pidx, coef, bidx)
                mean, spread = summarize(eta)
                tot = len_kind.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    share = np.where(tot[:, None] > 0, len_kind / tot[:, None], np.nan)
                out["eta"][r], out["spread"][r] = mean, spread
                out["sh_l"][r], out["sh_n"][r], out["sh_b"][r] = (
                    share[:, 0],
                    share[:, 1],
                    share[:, 2],
                )
                out["typ"][r] = ((pu.access_s + pu.t0_total)[pidx] / 60.0).mean(axis=1)


# ---------------------------------------------------------------------------
# 입력 읽기(라벨 열 금지)와 CLI
# ---------------------------------------------------------------------------
LABEL_COLS = {"resp_min", "y_late"}


def read_route_inputs(
    path: str | Path, cols: Sequence[str], max_year: int | None = None
) -> pd.DataFrame:
    """분할 parquet에서 화이트리스트 열만 읽는다. 라벨 열 요청은 ValueError, max_year 초과 연도가 있으면 ValueError."""
    bad = sorted(set(cols) & LABEL_COLS)
    if bad:
        raise ValueError(f"경로 피처 입력에 라벨 열을 쓸 수 없다: {bad}")
    df = pq.read_table(path, columns=list(cols)).to_pandas()
    if max_year is not None:
        y = pd.to_datetime(df["dclr_ts"]).dt.year
        if (y > max_year).any():
            raise ValueError(f"{path}: {max_year}년 이후 행이 있다(시험 구간은 --final-eval에서만)")
    return df


def _sha(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    from src.models.final_guard import sha256_file

    return sha256_file(p)


def _git_sha() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return out.stdout.strip()


def route_out_dir(cfg: dict) -> Path:
    """data/route_v1/{분할 변형 이름}."""
    return Path(cfg["route"]["out_dir"]) / cfg["route"]["variant"]


def run(
    splits: Sequence[str], sample: int | None, export_units: bool, cfg: dict | None = None
) -> dict:
    """선택한 분할의 경로 피처와 진단을 계산해 저장한다(라벨 미사용). 학습·검증·보정만 처리한다."""
    cfg = cfg or load_yaml(CFG_PATH)
    data = load_yaml(DATA_PATH)
    rc = cfg["route"]
    t0 = time.time()
    sd = Path(data["features_v3"]["splits_dir"]) / rc["variant"]
    max_year = int(load_yaml(SYSTEM_PATH)["guard"]["max_year"])
    frames, picks = [], {}
    for s in splits:
        f = read_route_inputs(sd / f"{s}.parquet", rc["inputs"], max_year)
        if sample:
            f = f.sample(n=min(sample, len(f)), random_state=int(data["seed"])).sort_index()
        picks[s] = f.index.to_numpy()
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    del frames
    log.info("route inputs %s", {s: len(v) for s, v in picks.items()})
    eta = RouteEta.load(cfg)
    # 1월 초 신고는 전년 12월 24시 bin을 쓴다
    years = route_keys(rows["dclr_ts"], eta.holidays)["date_b"].dt.year.unique()
    src = eta.default_source(range(int(years.min()), int(years.max()) + 1))
    sink = None
    out_dir = route_out_dir(cfg)
    if sample:
        out_dir = out_dir.parent / f"_sample_{sample}" / out_dir.name
    units_dir = Path(rc["units_dir"]) if not sample else out_dir / "units"
    if export_units:
        sink = UnitSink(units_dir, eta.ctx)
    feat, diag = eta.features_batch(rows, src, sink)
    unit_rows = sink.close() if sink else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    pos, summary = 0, {}
    for s in splits:
        n = len(picks[s])
        sl = slice(pos, pos + n)
        pos += n
        call_ids = (
            pq.read_table(sd / f"{s}.parquet", columns=["call_id"])
            .column(0)
            .to_numpy(zero_copy_only=False)[picks[s]]
        )
        df = pd.DataFrame({"call_id": call_ids})
        for c in FEATURE_COLS:
            df[c] = feat[c].to_numpy()[sl]
        df["route_missing"] = df["route_missing"].astype("int8")
        df.to_parquet(out_dir / f"{s}.parquet", index=False)
        dg = diag.iloc[sl].reset_index(drop=True).assign(call_id=call_ids)
        dg.to_parquet(out_dir / f"diag_{s}.parquet", index=False)
        summary[s] = {"rows": n, "missing_rate": float(df["route_missing"].mean())}
        log.info("route %s rows=%d missing=%.4f -> %s", s, n, summary[s]["missing_rate"], out_dir)
        if export_units:
            rows_df = dg[["call_id", "combo_id", "date_b", "h_b", "dt_b", "miss_reason"]].copy()
            rows_df["date_b"] = rows_df["date_b"].dt.strftime(
                "%Y-%m-%d"
            )  # 서버 Spark가 문자열을 날짜로 읽는다
            rows_df["split"] = s
            rows_df.to_parquet(units_dir / f"rows_{s}.parquet", index=False)
    manifest = {
        "created_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        ),
        "sample": sample,
        "splits": summary,
        "seconds": round(time.time() - t0, 1),
        "k": eta.k,
        "seed": eta.bt.seed,
        "unit_dtype": rc["unit_dtype"],
        "link_norm_years": eta.ctx.link_norm_years,
        "n_units": eta.ctx.n_units,
        "unit_rows": unit_rows,
        "grade_speed_kmh": rc.get("grade_speed_kmh"),
        "input_sha256": {
            "route_features_yaml": _sha(CFG_PATH),
            "routing_yaml": _sha(ROUTING_PATH),
            "linkmatch": _sha(cfg["paths"]["linkmatch"]),
            "link_norm": _sha(cfg["paths"]["link_norm"]),
            "speed_norm": _sha(cfg["paths"]["speed_norm"]),
            "speed_hist": _sha(cfg["paths"]["speed_hist"]),
            "node_jur": _sha(cfg["paths"]["node_jur"]),
            "node_admin": _sha(cfg["paths"]["node_admin"]),
            "center_coords": _sha(cfg["paths"]["center_coords"]),
            **{f"split_{s}": _sha(sd / f"{s}.parquet") for s in splits},
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8"
    )
    log.info("route done %s", manifest["splits"])
    return manifest


def main() -> None:
    """CLI: python -m src.spatial.route_eta --split all|train|valid|calib [--sample N] [--export-units]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["all", *SPLITS], default="all")
    ap.add_argument("--sample", type=int, help="분할마다 N행만(스모크, 표준 산출 경로에 쓰지 않음)")
    ap.add_argument(
        "--export-units", action="store_true", help="Spark 대조용 단위 표를 units_dir에 쓴다"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(list(SPLITS) if args.split == "all" else [args.split], args.sample, args.export_units)


if __name__ == "__main__":
    main()
