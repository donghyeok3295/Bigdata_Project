import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.api.activity_source import ActivitySource, TypicalActivity
from src.api.conditions import ConditionStore, LiveConditionStore, load_speed_hist, load_weather
from src.api.features_service import ROUTE_COLS, assert_features_available
from src.api.live_runtime import LiveCollector, build_live, resolve_mode
from src.api.model_service import ModelService
from src.api.route_service import RouteService
from src.api.turnout_source import TurnoutTypical
from src.models.features import center_sgg_map, load_center_rename, load_holidays, load_yaml
from src.spatial.geocode import Geocoder, load_env, load_gu_polygons
from src.spatial.graph import NODES_FILE, RoadGraph
from src.stream.clock import ReplayClock

log = logging.getLogger(__name__)


@dataclass
class Context:
    """API가 쓰는 객체 묶음. 일부 로드가 실패하면 errors에 이유를 남기고 /health가 degraded가 된다."""

    sys_cfg: dict
    data_cfg: dict
    clock: ReplayClock
    geocoder: Geocoder | None
    gus: list[dict]
    holidays: set
    model: ModelService | None = None
    ref: pd.DataFrame | None = None
    centers: pd.DataFrame | None = None
    jur_table: list[dict] = field(default_factory=list)
    conditions: ConditionStore | LiveConditionStore | None = None
    activity: ActivitySource | TypicalActivity = field(default_factory=lambda: ActivitySource(None))
    mode: str = "replay"
    collector: LiveCollector | None = None
    road: RoadGraph | None = None
    route_eta: RouteService | None = None
    turnout: TurnoutTypical | None = None
    routing_cfg: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _try(ctx: Context, name: str, fn):
    """로드 단계 하나를 실행하고 실패하면 errors에 남긴다."""
    try:
        return fn()
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
        msg = f"{name} 로드 실패: {type(e).__name__}: {e}"
        log.error(msg)
        ctx.errors.append(msg)
        return None


def load_context(sys_cfg: dict | None = None, data_cfg: dict | None = None) -> Context:
    """설정에서 모델·보정기·센터·관할표·조건·활동량·시계·지오코더를 읽는다."""
    load_env()
    sys_cfg = sys_cfg or load_yaml("configs/system.yaml")
    data_cfg = data_cfg or load_yaml("configs/data.yaml")
    paths = sys_cfg["paths"]
    max_year = sys_cfg["guard"]["max_year"]
    gus = load_gu_polygons(paths["gu_geojson_js"])
    gcfg = {**sys_cfg["geocode"], "cache_size": sys_cfg["cache"]["geocode_size"]}
    ctx = Context(
        sys_cfg=sys_cfg,
        data_cfg=data_cfg,
        clock=ReplayClock(sys_cfg),
        geocoder=Geocoder(gcfg, gus),
        gus=gus,
        holidays=load_holidays(paths["holidays"]),
        mode=resolve_mode(sys_cfg),
    )
    ctx.ref = _try(ctx, "center_to_sgg", lambda: pd.read_parquet(paths["center_to_sgg"]))
    ctx.model = _try(
        ctx, "model", lambda: ModelService(sys_cfg["model"]["run_dir"], sys_cfg["model"]["label"])
    )
    if ctx.model is not None:
        assert_features_available(ctx.model.required)
        if ctx.model.baseline is None:
            ctx.errors.append("baseline.json 없음: python -m src.api.make_baseline 실행 필요")

    def _centers() -> pd.DataFrame:
        df = pd.read_csv(paths["center_coords"])
        return df[df["lat"].notna() & df["lon"].notna()].reset_index(drop=True)

    ctx.centers = _try(ctx, "center_coords", _centers)

    def _jur() -> list[dict]:
        t = pd.read_csv(paths["center_jurisdiction"])
        t["partial"] = t["partial"].astype(str).str.lower().eq("true")
        return t.to_dict("records")

    ctx.jur_table = _try(ctx, "jurisdiction", _jur) or []

    def _live() -> LiveConditionStore:
        store, ctx.collector = build_live(sys_cfg, ctx.holidays)
        return store

    def _cond() -> ConditionStore:
        hist = load_speed_hist(paths, data_cfg["ref"]["speed_hist_legacy"], max_year)
        norm = pd.read_parquet(paths["speed_norm"])
        weather = load_weather(paths["weather"], max_year)
        return ConditionStore(hist, norm, weather, ctx.holidays, data_cfg["weather"])

    if ctx.mode == "live":
        ctx.conditions = _try(ctx, "live_conditions", _live)
        ctx.activity = TypicalActivity.from_file(sys_cfg["paths"]["activity_typical"], ctx.holidays)
    else:
        ctx.conditions = _try(ctx, "conditions", _cond)
        rename = _try(
            ctx,
            "center_rename",
            lambda: load_center_rename(data_cfg["features_v3"]["center_rename"]),
        )
        center_sgg = _try(ctx, "center_sgg_map", lambda: center_sgg_map(data_cfg))
        ctx.activity = ActivitySource.from_file(
            sys_cfg["replay"]["events"], max_year, rename, center_sgg
        )
    ctx.routing_cfg = load_yaml("configs/routing.yaml")
    ctx.road = _load_road(ctx, data_cfg)
    ctx.turnout = _try(
        ctx,
        "turnout_typical",
        lambda: TurnoutTypical.from_file(
            paths["turnout_typical"],
            sys_cfg["turnout_typical"]["min_n"],
            sys_cfg["turnout_typical"].get("center_min_n"),
        ),
    )
    if ctx.model is not None and any(c in ctx.model.required for c in ROUTE_COLS):
        ctx.route_eta = _try(ctx, "route_eta", lambda: _load_route(ctx))
    return ctx


def _load_route(ctx: Context) -> RouteService:
    """경로 피처 서비스(앱 시작 시 한 번). 재생 모드는 링크 속도 큐브까지 미리 읽는다."""
    svc = RouteService.load(ctx.mode, ctx.holidays)
    svc.warm_up(pd.Timestamp(ctx.sys_cfg["replay"]["default_ts"]))
    return svc


def _load_road(ctx: Context, data_cfg: dict) -> RoadGraph | None:
    """오프라인으로 만든 도로망을 읽고 센터를 노드에 붙인다. 없으면 None(직선거리 대체)."""
    if not data_cfg["ref"].get("road_dir"):
        return None
    road_dir = Path(data_cfg["ref"]["road_dir"])
    if not (road_dir / NODES_FILE).exists():
        log.warning("도로망 없음(%s): python -m src.spatial.graph --build 필요", road_dir)
        return None

    def _load() -> RoadGraph:
        g = RoadGraph.load(str(road_dir), ctx.routing_cfg)
        if ctx.centers is not None:
            g.register_centers(ctx.centers)
        return g

    return _try(ctx, "road_graph", _load)
