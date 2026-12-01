import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from src.api.context import Context
from src.api.features_service import ROUTE_COLS, build_rows, round_half_up_km
from src.api.route_service import describe_miss
from src.api.schemas import (
    CenterOut,
    CompareRequest,
    CompareResponse,
    GeocodeItem,
    Health,
    RiskRequest,
    RiskResponse,
    StreamStatus,
)
from src.models.dynamic_features import GU_OPEN_COL
from src.spatial.jurisdiction import find_centers
from src.spatial.route import ambulance_route, road_distances_to_point
from src.stream.activity import LAYERS, OPEN_COL

log = logging.getLogger(__name__)
router = APIRouter()

NO_ROUTE_WARNING = "도로망 없음: 직선거리 × 계수로 근사(경로선 없음)"
UNDECIDABLE = "판정 불가"


def get_ctx(request: Request) -> Context:
    """앱에 붙은 Context. 모델·센터가 없으면 503."""
    ctx: Context = request.app.state.ctx
    return ctx


def require_model(ctx: Context) -> None:
    """모델·보정기·센터 표가 로드되지 않았으면 503."""
    if ctx.model is None or ctx.model.baseline is None or ctx.ref is None:
        raise HTTPException(503, f"모델 준비 안 됨: {'; '.join(ctx.errors) or '알 수 없음'}")
    if ctx.route_eta is None and any(c in ctx.model.required for c in ROUTE_COLS):
        raise HTTPException(503, f"경로 피처 준비 안 됨: {'; '.join(ctx.errors) or '알 수 없음'}")


def risk_level(p: float, cfg: dict) -> str:
    """보정 확률을 양호/주의/위험으로 나눈다(경계값은 설정, 제안값)."""
    hi, lo = cfg["risk_level"]["cuts"]
    names = cfg["risk_level"]["names"]
    return names[0] if p >= hi else names[1] if p >= lo else names[2]


def now_ts(ctx: Context) -> pd.Timestamp:
    """모드의 현재 시각. live는 서울 현재 시각, replay는 재생 시계."""
    return pd.Timestamp.now(tz=ctx.clock.tz) if ctx.mode == "live" else ctx.clock.now()


def resolve_time(ctx: Context, ts: str | None) -> pd.Timestamp:
    """replay는 요청 시각을 검증한다(2025·범위 밖은 400). live는 요청 시각을 무시하고 현재 시각."""
    if ctx.mode == "live":
        return now_ts(ctx)
    try:
        return ctx.clock.check(ctx.clock.now() if ts is None else ts)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def haversine_km(lat1: float, lon1: float, lat2, lon2):
    """두 좌표 사이 직선거리(km). lat2·lon2는 배열 가능."""
    import numpy as np

    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def direction(contribution_pp: float) -> str:
    """기여도 부호를 문구로."""
    return "위험 증가" if contribution_pp < 0 else "위험 감소"


def conditions_for(ctx: Context, t: pd.Timestamp, sgg: str) -> tuple[dict, list[str]]:
    """재생 시각의 교통·강수. 저장소가 없으면 평소값 + 경고."""
    if ctx.conditions is None:
        cond = {
            "cong_idx": 1.0,
            "cong_missing": 1,
            "rain_3h_mm": 0.0,
            "rain_3h_missing": 1,
            "speed_hour": "-",
            "source": "fallback",
            "warnings": [],
        }
        return cond, [
            "교통·기상 자료 로드 실패: cong_idx=1, 강수는 0mm 표시·모델 입력은 결측으로 계산"
        ]
    cond = ctx.conditions.at(t, sgg)
    return cond, list(cond["warnings"])


def rain_inputs(cond: dict, override: float | None) -> tuple[float, int, float]:
    """(모델 입력 강수, rain_3h_missing, 화면 표시 강수). 결측이면 모델은 NaN, 화면은 0(D-018)."""
    if override is not None:
        return override, 0, override
    missing = int(cond["rain_3h_missing"])
    return (np.nan if missing else cond["rain_3h_mm"]), missing, cond["rain_3h_mm"]


def gu_open_for(
    ctx: Context, t: pd.Timestamp, sgg: str, given: float | None
) -> tuple[float | None, str, list[str]]:
    """신고 구의 관내 센터 출동 중 기록 수와 출처. 요청 입력 > 모드의 공급원(replay 재생 이벤트, live 평소값)."""
    if given is not None:
        return float(given), "request", []
    value, warns = ctx.activity.gu_open_at(t, sgg)
    return value, ctx.activity.source, warns


def route_args(ctx: Context, t: pd.Timestamp):
    """build_rows에 넘길 (경로 피처 서비스, 속도 원천). 재생은 과거 링크 속도, 실시간은 구별 정체 지수만(D6)."""
    if ctx.route_eta is None:
        return None, None

    def cong_fn(gu: str) -> float:
        return ctx.conditions.cong(t, gu)[0] if ctx.conditions is not None else 1.0

    return ctx.route_eta, ctx.route_eta.source_for(cong_fn)


def finite_or_none(x) -> float | None:
    """NaN이면 None."""
    return None if x is None or pd.isna(x) else float(x)


@router.post("/risk", response_model=RiskResponse)
def risk(req: RiskRequest, request: Request) -> RiskResponse:
    """조건 하나의 8분 내 도착 확률과 주요 요인."""
    ctx = get_ctx(request)
    require_model(ctx)
    t = resolve_time(ctx, req.timestamp)
    if ctx.centers is not None and req.center_id not in set(ctx.centers["center_id"]):
        raise HTTPException(400, f"알 수 없는 센터: {req.center_id}")
    if ctx.gus and req.sgg not in {g["name"] for g in ctx.gus}:
        raise HTTPException(400, f"서울 25개 구가 아닌 sgg: {req.sgg}")
    cond, warnings = conditions_for(ctx, t, req.sgg)
    act, act_warn = ctx.activity.at(t, req.sgg, req.center_id)
    warnings += act_warn
    gu_open, gu_open_source, gu_warn = gu_open_for(ctx, t, req.sgg, req.gu_open_ctr)
    warnings += gu_warn
    act_given = any(getattr(req, k) is not None for k in (*LAYERS, OPEN_COL))
    act_source = "request" if act_given else ctx.activity.source
    model_rain, rain_missing, shown_rain = rain_inputs(cond, req.rain_3h_mm)
    cong = req.cong_idx if req.cong_idx is not None else cond["cong_idx"]
    overridden = req.cong_idx is not None or req.rain_3h_mm is not None
    inputs_used = {
        "rain_3h_mm": shown_rain,
        "cong_idx": cong,
        "source": "request" if overridden else cond["source"],
        "activity_source": act_source,
        "gu_open_ctr": gu_open,
        "gu_open_source": gu_open_source,
    }

    def respond(p: float | None, level: str, factors: list[dict]) -> RiskResponse:
        return RiskResponse(
            p_ontime=p,
            risk_level=level,
            top_factors=factors,
            inputs_used=inputs_used,
            model=ctx.model.name,
            disclaimer=ctx.sys_cfg["disclaimer"],
            timestamp=t.isoformat(),
            warnings=warnings,
        )

    if not ctx.model.is_known_center(req.center_id):
        warnings.append(f"모델 학습에 없던 센터({req.center_id}): 판정 불가")
        return respond(None, UNDECIDABLE, [])
    item = {
        "center_id": req.center_id,
        "sgg": req.sgg,
        "dist_km": round_half_up_km(req.dist_km),
        **act,
    }
    for k in (*LAYERS, OPEN_COL):
        if getattr(req, k) is not None:
            item[k] = getattr(req, k)
    item[GU_OPEN_COL] = gu_open
    item["cong_idx"] = cong
    item["rain_3h_mm"] = model_rain
    item["rain_3h_missing"] = rain_missing
    item["cong_missing"] = cond["cong_missing"] if req.cong_idx is None else 0
    route, route_src = route_args(ctx, t)
    rows = build_rows([item], t, ctx.holidays, ctx.ref, ctx.data_cfg, route, route_src)
    p = float(ctx.model.predict_p_ontime(rows)[0])
    factors = ctx.model.top_factors(rows.iloc[0], ctx.model.baseline, ctx.sys_cfg["top_factors_k"])
    for f in factors:
        f["direction"] = direction(f["contribution_pp"])
    return respond(p, risk_level(p, ctx.sys_cfg), factors)


def resolve_location(ctx: Context, req: CompareRequest) -> tuple[float, float, dict]:
    """좌표(또는 주소 → 첫 후보)와 행정구역. 서울 밖·실패는 400."""
    lat, lon = req.lat, req.lon
    if (lat is None or lon is None) and req.address:
        hits = ctx.geocoder.search(req.address) if ctx.geocoder else []
        if not hits:
            raise HTTPException(400, "주소를 찾지 못했다(지오코딩 실패)")
        lat, lon = hits[0]["lat"], hits[0]["lon"]
    if lat is None or lon is None:
        raise HTTPException(400, "lat/lon 또는 address가 필요하다")
    region = ctx.geocoder.region(lat, lon) if ctx.geocoder else {"sgg": None}
    if not region.get("sgg") or region["sgg"] not in {g["name"] for g in ctx.gus}:
        raise HTTPException(400, "서울 밖 위치는 지원하지 않는다")
    return lat, lon, region


def judge_jurisdiction(ctx: Context, region: dict) -> dict:
    """행정동·법정동으로 관할 센터를 판정한다(화면 표시용, 모델 입력과 무관)."""
    dongs = [d for d in (region.get("hdong"), region.get("bdong")) if d]
    hits = find_centers(region["sgg"], dongs, ctx.jur_table) if dongs else []
    ids = list(dict.fromkeys(h["center_id"] for h in hits))
    status = "unknown" if not ids else "single" if len(ids) == 1 else "multiple"
    return {
        "center_ids": ids,
        "status": status,
        "matched_dong": hits[0]["dong"] if hits else None,
        "split_by_lot": any(bool(h.get("partial")) for h in hits),
    }


def road_dist_km(ctx: Context, lat: float, lon: float, centers: pd.DataFrame):
    """센터별 도로 거리(km, 정수화 전). 도로망이 없거나 실패하면 직선 × 계수로 대체하고 경고를 함께 돌려준다."""
    approx = centers["straight_km"] * ctx.sys_cfg["dist_approx_factor"]
    if ctx.road is None:
        return approx, [NO_ROUTE_WARNING]
    try:
        found = road_distances_to_point(ctx.road, lat, lon)
    except ValueError as e:
        return approx, [f"도로 거리 계산 실패({e}): 직선 × 계수로 대체"]
    km = centers["center_id"].map(found)
    missing = int(km.isna().sum())
    if missing == len(km):
        return approx, ["도로로 닿는 센터 없음: 직선 × 계수로 대체"]
    warns = [f"도로로 닿지 않는 센터 {missing}곳은 직선 × 계수로 대체"] if missing else []
    return km.where(km.notna(), approx), warns


def route_for(ctx: Context, center_id: str, lat: float, lon: float, t: pd.Timestamp) -> dict | None:
    """센터 → 신고 지점 경로선(설명용). 도로망이 없거나 실패하면 None."""
    if ctx.road is None:
        return None

    def cong_fn(gu: str) -> float:
        return ctx.conditions.cong(t, gu)[0] if ctx.conditions is not None else 1.0

    return ambulance_route(
        ctx.road,
        center_id,
        lat,
        lon,
        t,
        cong_fn,
        float(ctx.sys_cfg["turnout_min"]),
        float(ctx.sys_cfg.get("turnout_typical", {}).get("slowest_min_km", 0.1)),
    )


def delay_breakdown(ctx: Context, center_id: str, t: pd.Timestamp, route: dict | None) -> dict:
    """후보 카드용 지연 분해(설명용, 확률·순위에 쓰지 않음, D-026 8번). 출동 전 예상·이동 예상·가장 느린 구간."""
    pre = ctx.turnout.at(center_id, int(t.hour)) if ctx.turnout is not None else {}
    travel = None
    if route is not None:
        travel = round(float(route["eta_min"]) - float(route["turnout_min"]), 2)
    return {
        "pre_dispatch_min": pre.get("median_min"),
        "pre_dispatch_n": pre.get("n", 0),
        "pre_dispatch_basis": pre.get("basis"),
        "travel_min": travel,
        "slowest_segment": route.get("slowest") if route else None,
        "explain_only": True,
    }


@router.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest, request: Request) -> CompareResponse:
    """위치 입력 → 가까운 센터 5곳 + 관할 센터의 확률 순위."""
    ctx = get_ctx(request)
    require_model(ctx)
    if ctx.centers is None:
        raise HTTPException(503, "센터 좌표 없음")
    t = resolve_time(ctx, req.timestamp)
    lat, lon, region = resolve_location(ctx, req)
    sgg = region["sgg"]
    jur = judge_jurisdiction(ctx, region)
    cfg = ctx.sys_cfg
    centers = ctx.centers.copy()
    centers["straight_km"] = haversine_km(
        lat, lon, centers["lat"].to_numpy(), centers["lon"].to_numpy()
    )
    centers["road_km"], dist_warn = road_dist_km(ctx, lat, lon, centers)
    centers = centers.sort_values("road_km")
    nearest = centers.head(cfg["candidates"]["n_nearest"])
    jur_rows = centers[centers["center_id"].isin(jur["center_ids"])]
    cand = pd.concat([nearest, jur_rows]).drop_duplicates("center_id")
    cond, warnings = conditions_for(ctx, t, sgg)
    warnings += dist_warn
    model_rain, rain_missing, _ = rain_inputs(cond, None)
    overrides = req.center_activity or {}
    open_overrides = req.center_open_dspt or {}
    gu_open, gu_open_source, gu_warn = gu_open_for(ctx, t, sgg, req.gu_open_ctr)
    warnings += gu_warn
    items, acts, act_src = [], [], []
    for r in cand.itertuples():
        act, act_warn = ctx.activity.at(t, sgg, r.center_id)
        if r.center_id in overrides:
            act["center_dspt_60"] = overrides[r.center_id]
        if r.center_id in open_overrides:
            act[OPEN_COL] = open_overrides[r.center_id]
        acts.append(act)
        given = r.center_id in overrides or r.center_id in open_overrides
        act_src.append("request" if given else ctx.activity.source)
        warnings += [w for w in act_warn if w not in warnings]
        dist = round_half_up_km(r.road_km)
        items.append(
            {
                "center_id": r.center_id,
                "sgg": sgg,
                "dist_km": dist,
                **act,
                GU_OPEN_COL: gu_open,
                "cong_idx": cond["cong_idx"],
                "cong_missing": cond["cong_missing"],
                "rain_3h_mm": model_rain,
                "rain_3h_missing": rain_missing,
            }
        )
    route, route_src = route_args(ctx, t)
    rows = build_rows(items, t, ctx.holidays, ctx.ref, ctx.data_cfg, route, route_src)
    diag = rows.attrs.get("route_diag") or [{}] * len(rows)
    known = np.array([ctx.model.is_known_center(c) for c in cand["center_id"]], dtype=bool)
    p = np.full(len(cand), np.nan)
    p_raw = np.full(len(cand), np.nan)
    if known.any():
        p_raw[known], p[known] = ctx.model.predict_scores(rows[known])
    n_unseen = int((~known).sum())
    if n_unseen:
        warnings.append(
            f"모델 학습에 없던 센터 {n_unseen}곳(조직 개편 등): 판정 불가, 순위에서 제외"
        )
    k = cfg["top_factors_k"]
    out = []
    route_failed = 0
    for i, r in enumerate(cand.itertuples()):
        row = rows.iloc[i]
        route_line = route_for(ctx, r.center_id, lat, lon, t)
        route_failed += int(route_line is None and ctx.road is not None)
        dist_km = None if pd.isna(row["dist_km"]) else int(row["dist_km"])
        out_jur = None if pd.isna(row["out_of_jur"]) else int(row["out_of_jur"])
        ok = bool(known[i])
        out.append(
            {
                "center_id": r.center_id,
                "center_sgg": r.center_sgg,
                "lat": float(r.lat),
                "lon": float(r.lon),
                "p_ontime": float(p[i]) if ok else None,
                "p_ontime_raw": float(p_raw[i]) if ok else None,
                "risk_level": risk_level(float(p[i]), cfg) if ok else UNDECIDABLE,
                "dist_km": dist_km,
                "is_jurisdiction": r.center_id in jur["center_ids"],
                "out_of_range": bool(row["out_of_range"]),
                "out_of_jur": out_jur,
                "center_dspt_60": acts[i]["center_dspt_60"],
                "open_dspt_at_t": acts[i][OPEN_COL],
                "activity_source": act_src[i],
                "route_eta_min": finite_or_none(row["route_eta_min"]),
                "route_eta_spread": finite_or_none(row["route_eta_spread"]),
                "route_missing": None
                if pd.isna(row["route_missing"])
                else int(row["route_missing"]),
                "route_missing_reason": describe_miss(diag[i].get("miss_reason")),
                "delay_breakdown": delay_breakdown(ctx, r.center_id, t, route_line),
                "top_factors": ctx.model.top_factors(row, ctx.model.baseline, k) if ok else [],
                "route": route_line,
            }
        )
    if route_failed:
        warnings.append(f"경로선 계산 실패 {route_failed}곳: route=null")
    ranked = sorted((d for d in out if d["p_ontime"] is not None), key=lambda d: -d["p_ontime"])
    undecided = [d for d in out if d["p_ontime"] is None]
    for rank, c in enumerate(ranked, 1):
        c["rank"] = rank
    for c in undecided:
        c["rank"] = None
    out = ranked + undecided
    return CompareResponse(
        location={
            "lat": lat,
            "lon": lon,
            "sgg": sgg,
            "address": req.address or region.get("address"),
            "hdong": region.get("hdong"),
            "bdong": region.get("bdong"),
        },
        jurisdiction=jur,
        live={
            "rain_3h_mm": cond["rain_3h_mm"],
            "cong_idx": round(cond["cong_idx"], 2),
            "source": cond["source"],
            "speed_hour": cond["speed_hour"],
            "mode": ctx.mode,
            "activity_source": ("request" if overrides or open_overrides else ctx.activity.source),
            "gu_open_ctr": gu_open,
            "gu_open_source": gu_open_source,
            "route_link_applied": ctx.route_eta.link_applied if ctx.route_eta else None,
        },
        candidates=out,
        model_features=ctx.model.required,
        nearest_center_id=str(centers.iloc[0]["center_id"]),
        model=ctx.model.name,
        warnings=warnings,
        disclaimer=cfg["disclaimer"],
        timestamp=t.isoformat(),
    )


@router.get("/geocode", response_model=list[GeocodeItem])
def geocode(q: str, request: Request) -> list[dict]:
    """주소·장소 검색 후보(최대 5개)."""
    ctx = get_ctx(request)
    return ctx.geocoder.search(q) if ctx.geocoder else []


@router.get("/centers", response_model=list[CenterOut])
def centers(request: Request) -> list[dict]:
    """지도에 표시할 전체 센터."""
    ctx = get_ctx(request)
    if ctx.centers is None:
        return []
    df = ctx.centers.rename(columns={"center_sgg": "sgg"})
    return df[["center_id", "sgg", "lat", "lon"]].to_dict("records")


@router.get("/health", response_model=Health)
def health(request: Request) -> Health:
    """로드 상태. 모델·센터·조건 중 하나라도 실패하면 degraded."""
    ctx = get_ctx(request)
    ok = ctx.model is not None and ctx.centers is not None and not ctx.errors
    traffic_state, weather_state, last = _condition_states(ctx)
    traffic = getattr(ctx.conditions, "traffic", None) if ctx.mode == "live" else None
    live_warnings = list(getattr(traffic, "last_warnings", []))
    return Health(
        status="ok" if ok else "degraded",
        model=ctx.model.name if ctx.model else None,
        calibrator_loaded=ctx.model is not None,
        road_graph_loaded=ctx.road is not None,
        live_traffic=traffic_state,
        live_weather=weather_state,
        mode=ctx.mode,
        last_traffic_at=last,
        traffic_links_ok=getattr(traffic, "links_ok", None),
        traffic_links_total=getattr(traffic, "links_total", None),
        model_features=ctx.model.required if ctx.model else [],
        warnings=list(ctx.errors) + live_warnings + (ctx.geocoder.warnings if ctx.geocoder else []),
    )


def _condition_states(ctx: Context) -> tuple[str, str, str | None]:
    """(교통 상태, 강수 상태, 마지막 교통 자료 시각). live는 키·버퍼 유무를 반영한다."""
    if ctx.conditions is None:
        return "down", "down", None
    if ctx.mode != "live":
        d, h = _last_hour(ctx)
        return "replay", "replay", f"{d}T{h:02d}:00"
    from src.weather.live import key_from_env

    traffic = ctx.conditions.traffic
    samples = traffic.buffer.samples
    last = None if samples.empty else pd.Timestamp(samples["obs_ts"].max()).isoformat()
    t_state = "no_key" if not traffic.key else "live" if last else "waiting"
    w_env = ctx.conditions.cfg["keys"]["data_go_kr_env"]
    return t_state, "live" if key_from_env(w_env) else "no_key", last


def _last_hour(ctx: Context) -> tuple:
    """현재 시각 직전 완결 시간 bin의 (날짜, 종료 시)."""
    from src.traffic.congestion import last_complete_hour

    t = now_ts(ctx).tz_localize(None)
    return last_complete_hour(t)


def server_stream_result(results_dir: str | None) -> dict | None:
    """서버 Spark 재생 스트림 실행 결과(D-029) 요약. 파일이 없으면 None."""
    if not results_dir:
        return None
    d = Path(results_dir)
    try:
        s = pd.read_csv(d / "stream_summary.csv").iloc[0]
        cmp = pd.read_csv(d / "replay_compare.csv").set_index("item")["value"]
        m = pd.read_csv(d / "stream_metrics.csv")
    except (OSError, pd.errors.ParserError, IndexError, KeyError):
        return None
    start = pd.Timestamp(m["chunk_start"].min())
    end = pd.Timestamp(m["chunk_end"].max())
    return {
        "throughput_eps": round(float(s["rows_per_sec"]), 1),
        "throughput_history": m["n_rows"].astype(float).tolist(),
        "history_labels": pd.to_datetime(m["chunk_start"]).dt.strftime("%m-%d %H:%M").tolist(),
        "latency_p95_s": float(s["latency_p95_sec"]),
        "backlog_batches": int(s["max_backlog_files"]),
        "batch_stream_mismatch": int(cmp["total_mismatch"]),
        "source": (
            f"서버 Spark 재생 {start:%Y-%m-%d %H:%M}~{end:%m-%d %H:%M} · "
            f"{int(s['n_batches'])}배치 · 신고 {int(cmp['n_matched']):,}건 배치 대조"
        ),
    }


@router.get("/stream/status", response_model=StreamStatus)
def stream_status(request: Request) -> StreamStatus:
    """스트림 상태. 웹과 연결된 스트림은 없고, 서버 Spark 재생 결과가 있으면 그 요약을 싣는다(D-029)."""
    ctx = get_ctx(request)
    t = now_ts(ctx)
    cong, calls = {}, {}
    for g in ctx.gus:
        if ctx.conditions is not None:
            cong[g["name"]] = round(ctx.conditions.cong(t, g["name"])[0], 3)
        calls[g["name"]] = None
    res = server_stream_result(ctx.sys_cfg["stream"].get("server_results_dir"))
    state = "server_done" if res else "stopped"
    base = {
        "throughput_eps": 0.0,
        "throughput_history": [],
        "latency_p95_s": None,
        "backlog_batches": 0,
        "batch_stream_mismatch": None,
    }
    return StreamStatus(
        mode=ctx.mode if ctx.mode == "live" else ctx.sys_cfg["stream"]["expected_mode"],
        **(res or base),
        replayer=state,
        streaming=state,
        gu_calls_60=calls,
        gu_cong_idx=cong,
        updated_at=t.isoformat(),
    )
