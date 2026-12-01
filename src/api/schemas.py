from pydantic import BaseModel, ConfigDict, Field


class RiskRequest(BaseModel):
    """POST /risk 요청(명세 5.1). null이면 재생 시각의 값을 쓴다."""

    center_id: str
    sgg: str
    timestamp: str | None = None
    dist_km: float | None = None
    center_dspt_60: float | None = None
    open_dspt_at_t: float | None = None
    sgg_calls_60: float | None = None
    sgg_dspt_60: float | None = None
    city_calls_60: float | None = None
    gu_open_ctr: float | None = Field(default=None, ge=0)
    rain_3h_mm: float | None = None
    cong_idx: float | None = None


class Factor(BaseModel):
    """요인 하나. /risk는 direction, /compare는 contribution_pp를 채운다."""

    feature: str
    value: float | str | None = None
    baseline: float | str | None = None
    direction: str | None = None
    contribution_pp: float | None = None


class InputsUsed(BaseModel):
    """실제로 계산에 쓴 입력."""

    rain_3h_mm: float
    cong_idx: float
    source: str
    activity_source: str | None = None
    gu_open_ctr: float | None = None
    gu_open_source: str | None = None


class RiskResponse(BaseModel):
    """POST /risk 응답. timestamp는 서버 재생 시각(추가 필드)."""

    p_ontime: float | None
    risk_level: str
    top_factors: list[Factor]
    inputs_used: InputsUsed
    model: str
    disclaimer: str
    timestamp: str | None = None
    warnings: list[str] = []


class CompareRequest(BaseModel):
    """POST /compare 요청(명세 5.2)."""

    lat: float | None = None
    lon: float | None = None
    address: str | None = None
    timestamp: str | None = None
    center_activity: dict[str, float] | None = None
    center_open_dspt: dict[str, float] | None = None
    gu_open_ctr: float | None = Field(default=None, ge=0)
    mode: str = "slider"


class Location(BaseModel):
    """신고 지점."""

    lat: float
    lon: float
    sgg: str
    address: str | None = None
    hdong: str | None = None
    bdong: str | None = None


class Jurisdiction(BaseModel):
    """관할 센터 판정(화면 표시용, D-011)."""

    center_ids: list[str]
    status: str
    matched_dong: str | None = None
    split_by_lot: bool = False


class Live(BaseModel):
    """재생 시각의 교통·강수 입력."""

    model_config = ConfigDict(extra="allow")
    rain_3h_mm: float | None
    cong_idx: float
    source: str
    speed_hour: str
    mode: str | None = None
    activity_source: str | None = None
    gu_open_ctr: float | None = None
    gu_open_source: str | None = None
    route_link_applied: bool | None = None


class SlowestSegment(BaseModel):
    """경로상 가장 느린 구간(설명용)."""

    road: str
    km: float
    kmh: float


class DelayBreakdown(BaseModel):
    """후보 카드의 지연 분해. 설명용이며 확률·순위에 반영되지 않는다(D-026 8번)."""

    pre_dispatch_min: float | None = None
    pre_dispatch_n: int = 0
    pre_dispatch_basis: str | None = None
    travel_min: float | None = None
    slowest_segment: SlowestSegment | None = None
    explain_only: bool = True


class Candidate(BaseModel):
    """후보 센터 한 곳."""

    rank: int | None
    center_id: str
    center_sgg: str
    lat: float
    lon: float
    p_ontime: float | None
    p_ontime_raw: float | None = None  # 보정 전 점수(설명용). 순위·위험 등급에 쓰지 않음
    risk_level: str
    dist_km: int | None
    is_jurisdiction: bool
    out_of_range: bool
    out_of_jur: int | None
    center_dspt_60: float | None = None
    open_dspt_at_t: float | None = None
    activity_source: str | None = None
    route_eta_min: float | None = None
    route_eta_spread: float | None = None
    route_missing: int | None = None
    route_missing_reason: str | None = None
    delay_breakdown: DelayBreakdown | None = None
    top_factors: list[Factor]
    route: dict | None = None


class CompareResponse(BaseModel):
    """POST /compare 응답. timestamp는 서버 재생 시각(추가 필드)."""

    location: Location
    jurisdiction: Jurisdiction
    live: Live
    candidates: list[Candidate]
    nearest_center_id: str
    model: str
    model_features: list[str] = []
    warnings: list[str]
    disclaimer: str
    timestamp: str | None = None


class CenterOut(BaseModel):
    """GET /centers 항목."""

    center_id: str
    sgg: str
    lat: float
    lon: float


class GeocodeItem(BaseModel):
    """GET /geocode 항목."""

    label: str
    lat: float
    lon: float
    precise: bool


class Health(BaseModel):
    """GET /health 응답(명세 5.4). warnings·model_features는 추가 필드."""

    status: str
    model: str | None
    calibrator_loaded: bool
    road_graph_loaded: bool
    live_traffic: str
    live_weather: str
    mode: str = "replay"
    last_traffic_at: str | None
    traffic_links_ok: int | None = None
    traffic_links_total: int | None = None
    model_features: list[str] = []
    warnings: list[str] = []


class StreamStatus(BaseModel):
    """GET /stream/status 응답(명세 5.4)."""

    mode: str
    throughput_eps: float
    throughput_history: list[float]
    latency_p95_s: float | None
    backlog_batches: int
    batch_stream_mismatch: int | None
    replayer: str
    streaming: str
    gu_calls_60: dict[str, int | None]
    gu_cong_idx: dict[str, float]
    updated_at: str
    history_labels: list[str] = []
    source: str | None = None
