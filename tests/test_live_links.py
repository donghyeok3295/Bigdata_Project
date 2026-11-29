import logging
from datetime import date

import httpx
import pandas as pd
import pytest

from src.api.live_links import (
    LiveLinkTraffic,
    parse_link_xml,
    sample_cong_idx,
    select_links,
)
from src.api.live_runtime import build_live
from src.traffic.live import LiveFetchError, SampleBuffer
from src.weather.live import load_config

CFG = load_config()
KEY = "SECRETKEY123"
OK = ["INFO-000"]
T = pd.Timestamp("2026-11-24 15:30")  # 화요일, 직전 완결 시간 = 15시 bin = [14:00, 15:00)


def xml_ok(link_id: str, speed: float) -> str:
    return (
        "<TrafficInfo><list_total_count>1</list_total_count><RESULT><CODE>INFO-000</CODE>"
        "<MESSAGE>정상 처리되었습니다</MESSAGE></RESULT><row>"
        f"<link_id>{link_id}</link_id><prcs_spd>{speed}</prcs_spd><prcs_trv_time>771</prcs_trv_time>"
        "</row></TrafficInfo>"
    )


XML_ERR = "<response><RESULT><CODE>ERROR-301</CODE><MESSAGE>x</MESSAGE></RESULT></response>"


def make_links(n_a: int, n_b: int) -> pd.DataFrame:
    rows = [("가구", f"a{i}") for i in range(n_a)] + [("나구", f"b{i}") for i in range(n_b)]
    return pd.DataFrame(rows, columns=["sgg", "link_id"])


def make_norm(links: pd.DataFrame, value: float = 20.0) -> dict:
    return {(lid, "weekday", 15): value for lid in links["link_id"]}


def traffic_with(handler, links, norm, key=KEY, min_links=None):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = {**CFG, "traffic": {**CFG["traffic"], "max_workers": 4}}
    if min_links is not None:
        cfg["traffic"]["min_links_per_gu"] = min_links
    return LiveLinkTraffic(
        links, norm, set(), client, cfg, key=key, buffer=SampleBuffer(2, None), auto_refresh=False
    )


def handler_for(speeds: dict[str, float]):
    def handler(req: httpx.Request) -> httpx.Response:
        lid = req.url.path.rsplit("/", 1)[-1]
        if lid not in speeds:
            return httpx.Response(200, text=XML_ERR)
        return httpx.Response(200, text=xml_ok(lid, speeds[lid]))

    return handler


def test_parse_xml_ok_and_error():
    assert parse_link_xml(xml_ok("1220003800", 14), OK) == ("1220003800", 14.0)
    with pytest.raises(LiveFetchError, match="ERROR-301"):
        parse_link_xml(XML_ERR, OK)
    with pytest.raises(LiveFetchError):
        parse_link_xml("<broken", OK)


def test_partial_failure_and_min_links_fallback():
    links = make_links(6, 6)
    speeds = {f"a{i}": 10.0 for i in range(6)} | {
        f"b{i}": 10.0 for i in range(3)
    }  # 나구 3개만 성공
    tr = traffic_with(handler_for(speeds), links, make_norm(links), min_links=5)
    warnings = tr.refresh(force=True)
    assert tr.links_ok == 9 and tr.links_total == 12
    assert not any("조회 실패" in w for w in warnings)  # 일부 실패는 /health 링크 수로만 보인다
    ok = tr.cong_idx(pd.Timestamp("2026-11-24 15:30"), "가구")
    assert ok[1] == 0 and ok[0] == pytest.approx(0.5)  # 최신 관측 대체이므로 대체 경고만 붙는다
    idx, missing, w = tr.cong_idx(T, "나구")
    assert (idx, missing) == (1.0, 1)
    assert any("나구" in x for x in w)


def test_all_failures_keep_buffer_empty():
    links = make_links(6, 0)
    tr = traffic_with(handler_for({}), links, make_norm(links))
    w = tr.refresh(force=True)
    assert any("전부 실패" in x for x in w)
    assert tr.cong_idx(T, "가구")[:2] == (1.0, 1)


def test_cong_idx_is_live_mean_over_norm_mean_same_daytype_hour():
    samples = pd.DataFrame(
        {
            "link_id": ["a0", "a1", "a2", "x"],
            "speed_kmh": pd.array([10.0, 20.0, 30.0, 99.0], dtype="float32"),
        }
    )
    links = make_links(3, 0)
    norm = {("a0", "weekday", 15): 10.0, ("a1", "weekday", 15): 30.0, ("a2", "weekday", 15): 20.0}
    norm[("a0", "offday", 15)] = 1.0
    idx, miss, n = sample_cong_idx(samples, links, norm, "가구", date(2026, 11, 24), 15, set(), 3)
    assert (miss, n) == (0, 3) and idx == pytest.approx(20.0 / 20.0)
    # 공휴일이면 offday 평소 속도
    idx, _, _ = sample_cong_idx(
        samples[:1], links, norm, "가구", date(2026, 11, 24), 15, {date(2026, 11, 24)}, 1
    )
    assert idx == pytest.approx(10.0)


def test_uses_last_complete_hour_bin_only():
    links = make_links(5, 0)
    norm = make_norm(links)
    tr = traffic_with(lambda r: httpx.Response(500), links, norm, min_links=5)
    rows = []
    for lid in links["link_id"]:
        rows += [(lid, 10.0, "2026-11-24 14:20"), (lid, 90.0, "2026-11-24 15:10")]
    s = pd.DataFrame(rows, columns=["link_id", "speed_kmh", "obs_ts"])
    s["speed_kmh"] = s["speed_kmh"].astype("float32")
    s["obs_ts"] = pd.to_datetime(s["obs_ts"])
    tr.buffer.add(s)
    idx, miss, w = tr.cong_idx(T, "가구")
    assert miss == 0 and idx == pytest.approx(0.5) and not w


def test_key_never_in_logs_or_exceptions(caplog):
    links = make_links(3, 0)

    def boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connect failed {req.url}")

    tr = traffic_with(boom, links, make_norm(links))
    with caplog.at_level(logging.DEBUG):
        warnings = tr.refresh(force=True)
    text = " ".join(warnings) + caplog.text
    assert KEY not in text
    from src.api.live_links import fetch_one_link

    with pytest.raises(LiveFetchError) as ei:
        fetch_one_link(KEY, "a0", tr.client, tr.cfg["traffic"])
    assert KEY not in str(ei.value)


def test_no_key_returns_fallback():
    links = make_links(3, 0)
    tr = traffic_with(handler_for({}), links, make_norm(links), key="")
    tr.key = None
    assert tr.cong_idx(T, "가구")[:2] == (1.0, 1)


def test_select_links_deterministic_and_top_by_obs():
    counts = pd.DataFrame(
        {
            "link_id": [f"l{i}" for i in range(10)],
            "sgg": ["가구"] * 10,
            "n_obs": [5, 5, 5, 5, 9, 9, 1, 1, 7, 7],
        }
    )
    a = select_links(counts, 4)
    b = select_links(counts.sample(frac=1, random_state=1), 4)
    assert a.equals(b)
    assert set(a["link_id"][:2]) == {"l4", "l5"}  # 관측 많은 순
    assert set(a["link_id"][2:4]) == {"l8", "l9"}
    assert list(a["rank"]) == [1, 2, 3, 4]


def test_build_counts_only_train_years(tmp_path):
    from src.api.live_links import count_train_obs

    def write(year: int, link: int):
        df = pd.DataFrame(
            {"링크아이디": [link], "권역구분": ["가구"], "01시": [1.0], "02시": [2.0]}
        )
        df.to_parquet(tmp_path / f"speed_{year}.parquet")

    for y, link in [(2019, 1), (2022, 2), (2023, 3)]:
        write(y, link)
    out = count_train_obs(str(tmp_path), "speed_{year}.parquet", [2019, 2022])
    assert set(out["link_id"]) == {"1", "2"}
    assert (out["n_obs"] == 2).all()


def test_build_live_uses_link_traffic_and_source_for_gets_gu_values(tmp_path):
    links = make_links(5, 0).assign(n_obs=1, rank=1)
    links.to_parquet(tmp_path / "links.parquet")
    norm = pd.DataFrame({"link_id": [0], "day_type": ["weekday"], "hour": [15], "norm_kmh": [1.0]})
    norm.to_parquet(tmp_path / "norm.parquet")
    cfg = {**CFG, "traffic": {**CFG["traffic"], "links_path": str(tmp_path / "links.parquet"),
                              "link_norm_path": str(tmp_path / "norm.parquet")}}  # fmt: skip
    import src.api.live_runtime as rt

    orig = rt.load_config
    rt.load_config = lambda: cfg
    try:
        store, collector = build_live({}, set(), httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(500))))  # fmt: skip
    finally:
        rt.load_config = orig
    assert isinstance(store.traffic, LiveLinkTraffic)
    assert collector.traffic is store.traffic and len(store.traffic.links) == 5

    from src.api.route_service import RouteService
    from src.spatial.route_eta import LiveSpeedSource

    links2 = make_links(5, 0)
    tr = traffic_with(lambda r: httpx.Response(500), links2, make_norm(links2, 40.0), min_links=5)
    s = pd.DataFrame(
        {"link_id": list(links2["link_id"]), "speed_kmh": 20.0, "obs_ts": "2026-11-24 14:20"}
    )
    s["speed_kmh"] = s["speed_kmh"].astype("float32")
    s["obs_ts"] = pd.to_datetime(s["obs_ts"])
    tr.buffer.add(s)
    store.traffic = tr
    svc = RouteService.__new__(RouteService)
    svc.mode = "live"
    svc.route = type("R", (), {"ctx": type("C", (), {"gu_names": ["가구", "나구"]})()})()
    src = svc.source_for(lambda g: store.cong(T, g)[0])
    assert isinstance(src, LiveSpeedSource)
    assert src.cong_by_gu["가구"] == pytest.approx(0.5)
    assert src.cong_by_gu["나구"] == 1.0
