import httpx

from src.spatial.geocode import Geocoder

CFG = {
    "kakao_key_env": "TEST_KAKAO_KEY",
    "kakao_url": "https://kakao.test",
    "nominatim_url": "https://nominatim.test",
    "user_agent": "test",
    "timeout_s": 1,
    "retries": 0,
    "fallback": "nominatim",
}
# 단순화 폴리곤에서는 서초구로 잡히는 정사각형(경계 오차 재현)
GUS = [
    {
        "name": "서초구",
        "polygons": [[[[126.9, 37.4], [127.1, 37.4], [127.1, 37.6], [126.9, 37.6], [126.9, 37.4]]]],
    }
]


def _doc(gu: str, dong: str, rtype: str, si: str = "서울특별시") -> dict:
    return {
        "region_type": rtype,
        "region_1depth_name": si,
        "region_2depth_name": gu,
        "region_3depth_name": dong,
        "address_name": f"{si} {gu} {dong}",
    }


def _geocoder(monkeypatch, docs: list[dict]) -> Geocoder:
    monkeypatch.setenv("TEST_KAKAO_KEY", "dummy")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"documents": docs}))
    )
    return Geocoder(CFG, GUS, client)


def test_region_prefers_kakao_gu_over_polygon(monkeypatch):
    g = _geocoder(monkeypatch, [_doc("강남구", "역삼동", "B"), _doc("강남구", "역삼1동", "H")])
    out = g.region(37.4981, 127.0280)
    assert out["sgg"] == "강남구"
    assert out["hdong"] == "역삼1동"
    assert out["bdong"] == "역삼동"


def test_region_keeps_polygon_when_kakao_outside_seoul(monkeypatch):
    g = _geocoder(monkeypatch, [_doc("성남시 분당구", "정자동", "B", si="경기도")])
    assert g.region(37.5, 127.0)["sgg"] == "서초구"
