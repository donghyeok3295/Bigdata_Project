import json
import logging
import os
import re
from collections import OrderedDict
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

MAX_RESULTS = 5


def load_env(path: str = ".env") -> None:
    """.env의 KEY=VALUE를 환경변수에 넣는다(이미 있는 값은 유지, 값은 로그에 남기지 않는다)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text("utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def load_gu_polygons(js_path: str) -> list[dict]:
    """mockup seoul_gu.js(window.SEOUL_GU = {...};)에서 구 이름과 폴리곤 좌표를 읽는다."""
    text = Path(js_path).read_text("utf-8")
    body = text[text.index("{") : text.rindex("}") + 1]
    feats = json.loads(body)["features"]
    out = []
    for f in feats:
        geom = f["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        out.append({"name": f["properties"]["name"], "polygons": polys})
    return out


def _in_ring(lon: float, lat: float, ring: list) -> bool:
    """레이 캐스팅으로 점이 고리 안에 있는지 판정한다."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def gu_of(lat: float, lon: float, gus: list[dict]) -> str | None:
    """좌표가 속한 서울 구 이름. 서울 밖이면 None."""
    for gu in gus:
        for poly in gu["polygons"]:
            if _in_ring(lon, lat, poly[0]) and not any(_in_ring(lon, lat, h) for h in poly[1:]):
                return gu["name"]
    return None


class Geocoder:
    """주소·장소 검색과 좌표 → 행정구역. 카카오 우선, 키가 없거나 실패하면 Nominatim 대체.

    타임아웃·재시도 1회·LRU 캐시. 대체 경로는 warnings에 이유를 남긴다.
    """

    def __init__(self, cfg: dict, gus: list[dict], client: httpx.Client | None = None):
        self.cfg = cfg
        self.gus = gus
        self.key = os.environ.get(cfg["kakao_key_env"]) or None
        self.client = client or httpx.Client(timeout=cfg["timeout_s"])
        self.retries = int(cfg["retries"])
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = int(cfg.get("cache_size", 512))
        self.warnings: list[str] = []
        if not self.key:
            self.warn(f"{cfg['kakao_key_env']} 없음: 카카오 대신 {cfg['fallback']} 대체 사용")

    @property
    def has_key(self) -> bool:
        """카카오 키가 설정돼 있는지(값은 노출하지 않는다)."""
        return self.key is not None

    def warn(self, msg: str) -> None:
        """경고를 기록한다(중복 제거)."""
        if msg not in self.warnings:
            self.warnings.append(msg)
            log.warning(msg)

    def _get(self, url: str, params: dict, headers: dict | None = None) -> dict:
        """GET JSON. 실패하면 재시도 후 예외를 그대로 올린다."""
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                res = self.client.get(url, params=params, headers=headers)
                res.raise_for_status()
                return res.json()
            except (httpx.HTTPError, ValueError) as e:
                last = e
        assert last is not None
        raise last

    def _cached(self, key: tuple, fn):
        """LRU 캐시를 거친다."""
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        value = fn()
        self.cache[key] = value
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value

    def _kakao(self, path: str, params: dict) -> dict:
        """카카오 로컬 API 호출."""
        headers = {"Authorization": f"KakaoAK {self.key}"}
        return self._get(self.cfg["kakao_url"] + path, params, headers)

    def _search_kakao(self, q: str) -> list[dict]:
        """카카오 주소 검색, 결과가 없으면 키워드 검색."""
        out = []
        for d in self._kakao("/v2/local/search/address.json", {"query": q})["documents"]:
            label = d.get("address_name") or q
            out.append(
                {"label": label, "lat": float(d["y"]), "lon": float(d["x"]), "precise": True}
            )
        if not out:
            for d in self._kakao("/v2/local/search/keyword.json", {"query": q})["documents"]:
                label = f"{d['place_name']} · {d.get('address_name', '')}".strip(" ·")
                out.append({"label": label, "lat": float(d["y"]), "lon": float(d["x"]),
                            "precise": True})  # fmt: skip
        return out

    def _search_nominatim(self, q: str) -> list[dict]:
        """Nominatim 검색(서울 우선 범위)."""
        params = {"q": q, "format": "jsonv2", "limit": MAX_RESULTS, "countrycodes": "kr",
                  "accept-language": "ko"}  # fmt: skip
        headers = {"User-Agent": self.cfg["user_agent"]}
        rows = self._get(self.cfg["nominatim_url"] + "/search", params, headers)
        return [
            {"label": r["display_name"], "lat": float(r["lat"]), "lon": float(r["lon"]),
             "precise": r.get("addresstype") not in ("city", "state", "suburb", "county")}
            for r in rows
        ]  # fmt: skip

    def search(self, q: str) -> list[dict]:
        """주소·장소 검색 결과 최대 5개 [{label, lat, lon, precise}]. 모두 실패하면 빈 목록."""
        q = q.strip()
        if not q:
            return []
        return self._cached(("search", q), lambda: self._search_uncached(q))

    def _search_uncached(self, q: str) -> list[dict]:
        """카카오 → 대체 순서로 검색한다."""
        if self.key:
            try:
                return self._search_kakao(q)[:MAX_RESULTS]
            except (httpx.HTTPError, ValueError, KeyError) as e:
                self.warn(f"카카오 검색 실패({type(e).__name__}): 대체 검색 사용")
        try:
            return self._search_nominatim(q)[:MAX_RESULTS]
        except (httpx.HTTPError, ValueError, KeyError) as e:
            self.warn(f"대체 검색 실패({type(e).__name__})")
            return []

    def region(self, lat: float, lon: float) -> dict:
        """좌표의 {sgg, hdong, bdong, address}. 서울 밖이면 sgg=None. 행정동·법정동은 못 얻으면 None."""
        key = ("region", round(lat, 5), round(lon, 5))
        return self._cached(key, lambda: self._region_uncached(lat, lon))

    def _region_uncached(self, lat: float, lon: float) -> dict:
        """구·동·주소는 카카오로 얻는다. 카카오가 없으면 구는 폴리곤, 동·주소는 Nominatim 역지오코딩."""
        out = {"sgg": gu_of(lat, lon, self.gus), "hdong": None, "bdong": None, "address": None}
        if self.key:
            try:
                docs = self._kakao("/v2/local/geo/coord2regioncode.json", {"x": lon, "y": lat})
                for d in docs["documents"]:
                    if d["region_type"] == "H":
                        out["hdong"] = d["region_3depth_name"]
                        out["address"] = d["address_name"]
                    elif d["region_type"] == "B":
                        out["bdong"] = d["region_3depth_name"]
                # 단순화된 구 폴리곤은 구 경계(예: 강남대로)에서 틀릴 수 있어, 동과 같은 출처(카카오)의 구를 우선한다
                seoul = [
                    d
                    for d in docs["documents"]
                    if d.get("region_1depth_name", "").startswith("서울")
                ]
                if seoul:
                    out["sgg"] = seoul[0]["region_2depth_name"]
                elif out["sgg"] is None and docs["documents"]:
                    out["sgg"] = docs["documents"][0]["region_2depth_name"]
                return out
            except (httpx.HTTPError, ValueError, KeyError) as e:
                self.warn(f"카카오 행정구역 조회 실패({type(e).__name__}): 대체 사용")
        try:
            params = {"lat": lat, "lon": lon, "format": "jsonv2", "accept-language": "ko"}
            headers = {"User-Agent": self.cfg["user_agent"]}
            row = self._get(self.cfg["nominatim_url"] + "/reverse", params, headers)
            out["address"] = row.get("display_name")
            addr = row.get("address", {})
            dong = addr.get("quarter") or addr.get("suburb") or addr.get("neighbourhood")
            if dong and re.search(r"동$", dong):
                out["bdong"] = dong
        except (httpx.HTTPError, ValueError, KeyError) as e:
            self.warn(f"대체 역지오코딩 실패({type(e).__name__})")
        return out
