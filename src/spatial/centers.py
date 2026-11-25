import json
import logging
import re
from pathlib import Path

import pandas as pd

from src.models.features import load_yaml
from src.spatial.geocode import Geocoder, gu_of, load_env, load_gu_polygons

log = logging.getLogger(__name__)

COLUMNS = ["center_id", "center_sgg", "lat", "lon", "source", "in_sgg"]


def load_mockup_centers(js_path: str) -> dict[str, tuple[float, float]]:
    """mockup centers.js의 근사 좌표 {center_id: (lat, lon)}."""
    text = Path(js_path).read_text("utf-8")
    body = text[text.index("[") : text.rindex("]") + 1]
    return {c["id"]: (c["lnglat"][1], c["lnglat"][0]) for c in json.loads(body)}


def clean_address(address: str) -> str:
    """센터 주소에서 괄호 부분을 빼고 '서울특별시'를 앞에 붙인다(공개 정보만 검색에 쓴다)."""
    core = re.sub(r"\(.*?\)", "", address).strip()
    return core if core.startswith("서울") else f"서울특별시 {core}"


def build_center_coords(
    ref: pd.DataFrame,
    geocoder: Geocoder | None,
    gus: list[dict],
    manual: pd.DataFrame | None = None,
    mockup: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """센터 좌표표 [center_id, center_sgg, lat, lon, source, in_sgg].

    우선순위: 수동 보정 > 카카오 지오코딩 > mockup 근사(키가 없을 때). 좌표를 못 얻으면 행은 두되 NaN.
    """
    manual_map = {}
    if manual is not None and len(manual):
        manual_map = {r.center_id: (float(r.lat), float(r.lon)) for r in manual.itertuples()}
    use_api = geocoder is not None and geocoder.has_key
    if not use_api:
        log.warning("카카오 키 없음: 센터 좌표는 mockup 근사 좌표(source=mockup_approx)로 대체한다")
    rows = []
    for r in ref.itertuples():
        lat = lon = None
        source = None
        if r.center_id in manual_map:
            (lat, lon), source = manual_map[r.center_id], "manual"
        elif use_api:
            hits = geocoder.search(clean_address(r.address))
            if hits:
                lat, lon, source = hits[0]["lat"], hits[0]["lon"], "kakao"
        if lat is None and mockup and r.center_id in mockup:
            (lat, lon), source = mockup[r.center_id], "mockup_approx"
        in_sgg = bool(lat is not None and gu_of(lat, lon, gus) == r.center_sgg)
        rows.append((r.center_id, r.center_sgg, lat, lon, source, in_sgg))
    out = pd.DataFrame(rows, columns=COLUMNS)
    log.info(
        "center coords rows=%d located=%d in_sgg=%d sources=%s",
        len(out),
        int(out["lat"].notna().sum()),
        int(out["in_sgg"].sum()),
        out["source"].value_counts(dropna=False).to_dict(),
    )
    return out


def main() -> None:
    """CLI: python -m src.spatial.centers → data/ref/center_coords.csv."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    data_cfg = load_yaml("configs/data.yaml")
    sys_cfg = load_yaml("configs/system.yaml")
    gus = load_gu_polygons(sys_cfg["paths"]["gu_geojson_js"])
    gcfg = {**sys_cfg["geocode"], "cache_size": sys_cfg["cache"]["geocode_size"]}
    geocoder = Geocoder(gcfg, gus)
    ref = pd.read_parquet(data_cfg["ref_center_sgg"])
    manual_path = Path(data_cfg["ref"]["center_coords_manual"])
    manual = pd.read_csv(manual_path) if manual_path.exists() else None
    mockup = load_mockup_centers(sys_cfg["paths"]["centers_mockup_js"])
    out = build_center_coords(ref, geocoder, gus, manual, mockup)
    path = Path(data_cfg["ref"]["center_coords"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
