import argparse
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.models.dynamic_features import add_dynamic_features, load_dynamic_sources
from src.models.features import (
    apply_center_rename,
    build_base_table,
    center_sgg_map,
    filter_safety_center,
    load_center_rename,
    load_yaml,
)
from src.models.final_guard import check_ready_for_final, mark_stage_done
from src.models.make_splits import read_export
from src.stream.activity import ActivityIndex

if TYPE_CHECKING:
    from src.spatial.route_eta import RouteEta

log = logging.getLogger(__name__)


def zero_hour_gaps(path: str | Path, test_year: int) -> list[dict]:
    """2025 시간별 건수 CSV에서 0건 시간을 이어 붙인 누락 구간 [{start, end}] (D-023 3번). 시간이 빠지면 ValueError."""
    counts = pd.read_csv(path, dtype={"hour": str})
    hours = pd.to_datetime(counts["hour"])
    full = pd.date_range(f"{test_year}-01-01", f"{test_year + 1}-01-01", freq="h", inclusive="left")
    if len(hours) != len(full) or not (hours.sort_values().to_numpy() == full.to_numpy()).all():
        raise ValueError(
            f"{path}: {test_year}년 전 시간({len(full)}개)이 정확히 한 번씩 있어야 한다"
        )
    zero = hours[counts["n_rows"].astype(int).to_numpy() == 0].sort_values().tolist()
    gaps: list[dict] = []
    for h in zero:
        if gaps and pd.Timestamp(gaps[-1]["end"]) == h:
            gaps[-1]["end"] = str(h + pd.Timedelta(hours=1))
        else:
            gaps.append({"start": str(h), "end": str(h + pd.Timedelta(hours=1))})
    return gaps


def check_test_sources(sources: dict, test_year: int) -> None:
    """2025 별도 입력(이벤트·강수·속도)이 시험 연도 안에 있는지 확인한다. 벗어나면 ValueError."""
    lo, hi = (
        pd.Timestamp(year=test_year, month=1, day=1),
        pd.Timestamp(year=test_year + 1, month=1, day=1),
    )
    for name, col in (("events", "call_ts"), ("weather", "ts"), ("speed_hist", "date")):
        t = pd.to_datetime(sources[name][col])
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
        if t.min() < lo or t.max() >= hi:
            raise ValueError(f"{name}의 {col} 범위 {t.min()}~{t.max()}가 {test_year}년이 아니다")


def load_test_sources(data_cfg: dict, center_rename: dict[str, str] | None = None) -> dict:
    """동결된 2019~2024 입력에 2025 별도 파일(이벤트·강수·속도)을 이어 붙이고 2025 누락 시간을 활동량 누락 구간에 더한다."""
    sources = load_dynamic_sources(data_cfg, center_rename)
    fin = data_cfg["final"]
    test_year = data_cfg["split_years"]["test"][0]
    new = {
        "events": pd.read_parquet(fin["test_events"], columns=list(sources["events"])),
        "weather": pd.read_parquet(fin["test_weather"]),
        "speed_hist": pd.read_parquet(fin["test_speed_hist"]),
    }
    if center_rename:
        new["events"] = apply_center_rename(new["events"], center_rename)
    check_test_sources(new, test_year)
    gaps = zero_hour_gaps(fin["test_hourly_counts"], test_year)
    log.info("2025 누락 구간(0건 시간 병합) %d개", len(gaps))
    for key, frame in new.items():
        sources[key] = pd.concat([sources[key], frame], ignore_index=True)
    base_gaps = (data_cfg.get("activity") or {}).get("gap_days")
    sources["activity_index"] = ActivityIndex.from_events(
        sources["events"], gap_days=[*(base_gaps or []), *gaps]
    )
    return sources


def write_test_route(
    df: pd.DataFrame, data_cfg: dict, splits_dir: str, eta: "RouteEta | None" = None
) -> Path:
    """시험 분할의 경로 피처를 학습과 같은 RouteEta.features_batch로 만들어 {route_dir}/{변형}/test.parquet에 쓴다(동결 후 1회).

    입력 열은 화이트리스트(call_id, dclr_ts, center_id, sgg, dist_km, out_of_jur)뿐이고 라벨 열은 넘기지 않는다.
    """
    from src.spatial.route_eta import FEATURE_COLS, RouteEta, route_keys

    out_dir = Path(data_cfg["features_v3"]["route_dir"]) / Path(splits_dir).name
    out = out_dir / "test.parquet"
    if out.exists():
        raise RuntimeError(f"{out}가 이미 있다. 시험 경로 피처는 한 번만 만든다")
    eta = eta or RouteEta.load(final_eval=True)
    cols = list(load_yaml("configs/route_features.yaml")["route"]["inputs"])
    rows = df[cols].reset_index(drop=True)
    # 1월 초 신고는 전년 12월 24시 bin을 쓰므로 원천이 담당할 연도는 route_key 기준이다
    years = route_keys(rows["dclr_ts"], eta.holidays)["date_b"].dt.year.unique()
    src = eta.default_source(range(int(years.min()), int(years.max()) + 1))
    feat, diag = eta.features_batch(rows.drop(columns=["call_id"]), src)
    res = pd.DataFrame({"call_id": rows["call_id"].to_numpy()})
    for c in FEATURE_COLS:
        res[c] = feat[c].to_numpy()
    res["route_missing"] = res["route_missing"].astype("int8")
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out, index=False)
    diag.assign(call_id=res["call_id"].to_numpy()).to_parquet(
        out_dir / "diag_test.parquet", index=False
    )
    log.info(
        "test route rows=%d missing=%.4f -> %s", len(res), float(res["route_missing"].mean()), out
    )
    return out


def make_test(data_cfg: dict, feat_cfg: dict, manifest_path: str | Path | None = None) -> Path:
    """동결 확인 후 2025 기본 표 → 안전센터 → 동적 피처를 붙여 {splits_dir}/test.parquet를 만든다."""
    manifest = check_ready_for_final(data_cfg, manifest_path)
    out = Path(manifest["splits_dir"]) / "test.parquet"
    if out.exists():
        raise RuntimeError(f"{out}가 이미 있다. 시험 입력은 한 번만 만든다")
    t0 = time.time()
    test_year = data_cfg["split_years"]["test"][0]
    raw = read_export(data_cfg["final"]["test_base_dir"])
    v3 = manifest.get("feature_set") == "v3"
    rename = load_center_rename(data_cfg["features_v3"]["center_rename"]) if v3 else None
    base = build_base_table(raw, data_cfg, feat_cfg, rename, round_km=v3)
    if (base["year"] != test_year).any():
        raise ValueError(f"2025 사본에 {test_year}년이 아닌 행이 있다")
    kept, _ = filter_safety_center(base)
    sources = load_test_sources(data_cfg, rename)
    if v3:
        sources["center_sgg"] = center_sgg_map(data_cfg)
    df = add_dynamic_features(kept, sources, data_cfg, feat_cfg, True)
    train_cols = list(pd.read_parquet(Path(manifest["splits_dir"]) / "calib.parquet").columns)
    if list(df.columns) != train_cols:
        raise ValueError(f"열 구성이 calib과 다르다: {list(df.columns)} != {train_cols}")
    if v3 and (data_cfg.get("final") or {}).get("route_seal"):
        write_test_route(
            df, data_cfg, manifest["splits_dir"]
        )  # 실패하면 test.parquet를 쓰지 않아 다시 실행할 수 있다
    df.to_parquet(out, index=False)
    mark_stage_done(data_cfg, "make_test", {"rows": len(df), "path": str(out)})
    log.info("make_test rows in=%d out=%d sec=%.1f -> %s", len(raw), len(df), time.time() - t0, out)
    return out


def main() -> None:
    """CLI: 동결 태그·해시를 확인한 뒤 시험 분할을 만든다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=None, help="기본: configs/data.yaml의 final.manifest")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    make_test(load_yaml("configs/data.yaml"), load_yaml("configs/features.yaml"), args.manifest)


if __name__ == "__main__":
    main()
