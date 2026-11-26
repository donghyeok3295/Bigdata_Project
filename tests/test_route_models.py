"""G6 모델 쪽 연결 테스트: 경로 피처 조인, D+ 전용 G6(동결·비교), 봉인 대상, 시험 경로 피처 생성."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import compare_stages as cs
from src.models import final_guard as fg
from src.models import freeze, make_test
from src.models.features import load_yaml
from src.models.splits import ROUTE_COLS, join_route, load_split, route_file
from src.models.train import resolve_features, train_model
from tests.test_final_experiment import fake_run
from tests.test_stage_experiment import STAGES, TUNE, cfg

FEAT = load_yaml("configs/features.yaml")


def _split(tmp_path: Path, feature_set: str | None = "v3", name: str = "splits") -> tuple[str, str]:
    sd = tmp_path / name
    sd.mkdir()
    variant = {
        "name": "v",
        "train_years": [2019, 2022],
        "calib_months": [1, 12],
        "cohort": "center",
    }
    if feature_set:
        variant["feature_set"] = feature_set
    (sd / "variant.json").write_text(json.dumps(variant), "utf-8")
    df = pd.DataFrame(
        {"call_id": ["c3", "c1", "c2"], "dist_km": [1.0, 2.0, np.nan], "y_late": [0, 1, 0]}
    )
    df.to_parquet(sd / "train.parquet", index=False)
    root = tmp_path / "route"
    (root / "v").mkdir(parents=True, exist_ok=True)
    return str(sd), str(root)


def _route(call_ids) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "call_id": call_ids,
            "route_eta_min": [5.0, 7.5, np.nan][: len(call_ids)],
            "route_eta_spread": [1.0, 2.0, np.nan][: len(call_ids)],
            "route_missing": np.array([0, 0, 1], dtype="int8")[: len(call_ids)],
        }
    )


# 12 ---------------------------------------------------------------------------
def test_load_split_joins_route_by_call_id(tmp_path):
    sd, root = _split(tmp_path)
    base = pd.read_parquet(Path(sd) / "train.parquet")
    route = _route(["c1", "c2", "c3"])  # 순서가 달라도 call_id로 붙는다
    route.to_parquet(Path(root) / "v" / "train.parquet", index=False)
    out = load_split("train", sd, route_dir=root)
    assert out["call_id"].tolist() == ["c3", "c1", "c2"]  # 분할 순서 유지
    assert out[list(base.columns)].equals(base)
    by_id = out.set_index("call_id")
    assert by_id.loc["c2", "route_eta_min"] == 7.5 and by_id.loc["c3", "route_missing"] == 1
    assert out["route_missing"].dtype == "int8" and list(out.columns)[-3:] == ROUTE_COLS


def test_load_split_route_join_failures(tmp_path):
    sd, root = _split(tmp_path)
    path = Path(root) / "v" / "train.parquet"
    base = pd.read_parquet(Path(sd) / "train.parquet")
    _route(["c1", "c2"]).to_parquet(path, index=False)  # 행 수 어긋남
    with pytest.raises(ValueError, match="행 수"):
        load_split("train", sd, route_dir=root)
    _route(["c1", "c1", "c2"]).to_parquet(path, index=False)  # 고유하지 않음
    with pytest.raises(ValueError, match="고유"):
        load_split("train", sd, route_dir=root)
    _route(["c1", "c2", "cX"]).to_parquet(path, index=False)  # call_id 없음
    with pytest.raises(ValueError, match="없다"):
        load_split("train", sd, route_dir=root)
    with pytest.raises(ValueError, match="이미 경로 열"):
        join_route(base.assign(route_eta_min=1.0), _route(["c3", "c1", "c2"]))


def test_load_split_without_route_file_or_v2(tmp_path):
    sd, root = _split(tmp_path)
    assert list(load_split("train", sd, route_dir=root).columns) == ["call_id", "dist_km", "y_late"]
    assert route_file("train", sd, root) is None
    _route(["c1", "c2", "c3"]).to_parquet(Path(root) / "v" / "train.parquet", index=False)
    assert route_file("train", sd, root) is not None
    sd2, _ = _split(tmp_path, "v2", "splits_v2")
    assert route_file("train", sd2, root) is None  # v2 분할은 붙이지 않는다
    assert "route_eta_min" not in load_split("train", sd2, route_dir=root).columns


# 14 ---------------------------------------------------------------------------
def test_g6_configs_are_dplus_only_and_use_route_columns():
    for name in ("g6", "lr_g6"):
        c = cfg(name)
        assert c["dist_modes"] == ["plus"]
        spec = resolve_features(c, FEAT, "plus")
        for col in ROUTE_COLS + ["gu_open_ctr"]:
            assert col in spec["numeric"] or col in spec["categorical"]
        with pytest.raises(ValueError, match="plus"):
            train_model(c, TUNE, FEAT, "minus", None, None, "unused")
    g5g, g6 = cfg("g5g")["extra_numeric"], cfg("g6")["extra_numeric"]
    assert g6 == g5g + ROUTE_COLS  # G6 = G5g + 경로 3개
    assert cfg("lr_g6")["extra_numeric"] == cfg("lr_g5g")["extra_numeric"] + ROUTE_COLS


def test_stages_cfg_has_g6_pairs_and_expected_runs_dplus_only():
    assert STAGES["order"][-1] == "g6"
    assert ["g6", "g5g"] in STAGES["compare"] and ["g6", "g0"] in STAGES["supplementary"]
    assert STAGES["families"]["lgb"]["g6"] == "g6" and STAGES["families"]["lr"]["g6"] == "lr_g6"
    exp = freeze.expected_runs(STAGES)
    assert exp["g6"] == ["plus"] and exp["lr_g6"] == ["plus"]
    assert exp["g5g"] == ["plus", "minus"] and exp["lr_g5g"] == ["plus", "minus"]
    assert exp["b0"] == ["plus"]


def test_compare_skips_g6_on_dminus():
    info = {
        "runs": {
            "g0": {"plus": "r/g0p", "minus": "r/g0m"},
            "g5g": {"plus": "r/g5gp", "minus": "r/g5gm"},
            "g6": {"plus": "r/g6p"},
        }
    }
    names = STAGES["families"]["lgb"]
    plus = cs.available_runs(info, names, "plus")
    minus = cs.available_runs(info, names, "minus")
    assert "g6" in plus and "g6" not in minus
    assert ("g6", "g5g", "main") in cs.pairs_for(plus, STAGES)
    assert ("g6", "g0", "supplementary") in cs.pairs_for(plus, STAGES)
    assert all("g6" not in p[:2] for p in cs.pairs_for(minus, STAGES))
    assert ("g5g", "g5", "main") not in cs.pairs_for(minus, STAGES)  # g5 run이 없으면 쌍이 빠진다


def test_freeze_family_check_ignores_missing_dminus_g6(tmp_path):
    sd = "data/splits_v3/x"
    runs = {
        "g0": {
            "plus": str(fake_run(tmp_path, "a", sd, TUNE)),
            "minus": str(fake_run(tmp_path, "b", sd, TUNE)),
        },
        "g6": {"plus": str(fake_run(tmp_path, "c", sd, TUNE, "g6"))},
    }
    stages = {"families": {"lgb": {"g0": "g0", "g6": "g6"}}}
    freeze.check_families(runs, stages, sd)  # D−에 g6가 없어도 오류 없이 통과
    bad = {**runs, "g6": {"plus": str(fake_run(tmp_path, "d", sd, {**TUNE, "n_trials": 3}, "g6"))}}
    with pytest.raises(ValueError, match="탐색 설정"):
        freeze.check_families(bad, stages, sd)


# 봉인 대상 --------------------------------------------------------------------
def test_route_seal_adds_hash_paths_only_when_configured(tmp_path):
    data = load_yaml("configs/data.yaml")
    sd = "data/splits_v3/train2019-2022_calib1-12"
    keys = set(fg.data_hash_paths(data, sd))
    assert {
        "route_train",
        "route_valid",
        "route_calib",
        "linkmatch",
        "link_norm",
        "center_rename",
    } <= keys
    assert {"node_jur", "node_admin", "link_norm_manifest", "route_features_yaml"} <= keys
    assert {"road_edges", "road_nodes", "road_edge_geom", "road_meta"} <= keys
    assert all(fg.data_hash_paths(data, sd)[k].exists() for k in ("road_edges", "road_nodes"))
    assert "src/spatial/route_eta.py" in data["final"]["code_paths"]
    assert "src/spatial" not in data["final"]["code_paths"]  # 웹용 geocode 등은 봉인하지 않는다
    off = {**data, "final": {**data["final"], "route_seal": None}}
    assert not {k for k in fg.data_hash_paths(off, sd) if k.startswith("route_")}
    assert "linkmatch" not in fg.data_hash_paths(off, sd)


# 시험 경로 피처 생성 -----------------------------------------------------------
class StubEta:
    def __init__(self):
        self.holidays: set = set()
        self.seen = {}

    def default_source(self, years):
        self.seen["years"] = list(years)
        return "src"

    def features_batch(self, rows, src, sink=None):
        self.seen["cols"] = list(rows.columns)
        n = len(rows)
        feat = pd.DataFrame(
            {
                "route_eta_min": np.arange(n, dtype=float),
                "route_eta_spread": 1.0,
                "route_missing": np.zeros(n, dtype="int8"),
            }
        )
        diag = pd.DataFrame({"n_cand": np.ones(n, dtype="int32")})
        return feat, diag


def test_write_test_route_uses_whitelist_columns_and_writes_once(tmp_path):
    cols = load_yaml("configs/route_features.yaml")["route"]["inputs"]
    df = pd.DataFrame(
        {
            "call_id": ["a", "b"],
            "dclr_ts": ["2025-01-01 00:10:00", "2025-06-01 12:00:00"],
            "center_id": "C",
            "sgg": "A",
            "dist_km": [1.0, 2.0],
            "out_of_jur": [0.0, 1.0],
            "resp_min": [5.0, 9.0],
            "y_late": [0, 1],
        }
    )
    data_cfg = {"features_v3": {"route_dir": str(tmp_path / "route")}}
    eta = StubEta()
    out = make_test.write_test_route(df, data_cfg, "data/splits_v3/v", eta)
    assert out == tmp_path / "route" / "v" / "test.parquet"
    res = pd.read_parquet(out)
    assert res["call_id"].tolist() == ["a", "b"] and res["route_eta_min"].tolist() == [0.0, 1.0]
    assert eta.seen["cols"] == [c for c in cols if c != "call_id"]  # 라벨 열은 넘기지 않는다
    assert eta.seen["years"] == [2024, 2025]  # 1월 초 신고는 전년 24시 bin
    assert (tmp_path / "route" / "v" / "diag_test.parquet").exists()
    with pytest.raises(RuntimeError, match="한 번만"):
        make_test.write_test_route(df, data_cfg, "data/splits_v3/v", StubEta())


# 서비스 연결 ------------------------------------------------------------------
class StubRoute:
    def __init__(self):
        self.calls = []

    def features_one(self, center_id, sgg, d, out_of_jur, t, src):
        self.calls.append((center_id, sgg, d, out_of_jur, t, src))
        return {"route_eta_min": 6.5, "route_eta_spread": 2.0, "route_missing": 0}


def test_build_rows_route_columns_only_change_when_route_given():
    from src.api.features_service import SERVICE_COLUMNS, build_rows

    data_cfg = load_yaml("configs/data.yaml")
    ref = pd.DataFrame({"center_id": ["C1"], "center_sgg": ["강남구"]})
    items = [{"center_id": "C1", "sgg": "강남구", "dist_km": 3.0}]
    ts = pd.Timestamp("2024-06-12 18:30:00", tz="Asia/Seoul")
    plain = build_rows(items, ts, set(), ref, data_cfg)
    stub = StubRoute()
    with_route = build_rows(items, ts, set(), ref, data_cfg, route=stub, route_src="live")
    other = [c for c in SERVICE_COLUMNS if c not in ROUTE_COLS]
    assert plain[other].equals(with_route[other])  # 서비스 모델이 쓰는 열(확률)은 그대로다
    assert plain[ROUTE_COLS].isna().all().all()
    assert with_route["route_eta_min"].iat[0] == 6.5 and with_route["route_missing"].iat[0] == 0
    assert stub.calls[0][:3] == ("C1", "강남구", 3.0) and stub.calls[0][5] == "live"


# 서버 Spark 보조 함수(pyspark 없이 순수 함수만) --------------------------------
def test_route_spark_pure_helpers():
    from src.pipeline.route_spark import hour_column, percentile_position

    x = np.sort(np.random.default_rng(0).uniform(0, 30, 30))
    for q in (0.1, 0.9):
        lo, frac = percentile_position(30, q)
        assert x[lo] + (x[min(lo + 1, 29)] - x[lo]) * frac == pytest.approx(
            np.percentile(x, q * 100)
        )
    assert hour_column(["일자", "01시", "~02시", "24시"], 2) == "~02시"
    with pytest.raises(ValueError):
        hour_column(["01시", "~01시"], 1)
    with pytest.raises(ValueError):
        hour_column(["01시"], 5)
    cfg = load_yaml("configs/server/route_spark.yaml")["route_spark"]
    route = load_yaml("configs/route_features.yaml")
    assert (
        cfg["speed_clip_kmh"] == route["route"]["speed_clip_kmh"]
        and cfg["k"] == route["backtrack"]["k"]
    )
    assert cfg["cong_clip"] == load_yaml("configs/routing.yaml")["road"]["cong_clip"]
    assert cfg["tol_min"] == route["route"]["spark_tol_min"]
