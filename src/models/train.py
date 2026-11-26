import argparse
import hashlib
import json
import logging
import pickle
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.baselines import SimpleRateModel
from src.models.features import load_yaml
from src.models.metrics import log_loss
from src.models.splits import ROUTE_COLS, fix_categories, load_split, route_file, train_categories

log = logging.getLogger(__name__)

WEIGHT_KEYS = {
    "scale_pos_weight", "is_unbalance", "unbalance", "unbalanced_sets", "class_weight",
    "pos_bagging_fraction", "neg_bagging_fraction", "weight_column", "weight", "sample_weight",
}  # fmt: skip
TARGET = "y_late"
DIST_COL = "dist_km"
OUT_OF_JUR_COL = "out_of_jur"
MISSING = "__nan__"
UNSEEN = "__unseen__"


def assert_no_weights(cfg: object) -> None:
    """설정 어디에든 클래스 가중치 키가 있으면 실패한다(규칙 5)."""
    if isinstance(cfg, dict):
        bad = WEIGHT_KEYS & set(cfg)
        if bad:
            raise ValueError(f"가중치 설정은 금지다: {sorted(bad)}")
        for value in cfg.values():
            assert_no_weights(value)
    elif isinstance(cfg, list):
        for value in cfg:
            assert_no_weights(value)


def search_signature(model_cfg: dict, tune_cfg: dict) -> dict:
    """탐색 설정 서명: 시행 횟수·시드·탐색 공간 해시. 비교하는 run끼리 같아야 한다(규칙 6)."""
    kind = model_cfg["kind"]
    if kind == "lgb":
        space = {
            k: tune_cfg[k]
            for k in ("lgb_space", "lgb_fixed", "n_estimators", "early_stopping_rounds")
        }
        n_trials = int(tune_cfg["n_trials"])
    elif kind == "lr":
        space = {"lr_c_grid": tune_cfg["lr_c_grid"]}
        n_trials = int(tune_cfg["lr_c_grid"]["n"])
    else:
        space = {"min_n": model_cfg.get("min_n")}
        n_trials = 0
    digest = hashlib.sha256(json.dumps(space, sort_keys=True).encode("utf-8")).hexdigest()
    return {"kind": kind, "n_trials": n_trials, "seed": int(tune_cfg["seed"]), "space_hash": digest}


def resolve_features(model_cfg: dict, feat_cfg: dict, dist: str) -> dict[str, list[str]]:
    """모델 설정과 D+/D−에 맞춰 수치형·범주형 피처 목록을 정한다."""
    if "features_from" in model_cfg:
        base = feat_cfg[model_cfg["features_from"]]
        numeric = list(base["numeric"]) + [base["distance"]]
        categorical = list(base["categorical"])
    else:
        numeric = list(model_cfg["features"]["numeric"])
        categorical = list(model_cfg["features"]["categorical"])
    numeric += [c for c in model_cfg.get("extra_numeric", []) if c not in numeric]
    if dist == "minus":
        numeric = [c for c in numeric if c != DIST_COL]
    as_cat = model_cfg.get("as_categorical", [])
    numeric_out = [c for c in numeric if c not in as_cat]
    return {
        "numeric": numeric_out,
        "categorical": categorical + [c for c in numeric if c in as_cat],
    }


def sample_params(space: dict, rng: np.random.Generator) -> dict:
    """탐색 공간에서 하이퍼파라미터 한 벌을 뽑는다."""
    out = {}
    for name, spec in space.items():
        lo, hi = spec["low"], spec["high"]
        if spec["type"] == "int":
            out[name] = int(rng.integers(lo, hi + 1))
        elif spec["type"] == "log_float":
            out[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            out[name] = float(rng.uniform(lo, hi))
    return out


def lr_frame(df: pd.DataFrame, spec: dict, categories: dict) -> pd.DataFrame:
    """LR 입력 표. 결측 표시를 붙이고, 범주 결측은 __nan__, 학습에 없던 값은 __unseen__으로 둔다."""
    out = pd.DataFrame(index=df.index)
    for col in spec["numeric"]:
        out[col] = pd.to_numeric(df[col]).astype(float)
    if DIST_COL in spec["numeric"]:
        out["dist_missing"] = out[DIST_COL].isna().astype(float)
    if OUT_OF_JUR_COL in spec["numeric"]:
        out["out_of_jur_missing"] = out[OUT_OF_JUR_COL].isna().astype(float)
    for col in spec["categorical"]:
        values = df[col].astype(object)
        known = values.isin(categories[col])
        coded = values.astype(str).where(known, UNSEEN)
        out[col] = coded.where(values.notna(), MISSING)
    return out


def build_lr(spec: dict, c: float, seed: int) -> Pipeline:
    """결측은 학습 중앙값, 수치 표준화, 범주 원-핫인 로지스틱 회귀."""
    num_cols = list(spec["numeric"])
    if DIST_COL in num_cols:
        num_cols.append("dist_missing")
    if OUT_OF_JUR_COL in num_cols:
        num_cols.append("out_of_jur_missing")
    parts = []
    if num_cols:
        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        parts.append(("num", num, num_cols))
    if spec["categorical"]:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), spec["categorical"]))
    return Pipeline(
        [
            ("prep", ColumnTransformer(parts)),
            ("lr", LogisticRegression(C=c, max_iter=1000, random_state=seed)),
        ]
    )


def lgb_frame(df: pd.DataFrame, spec: dict, categories: dict) -> pd.DataFrame:
    """LightGBM 입력 표. 범주형은 학습 구간 목록으로 고정한다."""
    cols = list(spec["numeric"]) + list(spec["categorical"])
    return fix_categories(df, categories)[cols]


def fit_simple(model_cfg: dict, train: pd.DataFrame) -> tuple[SimpleRateModel, dict]:
    """단순 기준 모델을 학습 구간에 맞춘다."""
    model = SimpleRateModel(model_cfg["min_n"]).fit(train, TARGET)
    return model, {"min_n": model_cfg["min_n"]}


def boundary_side(best_index: int, n: int) -> str | None:
    """최적 격자 위치가 하한이면 low, 상한이면 high, 안쪽이면 None."""
    if n > 1 and best_index == 0:
        return "low"
    if n > 1 and best_index == n - 1:
        return "high"
    return None


def fit_lr(
    spec: dict, tune_cfg: dict, train: pd.DataFrame, valid: pd.DataFrame, categories: dict
) -> tuple[Pipeline, dict]:
    """C 로그 격자를 valid 로그 손실로 고른다."""
    grid = tune_cfg["lr_c_grid"]
    xt, xv = lr_frame(train, spec, categories), lr_frame(valid, spec, categories)
    best, trials = None, []
    for k, c in enumerate(np.logspace(np.log10(grid["low"]), np.log10(grid["high"]), grid["n"])):
        model = build_lr(spec, float(c), tune_cfg["seed"]).fit(xt, train[TARGET])
        score = log_loss(valid[TARGET].to_numpy(), model.predict_proba(xv)[:, 1])
        trials.append({"C": float(c), "valid_log_loss": score})
        log.info("lr C=%.4g valid_log_loss=%.5f", c, score)
        if best is None or score < best[0]:
            best = (score, model, float(c), k)
    score, model, c, k = best
    side = boundary_side(k, len(trials))
    if side:
        log.warning("lr 최적 C=%.4g가 격자 %s 끝이다. 범위 밖에 더 나은 값이 있을 수 있다", c, side)
    info = {
        "C": c,
        "best_valid_log_loss": score,
        "best_at_boundary": side is not None,
        "boundary_side": side,
        "c_curve": [[t["C"], t["valid_log_loss"]] for t in trials],
        "trials": trials,
    }
    return model, info


def fit_lgb(
    spec: dict, tune_cfg: dict, train: pd.DataFrame, valid: pd.DataFrame, categories: dict
) -> tuple[lgb.Booster, dict]:
    """랜덤 탐색 n_trials회, valid 로그 손실로 고른다. 모든 모델이 같은 시행 열을 쓴다."""
    xt, xv = lgb_frame(train, spec, categories), lgb_frame(valid, spec, categories)
    dtrain = lgb.Dataset(xt, train[TARGET], free_raw_data=False)
    dvalid = lgb.Dataset(xv, valid[TARGET], reference=dtrain, free_raw_data=False)
    rng = np.random.default_rng(tune_cfg["seed"])
    best, trials = None, []
    for i in range(tune_cfg["n_trials"]):
        sampled = sample_params(tune_cfg["lgb_space"], rng)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "seed": tune_cfg["seed"],
            "verbose": -1,
            **tune_cfg["lgb_fixed"],
            **sampled,
        }
        t0 = time.time()
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=tune_cfg["n_estimators"],
            valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(tune_cfg["early_stopping_rounds"], verbose=False)],
        )
        score = float(booster.best_score["valid_0"]["binary_logloss"])
        trials.append({"trial": i, "params": sampled, "valid_log_loss": score})
        log.info(
            "lgb trial=%d valid_log_loss=%.5f iters=%d sec=%.1f",
            i,
            score,
            booster.best_iteration,
            time.time() - t0,
        )
        if best is None or score < best[0]:
            best = (score, booster, sampled)
    score, booster, sampled = best
    info = {
        "best_params": sampled,
        "best_valid_log_loss": score,
        "best_iteration": booster.best_iteration,
        "trials": trials,
    }
    return booster, info


def train_model(
    model_cfg: dict,
    tune_cfg: dict,
    feat_cfg: dict,
    dist: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    models_dir: str,
    run_id: str | None = None,
    splits_dir: str | None = None,
) -> Path:
    """모델 하나를 학습해 models/{name}/{dplus|dminus}/{run_id}/에 저장하고 경로를 돌려준다."""
    assert_no_weights(model_cfg)
    assert_no_weights(tune_cfg)
    if dist not in model_cfg["dist_modes"]:
        raise ValueError(f"{model_cfg['name']}은(는) {model_cfg['dist_modes']}만 지원한다")
    kind = model_cfg["kind"]
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(models_dir) / model_cfg["name"] / f"d{dist}" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    spec = {"numeric": [], "categorical": []}
    categories: dict = {}
    if kind != "simple":
        spec = resolve_features(model_cfg, feat_cfg, dist)
        categories = train_categories(train, spec["categorical"])
    if kind == "simple":
        model, info = fit_simple(model_cfg, train)
        (run_dir / "model.pkl").write_bytes(pickle.dumps(model))
    elif kind == "lr":
        model, info = fit_lr(spec, tune_cfg, train, valid, categories)
        (run_dir / "model.pkl").write_bytes(pickle.dumps(model))
    elif kind == "lgb":
        model, info = fit_lgb(spec, tune_cfg, train, valid, categories)
        model.save_model(str(run_dir / "model.txt"), num_iteration=info["best_iteration"])
    else:
        raise ValueError(f"알 수 없는 kind: {kind}")

    features = {"kind": kind, "dist": dist, **spec, "categories": categories}
    (run_dir / "features.json").write_text(json.dumps(features, ensure_ascii=False), "utf-8")
    params = {
        "run_id": run_id,
        "seed": tune_cfg["seed"],
        "n_trials": tune_cfg["n_trials"],
        "n_train": len(train),
        "n_valid": len(valid),
        "splits_dir": splits_dir,
        "search": search_signature(model_cfg, tune_cfg),
        "valid_used_for_selection": True,
        **info,
    }
    if splits_dir and any(c in spec["numeric"] for c in ROUTE_COLS):
        params["route_sha256"] = {
            n: hashlib.sha256(route_file(n, splits_dir).read_bytes()).hexdigest()
            for n in ("train", "valid", "calib")
        }
    (run_dir / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), "utf-8")
    log.info("train %s %s rows=%d sec=%.1f -> %s", model_cfg["name"], dist, len(train),
             time.time() - t0, run_dir)  # fmt: skip
    return run_dir


class Predictor:
    """저장된 실행 폴더에서 모델을 읽어 원 확률을 예측한다."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.features = json.loads((self.run_dir / "features.json").read_text("utf-8"))
        self.kind = self.features["kind"]
        if self.kind == "lgb":
            self.model = lgb.Booster(model_file=str(self.run_dir / "model.txt"))
        else:
            self.model = pickle.loads((self.run_dir / "model.pkl").read_bytes())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """지연 확률(보정 전)을 돌려준다."""
        if self.kind == "simple":
            return self.model.predict(df).to_numpy()
        if self.kind == "lr":
            frame = lr_frame(df, self.features, self.features["categories"])
            return self.model.predict_proba(frame)[:, 1]
        return self.model.predict(lgb_frame(df, self.features, self.features["categories"]))


def main() -> None:
    """CLI: 설정 하나와 D+/D−를 지정해 학습한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dist", choices=["plus", "minus"], required=True)
    parser.add_argument("--n-trials", type=int)
    parser.add_argument("--splits-dir", help="분할 변형 폴더(기본: configs의 splits_dir)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    feat_cfg = load_yaml("configs/features.yaml")
    tune_cfg = load_yaml("configs/models/tuning.yaml")
    if args.n_trials:
        tune_cfg["n_trials"] = args.n_trials
    splits_dir = args.splits_dir or data_cfg["splits_dir"]
    train = load_split("train", splits_dir)
    valid = load_split("valid", splits_dir)
    train_model(
        load_yaml(args.config), tune_cfg, feat_cfg, args.dist, train, valid, data_cfg["models_dir"],
        splits_dir=splits_dir,
    )  # fmt: skip


if __name__ == "__main__":
    main()
