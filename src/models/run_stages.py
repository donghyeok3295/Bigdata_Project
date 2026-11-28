import argparse
import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.models.calibrate import calibrate_run
from src.models.compare_stages import run_compare
from src.models.dup_report import write_report
from src.models.eval_conditions import CONFIG as EVAL_CONDITIONS_YAML
from src.models.eval_conditions import run_final_conditions
from src.models.evaluate import append_results, evaluate_run, result_paths
from src.models.features import load_yaml
from src.models.final_guard import (
    check_ready_for_final,
    check_stage_open,
    mark_final_done,
    mark_stage_done,
    stage_done,
)
from src.models.make_test import make_test
from src.models.splits import load_split, read_variant
from src.models.train import train_model

log = logging.getLogger(__name__)


def stage_runs_path(
    data_cfg: dict, stages_cfg: dict, splits_dir: str, set_id: str = "main"
) -> Path:
    """work/stage_runs_{variant}_{set_id}.json. v2처럼 feature_set이 있으면 이름 앞에 붙인다."""
    variant = read_variant(splits_dir)
    name = variant["name"]
    if variant.get("feature_set"):
        name = f"{variant['feature_set']}_{name}"
    file = stages_cfg["stage_runs_file"].format(variant=name, set_id=set_id)
    return Path(data_cfg["paths"]["work"]) / file


def check_repro(info: dict, stages_cfg: dict) -> dict:
    """G0 D+ 재학습의 valid log loss가 중간발표 값과 허용 오차 안인지 비교한다."""
    ref = stages_cfg["repro"]
    run = info["runs"].get(ref["model"], {}).get(ref["dist"])
    if run is None:
        return {}
    params = json.loads((Path(run) / "params.json").read_text("utf-8"))
    if params.get("search", {}).get("n_trials") != ref["n_trials"]:
        log.info("repro 건너뜀: 시행 횟수가 %s가 아니다(스모크)", ref["n_trials"])
        return {}
    got = float(params["best_valid_log_loss"])
    diff = got - float(ref["valid_log_loss"])
    out = {"run": run, "valid_log_loss": got, "reference": ref["valid_log_loss"], "diff": diff,
           "ok": abs(diff) <= float(ref["tol"])}  # fmt: skip
    log.info("repro %s %s valid_log_loss=%.6f ref=%.6f diff=%+.6f ok=%s", ref["model"],
             ref["dist"], got, ref["valid_log_loss"], diff, out["ok"])  # fmt: skip
    if not out["ok"]:
        log.warning("G0 재현성 허용 오차(%s)를 넘었다", ref["tol"])
    return out


def run_stages(
    dist: str,
    splits_dir: str,
    models: list[str],
    results_tag: str = "final",
    data_cfg: dict | None = None,
    tune_cfg: dict | None = None,
    run_id: str | None = None,
    set_id: str = "main",
    reset: bool = False,
) -> dict:
    """모델 목록을 학습 → 보정 → 평가하고 (모델, 거리) → run 폴더를 stage_runs 파일에 기록한다."""
    data_cfg = {**(data_cfg or load_yaml("configs/data.yaml")), "splits_dir": splits_dir}
    tune_cfg = tune_cfg or load_yaml("configs/models/tuning.yaml")
    feat_cfg = load_yaml("configs/features.yaml")
    stages_cfg = load_yaml("configs/models/stages.yaml")
    metrics_path, calib_path = result_paths(tune_cfg, data_cfg["paths"]["results"], results_tag)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    train = load_split("train", splits_dir)
    valid = load_split("valid", splits_dir)
    log.info("run_stages splits=%s set=%s train=%d valid=%d models=%s", splits_dir, set_id,
             len(train), len(valid), models)  # fmt: skip
    path = stage_runs_path(data_cfg, stages_cfg, splits_dir, set_id)
    if path.exists() and not reset:
        info = json.loads(path.read_text("utf-8"))
    else:
        info = {"runs": {}}
    info.update({"splits_dir": splits_dir, "set_id": set_id, "n_trials": tune_cfg["n_trials"]})
    runs: dict[str, dict[str, str]] = {}
    for name in models:
        cfg = load_yaml(f"configs/models/{name}.yaml")
        for d in ["plus", "minus"] if dist == "both" else [dist]:
            if d not in cfg["dist_modes"]:
                continue
            t0 = time.time()
            run = train_model(
                cfg, tune_cfg, feat_cfg, d, train, valid, data_cfg["models_dir"], run_id,
                splits_dir,
            )  # fmt: skip
            calibrate_run(run, data_cfg, tune_cfg)
            metrics, rel = evaluate_run(run, data_cfg, tune_cfg)
            append_results(metrics, metrics_path)
            append_results(rel, calib_path)
            runs.setdefault(name, {})[d] = str(run)
            info["runs"].setdefault(name, {})[d] = str(run)
            if set_id == "main":  # 중간발표 기준값은 기본 분할(학습 2019–22)에만 맞다
                info["repro"] = check_repro(info, stages_cfg) or info.get("repro", {})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
            log.info("stage %s %s done sec=%.1f -> %s", name, d, time.time() - t0, run)
    return runs


def run_final_eval(data_cfg: dict, tune_cfg: dict, results_tag: str = "final") -> int:
    """동결 매니페스트의 run을 시험 구간으로 평가한다(재학습·재보정 없음). 단계 완료 표시를 쓰고 재실행은 거부한다."""
    manifest = check_ready_for_final(data_cfg)
    check_stage_open(data_cfg, "evaluate")
    data_cfg = {**data_cfg, "splits_dir": manifest["splits_dir"]}
    metrics_path, calib_path = result_paths(tune_cfg, data_cfg["paths"]["results"], results_tag)
    n = 0
    for name, by_dist in manifest["runs"].items():
        for d, run in by_dist.items():
            t0 = time.time()
            metrics, rel = evaluate_run(run, data_cfg, tune_cfg, final_eval=True)
            append_results(metrics, metrics_path)
            append_results(rel, calib_path)
            n += 1
            log.info("final-eval %s %s sec=%.1f", name, d, time.time() - t0)
    mark_stage_done(data_cfg, "evaluate", {"n_runs": n, "results_tag": results_tag})
    return n


def run_final(data_cfg: dict, tune_cfg: dict, feat_cfg: dict, stages_cfg: dict) -> None:
    """시험 단일 진입점: make_test → 동결 run 전체 평가 → 단계 비교 → 조건별 평가 → dup 보고 → 완료 표시(D-023 4번, D-027).

    단계별 완료 표시가 있는 단계는 건너뛰고 이어서 돈다. 최종 완료 표시는 맨 끝에 한 번만 찍고, 그 뒤엔 거부한다.
    """
    manifest = check_ready_for_final(data_cfg)
    if (
        stage_done(data_cfg, "make_test")
        or (Path(manifest["splits_dir"]) / "test.parquet").exists()
    ):
        log.info("make_test를 건너뛴다(이미 끝났거나 test.parquet가 있다)")
    else:
        make_test(data_cfg, feat_cfg)
    if stage_done(data_cfg, "evaluate"):
        log.info("evaluate 단계는 이미 끝나 건너뛴다")
    else:
        run_final_eval(data_cfg, tune_cfg)
    if stage_done(data_cfg, "compare"):
        log.info("compare 단계는 이미 끝나 건너뛴다")
    else:
        run_compare(
            data_cfg["final"]["manifest"], "both", "test", "calibrated",
            list(stages_cfg["families"]), data_cfg, tune_cfg, stages_cfg, final_eval=True,
        )  # fmt: skip
    if stage_done(data_cfg, "conditions"):
        log.info("conditions 단계는 이미 끝나 건너뛴다")
    else:
        t0 = time.time()
        run_final_conditions(
            Path(data_cfg["paths"]["results"]) / "conditions" / "conditions_test.csv",
            load_yaml(EVAL_CONDITIONS_YAML), data_cfg, stages_cfg, tune_cfg, manifest,
        )  # fmt: skip
        log.info("conditions 단계 sec=%.1f", time.time() - t0)
    write_report(
        "test", manifest["splits_dir"], data_cfg["paths"]["results"], True, data_cfg["freeze_tag"]
    )  # 보고 전용(D-025 6번)
    mark_final_done(data_cfg, {"manifest": str(data_cfg["final"]["manifest"])})


def backup_file(path: Path, stamp: str) -> Path | None:
    """파일이 있으면 {이름}.bak_{stamp}로 옮기고 새 경로를 돌려준다."""
    if not path.exists():
        return None
    dest = path.with_name(f"{path.name}.bak_{stamp}")
    shutil.move(str(path), str(dest))
    return dest


def recalibrate(
    runs_file: str | Path,
    data_cfg: dict,
    tune_cfg: dict,
    stages_cfg: dict,
    results_tag: str = "final",
    refit: bool = False,
) -> pd.DataFrame:
    """재학습 없이 기존 run의 보정기(calibrator.pkl)로 자르기를 적용해 평가·비교를 다시 쓴다(D-023 1번). 지표표를 돌려준다.

    refit이면 보정기를 tuning.yaml calibration 설정으로 다시 맞춘다(D-025). 단계 비교는 raw·crossfit만
    쓰므로 보정기와 무관해 다시 계산하지 않고 delta.csv도 건드리지 않는다.
    """
    info = json.loads(Path(runs_file).read_text("utf-8"))
    splits_dir = info["splits_dir"]
    data_cfg = {**data_cfg, "splits_dir": splits_dir}
    metrics_path, calib_path = result_paths(tune_cfg, data_cfg["paths"]["results"], results_tag)
    delta_path = Path(data_cfg["paths"]["results"]) / stages_cfg["delta_file"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for path in (metrics_path, calib_path) + (() if refit else (delta_path,)):
        moved = backup_file(path, stamp)
        if moved:
            log.info("백업 %s -> %s", path, moved)
    tables = []
    for name, by_dist in info["runs"].items():
        for d, run in by_dist.items():
            t0 = time.time()
            if refit:
                calibrate_run(run, data_cfg, tune_cfg)
            metrics, rel = evaluate_run(run, data_cfg, tune_cfg)
            append_results(metrics, metrics_path)
            append_results(rel, calib_path)
            tables.append(metrics)
            log.info("recalibrate %s %s sec=%.1f", name, d, time.time() - t0)
    if refit:
        return pd.concat(tables, ignore_index=True)
    families = list(stages_cfg["families"])
    for split, stage in (("calib", "crossfit"), ("calib", "raw"), ("valid", "raw")):
        run_compare(runs_file, "both", split, stage, families, data_cfg, tune_cfg, stages_cfg)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """CLI: 단계 모델을 학습·보정·평가한다. 결과는 --results-tag(기본 final) 파일에 쓴다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", choices=["plus", "minus", "both"], default="both")
    parser.add_argument("--splits-dir", help="분할 폴더(기본: configs의 splits_dir)")
    parser.add_argument("--family", choices=["lgb", "lr", "all"], default="lgb")
    parser.add_argument("--models", nargs="+", help="설정 이름 직접 지정(--family보다 우선)")
    parser.add_argument("--results-tag", default="final", help="final(기본) | midterm | smoke")
    parser.add_argument("--set-id", default="main", help="실행 세트 이름(stage_runs 파일 이름)")
    parser.add_argument("--reset", action="store_true", help="같은 세트의 기존 기록을 지우고 시작")
    parser.add_argument("--n-trials", type=int, help="LightGBM 시행 횟수 덮어쓰기(스모크 전용)")
    parser.add_argument("--sandbox", help="모델·결과·work를 이 폴더 아래에 쓴다(스모크용)")
    parser.add_argument(
        "--final-eval", action="store_true", help="동결 후 시험 1회(make_test→평가→비교→완료 표시)"
    )
    parser.add_argument(
        "--recalibrate", action="store_true",
        help="재학습 없이 보정 자르기를 적용해 평가·비교를 다시 쓴다(--runs 필요)",
    )  # fmt: skip
    parser.add_argument("--runs", help="--recalibrate용 stage_runs 파일")
    parser.add_argument(
        "--refit-calibrator", action="store_true",
        help="--recalibrate에서 보정기도 다시 맞춘다(D-025, 단계 비교는 다시 하지 않음)",
    )  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    stages_cfg = load_yaml("configs/models/stages.yaml")
    tune_cfg = load_yaml("configs/models/tuning.yaml")
    if args.recalibrate:
        if not args.runs:
            parser.error("--recalibrate에는 --runs가 필요하다")
        recalibrate(
            args.runs, data_cfg, tune_cfg, stages_cfg, args.results_tag, args.refit_calibrator
        )
        return
    if args.final_eval:
        run_final(data_cfg, tune_cfg, load_yaml("configs/features.yaml"), stages_cfg)
        return
    if args.n_trials:
        if args.set_id == "main":
            parser.error("--n-trials는 --set-id main에 쓸 수 없다(규칙 6: 같은 시행 횟수)")
        tune_cfg["n_trials"] = args.n_trials
    if args.sandbox:
        box = Path(args.sandbox)
        data_cfg["models_dir"] = str(box / "models")
        data_cfg["paths"] = {**data_cfg["paths"], "work": str(box / "work"),
                             "results": str(box / "results")}  # fmt: skip
    models = args.models
    if not models:
        fams = list(stages_cfg["families"]) if args.family == "all" else [args.family]
        models = [stages_cfg["families"][f][s] for f in fams for s in stages_cfg["order"]]
    run_stages(
        args.dist, args.splits_dir or data_cfg["splits_dir"], models, args.results_tag, data_cfg,
        tune_cfg, set_id=args.set_id, reset=args.reset,
    )  # fmt: skip


if __name__ == "__main__":
    main()
