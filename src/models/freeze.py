import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import yaml

from src.models.compare_stages import check_run_compat
from src.models.features import load_yaml
from src.models.final_guard import artifact_hashes, code_state, data_hash_paths, sha256_file
from src.models.run_stages import stage_runs_path
from src.models.splits import read_variant

log = logging.getLogger(__name__)

BASELINES = ["simple", "b0"]


def dist_modes_of(model: str) -> list[str]:
    """모델 설정(configs/models/{model}.yaml)의 dist_modes. 설정 파일이 없으면 두 설정 모두."""
    path = Path("configs/models") / f"{model}.yaml"
    if path.exists():
        return list(load_yaml(str(path))["dist_modes"])
    return ["plus", "minus"]


def expected_runs(stages_cfg: dict) -> dict[str, list[str]]:
    """동결에 반드시 있어야 할 {모델: [거리]}: 두 계열 단계별 모델은 dist_modes대로(G6는 D+만), simple·b0 D+."""
    out = {m: dist_modes_of(m) for fam in stages_cfg["families"].values() for m in fam.values()}
    out.update({m: ["plus"] for m in BASELINES})
    return out


def check_families(runs: dict[str, dict[str, str]], stages_cfg: dict, splits_dir: str) -> None:
    """계열·거리별로 비교할 run이 같은 분할·시행 횟수·탐색 공간인지 확인한다. D+ 전용 모델(G6)은 D−에서 빠진다."""
    for family in stages_cfg["families"].values():
        for d in ("plus", "minus"):
            group = {st: Path(runs[m][d]) for st, m in family.items() if d in runs.get(m, {})}
            check_run_compat(group, splits_dir)


def build_manifest(
    stage_runs_file: str | Path,
    data_cfg: dict,
    stages_cfg: dict,
    tune_cfg: dict,
    expected: dict[str, list[str]] | None = None,
) -> dict:
    """stage_runs 기록으로 동결 매니페스트를 만든다. 빠진 run이나 비교 불가 run이 있으면 ValueError."""
    info = json.loads(Path(stage_runs_file).read_text("utf-8"))
    splits_dir = info["splits_dir"]
    expected = expected or expected_runs(stages_cfg)
    runs: dict[str, dict[str, str]] = {}
    for name, dists in expected.items():
        for d in dists:
            path = info["runs"].get(name, {}).get(d)
            if not path:
                raise ValueError(f"run이 없다: {name} {d}")
            runs.setdefault(name, {})[d] = path
    check_families(runs, stages_cfg, splits_dir)
    data_sha = {k: sha256_file(p) for k, p in data_hash_paths(data_cfg, splits_dir).items()}
    artifacts = {run: artifact_hashes(run) for by_d in runs.values() for run in by_d.values()}
    variant = read_variant(splits_dir)
    cal_cfg = tune_cfg["calibration"]
    calib_n = {}
    for by_d in runs.values():
        for run in by_d.values():
            thr = json.loads((Path(run) / "threshold.json").read_text("utf-8"))
            calib_n[run] = {"n": thr.get("n"), "fit_from": thr.get("fit_from")}
    tuning_hash = sha256_file(Path("configs/models/tuning.yaml"))
    return {
        "freeze_version": "v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "freeze_tag": data_cfg["freeze_tag"],
        "splits_dir": splits_dir,
        "feature_set": variant.get("feature_set", "v1"),
        "variant": variant["name"],
        "service_model": dict(stages_cfg["service_model"]),
        "runs": runs,
        "search": {
            name: json.loads((Path(by_d["plus"]) / "params.json").read_text("utf-8"))["search"]
            for name, by_d in runs.items()
        },
        "bootstrap": stages_cfg["bootstrap"],
        "compare": {"main": stages_cfg["compare"], "supplementary": stages_cfg["supplementary"]},
        "tuning_yaml_sha256": tuning_hash,
        "calibration": {"fit_from": cal_cfg.get("fit_from"), "clip_eps": cal_cfg["clip_eps"]},
        "calib_n": calib_n,
        "tuning": {"n_trials": tune_cfg["n_trials"], "seed": tune_cfg["seed"]},
        "data_sha256": data_sha,
        "code": code_state(data_cfg),
        "artifact_sha256": artifacts,
    }


def main() -> None:
    """CLI: 동결 매니페스트를 점검하고 --write면 configs/freeze_v1.yaml에 쓴다. 커밋·태그는 사람이 한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", help="stage_runs 파일(기본: main 세트)")
    parser.add_argument(
        "--splits-dir", help="분할 변형 폴더(예: data/splits_v2/train2019-2022_calib1-12)"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_cfg = load_yaml("configs/data.yaml")
    stages_cfg = load_yaml("configs/models/stages.yaml")
    tune_cfg = load_yaml("configs/models/tuning.yaml")
    if not (args.runs or args.splits_dir):
        parser.error("--runs 또는 --splits-dir(분할 변형 폴더)가 필요하다")
    runs_file = args.runs or stage_runs_path(data_cfg, stages_cfg, args.splits_dir)
    manifest = build_manifest(runs_file, data_cfg, stages_cfg, tune_cfg)
    n = sum(len(v) for v in manifest["runs"].values())
    log.info("freeze check runs=%d splits=%s", n, manifest["splits_dir"])
    if args.write:
        out = Path(data_cfg["final"]["manifest"])
        out.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), "utf-8")
        log.info("wrote %s. 이제 커밋하고 git tag %s", out, data_cfg["freeze_tag"])


if __name__ == "__main__":
    main()
