import hashlib
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

DATA_YAML = "configs/data.yaml"
TUNING_YAML = "configs/models/tuning.yaml"
FEATURES_YAML = "configs/features.yaml"
STAGES_YAML = "configs/models/stages.yaml"
EVAL_CONDITIONS_YAML = "configs/eval_conditions.yaml"


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    """파일(폴더면 하위 파일 전체를 이름순으로)의 sha256."""
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    h = hashlib.sha256()
    for f in files:
        if path.is_dir():
            h.update(str(f.relative_to(path)).encode("utf-8"))
        with open(f, "rb") as fh:
            while block := fh.read(chunk):
                h.update(block)
    return h.hexdigest()


def tag_exists(tag: str) -> bool:
    """git에 태그가 있는지 확인한다."""
    out = subprocess.run(["git", "tag", "--list", tag], capture_output=True, text=True, check=True)
    return tag in out.stdout.split()


def tagged_text(tag: str, path: str) -> str | None:
    """태그 시점에 커밋된 파일 내용. 없으면 None."""
    out = subprocess.run(
        ["git", "show", f"{tag}:{path.replace(chr(92), '/')}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return out.stdout if out.returncode == 0 else None


def route_hash_paths(data_cfg: dict, splits_dir: str) -> dict[str, Path]:
    """경로 피처 봉인 대상(D-026 11번): 경로 피처 파일, 링크 매칭표, 링크 평소 속도(와 연도 매니페스트), 관할·매핑표, 도로망, 설정.

    data.yaml final.route_seal이 없으면(G6 없이 봉인) 빈 사전이다.
    """
    seal = (data_cfg.get("final") or {}).get("route_seal")
    if not seal:
        return {}
    rcfg = load_yaml_file(seal)
    p = rcfg["paths"]
    root = Path(data_cfg["features_v3"]["route_dir"]) / Path(splits_dir).name
    out = {f"route_{n}": root / f"{n}.parquet" for n in ("train", "valid", "calib")}
    out["route_manifest"] = root / "manifest.json"
    out["linkmatch"] = Path(p["linkmatch"])
    out["link_norm"] = Path(p["link_norm"])
    out["link_norm_manifest"] = Path(str(p["link_norm"]) + ".manifest.json")
    out["link_gu"] = Path(p["link_gu"])
    out["node_jur"] = Path(p["node_jur"])
    out["node_admin"] = Path(p["node_admin"])
    out["center_coords"] = Path(p["center_coords"])
    out["center_rename"] = Path(data_cfg["features_v3"]["center_rename"])
    out["route_features_yaml"] = Path(seal)
    out["routing_yaml"] = Path("configs/routing.yaml")
    graph_dir = Path(load_yaml_file("configs/routing.yaml")["road"]["graph_dir"])
    for n in ("edges.parquet", "nodes.parquet", "edge_geom.npz", "meta.json"):
        out[f"road_{n.split('.')[0]}"] = graph_dir / n
    return out


def load_yaml_file(path: str | Path) -> dict:
    """YAML 설정 파일을 읽는다."""
    return yaml.safe_load(Path(path).read_text("utf-8"))


def data_hash_paths(data_cfg: dict, splits_dir: str) -> dict[str, Path]:
    """동결 대상 입력 파일: 분할 3개, 평소 속도·정체 원자료, 강수, 활동량 이벤트, 공휴일, 데이터·튜닝·피처·단계·조건 정의 설정, 경로 피처 봉인 대상."""
    sd = Path(splits_dir)
    return {
        **route_hash_paths(data_cfg, splits_dir),
        "train": sd / "train.parquet",
        "valid": sd / "valid.parquet",
        "calib": sd / "calib.parquet",
        "speed_norm": Path(data_cfg["ref"]["speed_norm"]),
        "speed_hist": Path(data_cfg["ref"]["speed_hist"]),
        "weather": Path(data_cfg["weather"]["out"]),
        "events": Path(data_cfg["features_v2"]["events"]),
        "holidays": Path(data_cfg["holidays"]),
        "data_yaml": Path(DATA_YAML),
        "tuning_yaml": Path(TUNING_YAML),
        "features_yaml": Path(FEATURES_YAML),
        "stages_yaml": Path(STAGES_YAML),
        "eval_conditions_yaml": Path(EVAL_CONDITIONS_YAML),
    }


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], check=False, capture_output=True, text=True)


def code_hash(data_cfg: dict) -> str:
    """실험 코드 파일(final.code_paths의 .py)을 경로순으로 합친 sha256."""
    h = hashlib.sha256()
    files = []
    for root in data_cfg["final"]["code_paths"]:
        root = Path(root)
        files += sorted(root.rglob("*.py")) if root.is_dir() else [root]
    for f in sorted(set(files)):
        h.update(str(f).replace("\\", "/").encode("utf-8"))
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def code_state(data_cfg: dict) -> dict:
    """동결 시점 코드 상태: git HEAD, 추적 파일 변경 여부, 실험 코드 해시."""
    head = _git("rev-parse", "HEAD").stdout.strip()
    manifest = str(data_cfg["final"]["manifest"]).replace("\\", "/")
    changed = [
        line[3:]
        for line in _git("status", "--porcelain", "--untracked-files=no").stdout.splitlines()
    ]
    dirty = [c for c in changed if c.replace("\\", "/") != manifest]
    untracked = _git(
        "ls-files", "--others", "--exclude-standard", "--", *data_cfg["final"]["code_paths"]
    ).stdout.split()
    if untracked:
        log.warning("실험 코드 경로에 추적되지 않는 파일이 있다: %s", untracked)
    dirty += untracked
    return {"git_head": head, "git_dirty": bool(dirty), "code_sha256": code_hash(data_cfg)}


def verify_code(manifest: dict, data_cfg: dict) -> list[str]:
    """실험 코드 해시와 git 이력이 동결 때와 다른 항목 목록."""
    want = manifest.get("code")
    if not want:
        return ["code: 매니페스트에 코드 상태가 없다"]
    bad = []
    if code_hash(data_cfg) != want["code_sha256"]:
        bad.append("code: 실험 코드 해시 불일치")
    if (
        want["git_head"]
        and _git("merge-base", "--is-ancestor", want["git_head"], "HEAD").returncode
    ):
        bad.append(f"code: 동결 커밋 {want['git_head'][:8]}가 현재 HEAD의 조상이 아니다")
    if want["git_dirty"]:
        log.warning("동결 시점에 커밋되지 않은 변경이 있었다(코드 해시로만 검증한다)")
    return bad


def artifact_hashes(run_dir: str | Path) -> dict[str, str]:
    """run 폴더의 모델 파일·보정기와, 있으면 features.json·threshold.json의 sha256."""
    run_dir = Path(run_dir)
    model = run_dir / "model.txt" if (run_dir / "model.txt").exists() else run_dir / "model.pkl"
    out = {"model": sha256_file(model), "calibrator": sha256_file(run_dir / "calibrator.pkl")}
    for key, name in (("features", "features.json"), ("threshold", "threshold.json")):
        if (run_dir / name).exists():
            out[key] = sha256_file(run_dir / name)
    return out


def manifest_runs(manifest: dict) -> dict[str, dict[str, str]]:
    """매니페스트의 {모델: {거리: run 폴더}}."""
    return manifest["runs"]


def verify_manifest(manifest: dict, data_cfg: dict) -> list[str]:
    """데이터·모델 해시가 매니페스트와 다른 항목 목록. 비어 있어야 통과."""
    bad = []
    for name, path in data_hash_paths(data_cfg, manifest["splits_dir"]).items():
        if not path.exists():
            bad.append(f"{name}: 파일 없음 {path}")
        elif sha256_file(path) != manifest["data_sha256"].get(name):
            bad.append(f"{name}: 해시 불일치")
    bad += verify_code(manifest, data_cfg)
    for run, want in manifest["artifact_sha256"].items():
        try:
            got = artifact_hashes(run)
        except FileNotFoundError:
            bad.append(f"{run}: 모델·보정기 파일 없음")
            continue
        if got != want:
            bad.append(f"{run}: 모델·보정기·피처·임계 해시 불일치")
    return bad


def done_path(data_cfg: dict) -> Path:
    """results/final_eval_done.json 경로."""
    return Path(data_cfg["paths"]["results"]) / data_cfg["final"]["done_file"]


def check_ready_for_final(
    data_cfg: dict, manifest_path: str | Path | None = None, verify_hashes: bool = True
) -> dict:
    """시험 구간을 열기 전 점검: 태그·커밋된 매니페스트·해시·완료 표시. 하나라도 어긋나면 RuntimeError."""
    manifest_path = Path(manifest_path or data_cfg["final"]["manifest"])
    tag = data_cfg["freeze_tag"]
    if not tag_exists(tag):
        raise RuntimeError(f"{tag} 태그가 없어 시험 구간을 열 수 없다")
    if done_path(data_cfg).exists():
        raise RuntimeError(f"{done_path(data_cfg)}가 있다. 시험은 한 번만 연다")
    if not manifest_path.exists():
        raise RuntimeError(f"매니페스트가 없다: {manifest_path}")
    text = manifest_path.read_text("utf-8")
    committed = tagged_text(tag, str(manifest_path))
    if committed is None or committed.replace("\r\n", "\n") != text.replace("\r\n", "\n"):
        raise RuntimeError(f"매니페스트가 {tag} 태그에 커밋된 내용과 다르다")
    manifest = yaml.safe_load(text)
    if verify_hashes:
        bad = verify_manifest(manifest, data_cfg)
        if bad:
            raise RuntimeError("동결 후 입력이 바뀌었다: " + "; ".join(bad))
    return manifest


def mark_final_done(data_cfg: dict, info: dict) -> Path:
    """시험 완료 표시를 쓴다. 이미 있으면 실패한다."""
    path = done_path(data_cfg)
    if path.exists():
        raise RuntimeError(f"{path}가 이미 있다")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"done_at": datetime.now().isoformat(timespec="seconds"), **info}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8")
    return path


def stage_done_path(data_cfg: dict, stage: str) -> Path:
    """results/final_stage_{stage}_done.json (시험 단계별 완료 표시)."""
    return Path(data_cfg["paths"]["results"]) / f"final_stage_{stage}_done.json"


def stage_done(data_cfg: dict, stage: str) -> bool:
    """이 시험 단계의 완료 표시가 있는지."""
    return stage_done_path(data_cfg, stage).exists()


def check_stage_open(data_cfg: dict, stage: str) -> None:
    """이 시험 단계가 이미 끝났으면 RuntimeError."""
    if stage_done_path(data_cfg, stage).exists():
        raise RuntimeError(f"시험 단계 {stage}는 이미 끝났다({stage_done_path(data_cfg, stage)})")


def mark_stage_done(data_cfg: dict, stage: str, info: dict | None = None) -> Path:
    """시험 단계 완료 표시를 쓴다. 이미 있으면 실패한다."""
    check_stage_open(data_cfg, stage)
    path = stage_done_path(data_cfg, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"done_at": datetime.now().isoformat(timespec="seconds"), "stage": stage, **(info or {})}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8")
    return path
