import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.calibrate import apply_calibrator
from src.models.train import Predictor

log = logging.getLogger(__name__)


class ModelService:
    """학습된 모델과 보정기를 읽어 보정 확률 p_ontime과 요인 분해를 계산한다."""

    def __init__(self, run_dir: str | Path, label: str | None = None):
        self.run_dir = Path(run_dir)
        self.predictor = Predictor(self.run_dir)
        self.calibrator = pickle.loads((self.run_dir / "calibrator.pkl").read_bytes())
        feats = self.predictor.features
        self.numeric: list[str] = list(feats["numeric"])
        self.categorical: list[str] = list(feats["categorical"])
        self.categories: dict[str, list] = feats.get("categories", {})
        dist = feats.get("dist", "plus")
        self.name = label or f"{self.run_dir.parts[-3].upper()}/d{dist}"
        base_path = self.run_dir / "baseline.json"
        self.baseline: dict | None = (
            json.loads(base_path.read_text("utf-8")) if base_path.exists() else None
        )

    @property
    def required(self) -> list[str]:
        """모델 입력 피처 이름 전체."""
        return self.numeric + self.categorical

    def is_known_center(self, center_id: str) -> bool:
        """center_id가 학습 범주에 있는지. 모델이 center_id 범주를 쓰지 않으면 항상 True."""
        cats = self.categories.get("center_id")
        return "center_id" not in self.categorical or not cats or center_id in set(cats)

    def predict_scores(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(보정 전 점수 = 1 − 원 지연 확률, 보정된 p_ontime). 점수는 설명용이다."""
        missing = [c for c in self.required if c not in rows.columns]
        if missing:
            raise KeyError(f"모델 입력 피처 누락: {missing}")
        raw_late = np.asarray(self.predictor.predict(rows), dtype=float)
        late = apply_calibrator(self.calibrator, raw_late)
        return 1.0 - raw_late, 1.0 - late

    def predict_p_ontime(self, rows: pd.DataFrame) -> np.ndarray:
        """제때 도착 확률 = 1 − 보정된 지연 확률."""
        return self.predict_scores(rows)[1]

    def top_factors(self, row: pd.Series | dict, baseline: dict, k: int = 5) -> list[dict]:
        """피처를 하나씩 기준값으로 바꿨을 때 보정 확률 변화(%p) 상위 k개. 모델 입력 피처만.

        contribution_pp < 0이면 기준값일 때보다 도착 확률을 낮추는 요인이다.
        """
        base_row = {c: row[c] for c in self.required}
        frames = [base_row]
        feats = [c for c in self.required if c in baseline]
        for f in feats:
            alt = dict(base_row)
            alt[f] = baseline[f]
            frames.append(alt)
        p = self.predict_p_ontime(pd.DataFrame(frames))
        out = []
        for f, p_alt in zip(feats, p[1:]):
            value = base_row[f]
            if isinstance(value, float) and np.isnan(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            base = baseline[f]
            if isinstance(base, np.generic):
                base = base.item()
            out.append({"feature": f, "value": value, "baseline": base,
                        "contribution_pp": round(float(p[0] - p_alt) * 100, 2)})  # fmt: skip
        out.sort(key=lambda d: abs(d["contribution_pp"]), reverse=True)
        return [d for d in out if d["contribution_pp"] != 0][:k]
