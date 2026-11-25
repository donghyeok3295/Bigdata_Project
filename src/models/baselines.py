import pandas as pd


class SimpleRateModel:
    """센터×시간대 지연율. 표본이 min_n 미만이면 센터 평균, 그다음 전체 평균."""

    def __init__(self, min_n: int = 50):
        self.min_n = min_n

    def fit(self, df: pd.DataFrame, target: str = "y_late") -> "SimpleRateModel":
        """학습 구간에서 지연율 표를 만든다."""
        center_id = df["center_id"].astype(object)
        self.global_rate = float(df[target].mean())
        by_center = df.groupby(center_id)[target].agg(["mean", "size"])
        self.center = by_center["mean"][by_center["size"] >= self.min_n].to_dict()
        by_cell = df.groupby([center_id, df["hour"]])[target].agg(["mean", "size"])
        self.cell = by_cell["mean"][by_cell["size"] >= self.min_n].to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """센터×시간 → 센터 → 전체 순서로 지연율을 찾는다."""
        keys = zip(df["center_id"].astype(object), df["hour"], strict=True)
        values = [self.cell.get(k, self.center.get(k[0], self.global_rate)) for k in keys]
        return pd.Series(values, index=df.index, dtype=float)
