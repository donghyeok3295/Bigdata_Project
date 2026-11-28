"""출동 전 예상(신고→출동) 평소값 표. 설명용이며 확률·순위에 쓰지 않는다(D-026 8번, 규칙 7)."""

import logging
from pathlib import Path

import pandas as pd

from src.models.features import apply_center_rename

log = logging.getLogger(__name__)

COLUMNS = ["center_id", "hour", "median_min", "n"]
BASIS_NAMES = {
    "center_hour": "센터 × 시간대",
    "center": "센터 전체 시간대",
    "pooled": "전체 센터 × 시간대",
}


def build_turnout_table(
    events: pd.DataFrame,
    train_years: tuple[int, int],
    max_lag_min: int,
    center_rename: dict[str, str] | None = None,
) -> pd.DataFrame:
    """학습 기간 이벤트로 (센터, 신고 시각의 시) 신고→출동 중앙값(분) 표를 만든다.

    출동 규칙은 활동량과 같다(0 ≤ 신고→출동 ≤ max_lag_min). center_id가 ""이면 전체 센터, hour가 -1이면 전체 시간대다.
    """
    df = events[["call_ts", "dspt_ts", "center_id"]].copy()
    if center_rename:
        df = apply_center_rename(df, center_rename)
    call = pd.to_datetime(df["call_ts"])
    lag = (pd.to_datetime(df["dspt_ts"]) - call).dt.total_seconds() / 60.0
    ok = call.dt.year.between(*train_years) & lag.between(0, max_lag_min)
    log.info("turnout table rows in=%d valid=%d", len(df), int(ok.sum()))
    d = pd.DataFrame(
        {"center_id": df["center_id"][ok], "hour": call.dt.hour[ok], "lag": lag[ok]}
    ).dropna()

    def agg(by: list[str]) -> pd.DataFrame:
        g = d.groupby(by)["lag"].agg(median_min="median", n="size").reset_index()
        for c in ("center_id", "hour"):
            if c not in g.columns:
                g[c] = "" if c == "center_id" else -1
        return g

    parts = [
        agg(["center_id", "hour"]),
        agg(["center_id"]),
        agg(["hour"]),
    ]
    pooled_all = pd.DataFrame(
        {"center_id": [""], "hour": [-1], "median_min": [d["lag"].median()], "n": [len(d)]}
    )
    out = pd.concat([*parts, pooled_all], ignore_index=True)[COLUMNS]
    out["hour"] = out["hour"].astype("int64")
    out["n"] = out["n"].astype("int64")
    return out


class TurnoutTypical:
    """출동 전 예상 조회. (센터, 시) 표본이 min_n 이상이면 그 값, 아니면 센터 전체(center_min_n 이상), 그것도 부족하면 전체 센터 × 시."""

    def __init__(self, table: pd.DataFrame | None, min_n: int, center_min_n: int | None = None):
        self.min_n = int(min_n)
        self.center_min_n = int(center_min_n if center_min_n is not None else min_n)
        self.lookup: dict[tuple[str, int], tuple[float, int]] = {}
        if table is not None:
            for r in table.itertuples(index=False):
                self.lookup[(str(r.center_id), int(r.hour))] = (float(r.median_min), int(r.n))

    @classmethod
    def from_file(cls, path: str, min_n: int, center_min_n: int | None = None) -> "TurnoutTypical":
        """표 parquet을 읽는다. 없으면 빈 조회기(값 null)."""
        if not Path(path).exists():
            log.warning(
                "출동 전 예상 표 없음(%s): python -m src.api.turnout_source 실행 필요", path
            )
            return cls(None, min_n, center_min_n)
        return cls(pd.read_parquet(path), min_n, center_min_n)

    @property
    def available(self) -> bool:
        """표가 있는지."""
        return bool(self.lookup)

    def at(self, center_id: str, hour: int) -> dict:
        """{'median_min', 'n', 'basis'}. 표가 없으면 값은 None."""
        for basis, key in (
            ("center_hour", (center_id, hour)),
            ("center", (center_id, -1)),
            ("pooled", ("", hour)),
        ):
            hit = self.lookup.get(key)
            need = self.center_min_n if basis == "center" else self.min_n
            if hit is not None and (hit[1] >= need or basis == "pooled"):
                return {"median_min": round(hit[0], 2), "n": hit[1], "basis": basis}
        return {"median_min": None, "n": 0, "basis": None}


def main() -> None:
    """CLI: python -m src.api.turnout_source (학습 기간 이벤트로 data/ref/turnout_typical.parquet 생성)."""
    from src.models.features import load_center_rename, load_yaml

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys_cfg = load_yaml("configs/system.yaml")
    data_cfg = load_yaml("configs/data.yaml")
    t = sys_cfg["turnout_typical"]
    train = tuple(data_cfg["split_years"]["train"])
    cutoff = f"{train[1] + 1}-01-01 00:00:00"
    events = pd.read_parquet(
        data_cfg["features_v2"]["events"],
        columns=["call_ts", "dspt_ts", "center_id"],
        filters=[("call_ts", "<", cutoff)],
    )
    rename = load_center_rename(data_cfg["features_v3"]["center_rename"])
    table = build_turnout_table(
        events, train, int(data_cfg["activity_spark"]["dspt_max_lag_min"]), rename
    )
    out = Path(sys_cfg["paths"]["turnout_typical"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    log.info("turnout typical rows=%d min_n=%d -> %s", len(table), t["min_n"], out)


if __name__ == "__main__":
    main()
