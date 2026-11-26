import logging
from pathlib import Path

import pandas as pd

from src.api.conditions import read_parquet_upto
from src.models.dynamic_features import GU_OPEN_COL, gu_open_for_rows
from src.models.features import apply_center_rename
from src.stream.activity import LAYERS, OPEN_COL, ActivityIndex
from src.traffic.congestion import day_type, day_types

log = logging.getLogger(__name__)

EVENT_COLUMNS = ["call_ts", "dspt_ts", "sgg", "center_id", "cbk_ts"]


class ActivitySource:
    """활동량 공급원. 재생 이벤트 파일이 없으면 모든 값을 None으로 돌려주고 경고를 단다."""

    source = "replay"

    def __init__(self, index: ActivityIndex | None, center_sgg: dict[str, str] | None = None):
        self.index = index
        self.center_sgg = center_sgg or {}

    @classmethod
    def from_file(
        cls,
        path: str,
        max_year: int,
        center_rename: dict[str, str] | None = None,
        center_sgg: dict[str, str] | None = None,
    ) -> "ActivitySource":
        """events.parquet를 읽는다. 없으면 index=None. max_year 이후 이벤트는 읽지 않는다.

        center_rename을 주면 이벤트 center_id에 학습과 같은 매핑을 적용하고(D-026 2번), center_sgg는 gu_open_ctr의 센터 → 소재 구 사전이다(D-027).
        """
        p = Path(path)
        if not p.exists():
            log.warning("재생 이벤트 파일 없음(%s): 활동량은 null", p)
            return cls(None)
        import pyarrow.parquet as pq

        names = set(pq.ParquetFile(p).schema_arrow.names)
        cols = [c for c in EVENT_COLUMNS if c in names]
        df = read_parquet_upto(p, "call_ts", max_year, "activity events", cols)
        if center_rename:
            df = apply_center_rename(df, center_rename)
        return cls(ActivityIndex.from_events(df), center_sgg)

    @property
    def available(self) -> bool:
        """이벤트 인덱스가 있는지."""
        return self.index is not None

    def gu_open_at(self, t: pd.Timestamp, sgg: str) -> tuple[float | None, list[str]]:
        """신고 구 소재 센터들의 출동 중 기록 수(gu_open_ctr). 학습과 같은 gu_open_for_rows를 쓴다. 못 구하면 (None, 경고)."""
        if self.index is None or self.index.open_start is None:
            return None, ["재생 이벤트에 복귀 시각 없음: 관내 센터 출동 중 기록 수는 null"]
        if not self.center_sgg:
            return None, ["센터 소재 구 표 없음: 관내 센터 출동 중 기록 수는 null"]
        ts = pd.Timestamp(t)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
        v = gu_open_for_rows(
            self.index, pd.Series([ts]), pd.Series([sgg], dtype=object), self.center_sgg
        ).iloc[0]
        if pd.isna(v):
            return None, ["최근 12시간이 원본 누락 구간과 겹쳐 관내 센터 출동 중 기록 수는 null"]
        return float(v), []

    def at(self, t: pd.Timestamp, sgg: str, center_id: str) -> tuple[dict, list[str]]:
        """(활동량 4값과 open_dspt_at_t, 못 구한 값은 None, 경고 목록)."""
        if self.index is None:
            return {k: None for k in (*LAYERS, OPEN_COL)}, [
                "재생 이벤트 없음: 활동량은 null(G0은 사용하지 않음)"
            ]
        got = self.index.at(t, sgg, center_id)
        warns = []
        if any(pd.isna(got[k]) for k in LAYERS):
            out = {k: None for k in LAYERS}
            warns.append("원본 누락일과 겹쳐 활동량은 null")
        else:
            out = {k: got[k] for k in LAYERS}
        if pd.isna(got[OPEN_COL]):
            out[OPEN_COL] = None
            if self.index.open_start is None:
                warns.append("재생 이벤트에 복귀 시각 없음: 복귀 전 출동기록 수는 null")
            else:
                warns.append("최근 12시간이 원본 누락 구간과 겹쳐 복귀 전 출동기록 수는 null")
        else:
            out[OPEN_COL] = got[OPEN_COL]
        return out, warns


SGG_LAYERS = ("sgg_calls_60", "sgg_dspt_60")


def build_typical_activity(
    train_path: str, holidays: set, out_path: str | None = None
) -> pd.DataFrame:
    """학습 분할로 활동량 평소값(중앙값) 표를 만든다.

    도시 층은 (요일유형, 시간), 구 층은 (구, 요일유형, 시간), 센터 층은 (센터, 요일유형, 시간)별.
    level=pooled 행은 해당 구·센터 자료가 없을 때 쓰는 전체 중앙값이다. 긴 표(level, key, ...)로 저장한다.
    """
    import pyarrow.parquet as pq

    names = set(pq.ParquetFile(train_path).schema_arrow.names)
    extra = [c for c in (OPEN_COL, GU_OPEN_COL) if c in names]
    cols = ["date", "hour", "sgg", "center_id", *LAYERS, *extra]
    df = pd.read_parquet(train_path, columns=cols)
    center_layers = ("center_dspt_60", *([OPEN_COL] if OPEN_COL in df.columns else []))
    sgg_layers = (*SGG_LAYERS, *([GU_OPEN_COL] if GU_OPEN_COL in df.columns else []))
    pooled_layers = (*LAYERS, *extra)
    df["day_type"] = day_types(df["date"], holidays)
    keys = ["day_type", "hour"]
    parts = []

    def add(level: str, by: str | None, layers: tuple) -> None:
        g = df.groupby(([by] if by else []) + keys, as_index=False)[list(layers)].median()
        g = g.melt(id_vars=([by] if by else []) + keys, var_name="layer", value_name="value")
        g["level"] = level
        g["key"] = g[by].astype(str) if by else ""
        parts.append(g[["level", "key", "day_type", "hour", "layer", "value"]])

    add("pooled", None, pooled_layers)
    add("city", None, ("city_calls_60",))
    add("sgg", "sgg", sgg_layers)
    add("center", "center_id", center_layers)
    out = pd.concat(parts, ignore_index=True)
    log.info("typical activity: rows in=%d out=%d", len(df), len(out))
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
    return out


class TypicalActivity:
    """실시간 모드 활동량 기본값: 학습 기간 같은 요일유형·시간대 중앙값(D-022 4번).

    구 층은 신고 구별, 센터 층은 센터별 값을 쓰고, 없으면 전체 중앙값으로 대체한다.
    """

    source = "typical"

    def __init__(self, table: pd.DataFrame | None, holidays: set):
        self.holidays = holidays
        self.lookup = {}
        if table is not None:
            for r in table.itertuples(index=False):
                self.lookup[(r.level, r.key, r.day_type, int(r.hour), r.layer)] = float(r.value)

    @classmethod
    def from_file(cls, path: str, holidays: set) -> "TypicalActivity":
        """중앙값 표 parquet을 읽는다. 없거나 옛 형식이면 빈 표(활동량 null + 경고)."""
        if not Path(path).exists():
            log.warning(
                "활동량 평소값 표 없음(%s): python -m src.api.activity_source 실행 필요", path
            )
            return cls(None, holidays)
        table = pd.read_parquet(path)
        if "level" not in table.columns:
            log.warning("활동량 평소값 표가 옛 형식(%s): 다시 생성 필요", path)
            return cls(None, holidays)
        return cls(table, holidays)

    @property
    def available(self) -> bool:
        """평소값 표가 있는지."""
        return bool(self.lookup)

    def gu_open_at(self, t: pd.Timestamp, sgg: str) -> tuple[float | None, list[str]]:
        """gu_open_ctr 평소값: (구, 요일유형, 시간) 중앙값, 없으면 전체 중앙값. 표에 없으면 (None, 경고)."""
        dt, hour = day_type(t.date(), self.holidays), int(t.hour)
        v = self.lookup.get(("sgg", str(sgg), dt, hour, GU_OPEN_COL))
        if v is None:
            v = self.lookup.get(("pooled", "", dt, hour, GU_OPEN_COL))
        if v is None:
            return None, ["활동량 평소값 표에 관내 센터 출동 중 기록 수 없음: 다시 생성 필요(null)"]
        return v, []

    def at(self, t: pd.Timestamp, sgg: str, center_id: str) -> tuple[dict, list[str]]:
        """(활동량 4값과 open_dspt_at_t, 없으면 None, 경고 목록). 구·센터별 값이 없으면 전체 중앙값."""
        if not self.lookup:
            return {k: None for k in (*LAYERS, OPEN_COL)}, ["활동량 평소값 표 없음: 활동량은 null"]
        dt, hour = day_type(t.date(), self.holidays), int(t.hour)
        level_key = {
            "city_calls_60": ("city", ""),
            "sgg_calls_60": ("sgg", str(sgg)),
            "sgg_dspt_60": ("sgg", str(sgg)),
            "center_dspt_60": ("center", str(center_id)),
            OPEN_COL: ("center", str(center_id)),
        }
        out = {}
        for layer, (level, key) in level_key.items():
            v = self.lookup.get((level, key, dt, hour, layer))
            if v is None:
                v = self.lookup.get(("pooled", "", dt, hour, layer))
            out[layer] = v
        if all(out[k] is None for k in LAYERS):
            return out, ["활동량 평소값 없음(해당 요일유형·시간): 활동량은 null"]
        return out, []


if __name__ == "__main__":
    from src.models.features import load_holidays, load_yaml

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_yaml("configs/system.yaml")
    tbl = build_typical_activity(
        str(Path(cfg["model"]["baseline_splits_dir"]) / "train.parquet"),
        load_holidays(cfg["paths"]["holidays"]),
        cfg["paths"]["activity_typical"],
    )
    print(tbl.shape)
