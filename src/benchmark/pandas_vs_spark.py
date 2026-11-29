"""서버 단독 실행용 pandas vs Spark 벤치마크(FR-D-13). pyspark, pandas, numpy, pyarrow, yaml만 쓴다.

작업: activity(3층 활동량), speed_hist(구×날짜×시간 평균 속도). 같은 입력 파일을 두 엔진이 읽는다.
Spark 활동량은 같은 폴더의 activity_spark.py(src/pipeline/activity_spark.py 복사본)를 불러 쓴다.
단일 노드 local[N] 측정이므로 다중 노드 확장(scale-out)은 주장하지 않는다.

  python3 pandas_vs_spark.py --config benchmark.yaml --engine pandas --tasks activity speed_hist
  spark-submit --master local[4] --driver-memory 12g pandas_vs_spark.py --config benchmark.yaml \
      --engine spark --tasks activity speed_hist
  python3 pandas_vs_spark.py --config benchmark.yaml --mode check      # outputs_equal 채우기
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
NS_PER_SEC = 10**9
LAYERS = ("city_calls_60", "sgg_calls_60", "sgg_dspt_60", "center_dspt_60")
COLUMNS = [
    "task",
    "engine",
    "rows_in",
    "rows_out",
    "sec_median",
    "sec_runs",
    "cores",
    "mem_gb",
    "spark_conf",
    "outputs_equal",
    "note",
]


def spark_uri(path: str) -> str:
    """스킴이 없는 경로는 로컬 파일(file://)로 읽는다."""
    return path if "://" in path else Path(os.path.abspath(path)).as_uri()


def guard_max_year(max_year: int | None, test_year: int, name: str) -> None:
    """입력의 최대 신고 연도가 시험 연도 이상이면 ValueError(규칙 3). 비어 있으면 통과."""
    if max_year is not None and int(max_year) >= int(test_year):
        raise ValueError(f"{name}에 시험 연도({test_year}) 이후 행이 있다(최대 연도 {max_year})")


def _sorted_ns(ts: pd.Series) -> np.ndarray:
    """시각 열을 정렬된 int64(ns) 배열로(결측 제외)."""
    return np.sort(ts.dropna().to_numpy(dtype="datetime64[ns]").astype("int64"))


def _count(arrays: dict, keys: pd.Series, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """키별 정렬 배열에서 행마다 [lo, hi) 개수를 센다. 키가 null이거나 배열이 없으면 0."""
    out = np.zeros(len(keys))
    codes, uniques = pd.factorize(keys)
    rows_of = pd.Series(np.arange(len(keys))).groupby(codes).indices
    for code, key in enumerate(uniques):
        arr = arrays.get(key)
        if arr is None or code not in rows_of:
            continue
        rows = rows_of[code]
        out[rows] = np.searchsorted(arr, hi[rows], "left") - np.searchsorted(arr, lo[rows], "left")
    return out


def activity_pandas(events: pd.DataFrame, queries: pd.DataFrame, b: dict) -> pd.DataFrame:
    """pandas·numpy searchsorted로 3층 활동량 4개의 원래 건수를 센다. 출동 층은 0~lag분만, 누락일 마스크는 없다."""
    call = pd.to_datetime(events["call_ts"], format=TS_FORMAT, errors="coerce")
    dspt = pd.to_datetime(events["dspt_ts"], format=TS_FORMAT, errors="coerce")
    lag = dspt - call
    ok = (
        dspt.notna()
        & (lag >= pd.Timedelta(0))
        & (lag <= pd.Timedelta(minutes=b["dspt_max_lag_min"]))
    )
    dspt = dspt.where(ok)
    city = _sorted_ns(call)
    sgg_calls = {k: _sorted_ns(g) for k, g in call.groupby(events["sgg"])}
    sgg_dspt = {k: _sorted_ns(g) for k, g in dspt.groupby(events["sgg"])}
    center_dspt = {k: _sorted_ns(g) for k, g in dspt.groupby(events["center_id"])}
    t = pd.to_datetime(queries["dclr_str"], format=TS_FORMAT)
    hi = t.to_numpy(dtype="datetime64[ns]").astype("int64")
    lo = hi - int(b["window_min"]) * 60 * NS_PER_SEC
    out = pd.DataFrame(
        {
            "call_id": queries["call_id"].to_numpy(),
            "city_calls_60": (
                np.searchsorted(city, hi, "left") - np.searchsorted(city, lo, "left")
            ).astype(float),
            "sgg_calls_60": _count(sgg_calls, queries["sgg"].reset_index(drop=True), lo, hi),
            "sgg_dspt_60": _count(sgg_dspt, queries["sgg"].reset_index(drop=True), lo, hi),
            "center_dspt_60": _count(
                center_dspt, queries["center_id"].reset_index(drop=True), lo, hi
            ),
        }
    )
    return out


def run_activity_pandas(b: dict, out_path: str) -> tuple[int, int]:
    """활동량 pandas 작업 1회(읽기 + 계산 + 저장). (입력 행 수, 출력 행 수)."""
    events = pd.read_parquet(
        b["activity"]["events_path"], columns=["call_ts", "dspt_ts", "sgg", "center_id"]
    )
    queries = pd.read_parquet(
        b["activity"]["queries_path"], columns=["call_id", "dclr_str", "sgg", "center_id"]
    )
    for name, col in (("events", events["call_ts"]), ("queries", queries["dclr_str"])):
        year = pd.to_datetime(col, format=TS_FORMAT, errors="coerce").dt.year.max()
        guard_max_year(None if pd.isna(year) else int(year), b["test_year"], name)
    out = activity_pandas(events, queries, b)
    out.to_parquet(out_path, index=False)
    return len(queries), len(out)


def load_activity_spark(script: str) -> object:
    """activity_spark.py를 파일 경로로 불러온다(같은 폴더에 복사해 둔다)."""
    spec = importlib.util.spec_from_file_location("activity_spark", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_activity_spark(spark: object, b: dict, out_path: str) -> tuple[int, int]:
    """활동량 Spark 작업 1회(읽기 + 윈도 집계 + 저장). (입력 행 수, 출력 행 수)."""
    from pyspark.sql import functions as F

    mod = load_activity_spark(b["activity"]["spark_script"])
    ev = spark.read.parquet(spark_uri(b["activity"]["events_path"])).select(
        F.to_timestamp("call_ts").alias("call_ts"),
        F.to_timestamp("dspt_ts").alias("dspt_ts"),
        # activity_spark.compute_activity는 복귀 전 출동기록(G5)도 함께 센다. pandas보다 일이 많아 Spark에 불리한 비교다
        F.to_timestamp("cbk_ts").alias("cbk_ts"),
        "sgg",
        "center_id",
    )
    q = spark.read.parquet(spark_uri(b["activity"]["queries_path"])).select(
        F.col("call_id").cast("string").alias("call_id"),
        "dclr_str",
        F.unix_timestamp(F.to_timestamp("dclr_str")).alias("t_sec"),
        "sgg",
        "center_id",
    )
    guard_max_year(ev.agg(F.max(F.year("call_ts"))).collect()[0][0], b["test_year"], "events")
    q_year = q.agg(F.max(F.year(F.to_timestamp("dclr_str")))).collect()[0][0]
    guard_max_year(q_year, b["test_year"], "queries")
    res = mod.compute_activity(ev, q, b).select("call_id", *LAYERS)
    res.write.mode("overwrite").parquet(spark_uri(out_path))
    return q.count(), spark.read.parquet(spark_uri(out_path)).count()


def run_speed_pandas(b: dict, out_path: str) -> tuple[int, int]:
    """speed_hist pandas 작업 1회: 파일을 배치로 읽어 (구, 날짜, 시간)별 합·건수를 누적한다."""
    import pyarrow.parquet as pq

    cols = b["speed_hist"]["columns"]
    path = b["speed_hist"]["input_path"]
    files = (
        sorted(os.path.join(path, f) for f in os.listdir(path)) if os.path.isdir(path) else [path]
    )
    keys = [cols["sgg"], cols["date"], cols["hour"]]
    parts, rows_in = [], 0
    for f in files:
        if not f.endswith(".parquet"):
            continue
        for batch in pq.ParquetFile(f).iter_batches(columns=[*keys, cols["speed_kmh"]]):
            df = batch.to_pandas()
            df = df[df[cols["speed_kmh"]].notna()]
            rows_in += len(df)
            parts.append(df.groupby(keys)[cols["speed_kmh"]].agg(["sum", "count"]))
    total = pd.concat(parts).groupby(level=keys).sum()
    out = (total["sum"] / total["count"]).rename("speed_kmh").reset_index()
    out.columns = ["sgg", "date", "hour", "speed_kmh"]
    out.to_parquet(out_path, index=False)
    return rows_in, len(out)


def run_speed_spark(spark: object, b: dict, out_path: str) -> tuple[int, int]:
    """speed_hist Spark 작업 1회: groupBy 평균."""
    from pyspark.sql import functions as F

    cols = b["speed_hist"]["columns"]
    df = spark.read.parquet(spark_uri(b["speed_hist"]["input_path"]))
    df = df.where(F.col(cols["speed_kmh"]).isNotNull())
    out = df.groupBy(
        F.col(cols["sgg"]).alias("sgg"),
        F.col(cols["date"]).alias("date"),
        F.col(cols["hour"]).alias("hour"),
    ).agg(F.avg(cols["speed_kmh"]).alias("speed_kmh"))
    out.write.mode("overwrite").parquet(spark_uri(out_path))
    return df.count(), spark.read.parquet(spark_uri(out_path)).count()


def measure(fn: object, repeats: int) -> tuple[list[float], tuple[int, int]]:
    """fn을 repeats번 돌려 걸린 초와 마지막 (rows_in, rows_out)을 돌려준다."""
    secs, counts = [], (0, 0)
    for i in range(repeats):
        t0 = time.time()
        counts = fn()
        secs.append(round(time.time() - t0, 2))
        log.info("run %d/%d sec=%.2f rows_in=%d rows_out=%d", i + 1, repeats, secs[-1], *counts)
    return secs, counts


def upsert(csv_path: str, row: dict) -> None:
    """결과 CSV에서 (task, engine)이 같은 행을 바꾸거나 새로 붙인다."""
    old = (
        pd.read_csv(csv_path, dtype=str)
        if os.path.exists(csv_path)
        else pd.DataFrame(columns=COLUMNS)
    )
    keep = old[~((old["task"] == row["task"]) & (old["engine"] == row["engine"]))]
    new = pd.concat([keep, pd.DataFrame([row])], ignore_index=True)[COLUMNS]
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    new.to_csv(csv_path, index=False)


def run_engine(cfg: dict, engine: str, tasks: list[str]) -> None:
    """엔진 하나로 작업들을 반복 측정해 결과 CSV에 기록한다."""
    b = cfg["benchmark"]
    os.makedirs(b["out_dir"], exist_ok=True)
    spark = None
    if engine == "spark":
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.appName("benchmark")
            .config("spark.sql.session.timeZone", "Asia/Seoul")
            .getOrCreate()
        )
    for task in tasks:
        out_path = os.path.join(b["out_dir"], f"{task}_{engine}.parquet")
        runners = {
            ("activity", "spark"): partial(run_activity_spark, spark, b, out_path),
            ("activity", "pandas"): partial(run_activity_pandas, b, out_path),
            ("speed_hist", "spark"): partial(run_speed_spark, spark, b, out_path),
            ("speed_hist", "pandas"): partial(run_speed_pandas, b, out_path),
        }
        if (task, engine) not in runners:
            raise ValueError(f"알 수 없는 작업: {task}")
        fn = runners[(task, engine)]
        secs, (n_in, n_out) = measure(fn, int(b["repeats"]))
        upsert(
            b["results_csv"],
            {
                "task": task,
                "engine": engine,
                "rows_in": n_in,
                "rows_out": n_out,
                "sec_median": statistics.median(secs),
                "sec_runs": ";".join(str(s) for s in secs),
                "cores": b["cores"],
                "mem_gb": b["mem_gb"],
                "spark_conf": b["spark_conf"] if engine == "spark" else "",
                "outputs_equal": "",
                "note": b["notes"].get(task, ""),
            },
        )


def outputs_equal(task: str, a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """두 엔진 출력이 같은지(수치 허용오차 1e-9, NaN 위치 포함)."""
    key = ["call_id"] if task == "activity" else ["sgg", "date", "hour"]
    a = a.sort_values(key).reset_index(drop=True)
    b = b.sort_values(key).reset_index(drop=True)
    if len(a) != len(b):
        return False
    for col in a.columns:
        if col in key:
            if not a[col].astype(str).equals(b[col].astype(str)):
                return False
        elif not np.allclose(
            a[col].to_numpy(float), b[col].to_numpy(float), atol=1e-9, equal_nan=True
        ):
            return False
    return True


def check(cfg: dict) -> None:
    """저장된 두 엔진 출력을 비교해 outputs_equal 열을 채운다."""
    b = cfg["benchmark"]
    df = pd.read_csv(b["results_csv"], dtype=str)
    for task in df["task"].unique():
        paths = [os.path.join(b["out_dir"], f"{task}_{e}.parquet") for e in ("pandas", "spark")]
        if not all(os.path.exists(p) for p in paths):
            log.warning("%s: 두 엔진 출력이 모두 있어야 비교할 수 있다", task)
            continue
        same = outputs_equal(task, *(pd.read_parquet(p) for p in paths))
        df.loc[df["task"] == task, "outputs_equal"] = str(same)
        log.info("outputs_equal task=%s %s", task, same)
    df.to_csv(b["results_csv"], index=False)


def main() -> None:
    """CLI: 엔진별 측정(run) 또는 출력 비교(check)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="benchmark.yaml")
    parser.add_argument("--mode", default="run", choices=["run", "check"])
    parser.add_argument("--engine", choices=["pandas", "spark"])
    parser.add_argument("--tasks", nargs="+", default=["activity", "speed_hist"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.mode == "check":
        check(cfg)
    else:
        if not args.engine:
            parser.error("--mode run에는 --engine이 필요하다")
        run_engine(cfg, args.engine, args.tasks)


if __name__ == "__main__":
    main()
