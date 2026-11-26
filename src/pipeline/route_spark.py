"""서버 단독 실행용 Spark 경로 피처 결합 단계 독립 재계산·전 행 대조 (D-026 보충 D2·D3).

프로젝트 코드 import 없음: pyspark, yaml, 표준 라이브러리만 쓴다(서버에 numpy·pandas·scipy 없음).

이 PC(numpy)가 경로 탐색과 단위 분해를 하고 `data/route_v1/units/`로 내보낸다. 서버 Spark는 그 표와
TOPIS 링크 속도 원본으로 **속도 결합 단계만** SQL 조인·집계로 다시 계산한다.
  ETA(행, 후보 k) = access_s + sum_unit(len_m * a + t0_s * b)
  a = 3.6 / v   (① v = clip(링크 속도), ② v = clip(링크 평소 속도 x clip(구 정체 지수)))
  b = 1 / clip(구 정체 지수)   (③ 등급 기본 속도 경로, a = 0)
  route_eta_min = mean(ETA_k) / 60, route_eta_spread = (p90 - p10) / 60 (선형 보간)
그리고 이 PC의 {train,valid,calib}.parquet(call_id, route_eta_min, route_eta_spread, route_missing)와 전 행 대조한다.
일치 기준 |Δ| <= tol_min(1e-6분). 1건이라도 넘으면 MISMATCH를 출력하고 종료 코드 2다.

  spark-submit --master local[4] --driver-memory 12g route_spark.py --config route_spark.yaml
  spark-submit --master local[4] --driver-memory 12g route_spark.py --config route_spark.yaml --hours 8 --splits valid   # 스모크
링크 평소 속도·구 정체 지수(speed_hist, speed_norm, link_norm)는 이 PC가 만든 표(학습 기간만)를 올려 쓴다.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time

import yaml

log = logging.getLogger(__name__)

HOUR_RE = re.compile(r"^~?(\d{2})시$")


def percentile_position(k: int, q: float) -> tuple[int, float]:
    """np.percentile(선형 보간)의 (아래 순번 0부터, 보간 비율). 길이 k 정렬 배열의 q(0~1) 분위."""
    pos = q * (k - 1)
    lo = math.floor(pos)
    return lo, pos - lo


def hour_column(columns: list[str], hour: int) -> str:
    """wide 속도 표에서 hour(1~24)시 열 이름('06시', '~06시'). 없거나 둘 이상이면 ValueError."""
    found = [c for c in columns if HOUR_RE.match(c) and int(HOUR_RE.match(c).group(1)) == hour]
    if len(found) != 1:
        raise ValueError(f"{hour}시 열이 하나가 아니다: {found}")
    return found[0]


def load_config(path: str) -> dict:
    """yaml 설정을 읽는다."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["route_spark"]


def clip(col: object, lo: float, hi: float) -> object:
    """Spark 열을 [lo, hi]로 자른다. null과 NaN은 null로 둔다(least·greatest가 null을 건너뛰어 값이 생기지 않게)."""
    from pyspark.sql import functions as F

    return F.when(col.isNull() | F.isnan(col), F.lit(None).cast("double")).otherwise(
        F.least(F.greatest(col, F.lit(float(lo))), F.lit(float(hi)))
    )


def cong_table(spark: object, cfg: dict, bins: object, hour: int) -> object:
    """bins(date_b, dt_b)와 시 hour의 구별 정체 지수 원값 (date_b, gu, cong). 자료가 없거나 norm <= 0이면 1.0(cong_idx_at과 같은 규칙)."""
    from pyspark.sql import functions as F

    hist = spark.read.parquet(cfg["speed_hist"]).where(F.col("hour") == hour)
    hist = hist.select(
        F.col("sgg").alias("gu"),
        F.col("date").cast("date").alias("date_b"),
        F.col("speed_kmh").cast("double").alias("hist"),
    )
    norm = spark.read.parquet(cfg["speed_norm"]).where(F.col("hour") == hour)
    norm = norm.select(
        F.col("sgg").alias("gu"),
        F.col("day_type").alias("dt_name"),
        F.col("norm_kmh").cast("double").alias("norm"),
    )
    gus = norm.select("gu").distinct()
    base = (
        bins.crossJoin(gus)
        .withColumn("dt_name", F.when(F.col("dt_b") == 1, "offday").otherwise("weekday"))
        .join(hist, ["gu", "date_b"], "left")
        .join(norm, ["gu", "dt_name"], "left")
    )
    ok = F.col("hist").isNotNull() & F.col("norm").isNotNull() & (F.col("norm") > 0)
    return base.select(
        "date_b",
        "gu",
        F.when(ok, F.col("hist") / F.col("norm")).otherwise(F.lit(1.0)).alias("cong"),
    )


def coefficients(spark: object, cfg: dict, units: object, bins: object, hour: int) -> object:
    """(date_b, unit_id)별 계수 a, b. bins: date_b, dt_b. 규칙은 모듈 docstring(① ② ③), D5 포함."""
    from pyspark.sql import functions as F

    smin, smax = cfg["speed_clip_kmh"]
    cmin, cmax = cfg["cong_clip"]
    raw = spark.read.parquet(cfg["speed_path"])
    date_col, link_col = cfg["speed_date_col"], cfg["speed_link_col"]
    vcol = hour_column(raw.columns, hour)
    link_v = (
        raw.select(
            F.to_date(F.col(date_col).cast("string"), cfg["speed_date_format"]).alias("date_b"),
            F.col(link_col).cast("long").alias("link_id"),
            # 이 PC는 링크 속도를 float32로 저장한다(link_norm·link_replay와 같은 규약). 같은 값이 되게 float32로 맞춘 뒤 double로 계산한다
            F.col(vcol).cast("float").cast("double").alias("v"),
        )
        .where(
            F.col("date_b") <= F.lit(cfg["max_date"]).cast("date")
        )  # 시험 연도 자료는 읽지 않는다
        .join(F.broadcast(bins.select("date_b")), "date_b")
    )
    lnorm = spark.read.parquet(cfg["link_norm"]).where(F.col("hour") == hour)
    lnorm = lnorm.select(
        F.col("link_id").cast("long").alias("link_id"),
        F.col("day_type").alias("dt_name"),
        F.col("norm_kmh").cast("double").alias("lnorm"),
    )
    cong = cong_table(spark, cfg, bins, hour).withColumn("cong", clip(F.col("cong"), cmin, cmax))
    c_link = cong.select("date_b", F.col("gu").alias("gu_link"), F.col("cong").alias("c_link"))
    c_e = cong.select("date_b", F.col("gu").alias("gu_e"), F.col("cong").alias("c_e"))
    t = (
        bins.crossJoin(units)
        .withColumn("dt_name", F.when(F.col("dt_b") == 1, "offday").otherwise("weekday"))
        .join(link_v, ["date_b", "link_id"], "left")
        .join(lnorm, ["link_id", "dt_name"], "left")
        .join(c_link, ["date_b", "gu_link"], "left")
        .join(c_e, ["date_b", "gu_e"], "left")
        .withColumn("c_link", F.coalesce(F.col("c_link"), F.lit(1.0)))
        .withColumn("c_e", F.coalesce(F.col("c_e"), F.lit(1.0)))
    )
    v1 = clip(F.col("v"), smin, smax)
    v2 = clip(F.col("lnorm") * F.col("c_link"), smin, smax)
    matched = F.col("link_id") >= 0
    speed = F.when(matched & v1.isNotNull(), v1).when(matched & v2.isNotNull(), v2)
    return t.select(
        "date_b",
        "unit_id",
        F.when(speed.isNotNull(), F.lit(3.6) / speed).otherwise(F.lit(0.0)).alias("a"),
        F.when(speed.isNull(), F.lit(1.0) / F.col("c_e")).otherwise(F.lit(0.0)).alias("b"),
    )


def eta_for_hour(spark: object, cfg: dict, units: object, rows: object, hour: int) -> object:
    """시 hour의 행(call_id, combo_id, date_b, dt_b)마다 (call_id, eta_min, spread_min). 조합(combo)이 없는 행은 들어오지 않는다."""
    from pyspark.sql import functions as F

    d = cfg["units_dir"]
    k = int(cfg["k"])
    rows_h = rows.where((F.col("h_b") == hour) & (F.col("combo_id") >= 0))
    bins = rows_h.select("date_b", "dt_b").distinct().cache()
    coef = coefficients(spark, cfg, units, bins, hour)
    combos = spark.read.parquet(f"{d}/combos.parquet")
    paths = (
        spark.read.parquet(f"{d}/paths.parquet")
        .where(F.col("h_b") == hour)
        .select("path_id", "access_s")
    )
    pu = spark.read.parquet(f"{d}/path_units.parquet")
    pairs = (
        rows_h.select("call_id", "combo_id", "date_b")
        .join(combos, "combo_id")
        .join(paths, "path_id")
    )
    # 경로 단위가 없는 경로(후보가 센터 노드뿐)는 left join으로 진입 시간만 남긴다
    pair_units = pairs.join(pu.select("path_id", "unit_id", "len_m", "t0_s"), "path_id", "left")
    val = pair_units.join(coef, ["date_b", "unit_id"], "left").withColumn(
        "sec", F.coalesce(F.col("len_m") * F.col("a") + F.col("t0_s") * F.col("b"), F.lit(0.0))
    )
    eta_k = (
        val.groupBy("call_id", "k", "path_id", "access_s")
        .agg(F.sum("sec").alias("sum_sec"))
        .withColumn("eta_min", (F.col("sum_sec") + F.col("access_s")) / 60.0)
    )
    by_row = eta_k.groupBy("call_id").agg(
        F.avg("eta_min").alias("eta"),
        F.sort_array(F.collect_list("eta_min")).alias("xs"),
        F.count("*").alias("n"),
    )
    lo10, f10 = percentile_position(k, 0.10)
    lo90, f90 = percentile_position(k, 0.90)

    def q(lo: int, frac: float) -> object:
        a, b = F.col("xs")[lo], F.col("xs")[min(lo + 1, k - 1)]
        return a + (b - a) * F.lit(frac)

    return by_row.select(
        "call_id",
        F.col("eta").alias("spark_eta"),
        (q(lo90, f90) - q(lo10, f10)).alias("spark_spread"),
        "n",
    )


def compare(spark: object, cfg: dict, split: str, spark_res: object, rows: object) -> dict:
    """한 분할의 Spark 결과와 이 PC 결과를 call_id로 전 행 대조한다. 요약 사전."""
    from pyspark.sql import functions as F

    local = spark.read.parquet(f"{cfg['local_features_dir']}/{split}.parquet")
    r = rows.where(F.col("split") == split).select("call_id")
    j = (
        local.join(r, "call_id")
        .join(spark_res, "call_id", "left")
        .withColumn("sp_missing", F.when(F.col("spark_eta").isNull(), 1).otherwise(0))
    )
    tol = float(cfg["tol_min"])
    d_eta = F.abs(F.col("route_eta_min") - F.col("spark_eta"))
    d_sp = F.abs(F.col("route_eta_spread") - F.col("spark_spread"))
    bad = (F.col("route_missing") != F.col("sp_missing")) | (
        (F.col("route_missing") == 0)
        & ((d_eta > tol) | (d_sp > tol) | d_eta.isNull() | d_sp.isNull())
    )
    s = j.agg(
        F.count("*").alias("rows"),
        F.sum("route_missing").alias("local_missing"),
        F.sum("sp_missing").alias("spark_missing"),
        F.sum(F.when(bad, 1).otherwise(0)).alias("mismatch"),
        F.max(F.when(F.col("route_missing") == 0, d_eta)).alias("max_abs_eta"),
        F.max(F.when(F.col("route_missing") == 0, d_sp)).alias("max_abs_spread"),
    ).first()
    vals = {
        k: (float(v) if "max" in k and v is not None else int(v or 0))
        for k, v in s.asDict().items()
    }
    return {"split": split, **vals}


def main() -> None:
    """CLI: 시(hour)마다 결합 단계를 다시 계산하고 분할별로 이 PC 결과와 전 행 대조한다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--hours", type=int, help="1~이 값까지의 시만(스모크). 기본 24")
    ap.add_argument("--splits", nargs="+", help="대조할 분할(기본: 설정의 splits)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    spark = SparkSession.builder.appName("route_spark").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", cfg.get("session_timezone", "Asia/Seoul"))
    spark.sparkContext.setLogLevel("WARN")
    t0 = time.time()
    d = cfg["units_dir"]
    splits = args.splits or cfg["splits"]
    units = (
        spark.read.parquet(f"{d}/unit_defs.parquet")
        .select(F.col("unit_id"), F.col("link_id").cast("long").alias("link_id"), "gu_e", "gu_link")
        .cache()
    )
    rows = None
    for s in splits:
        r = spark.read.parquet(f"{d}/rows_{s}.parquet").select(
            "call_id",
            "combo_id",
            F.col("date_b").cast("date").alias("date_b"),
            "h_b",
            "dt_b",
            F.lit(s).alias("split"),
        )
        rows = r if rows is None else rows.unionByName(r)
    hours = range(1, (args.hours or 24) + 1)
    parts = []
    for h in hours:
        t1 = time.time()
        res = eta_for_hour(spark, cfg, units, rows, h).cache()
        n = res.count()
        parts.append(res)
        log.info("route_spark h=%02d rows_out=%d sec=%.1f", h, n, time.time() - t1)
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    summary = []
    for s in splits:
        local_rows = rows.where(F.col("split") == s)
        if args.hours:  # 스모크는 계산한 시만 대조한다
            local_rows = local_rows.where(F.col("h_b") <= args.hours)
        res = compare(spark, cfg, s, out, local_rows)
        summary.append(res)
        flag = "MATCH" if res["mismatch"] == 0 else "MISMATCH"
        log.info("route_spark compare %s %s %s", s, flag, json.dumps(res, ensure_ascii=False))
    log.info("route_spark done sec=%.1f", time.time() - t0)
    spark.stop()
    if any(r["mismatch"] for r in summary):
        sys.exit(2)


if __name__ == "__main__":
    main()
