"""실시간 교통: 구별 대표 링크 표본 호출(D-030).

TrafficInfo는 XML만, 호출 1회에 링크 1개만 조회된다. 구마다 대표 링크를 정해 병렬 호출하고,
구 정체 지수 = 표본 링크 실시간 속도 평균 / 같은 링크의 학습 기간 평소 속도(link_norm) 평균.
"""

import argparse
import logging
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.traffic.congestion import HOUR_RE, day_type, last_complete_hour
from src.traffic.live import SAMPLE_COLUMNS, LiveFetchError, LiveTraffic, bin_range
from src.weather.live import load_config

log = logging.getLogger(__name__)

SEED = 42
TABLE_COLUMNS = ["sgg", "link_id", "n_obs", "rank"]


def select_links(counts: pd.DataFrame, per_gu: int, seed: int = SEED) -> pd.DataFrame:
    """[link_id, sgg, n_obs] → 구별 관측 많은 순 상위 per_gu개. 동률은 link_id 정렬 뒤 시드 난수로 결정."""
    df = counts.sort_values(["link_id", "sgg"]).reset_index(drop=True)
    df["_tie"] = np.random.default_rng(seed).random(len(df))
    df = df.sort_values(["sgg", "n_obs", "_tie"], ascending=[True, False, True])
    df["rank"] = df.groupby("sgg").cumcount() + 1
    out = df[df["rank"] <= per_gu].drop(columns="_tie")
    return out[TABLE_COLUMNS].reset_index(drop=True)


def count_train_obs(speed_dir: str, pattern: str, years: list[int]) -> pd.DataFrame:
    """학습 연도 속도 parquet의 링크별 유효 시간 관측 수와 구(관측 최다 구). 배치 단위로 읽는다."""
    parts = []
    for y in years:
        pf = pq.ParquetFile(Path(speed_dir) / pattern.format(year=y))
        hours = [c for c in pf.schema_arrow.names if HOUR_RE.match(str(c).strip())]
        for batch in pf.iter_batches(columns=["링크아이디", "권역구분", *hours]):
            b = batch.to_pandas()
            n = b[hours].notna().sum(axis=1)
            parts.append(
                pd.DataFrame(
                    {"link_id": b["링크아이디"].astype(str), "sgg": b["권역구분"], "n_obs": n}
                )
                .groupby(["link_id", "sgg"], as_index=False)["n_obs"]
                .sum()
            )
    both = pd.concat(parts, ignore_index=True).groupby(["link_id", "sgg"], as_index=False).sum()
    both = both.sort_values(["link_id", "n_obs", "sgg"], ascending=[True, False, True])
    return both.drop_duplicates("link_id").reset_index(drop=True)


def build_links_table(cfg: dict | None = None, data_cfg: dict | None = None) -> pd.DataFrame:
    """학습 기간(2019-22)만으로 대표 링크 표를 만든다. link_norm에 평소 속도가 있는 링크만 후보."""
    import yaml

    cfg = cfg or load_config()
    c = cfg["traffic"]
    data_cfg = data_cfg or yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
    lo, hi = data_cfg["split_years"]["train"]
    t0 = time.time()
    counts = count_train_obs(
        c["train_speed_dir"], c["train_speed_pattern"], list(range(lo, hi + 1))
    )
    norm_ids = set(pd.read_parquet(c["link_norm_path"], columns=["link_id"])["link_id"].astype(str))
    counts = counts[counts["link_id"].isin(norm_ids)]
    table = select_links(counts, int(c["links_per_gu"]))
    log.info(
        "live_links build: links in=%d out=%d gu=%d %.1fs",
        len(counts), len(table), table["sgg"].nunique(), time.time() - t0,
    )  # fmt: skip
    return table


def load_links_table(path: str) -> pd.DataFrame:
    """대표 링크 표 읽기(link_id는 문자열)."""
    df = pd.read_parquet(path)
    df["link_id"] = df["link_id"].astype(str)
    return df


def load_link_norm(path: str, link_ids: set[str]) -> dict[tuple, float]:
    """대표 링크의 학습 기간 평소 속도 {(link_id, day_type, hour): norm_kmh}."""
    ln = pd.read_parquet(path)
    ln["link_id"] = ln["link_id"].astype(str)
    ln = ln[ln["link_id"].isin(link_ids)].dropna(subset=["norm_kmh"])
    return {
        (lid, dt, int(h)): float(v)
        for lid, dt, h, v in zip(ln["link_id"], ln["day_type"], ln["hour"], ln["norm_kmh"])
    }


def parse_link_xml(text: str, ok_codes: list[str]) -> tuple[str, float]:
    """TrafficInfo XML 한 건에서 (link_id, 속도 km/h). 오류 코드·형식 오류는 LiveFetchError."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise LiveFetchError("XML 파싱 실패") from exc
    code = root.findtext(".//RESULT/CODE")
    if code not in ok_codes:
        raise LiveFetchError(f"응답 코드 {code}")
    row = root.find(".//row")
    if row is None:
        raise LiveFetchError("응답 행 없음")
    try:
        speed = float(row.findtext("prcs_spd"))
    except (TypeError, ValueError) as exc:
        raise LiveFetchError("속도 값 없음") from exc
    return str(row.findtext("link_id")), speed


def fetch_one_link(key: str, link_id: str, client: httpx.Client, c: dict) -> float:
    """링크 1개 호출. 타임아웃·재시도, 실패는 원인 형식 이름만 담은 LiveFetchError(URL·키 비노출)."""
    url = c["link_url"].format(
        base_url=c["base_url"],
        key=key,
        response_type=c["response_type"],
        service=c["service"],
        link_id=link_id,
    )
    last = "unknown"
    for _ in range(int(c["retries"]) + 1):
        try:
            resp = client.get(url, timeout=c["timeout_s"])
            resp.raise_for_status()
            lid, speed = parse_link_xml(resp.text, c["ok_codes"])
            if lid != str(link_id):
                raise LiveFetchError("링크 ID 불일치")
            return speed
        except LiveFetchError as exc:
            last = str(exc)
        except httpx.HTTPError as exc:
            last = type(exc).__name__
    raise LiveFetchError(last)


def fetch_sample_speeds(
    key: str | None,
    link_ids: list[str],
    client: httpx.Client,
    cfg: dict,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, int]:
    """대표 링크를 스레드 풀로 병렬 호출해 ([link_id, speed_kmh, obs_ts], 실패 수). 관측 시각은 수집 시각."""
    c = cfg["traffic"]
    if not key:
        raise LiveFetchError(f"{cfg['keys']['seoul_openapi_env']} 없음")
    at = pd.Timestamp(now or datetime.now())

    def one(lid: str) -> float | None:
        try:
            return fetch_one_link(key, lid, client, c)
        except LiveFetchError:
            return None

    with ThreadPoolExecutor(max_workers=int(c["max_workers"])) as pool:
        speeds = list(pool.map(one, link_ids))
    ok = [(lid, s) for lid, s in zip(link_ids, speeds) if s is not None]
    out = pd.DataFrame(
        {
            "link_id": [lid for lid, _ in ok],
            "speed_kmh": pd.array([s for _, s in ok], dtype="float32"),
            "obs_ts": at,
        }
    )
    return out[SAMPLE_COLUMNS], len(link_ids) - len(ok)


def sample_cong_idx(
    samples: pd.DataFrame,
    links: pd.DataFrame,
    norm: dict[tuple, float],
    sgg: str,
    d: date,
    h: int,
    holidays: set[date],
    min_links: int,
) -> tuple[float, int, int]:
    """구 표본 링크 속도 평균 / 같은 링크 평소 속도 평균. 반환 (cong_idx, cong_missing, 사용 링크 수)."""
    dt = day_type(d, holidays)
    ids = set(links.loc[links["sgg"] == sgg, "link_id"])
    per_link = samples[samples["link_id"].isin(ids)].groupby("link_id")["speed_kmh"].mean()
    pairs = [(float(v), norm.get((lid, dt, h))) for lid, v in per_link.items()]
    pairs = [(v, n) for v, n in pairs if pd.notna(v) and n is not None and n > 0]
    if len(pairs) < min_links or len(pairs) == 0:
        return 1.0, 1, len(pairs)
    live = float(np.mean([v for v, _ in pairs]))
    usual = float(np.mean([n for _, n in pairs]))
    return live / usual, 0, len(pairs)


class LiveLinkTraffic(LiveTraffic):
    """구별 대표 링크 표본 호출로 구 정체 지수를 만든다. 부족하면 (1.0, 1, 경고)."""

    def __init__(
        self,
        links: pd.DataFrame,
        link_norm: dict,
        holidays: set[date],
        client: httpx.Client,
        cfg: dict | None = None,
        key: str | None = None,
        buffer=None,
        auto_refresh: bool = True,
    ):
        super().__init__(
            links[["link_id", "sgg"]], {}, holidays, client, cfg, key, buffer, auto_refresh
        )
        self.links = links
        self.link_norm = link_norm
        self.min_links = int(self.cfg["traffic"]["min_links_per_gu"])
        self.last_collect_at: pd.Timestamp | None = None
        self.links_ok: int | None = None
        self.links_total = len(links)
        self.last_warnings: list[str] = []

    def refresh(self, force: bool = False) -> list[str]:
        """캐시가 만료됐으면(force면 무시) 대표 링크를 호출해 버퍼에 더한다. 실패 경고 목록을 돌려준다."""
        if not force and self.cache.get("fetched") is not None:
            return []
        t0 = time.time()
        ids = list(self.links["link_id"])
        try:
            new, failed = fetch_sample_speeds(self.key, ids, self.client, self.cfg)
        except LiveFetchError as exc:
            self.last_warnings = [f"{exc}: cong_idx=1, cong_missing=1(평소값)"]
            return list(self.last_warnings)
        self.last_collect_at = pd.Timestamp(datetime.now())
        self.links_ok = len(new)
        log.info("live links collect: ok=%d failed=%d %.1fs", len(new), failed, time.time() - t0)
        # 일부 링크 실패는 구별 최소 링크 수로 판정하고 /health의 traffic_links_ok/total로만 보인다.
        warnings = []
        if new.empty:
            warnings.append("대표 링크 전부 실패: cong_idx=1, cong_missing=1(평소값)")
        else:
            self.buffer.add(new)
            self.cache.put("fetched", True)
        self.last_warnings = warnings
        return list(warnings)

    def cong_idx(self, t: datetime | pd.Timestamp, sgg: str) -> tuple[float, int, list[str]]:
        """t·구의 (cong_idx, cong_missing, 경고). 직전 완결 시간 표본, 없으면 링크별 최신 관측."""
        if not self.key:
            env = self.cfg["keys"]["seoul_openapi_env"]
            return 1.0, 1, [f"{env} 없음: cong_idx=1, cong_missing=1"]
        warnings = self.refresh() if self.auto_refresh else []
        warnings = list(dict.fromkeys(warnings + self.last_warnings))
        samples = self.buffer.samples
        if samples.empty:
            return 1.0, 1, warnings or ["실시간 속도 버퍼 비어 있음: cong_idx=1, cong_missing=1"]
        d, h = last_complete_hour(t)
        start, end = bin_range(t)
        inside = samples[(samples["obs_ts"] >= start) & (samples["obs_ts"] < end)]
        idx, missing, n = sample_cong_idx(
            inside, self.links, self.link_norm, sgg, d, h, self.holidays, self.min_links
        )
        if missing:
            latest = samples.sort_values("obs_ts").groupby("link_id", as_index=False).tail(1)
            idx, missing, n = sample_cong_idx(
                latest, self.links, self.link_norm, sgg, d, h, self.holidays, self.min_links
            )
            if not missing:
                warnings.append("직전 완결 시간 평균 아님: 최신 관측으로 대체(수집 버퍼 부족)")
        if missing:
            warnings.append(
                f"{sgg} 성공 링크 {n}개(최소 {self.min_links}개 필요): cong_idx=1, cong_missing=1"
            )
        return idx, missing, warnings


def main() -> None:
    """CLI: --build로 대표 링크 표를 만들어 live.yaml traffic.links_path에 쓴다."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="대표 링크 표 생성")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    if not args.build:
        ap.print_help()
        return
    cfg = load_config()
    table = build_links_table(cfg)
    out = Path(cfg["traffic"]["links_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(table.groupby("sgg").size().to_string())
    print(f"총 {len(table)}개 -> {out}")


if __name__ == "__main__":
    main()
