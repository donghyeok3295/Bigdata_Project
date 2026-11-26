"""도로망 노드별 법정동·행정동 이름(카카오 coord2regioncode)을 이어받기 가능한 배치로 조회한다(D-026 3번, 관할 축소용).

결과는 노드 좌표만 보낸다(개인정보 없음). 응답은 한 줄씩 JSONL에 쌓아 중단 뒤 이어서 돈다.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import httpx
import pandas as pd

from src.spatial.geocode import load_env

log = logging.getLogger(__name__)

URL = "https://dapi.kakao.com/v2/local/geo/coord2regioncode.json"


def parse_region(doc: dict) -> dict:
    """coord2regioncode 응답에서 구·법정동·행정동 이름과 코드를 꺼낸다."""
    out = {
        "sgg_b": None,
        "bdong": None,
        "b_code": None,
        "sgg_h": None,
        "hdong": None,
        "h_code": None,
    }
    for d in doc.get("documents", []):
        kind = "b" if d.get("region_type") == "B" else "h" if d.get("region_type") == "H" else None
        if kind is None:
            continue
        out[f"sgg_{kind}"] = d.get("region_2depth_name") or None
        out["bdong" if kind == "b" else "hdong"] = d.get("region_3depth_name") or None
        out[f"{kind}_code"] = d.get("code") or None
    return out


def done_nodes(path: Path) -> set[int]:
    """JSONL에 이미 성공으로 적힌 node_idx."""
    if not path.exists():
        return set()
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("ok"):
                seen.add(int(row["node_idx"]))
    return seen


def fetch_nodes(
    nodes: pd.DataFrame,
    out_path: Path,
    key: str,
    rate_per_s: float = 8.0,
    timeout_s: float = 5.0,
    retries: int = 2,
    limit: int | None = None,
    client: httpx.Client | None = None,
) -> dict:
    """아직 성공하지 않은 노드만 조회해 JSONL에 덧붙인다. 429·5xx는 물러났다 재시도, 실패는 ok=False로 남긴다."""
    seen = done_nodes(out_path)
    todo = nodes[~nodes["node_idx"].isin(seen)]
    if limit is not None:
        todo = todo.head(limit)
    client = client or httpx.Client(timeout=timeout_s)
    headers = {"Authorization": f"KakaoAK {key}"}
    gap = 1.0 / rate_per_s
    n_ok = n_fail = 0
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for r in todo.itertuples(index=False):
            row = {"node_idx": int(r.node_idx), "ok": False}
            for attempt in range(retries + 1):
                start = time.time()
                try:
                    res = client.get(URL, params={"x": r.lon, "y": r.lat}, headers=headers)
                    if res.status_code == 429 or res.status_code >= 500:
                        raise httpx.HTTPStatusError("retry", request=res.request, response=res)
                    res.raise_for_status()
                    row.update(parse_region(res.json()), ok=True)
                    break
                except (httpx.HTTPError, ValueError) as e:
                    row["error"] = type(e).__name__
                    time.sleep(min(30.0, 2.0 * (attempt + 1)))
                finally:
                    wait = gap - (time.time() - start)
                    if wait > 0:
                        time.sleep(wait)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_ok += row["ok"]
            n_fail += not row["ok"]
            if (n_ok + n_fail) % 2000 == 0:
                f.flush()
                log.info(
                    "node_admin progress done=%d fail=%d sec=%.0f", n_ok, n_fail, time.time() - t0
                )
    info = {"todo": len(todo), "ok": n_ok, "fail": n_fail, "sec": round(time.time() - t0, 1)}
    log.info("node_admin fetch %s", info)
    return info


def build_table(jsonl: Path, nodes: pd.DataFrame) -> pd.DataFrame:
    """JSONL의 마지막 성공 기록을 노드 표에 붙인다. 성공 기록이 없는 노드는 결측."""
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    got = pd.DataFrame([r for r in rows if r.get("ok")]).drop_duplicates("node_idx", keep="last")
    cols = ["node_idx", "sgg_b", "bdong", "b_code", "sgg_h", "hdong", "h_code"]
    out = nodes[["node_idx", "gu"]].merge(got.reindex(columns=cols), on="node_idx", how="left")
    log.info("node_admin table rows=%d missing=%d", len(out), int(out["bdong"].isna().sum()))
    return out


def main() -> None:
    """CLI: --limit으로 시험 호출, 인자 없이 전체(이어받기). --build로 parquet을 만든다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", default="data/ref/road/nodes.parquet")
    parser.add_argument("--raw", default="work/route/node_admin_raw.jsonl")
    parser.add_argument("--out", default="data/ref/route/node_admin.parquet")
    parser.add_argument("--rate", type=float, default=8.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    nodes = pd.read_parquet(args.nodes, columns=["node_idx", "lat", "lon", "gu"])
    if args.build:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        build_table(Path(args.raw), nodes).to_parquet(out, index=False)
        return
    load_env()
    key = os.environ.get("KAKAO_REST_API_KEY")
    if not key:
        raise SystemExit("KAKAO_REST_API_KEY 없음(.env)")
    fetch_nodes(nodes, Path(args.raw), key, args.rate, limit=args.limit)


if __name__ == "__main__":
    main()
