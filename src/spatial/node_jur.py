"""도로 노드 -> 관할 센터 표 (D-026 3번 역추적의 관할 조건용, 학습·서비스 공용).

노드의 실제 구는 `sgg_b`(카카오 법정동 구)다. 노드 `gu`는 실제 위치가 아니다.
관할 표 행 (센터, 구, 동)이 노드와 맞는 순서
1. b: 구 == sgg_b, 동 == 법정동 이름(bdong)
2. h: 구 == sgg_h, 동 == 행정동 이름(hdong)
3. alias: 1·2가 모두 없는 행만, 설정의 별칭 이름으로 같은 비교 (확실한 표기 차이만).
   aliases_h(행정동 명칭 변경)는 행정동 이름에만 맞춘다
4. parent: 위가 모두 없는 행만, parent 이름으로 비교. 추정이라 설정 use_parent_fallback이 true일 때만
관할을 나눠 맡는 동(partial)도 맡는 모든 센터에 넣는다. 한 노드가 여러 센터에 속할 수 있다.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.features import load_yaml

log = logging.getLogger(__name__)

CFG_PATH = "configs/route_features.yaml"
VIA_ORDER = {"b": 0, "h": 1, "alias": 2, "parent": 3}


def _join(nodes: pd.DataFrame, rows: pd.DataFrame, kind: str, via: str) -> pd.DataFrame:
    """노드의 법정동(kind='b') 또는 행정동(kind='h') 이름이 rows의 (sgg, name)과 같은 쌍."""
    n = nodes[["node_idx", f"sgg_{kind}", f"{kind}dong"]].rename(
        columns={f"sgg_{kind}": "sgg", f"{kind}dong": "name"}
    )
    m = n.merge(rows[["row_id", "sgg", "name"]], on=["sgg", "name"])
    m["via"] = via
    return m[["node_idx", "row_id", "via"]]


def build_node_jurisdiction(
    node_admin: pd.DataFrame,
    table: pd.DataFrame,
    aliases: dict[str, list[str]],
    use_parent_fallback: bool = False,
    aliases_h: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """노드 -> 관할 센터 표. (node_idx, sgg_b, center_id, via) 표와, 행별 매칭 상태(row_id, via_used)를 돌려준다."""
    nodes = node_admin[["node_idx", "sgg_b", "bdong", "sgg_h", "hdong"]]
    t = table.reset_index(drop=True).copy()
    t["row_id"] = t.index
    direct = t.rename(columns={"dong": "name"})
    found = pd.concat(
        [_join(nodes, direct, "b", "b"), _join(nodes, direct, "h", "h")], ignore_index=True
    )
    done = set(found["row_id"])
    status = {r: "direct" for r in done}

    alias_rows = t[~t["row_id"].isin(done)]
    parts = [found]
    for amap, kinds in ((aliases, ("b", "h")), (aliases_h or {}, ("h",))):
        al = []
        for r in alias_rows.itertuples():
            for name in amap.get(r.dong, []):
                al.append({"row_id": r.row_id, "sgg": r.sgg, "name": name})
        if not al:
            continue
        al = pd.DataFrame(al)
        a = pd.concat([_join(nodes, al, k, "alias") for k in kinds])
        parts.append(a)
        for r in set(a["row_id"]):
            status[r] = "alias"
            done.add(r)

    pending = t[~t["row_id"].isin(done)]
    if use_parent_fallback and len(pending):
        pr = pending.assign(name=pending["parent"])
        p = pd.concat([_join(nodes, pr, "b", "parent"), _join(nodes, pr, "h", "parent")])
        parts.append(p)
        for r in set(p["row_id"]):
            status[r] = "parent"
            done.add(r)

    allm = pd.concat(parts, ignore_index=True)
    allm["center_id"] = allm["row_id"].map(t["center_id"])
    allm["rank"] = allm["via"].map(VIA_ORDER)
    allm = allm.sort_values(["node_idx", "center_id", "rank"]).drop_duplicates(
        ["node_idx", "center_id"]
    )
    out = allm.merge(nodes[["node_idx", "sgg_b"]], on="node_idx")[
        ["node_idx", "sgg_b", "center_id", "via"]
    ]
    out = out.sort_values(["node_idx", "center_id"]).reset_index(drop=True)
    st = t[["row_id", "center_id", "sgg", "dong", "parent", "partial"]].copy()
    st["status"] = st["row_id"].map(status).fillna("unmatched")
    return out, st


def diagnose(
    node_jur: pd.DataFrame, status: pd.DataFrame, node_admin: pd.DataFrame, centers: list[str]
) -> pd.DataFrame:
    """관할 일치 수, 구별 무관할 노드 비율, 센터별 관할 노드 수. 열: section, key, value, note."""
    rows = []

    def add(section, key, value, note=""):
        rows.append({"section": section, "key": key, "value": value, "note": note})

    add("rows", "table_rows", len(status))
    for k, v in status["status"].value_counts().items():
        add("rows", f"status_{k}", int(v))
    for r in status[status["status"] == "unmatched"].itertuples():
        add("unmatched_row", f"{r.sgg} {r.dong}", r.center_id, f"parent={r.parent}")
    add("via_pairs", "pairs", len(node_jur))
    for k, v in node_jur["via"].value_counts().items():
        add("via_pairs", k, int(v))
    covered = set(node_jur["node_idx"])
    na = node_admin.assign(has_center=node_admin["node_idx"].isin(covered))
    add("nodes", "nodes_total", len(na))
    add("nodes", "nodes_with_center", int(na["has_center"].sum()))
    add("nodes", "no_center_rate", float(1 - na["has_center"].mean()))
    for gu, g in na.groupby("sgg_b"):
        add("no_center_rate_by_gu", gu, float(1 - g["has_center"].mean()), f"nodes={len(g)}")
    per = node_jur.groupby("center_id").size()
    for c in centers:
        n = int(per.get(c, 0))
        add("center_nodes", c, n, "zero" if n == 0 else "")
    return pd.DataFrame(rows)


def load_node_jur(path: str) -> dict[str, np.ndarray]:
    """저장된 node_jur.parquet를 {center_id: 정렬된 node_idx 배열}로 읽는다."""
    d = pd.read_parquet(path, columns=["node_idx", "center_id"])
    return {c: g["node_idx"].sort_values().to_numpy() for c, g in d.groupby("center_id")}


def run(cfg: dict | None = None) -> dict:
    """node_jur.parquet와 진단표를 만든다."""
    cfg = cfg or load_yaml(CFG_PATH)
    p, jc = cfg["paths"], cfg["jurisdiction"]
    t0 = time.time()
    na = pd.read_parquet(p["node_admin"])
    table = pd.read_csv(p["jurisdiction_table"])
    nj, status = build_node_jurisdiction(
        na,
        table,
        jc["aliases"],
        bool(jc.get("use_parent_fallback", False)),
        jc.get("aliases_h"),
    )
    centers = sorted(table["center_id"].unique())
    Path(p["node_jur"]).parent.mkdir(parents=True, exist_ok=True)
    nj.to_parquet(p["node_jur"], index=False)
    diag = diagnose(nj, status, na, centers)
    Path(p["jurisdiction_diag"]).parent.mkdir(parents=True, exist_ok=True)
    diag.to_csv(p["jurisdiction_diag"], index=False, encoding="utf-8-sig")
    res = {
        "in": len(na),
        "out_rows": len(nj),
        "unmatched_rows": int((status["status"] == "unmatched").sum()),
        "sec": round(time.time() - t0, 1),
    }
    log.info("node_jur %s", res)
    return res


def main() -> None:
    """CLI: python -m src.spatial.node_jur."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser().parse_args()
    run()


if __name__ == "__main__":
    main()
