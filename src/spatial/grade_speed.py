"""D9: 도로 등급별 기본 주행 속도 = 학습 기간(2019-22) 매칭 엣지의 링크 평소 속도(link_norm) 중앙값.

라벨과 무관하다. 매칭 엣지가 grade_min_edges 미만인 등급은 routing.yaml 제안값을 유지한다.
결과는 results/route/grade_speed.csv와 stdout의 YAML 조각(configs/route_features.yaml route.grade_speed_kmh)으로 낸다.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.features import load_yaml
from src.spatial.route_eta import CFG_PATH, ROUTING_PATH, load_edge_links
from src.traffic.links import read_link_norm_manifest

log = logging.getLogger(__name__)


def grade_table(
    highway: np.ndarray,
    edge_link: np.ndarray,
    link_norm: pd.DataFrame,
    proposed: dict[str, float],
    min_edges: int,
    clip: tuple[float, float],
) -> pd.DataFrame:
    """등급별 (매칭 엣지 수, 평소 속도 있는 엣지 수, 값 수, 중앙값, 제안값, 채택값, 출처) 표."""
    ln = link_norm.copy()
    ln["norm_kmh"] = ln["norm_kmh"].clip(*clip)
    per_link = ln.groupby("link_id")["norm_kmh"].apply(np.asarray)
    rows = []
    for hw in sorted(set(highway)):
        e = np.flatnonzero(highway == hw)
        matched = e[edge_link[e] >= 0]
        vals = [per_link[l] for l in edge_link[matched] if l in per_link.index]
        n_norm = len(vals)
        allv = np.concatenate(vals) if vals else np.empty(0)
        med = float(np.median(allv)) if len(allv) else np.nan
        use = n_norm >= min_edges and np.isfinite(med)
        prop = float(proposed.get(hw, proposed["other"]))
        rows.append(
            {
                "highway": hw,
                "edges": len(e),
                "matched_edges": len(matched),
                "matched_with_norm": n_norm,
                "n_values": len(allv),
                "median_kmh": med,
                "proposed_kmh": prop,
                "adopted_kmh": round(med, 1) if use else prop,
                "source": "link_norm_median" if use else "routing_yaml",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: python -m src.spatial.grade_speed."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argparse.ArgumentParser().parse_args()
    cfg, routing = load_yaml(CFG_PATH), load_yaml(ROUTING_PATH)
    data = load_yaml("configs/data.yaml")
    p, rc = cfg["paths"], cfg["route"]
    read_link_norm_manifest(p["link_norm"], tuple(data["split_years"]["train"]))
    edges = pd.read_parquet(
        Path(routing["road"]["graph_dir"]) / "edges.parquet", columns=["highway"]
    )
    edge_link = load_edge_links(p["linkmatch"], len(edges))
    t = grade_table(
        edges["highway"].to_numpy(),
        edge_link,
        pd.read_parquet(p["link_norm"]),
        routing["default_speed_kmh"],
        int(rc["grade_min_edges"]),
        tuple(rc["speed_clip_kmh"]),
    )
    Path(p["grade_speed_csv"]).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(p["grade_speed_csv"], index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    print("grade_speed_kmh:")
    for r in t.itertuples():
        print(f"  {r.highway}: {r.adopted_kmh}")


if __name__ == "__main__":
    main()
