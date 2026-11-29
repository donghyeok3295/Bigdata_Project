"""D-031 긴급자동차 특례(역방향 통행) 상한 효과 점검(분석 전용, 서비스·모델과 무관): 화면 경로의 일방통행 비율과 역방향 허용 시 시간 단축.

신고 지점: 도로망 노드에서 무작위 1,000개(시드 42). 후보: 도로 시간 기준 가까운 센터 5곳(/compare와 같은 수).
속도: 도로 등급 기본 속도(정체 지수 1). 역방향 허용: 일방통행 엣지의 반대 방향을 length × penalty 시간으로 추가.
MODE=minor(기본): 이면·보조 도로 일방통행만, MODE=all: 간선 분리 차로까지(비현실적 상한).
실행: MODE=minor py -3.12 -m src.spatial.contraflow_check → results/oneway_contraflow_check_{MODE}.csv
"""

import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from src.models.features import load_yaml
from src.spatial.graph import EDGES_FILE, RoadGraph

sys_cfg = load_yaml("configs/system.yaml")
data_cfg = load_yaml("configs/data.yaml")
rcfg = load_yaml("configs/routing.yaml")
road_dir = data_cfg["ref"]["road_dir"]
g = RoadGraph.load(road_dir, rcfg)
cent = pd.read_csv(sys_cfg["paths"]["center_coords"])
cent = cent[cent["lat"].notna() & cent["lon"].notna()].reset_index(drop=True)
g.register_centers(cent)
edges = pd.read_parquet(f"{road_dir}/{EDGES_FILE}")
oneway = edges["oneway"].to_numpy(bool)
assert len(oneway) == len(g.u)

sec = g.length_m / (g.base_kmh / 3.6)
n = g.n
has_rev = np.isin(g.v * n + g.u, g.keys)

MODE = os.environ.get("MODE", "minor")
MINOR = {"tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"}
contra = oneway & ~has_rev  # 반대 방향 엣지가 없는 일방통행(간선의 분리 차로 포함)
if MODE == "minor":  # 간선 분리 차로(중앙분리대 건너편)는 역방향 통행이 사실상 불가하므로 뺀다
    contra = contra & np.isin(g.highway, list(MINOR))
print("MODE", MODE)
print(
    f"엣지 {len(g.u):,}개, oneway 표시 {oneway.mean():.1%}, 반대 방향 없음 {contra.mean():.1%}, "
    f"길이 기준 {g.length_m[contra].sum() / g.length_m.sum():.1%}"
)
hw = pd.Series(g.highway[contra]).value_counts(normalize=True).head(6)
print("역방향 가능 엣지의 도로 등급:", hw.round(3).to_dict())


def rev_graph(penalty):
    """센터→신고 지점 시간을 신고 지점 기준 단일 출발로 구하기 위한 전치 그래프."""
    u, v, w = g.u, g.v, sec
    if penalty is not None:
        u = np.concatenate([u, g.v[contra]])
        v = np.concatenate([v, g.u[contra]])
        w = np.concatenate([w, sec[contra] * penalty])
    return csr_matrix((w, (v, u)), shape=(n, n))


rng = np.random.default_rng(42)
inc = rng.choice(n, 1000, replace=False)
cn = g.center_node
penalties = [None, 1.0, 1.5, 2.0]
mats = {p: rev_graph(p) for p in penalties}
T = {p: np.zeros((len(inc), len(cn))) for p in penalties}
share_on_oneway, share_on_contra_able, share_contra = [], [], {1.0: [], 1.5: [], 2.0: []}
base_rev = mats[None]
for s in range(0, len(inc), 50):
    idx = inc[s : s + 50]
    for p in penalties:
        d, pred = dijkstra(mats[p], directed=True, indices=idx, return_predecessors=True)
        T[p][s : s + 50] = d[:, cn]
        # 가장 빠른 센터 경로의 일방통행 길이 비율
        for k, node in enumerate(idx):
            c = int(np.argmin(d[k, cn]))
            x = int(cn[c])
            if not np.isfinite(d[k, x]):
                continue
            path = [x]
            while path[-1] != node:
                path.append(int(pred[k, path[-1]]))
            a, b = np.array(path[:-1]), np.array(path[1:])
            if len(a) == 0:
                continue
            fwd = np.searchsorted(g.keys, a * n + b)
            ok = (fwd < len(g.keys)) & (g.keys[np.minimum(fwd, len(g.keys) - 1)] == a * n + b)
            L_fwd = g.length_m[fwd[ok]]
            L_contra = g.length_m[np.searchsorted(g.keys, b[~ok] * n + a[~ok])]
            total = L_fwd.sum() + L_contra.sum()
            if p is None:
                share_on_oneway.append(g.length_m[fwd[ok]][oneway[fwd[ok]]].sum() / total)
                share_on_contra_able.append(g.length_m[fwd[ok]][contra[fwd[ok]]].sum() / total)
            else:
                share_contra[p].append(L_contra.sum() / total)

rows = []
base = T[None]
top5 = np.argsort(base, axis=1)[:, :5]
bt = np.take_along_axis(base, top5, 1)
fin = np.isfinite(bt).all(1)
for p in [1.0, 1.5, 2.0]:
    t = np.take_along_axis(T[p], top5, 1)
    save = (bt - t)[fin]  # 초
    order_changed = (np.argsort(bt[fin], 1) != np.argsort(t[fin], 1)).any(1)
    top1_changed = np.argmin(bt[fin], 1) != np.argmin(t[fin], 1)
    sc = np.array(share_contra[p])
    rows.append(
        {
            "penalty": p,
            "save_sec_median": np.median(save),
            "save_sec_p90": np.quantile(save, 0.9),
            "save_sec_max": save.max(),
            "pairs_saving_any": (save > 0.5).mean() * 100,
            "pairs_saving_30s": (save >= 30).mean() * 100,
            "order_changed_pct": order_changed.mean() * 100,
            "top1_changed_pct": top1_changed.mean() * 100,
            "contra_len_share_median_pct": np.median(sc) * 100,
            "routes_using_contra_pct": (sc > 0).mean() * 100,
        }
    )
out = pd.DataFrame(rows).round(2)
print(f"신고 지점 {fin.sum()}개 × 후보 5곳, 기본 경로 시간 중앙값 {np.median(bt[fin]) / 60:.1f}분")
so = np.array(share_on_oneway)
print(
    f"현재 경로(가장 빠른 센터)의 oneway 표시 구간(간선 분리 차로 포함) 길이 비율: 중앙값 {np.median(so):.1%}, 평균 {so.mean():.1%}, "
    f"p90 {np.quantile(so, 0.9):.1%}, 일방통행을 하나라도 지나는 경로 {(so > 0).mean():.1%}"
)
sa = np.array(share_on_contra_able)
print(
    f"현재 경로의 역방향 허용 대상({MODE}) 구간 길이 비율: 중앙값 {np.median(sa):.1%}, 평균 {sa.mean():.1%}, "
    f"p90 {np.quantile(sa, 0.9):.1%}, 하나라도 지나는 경로 {(sa > 0).mean():.1%}"
)
print(out.T.to_string())
out.to_csv(f"results/oneway_contraflow_check_{MODE}.csv", index=False)
