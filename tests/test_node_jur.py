import pandas as pd

from src.spatial.node_jur import build_node_jurisdiction, diagnose

ALIASES = {"상계3동": ["상계3.4동"], "상계4동": ["상계3.4동"]}


def _nodes():
    return pd.DataFrame(
        {
            "node_idx": [0, 1, 2, 3, 4],
            "sgg_b": ["가구", "가구", "나구", "나구", "나구"],
            "bdong": ["갑동", "갑동", "상계3.4동", "을동", "병동"],
            "sgg_h": ["가구", "가구", "나구", "나구", "나구"],
            "hdong": ["갑1동", "갑2동", "상계3.4동", "을1동", "병1동"],
        }
    )


def _table():
    return pd.DataFrame(
        {
            "center_id": ["X", "Y", "Z", "Z", "W", "W"],
            "sgg": ["가구", "가구", "나구", "나구", "나구", "나구"],
            "dong": ["갑1동", "갑동", "상계3동", "상계4동", "병2동", "을1동"],
            "parent": ["갑동", "갑동", "상계3.4동", "상계3.4동", "병동", "을동"],
            "partial": [False, True, False, False, False, False],
        }
    )


def test_direct_alias_and_partial_multi_center():
    nj, _ = build_node_jurisdiction(_nodes(), _table(), ALIASES)
    pairs = {(r.node_idx, r.center_id): r.via for r in nj.itertuples()}
    assert pairs[(0, "X")] == "h"  # 갑1동은 행정동 이름
    assert pairs[(0, "Y")] == "b"  # 갑동은 법정동 이름, 나눠 맡는 동도 맡는 모든 센터에 들어간다
    assert pairs[(1, "Y")] == "b" and (1, "X") not in pairs
    assert pairs[(2, "Z")] == "alias"
    assert len(nj[(nj["node_idx"] == 2) & (nj["center_id"] == "Z")]) == 1  # 별칭 두 행도 한 쌍
    assert pairs[(3, "W")] == "h"


def test_aliases_h_match_admin_dong_only():
    nodes = pd.DataFrame(
        {
            "node_idx": [0, 1],
            "sgg_b": ["중구", "중구"],
            "bdong": ["신당동", "신당동"],
            "sgg_h": ["중구", "중구"],
            "hdong": ["신당동", "다산동"],
        }
    )
    table = pd.DataFrame(
        {
            "center_id": ["무학"],
            "sgg": ["중구"],
            "dong": ["신당1동"],
            "parent": ["신당동"],
            "partial": [False],
        }
    )
    nj, _ = build_node_jurisdiction(nodes, table, {}, aliases_h={"신당1동": ["신당동"]})
    assert set(nj["node_idx"]) == {0}  # 법정동 신당동인 다산동 노드는 붙지 않는다
    nj_b, _ = build_node_jurisdiction(nodes, table, {"신당1동": ["신당동"]})
    assert set(nj_b["node_idx"]) == {0, 1}


def test_unmatched_row_not_guessed_via_parent():
    nj, st = build_node_jurisdiction(_nodes(), _table(), {})
    assert set(st[st["status"] == "unmatched"]["dong"]) == {"상계3동", "상계4동", "병2동"}
    assert 4 not in set(nj["node_idx"])  # 병2동은 parent(병동)가 있어도 추정하지 않는다
    nj2, _ = build_node_jurisdiction(_nodes(), _table(), {}, use_parent_fallback=True)
    assert ((nj2["node_idx"] == 4) & (nj2["via"] == "parent")).any()


def test_diagnose_zero_center_and_no_center_nodes():
    nj, st = build_node_jurisdiction(_nodes(), _table(), {})
    d = diagnose(nj, st, _nodes(), ["X", "Y", "Z", "W", "V"])
    zero = d[(d["section"] == "center_nodes") & (d["note"] == "zero")]["key"].tolist()
    assert set(zero) == {"Z", "V"}
    rate = d[(d["section"] == "nodes") & (d["key"] == "no_center_rate")]["value"].iloc[0]
    assert abs(rate - 2 / 5) < 1e-9  # 노드 2(별칭 없음)와 4가 무관할
