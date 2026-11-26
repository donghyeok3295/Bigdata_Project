import json

import httpx
import pandas as pd

from src.spatial import node_admin as na

DOC = {
    "documents": [
        {
            "region_type": "B",
            "region_2depth_name": "강남구",
            "region_3depth_name": "개포동",
            "code": "1168010300",
        },
        {
            "region_type": "H",
            "region_2depth_name": "강남구",
            "region_3depth_name": "개포1동",
            "code": "1168066000",
        },
    ]
}


def test_parse_region_both_levels():
    got = na.parse_region(DOC)
    assert got == {"sgg_b": "강남구", "bdong": "개포동", "b_code": "1168010300",
                   "sgg_h": "강남구", "hdong": "개포1동", "h_code": "1168066000"}  # fmt: skip
    assert na.parse_region({"documents": []})["bdong"] is None


def _client(fail_first: set[int]):
    calls: dict[float, int] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        x = float(req.url.params["x"])
        calls[x] = calls.get(x, 0) + 1
        if x in fail_first and calls[x] == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=DOC)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_fetch_resumes_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(na.time, "sleep", lambda s: None)
    nodes = pd.DataFrame(
        {
            "node_idx": [0, 1, 2],
            "lat": [37.5] * 3,
            "lon": [127.0, 127.1, 127.2],
            "gu": ["강남구"] * 3,
        }
    )
    out = tmp_path / "raw.jsonl"
    client, calls = _client({127.1})
    info = na.fetch_nodes(nodes, out, "k", rate_per_s=1000, limit=2, client=client)
    assert info == {"todo": 2, "ok": 2, "fail": 0, "sec": info["sec"]}
    assert calls[127.1] == 2  # 429 후 재시도
    info2 = na.fetch_nodes(nodes, out, "k", rate_per_s=1000, client=client)
    assert info2["todo"] == 1 and 127.0 not in [k for k, v in calls.items() if v > 1]
    table = na.build_table(out, nodes)
    assert table["bdong"].tolist() == ["개포동"] * 3 and table["hdong"].iloc[0] == "개포1동"
    assert all(json.loads(line)["ok"] for line in out.read_text(encoding="utf-8").splitlines())


def test_failure_is_recorded_and_retried_next_run(tmp_path, monkeypatch):
    monkeypatch.setattr(na.time, "sleep", lambda s: None)
    nodes = pd.DataFrame({"node_idx": [5], "lat": [37.5], "lon": [127.3], "gu": ["강남구"]})
    out = tmp_path / "raw.jsonl"
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert na.fetch_nodes(nodes, out, "k", rate_per_s=1000, retries=1, client=bad)["fail"] == 1
    good, _ = _client(set())
    assert na.fetch_nodes(nodes, out, "k", rate_per_s=1000, client=good)["ok"] == 1
    assert na.build_table(out, nodes)["bdong"].iloc[0] == "개포동"
