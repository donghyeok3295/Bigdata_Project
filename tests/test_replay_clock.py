import json

import pandas as pd
import pytest

from src.stream.clock import ReplayClock


def _cfg(tmp_path) -> dict:
    return {
        "replay": {
            "window": ["2024-03-01", "2024-12-31"],
            "default_ts": "2024-06-12T18:30:00+09:00",
            "timezone": "Asia/Seoul",
            "clock_file": str(tmp_path / "clock.json"),
        },
        "guard": {"max_year": 2024},
    }


def test_default_and_clock_file(tmp_path):
    clock = ReplayClock(_cfg(tmp_path))
    assert clock.now() == pd.Timestamp("2024-06-12 18:30", tz="Asia/Seoul")
    (tmp_path / "clock.json").write_text(json.dumps({"ts": "2024-07-01T09:00:00+09:00"}))
    assert clock.now() == pd.Timestamp("2024-07-01 09:00", tz="Asia/Seoul")


def test_check_rejects_2025_and_out_of_window(tmp_path):
    clock = ReplayClock(_cfg(tmp_path))
    assert clock.check("2024-12-31T23:30:00+09:00").year == 2024
    for bad in ("2025-01-01T00:00:00+09:00", "2024-02-28T12:00:00+09:00", "2025-03-01 10:00"):
        with pytest.raises(ValueError):
            clock.check(bad)


def test_clock_file_out_of_range_falls_back_to_default(tmp_path):
    clock = ReplayClock(_cfg(tmp_path))
    for bad in ("2025-03-01T10:00:00+09:00", "2024-02-01T10:00:00+09:00"):
        (tmp_path / "clock.json").write_text(json.dumps({"ts": bad}))
        assert clock.now() == clock.default_ts


def test_default_ts_out_of_range_raises(tmp_path):
    for bad in ("2025-01-02T10:00:00+09:00", "2024-01-15T10:00:00+09:00"):
        cfg = _cfg(tmp_path)
        cfg["replay"]["default_ts"] = bad
        with pytest.raises(ValueError):
            ReplayClock(cfg)
