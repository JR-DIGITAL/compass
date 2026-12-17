"""CostLog on fake stages (no data)."""

import json
import time

import pytest
from compass_cost import CostLog


def test_stage_records_fields():
    cost = CostLog(run="t")
    with cost.stage("extract", n_pixels=10, n_dims=192, source="x") as st:
        time.sleep(0.02)
        sum(i * i for i in range(100_000))
        st.count("polygons", 3)
    (s,) = cost.stages
    assert s["name"] == "extract"
    assert s["n_pixels"] == 10
    assert s["n_dims"] == 192
    assert s["wall_s"] >= 0.02
    assert s["cpu_s"] >= 0
    assert s["peak_rss_mib"] > 0
    assert s["counters"] == {"source": "x", "polygons": 3}
    assert s["host"]
    assert s["cpu_count"]


def test_stage_recorded_on_exception():
    cost = CostLog()
    with pytest.raises(ValueError, match="boom"), cost.stage("fit"):
        raise ValueError("boom")
    assert [s["name"] for s in cost.stages] == ["fit"]


def test_json_sorted_and_newline(tmp_path):
    cost = CostLog(run="t")
    with cost.stage("a"):
        pass
    with cost.stage("b", n_pixels=5):
        pass
    text = cost.to_json()
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    doc = json.loads(text)
    assert list(doc) == sorted(doc)
    assert [s["name"] for s in doc["stages"]] == ["a", "b"]
    assert doc["totals"]["wall_s"] == pytest.approx(sum(s["wall_s"] for s in doc["stages"]))
    p = cost.write(tmp_path / "sub" / "cost_log.json")
    assert p.read_text() == text


def test_summary_table():
    cost = CostLog()
    with cost.stage("fit", n_pixels=1234, n_dims=64):
        pass
    out = cost.summary()
    for token in ("fit", "1,234", "total", "host="):
        assert token in out
