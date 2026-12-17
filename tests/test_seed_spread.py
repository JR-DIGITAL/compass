"""seed_spread.py (R4, 2026-10-30): mean and std over head-seed replicates of rq1_eval output."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import seed_spread as ss

if TYPE_CHECKING:
    from pathlib import Path

LEVELS = ("pixel", "unit_mean", "unit_primary", "unit_vote")


def _set(auroc: float, fpr: float) -> dict:
    return {
        "threshold_free": {"unit_mean": {"point": {"auroc": auroc, "auprc": 0.9}}},
        "operating_points": {
            op: {lv: {"per_class_called_cocoa": {"forest": {"point": fpr}}} for lv in LEVELS}
            for op in ("own_t_star", "matched_area")
        },
    }


def _doc(seed: int, auroc: float, cache: str = "/x/k.npz", old: bool = False) -> dict:
    seeds = (
        {"bootstrap": 0, "training": seed} if old else {"bootstrap": 0, "data": 0, "training": seed}
    )
    return {
        "data_paths": {"cache": cache},
        "holdout_cells_hash": "h",
        "aoi_sample_sha256": "a",
        "seeds": seeds,
        "training_seed": seed,
        "sets": {"ghana": _set(auroc, 0.2 + seed / 100), "coldci": _set(auroc - 0.1, 0.1)},
    }


def _run(tmp_path: Path, name: str, doc: dict, extra: bool = False) -> Path:
    d = tmp_path / name / "2019-2021_xgb"
    d.mkdir(parents=True)
    (d / "window_2019-2021.json").write_text(json.dumps(doc))
    if extra:
        (d / "window_2023-2025.json").write_text(json.dumps(doc))
    side = tmp_path / name / "kalischek_band"  # post-processing output, not a result
    side.mkdir()
    (side / "meta.json").write_text(json.dumps({"note": "x"}))
    return tmp_path / name


def test_mean_std_and_refusals(tmp_path):
    # Seed 0 evaluated before ec9be6e (no seeds['data']), on another host (other folder).
    runs = [
        _run(tmp_path, "r0", _doc(0, 0.97, cache="/share/k.npz", old=True), extra=True),
        _run(tmp_path, "r1", _doc(1, 0.98)),
        _run(tmp_path, "r2", _doc(2, 0.99)),
    ]
    res = ss.spread(runs)
    ev = res["evals"]["2019-2021_xgb/window_2019-2021"]
    m = ev["ghana"]["threshold_free/unit_mean/auroc"]
    assert m["mean"] == pytest.approx(0.98)
    assert m["std"] == pytest.approx(0.01)
    assert m["values"] == [0.97, 0.98, 0.99]
    assert ev["coldci"]["threshold_free/unit_mean/auroc"]["mean"] == pytest.approx(0.88)
    for op in ("own_t_star", "matched_area"):
        for lv in LEVELS:
            assert ev["ghana"][f"{op}/{lv}/called_cocoa/forest"]["max"] == pytest.approx(0.22)
    assert res["head_seeds"] == [0, 1, 2]
    assert res["not_in_all_runs"] == ["2019-2021_xgb/window_2023-2025"]
    assert "ghana 0.980 +- 0.010" in ss.summary(res)
    with pytest.raises(SystemExit, match="head seeds repeat"):
        ss.spread([runs[1], _run(tmp_path, "dup", _doc(1, 0.95))])
    with pytest.raises(SystemExit, match="differ in cache_key"):
        ss.spread([runs[1], _run(tmp_path, "other", _doc(5, 0.95, cache="/x/k2.npz"))])
    with pytest.raises(SystemExit, match="differ in data_seed"):
        ss.spread([runs[1], _run(tmp_path, "old7", _doc(7, 0.95, old=True))])
    nocache = _doc(6, 0.95)
    nocache["data_paths"] = {}
    with pytest.raises(SystemExit, match=r"no data_paths\.cache"):
        ss.spread([runs[1], _run(tmp_path, "nocache", nocache)])
    with pytest.raises(SystemExit, match="at least two"):
        ss.spread(runs[:1])
    # galamsey sensitivity outputs are never averaged with the normal ones
    dropped = _doc(8, 0.95)
    dropped["data_paths"]["drop_classes"] = ["galamsey"]
    with pytest.raises(SystemExit, match="differ in drop_classes"):
        ss.spread([runs[1], _run(tmp_path, "drop8", dropped)])
    trained = _doc(9, 0.95)
    trained["train_class_drop"] = {"classes": ["galamsey"]}
    with pytest.raises(SystemExit, match="differ in train_drop_classes"):
        ss.spread([runs[1], _run(tmp_path, "train9", trained)])
