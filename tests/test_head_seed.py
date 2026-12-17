"""R4 seed replicates (2026-10-30): --head-seed changes only the heads' random_state, so a
--fit-only run from the same cache gives the three-seed spread of the headline fits."""

from __future__ import annotations

import json

import aef_yearwindow_sweep as sweep
import compass_common as cc
import joblib
import numpy as np
from test_c2_dataset_build import _stamps
from test_sweep_spec_b1 import synthetic_aoi  # noqa: F401 (fixture)


def _strip(d: object) -> object:
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if "time" not in k and "seconds" not in k}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def test_head_seed_changes_only_the_heads(synthetic_aoi, tmp_path, monkeypatch, small_heads):  # noqa: F811
    _stamps(monkeypatch, "20261030")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    sweep.main(["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models",
                "lr", "--build-only"])  # fmt: skip
    cache = json.loads(
        (tmp_path / "out" / "yrwindow_20261030_000000" / "run_config.json").read_text()
    )["dataset_cache"]
    fit = ["--fit-only", "--cache", cache, "--models", "lr,xgb", "--windows", "2020-2020"]
    runs = {}
    for hs in (None, 0, 1):
        before = set((tmp_path / "out").glob("yrwindow_*"))
        sweep.main([*fit] if hs is None else [*fit, "--head-seed", str(hs)])
        (runs[hs],) = set((tmp_path / "out").glob("yrwindow_*")) - before
    assert runs[0].name.endswith("_hs0")
    assert runs[1].name.endswith("_hs1")
    assert "_hs" not in runs[None].name
    cfg = {hs: json.loads((r / "run_config.json").read_text()) for hs, r in runs.items()}
    assert cfg[None]["seed"] == cfg[1]["seed"] == 0  # data draws and folds unchanged
    assert [cfg[hs]["head_seed"] for hs in (None, 0, 1)] == [0, 0, 1]
    m = {hs: json.loads((r / "metrics.json").read_text()) for hs, r in runs.items()}
    assert _strip(m[None]) == _strip(m[0])  # --head-seed 0 is the spec-b1 default
    w0, w1 = m[0]["windows"], m[1]["windows"]
    assert _strip(w0["2020-2020"]) == _strip(w1["2020-2020"])  # LR: folds, thresholds unchanged
    assert _strip(w0["2020-2020_xgb"]["cv"]) != _strip(w1["2020-2020_xgb"]["cv"])  # run_cv
    xgb = {hs: joblib.load(runs[hs] / "model_2020-2020_xgb.joblib") for hs in (0, 1)}
    assert xgb[0].get_params()["clf__random_state"] == 0
    assert xgb[1].get_params()["clf__random_state"] == 1
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, xgb[0].n_features_in_)).astype(np.float32)
    assert not np.allclose(xgb[0].predict_proba(X), xgb[1].predict_proba(X))
    lr = {hs: joblib.load(runs[hs] / "model_2020-2020.joblib") for hs in (0, 1)}
    np.testing.assert_allclose(lr[0].predict_proba(X), lr[1].predict_proba(X))  # lbfgs
