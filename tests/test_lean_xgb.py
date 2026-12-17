"""The lean xgb path of x2_transfer.fit_config (fit_xgb_lean: no scaler, no X[tr] copy,
QuantileDMatrix from row batches) against the scaled copy path, on synthetic data."""

from __future__ import annotations

import tracemalloc
from typing import TYPE_CHECKING, Any

import compass_common as cc
import compass_cost
import numpy as np
import x2_transfer as xt
from sklearn.metrics import roc_auc_score

if TYPE_CHECKING:
    from pathlib import Path


def synth(n: int = 6000, d: int = 16, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d), dtype=np.float32) * rng.uniform(0.1, 50, d).astype(
        np.float32
    ) + rng.uniform(-100, 100, d).astype(np.float32)  # far from standardised
    z = (X - X.mean(0)) / X.std(0)
    y = (z[:, 0] + 0.7 * z[:, 1] * z[:, 2] + rng.standard_normal(n) > 0.8).astype(np.int8)
    groups = np.array([f"h3_{i}" for i in rng.integers(0, 300, n)])
    w = rng.uniform(0.3, 3.0, n)
    src = rng.choice(["coldci", "forest", "ghana_farm"], n)
    return X, y, groups, w, src


def test_lean_fit_equals_unscaled_head_in_one_batch(small_heads: Any) -> None:
    """One batch, no scaler: the lean fit is the registry head fitted on X[idx]."""
    X, y, _, w, _ = synth()
    idx = np.sort(np.random.default_rng(1).choice(len(y), 4500, replace=False))
    lean = xt.fit_xgb_lean(X, y, w, 7, 2, idx=idx, chunk=len(y))
    head = xt.make_pipe("xgb", 7, 2).named_steps["clf"]
    head.fit(X[idx], y[idx], sample_weight=w[idx])
    np.testing.assert_array_equal(lean.predict_proba(X), head.predict_proba(X))
    assert list(lean.named_steps) == ["clf"]
    assert list(lean.named_steps["clf"].classes_) == [0, 1]


def test_lean_batches_close_to_one_batch(small_heads: Any) -> None:
    X, y, _, w, _ = synth()
    one = xt.fit_xgb_lean(X, y, w, 0, 2, chunk=len(y)).predict_proba(X)[:, 1]
    many = xt.fit_xgb_lean(X, y, w, 0, 2, chunk=700).predict_proba(X)[:, 1]
    assert np.abs(one - many).max() < 0.1
    assert abs(roc_auc_score(y, one) - roc_auc_score(y, many)) < 0.005


def test_fit_config_lean_vs_scaled(tmp_path: Path, small_heads: Any) -> None:
    """Same folds and weights; OOF probabilities close; t* within 0.01; the OOF files
    hold the same arrays except oof (and the logged t_star)."""
    X, y, groups, w, src = synth()
    cost = compass_cost.CostLog(what="t")
    res = {}
    for lean in (False, True):
        out = tmp_path / ("lean" if lean else "copy")
        out.mkdir()
        pipe, info = xt.fit_config("c", "xgb", X, y, groups, 0, cost, out, w, n_jobs=2,
                                   oof_dir=out / "oof", sources=src, lean=lean,
                                   mem_log=True)  # fmt: skip
        res[lean] = (pipe, info, dict(np.load(info["oof_path"])))
        assert info["lean_xgb"] is lean
    (p0, i0, z0), (p1, i1, z1) = res[False], res[True]
    assert sorted(z0) == sorted(z1)
    for k in ("y", "weights", "groups", "fold", "source"):
        np.testing.assert_array_equal(z0[k], z1[k])
        assert z0[k].dtype == z1[k].dtype
    assert z0["oof"].dtype == z1["oof"].dtype == np.float32
    assert not np.isnan(z1["oof"]).any()
    diff = np.abs(z0["oof"] - z1["oof"])
    assert diff.max() < 0.15
    assert diff.mean() < 0.01
    assert abs(i0["cv"]["auroc_oof"] - i1["cv"]["auroc_oof"]) < 0.005
    assert abs(i0["t_star"] - i1["t_star"]) <= 0.01 + 1e-9
    # folds as cc.make_cv_splits draws them
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    for k, (_, te) in enumerate(splits):
        assert (z1["fold"][te] == k).all()
    # the final models score raw features alike
    q0, q1 = p0.predict_proba(X)[:, 1], p1.predict_proba(X)[:, 1]
    assert np.abs(q0 - q1).max() < 0.15
    assert "scaler" in p0.named_steps
    assert "scaler" not in p1.named_steps


def test_lean_fit_allocates_no_fold_copy(small_heads: Any) -> None:
    """Python-side allocations of a lean fold fit stay well below one copy of X[tr]
    (the copy path allocates X[tr], the scaler's float64 temporary and a scaled copy)."""
    rng = np.random.default_rng(0)
    n, d = 60_000, 256
    X = rng.standard_normal((n, d), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype(np.int8)
    w = np.ones(n)
    tr = np.sort(rng.choice(n, int(0.8 * n), replace=False))
    tracemalloc.start()
    xt.fit_xgb_lean(X, y, w, 0, 2, idx=tr, chunk=5_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 0.25 * X[tr].nbytes, peak / X[tr].nbytes
    tracemalloc.start()
    xt.predict_rows(xt.fit_xgb_lean(X, y, w, 0, 2, chunk=5_000), X, tr, chunk=5_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 0.25 * X[tr].nbytes, peak / X[tr].nbytes


def test_lean_pipeline_joblib_round_trip(tmp_path: Path, small_heads: Any) -> None:
    """The saved Pipeline([clf]) of a lean fit loads back and scores raw features alike."""
    import joblib

    X, y, _, w, _ = synth(2000, 8)
    pipe = xt.fit_xgb_lean(X, y, w, 0, 2, chunk=500)
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    back = joblib.load(path)
    assert list(back.named_steps) == ["clf"]
    assert back.n_features_in_ == X.shape[1]
    np.testing.assert_array_equal(back.predict_proba(X), pipe.predict_proba(X))
    np.testing.assert_array_equal(back.predict(X), pipe.predict(X))
