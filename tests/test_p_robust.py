"""p_robust (review 2026-11-01): Holm adjustment and the cell-balanced AUROC."""

from __future__ import annotations

import compass_eval as ce
import numpy as np
import pandas as pd
import pytest
from p_robust import auroc_reps, contrast, holm
from sklearn.metrics import roc_auc_score


def _units(seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 300
    cell = rng.choice([f"c{i}" for i in range(12)], size=n, p=np.r_[0.45, np.full(11, 0.05)])
    y = rng.integers(0, 2, n)
    return pd.DataFrame(
        {"cell": cell, "y": y, "mean_prob": rng.random(n) * 0.5 + y * (0.3 + shift)}
    )


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([0.2, 0.9]) == pytest.approx([0.4, 0.9])


def test_point_and_cell_balanced_match_sklearn():
    df = _units(0)
    draws = ce.make_draws(df["cell"], 50, 0)
    pt, reps = auroc_reps(df, draws)
    assert pt == pytest.approx(roc_auc_score(df["y"], df["mean_prob"]))
    assert reps.shape == (50,)
    w = 1.0 / df.groupby("cell")["y"].transform("size")
    pb, _ = auroc_reps(df, draws, balanced=True)
    assert pb == pytest.approx(roc_auc_score(df["y"], df["mean_prob"], sample_weight=w))
    assert pb != pytest.approx(pt)


def test_contrast_basic_interval_mirrors_percentile():
    a, b = _units(1, 0.1), _units(1)
    draws = ce.make_draws(a["cell"], 200, 0)
    r = contrast(a, b, draws)
    assert r["delta"] > 0
    lo, hi = r["pct95"]
    assert r["basic95"] == pytest.approx([2 * r["delta"] - hi, 2 * r["delta"] - lo])
    assert 0.0 <= r["p_boot"] <= 1.0
