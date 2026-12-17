"""Weighted cluster-bootstrap metrics of scripts/aef_window_eval.py vs sklearn (synthetic data)."""

import aef_window_eval as we
import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THR = 0.5


def _data(
    seed: int, n: int = 600, n_cells: int = 12, ties: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cell = rng.integers(0, n_cells, n)
    y = (rng.random(n) < 0.4).astype(int)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.25), 0, 1)
    if ties:
        p = np.round(p, 1)  # many tied scores, incl. exactly at the threshold
    return p, y, cell


def _sklearn(p: np.ndarray, y: np.ndarray, w: np.ndarray | None) -> dict[str, float]:
    pred = (p >= THR).astype(int)
    return {
        "auroc": roc_auc_score(y, p, sample_weight=w),
        "auprc": average_precision_score(y, p, sample_weight=w),
        "f1": f1_score(y, pred, sample_weight=w),
        "precision": precision_score(y, pred, sample_weight=w, zero_division=0),
        "recall": recall_score(y, pred, sample_weight=w, zero_division=0),
    }


@pytest.mark.parametrize("ties", [True, False])
def test_unit_weights_match_sklearn(ties):
    p, y, cell = _data(0, ties=ties)
    got = we.weighted_metrics(p, y, cell, THR, np.ones((1, 12), dtype=np.int64))
    for k, v in _sklearn(p, y, None).items():
        assert got[k][0] == pytest.approx(v, abs=1e-12), k


@pytest.mark.parametrize("ties", [True, False])
def test_integer_cell_weights_match_sklearn(ties):
    p, y, cell = _data(1, ties=ties)
    W = we.draw_weights(12, 8, np.random.default_rng(3))
    got = we.weighted_metrics(p, y, cell, THR, W)
    for b in range(len(W)):
        for k, v in _sklearn(p, y, W[b][cell]).items():
            assert got[k][b] == pytest.approx(v, abs=1e-12), (b, k)


def test_h3_cell_ids_merge_cocoa_and_background_keys():
    ids = we.h3_cell_ids(np.array(["ghana_tile_86750110fffffff", "ghana_neg_tile_86750110fffffff"]))
    assert ids[0] == ids[1] == "86750110fffffff"
