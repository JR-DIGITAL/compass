"""T7 reliability bins, ECE and Brier on synthetic probabilities."""

import numpy as np
import pytest
import t7_calibration as t7


def test_bins_edges_and_counts():
    p = np.array([0.0, 0.05, 0.1, 0.55, 0.99, 1.0])
    y = np.array([0, 0, 1, 1, 1, 0])
    b = t7.reliability_bins(p, y, n_bins=10)
    assert b["n"] == [2, 1, 0, 0, 0, 1, 0, 0, 0, 2]
    assert b["mean_pred"][0] == pytest.approx(0.025)
    assert b["obs_frac"][9] == pytest.approx(0.5)
    assert np.isnan(b["obs_frac"][2])


def test_ece_zero_when_calibrated_and_known_value():
    # each bin: observed fraction equals the mean prediction
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert t7.ece(t7.reliability_bins(p, y)) == pytest.approx(0.0)
    # all predictions 0.9, half are cocoa: |0.5 - 0.9| = 0.4
    p = np.full(10, 0.9)
    y = np.array([1, 0] * 5)
    assert t7.ece(t7.reliability_bins(p, y)) == pytest.approx(0.4)


def test_ece_weights_bins_by_count():
    p = np.array([0.15] * 3 + [0.85])
    y = np.array([0, 0, 0, 1])
    # bin 1: gap 0.15, weight 3/4; bin 8: gap 0.15, weight 1/4
    assert t7.ece(t7.reliability_bins(p, y)) == pytest.approx(0.15)


def test_brier_and_class_means():
    p = np.array([1.0, 0.0, 0.5, 0.5])
    y = np.array([1, 0, 1, 0])
    assert t7.brier(p, y) == pytest.approx(0.125)
    m = t7.class_means(
        np.array([0.8, 0.6, 0.2, 0.0, 0.4]), np.array([1, 1, 0, 0, 0]), np.array([0, 0, 1, 2, 2])
    )
    assert m["pixel"]["cocoa"] == pytest.approx(0.7)
    assert m["pixel"]["background"] == pytest.approx(0.2)
    assert m["unit"]["background"] == pytest.approx((0.2 + 0.2) / 2)
