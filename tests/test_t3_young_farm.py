"""T3 young-farm flag rule on synthetic Hansen values."""

import numpy as np
import pytest
import t3_young_farm as t3


def test_loss_after_mask_needs_tree_cover_and_later_loss():
    tc = np.array([50, 50, 29, 30, 80, 80, 80])
    ly = np.array([22, 21, 23, 24, 0, -1, 19])  # 2022, 2021, 2023, 2024, none, nodata, 2019
    got = t3.loss_after_mask(tc, ly, 2021)
    assert got.tolist() == [True, False, False, True, False, False, False]


def test_window_rule_per_window():
    # one unit, 10 pixels, two of them lost in 2022: flagged after 2019-2021 and
    # 2020-2021 windows, not after 2022 or later
    units = np.array(["a"] * 10)
    tc = np.full(10, 60)
    ly = np.array([22, 22, 0, 0, 0, 0, 0, 0, 0, 0])
    for last, share, flag in ((2021, 0.2, True), (2022, 0.0, False), (2024, 0.0, False)):
        u, n, sh = t3.unit_loss_share(units, tc, ly, last)
        assert u.tolist() == ["a"]
        assert n.tolist() == [10]
        assert sh[0] == pytest.approx(share)
        assert t3.is_flagged(sh).tolist() == [flag]


def test_ten_percent_boundary_and_units_separate():
    units = np.array(["a"] * 10 + ["b"] * 11)
    tc = np.full(21, 40)
    ly = np.zeros(21, dtype=int)
    ly[0] = 23  # a: 1/10 = 0.10 -> flagged (>=)
    ly[10] = 23  # b: 1/11 < 0.10 -> not flagged
    u, n, sh = t3.unit_loss_share(units, tc, ly, 2022)
    assert u.tolist() == ["a", "b"]
    assert n.tolist() == [10, 11]
    assert t3.is_flagged(sh).tolist() == [True, False]


def test_hansen_end_windows_cannot_flag():
    assert t3.window_can_flag(2021)
    assert t3.window_can_flag(2023)
    assert not t3.window_can_flag(2024)
    assert not t3.window_can_flag(2025)
    assert t3.window_last_year("window_2023-2025") == 2025
    units = np.array(["a"] * 3)
    _, _, sh = t3.unit_loss_share(units, np.full(3, 90), np.full(3, 24), 2024)
    assert not t3.is_flagged(sh).any()


def test_subset_eval_set_drops_flagged_units():
    import compass_eval as ce

    es = ce.make_eval_set(
        [1, 1, 0, 0, 1], ["a", "a", "b", "b", "c"], ["s"] * 5, ["c1", "c1", "c2", "c2", "c3"]
    )
    flag = np.array([u == "b" for u in es.unit_id])
    keep = ~flag[es.pixel_unit]
    sub = t3.subset_eval_set(es, keep, ce)
    assert sorted(sub.unit_id.tolist()) == ["a", "c"]
    assert sub.cells.tolist() == ["c1", "c3"]
    assert sub.n_pixels == 3
