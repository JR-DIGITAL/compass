"""scripts/e4_kalischek_units.py helpers on synthetic data: unit matching, hit-to-tile
mapping, pixel-centre indexing, the matched-units rule, operating point renaming for paired
deltas, and the Kalischek wording-rule verdict."""

import compass_eval as ce
import e4_kalischek_units as e4
import h3
import numpy as np
import pytest
import rasterio.transform


# --------------------------------------------------------------------------------------
# matching against the cache
# --------------------------------------------------------------------------------------
def test_compare_component_exact():
    units = np.array(["a", "a", "b", "c", "c", "c"], dtype=object)
    px = np.arange(6 * 2 * 3, dtype=np.int8).reshape(6, 2, 3)
    groups = np.array(["g_1"] * 6, dtype=object)
    r = e4.compare_component(units, units.copy(), px, px.copy(), groups, groups.copy())
    assert r["exact"]
    assert r["units_same_order"]
    assert r["pixels_identical"]
    assert r["n_units_cache"] == 3
    assert r["n_units_count_mismatch"] == 0


def test_compare_component_reports_mismatches():
    ref = np.array(["a", "a", "b", "c"], dtype=object)
    new = np.array(["a", "b", "b", "d"], dtype=object)
    r = e4.compare_component(ref, new)
    assert not r["exact"]
    assert r["units_only_in_cache"] == ["c"]
    assert r["units_only_reextracted"] == ["d"]
    assert r["n_units_count_mismatch"] == 2  # a: 2 vs 1, b: 1 vs 2
    ex = {d["unit_id"]: (d["cache"], d["reextracted"]) for d in r["count_mismatch_examples"]}
    assert ex == {"a": (2, 1), "b": (1, 2)}


def test_compare_component_pixel_difference():
    units = np.array(["a", "b"], dtype=object)
    px = np.zeros((2, 1, 2), dtype=np.int8)
    px2 = px.copy()
    px2[1, 0, 1] = 5
    r = e4.compare_component(units, units, px, px2)
    assert r["units_same_order"]
    assert not r["pixels_identical"]
    assert not r["exact"]


def test_unit_runs_and_tiles_from_hits():
    units = np.array(["u1", "u1", "u2", "u3", "u3", "u3"], dtype=object)
    starts, lengths = e4.unit_runs(units)
    assert starts.tolist() == [0, 2, 3]
    assert lengths.tolist() == [2, 1, 3]
    hits = [("30NVN", 2), ("30NWN", 1), ("29NQJ", 3)]
    tiles = e4.tiles_from_hits(units, hits, capped=False)
    assert tiles.tolist() == ["30NVN", "30NVN", "30NWN", "29NQJ", "29NQJ", "29NQJ"]
    # a capped source (COLD-CI) read more pixels than it kept: only the run count is checked
    capped_hits = [("30NVN", 5), ("30NWN", 1), ("29NQJ", 9)]
    assert e4.tiles_from_hits(units, capped_hits, capped=True).tolist() == tiles.tolist()
    with pytest.raises(ValueError, match="rows but the read returned"):
        e4.tiles_from_hits(units, capped_hits, capped=False)
    with pytest.raises(ValueError, match="unit runs"):
        e4.tiles_from_hits(units, hits[:2], capped=True)


# --------------------------------------------------------------------------------------
# pixel centres on the tile grid, matched-units rule
# --------------------------------------------------------------------------------------
def test_pixel_rowcol_exact_centres():
    res = 8.983152841195215e-05
    tr = rasterio.transform.from_origin(-3.9, 7.24, res, res)
    rows = np.array([0, 5, 100, 11000])
    cols = np.array([0, 7, 3, 11000])
    xs, ys = rasterio.transform.xy(tr, rows, cols)  # centres, as crop_coords returns
    r, c, off = e4.pixel_rowcol(np.asarray(xs), np.asarray(ys), tr)
    assert r.tolist() == rows.tolist()
    assert c.tolist() == cols.tolist()
    assert off < 1e-6
    with pytest.raises(ValueError, match="off a pixel centre"):
        e4.pixel_rowcol(np.asarray(xs) + 0.3 * res, np.asarray(ys), tr)


def test_matched_counts():
    units = np.array(["a", "a", "b", "b", "c"], dtype=object)
    valid = np.array([True, False, False, False, True])
    mc = e4.matched_counts(units, valid)
    assert mc == {
        "n_pixels": 5,
        "n_pixels_nodata": 3,
        "n_units": 3,
        "n_units_dropped": 1,  # b
        "n_units_partial": 1,  # a
    }


# --------------------------------------------------------------------------------------
# paired comparison at different thresholds, verdict
# --------------------------------------------------------------------------------------
def _toy_set(seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    cells = [h3.latlng_to_cell(6.0 + 0.1 * i, -2.0 + 0.1 * i, 6) for i in range(30)]
    n_units = 300
    size = rng.integers(1, 5, n_units)
    uidx = np.repeat(np.arange(n_units), size)
    y_u = (np.arange(n_units) % 2).astype(np.int8)
    cell_u = np.array(cells)[np.arange(n_units) % len(cells)]
    y = y_u[uidx]
    es = ce.make_eval_set(
        y,
        np.array([f"u{i}" for i in uidx]),
        np.where(y == 1, "ghana_farm", "ghana_point"),
        cell_u[uidx],
        np.where(y == 1, "cocoa", "oil_palm"),
    )
    return es, y, rng


def test_rename_ops_gives_paired_delta_of_different_thresholds():
    es, y, rng = _toy_set()
    draws = ce.make_draws(es.cells, 200, 0)
    p_a = np.clip(0.6 * y + rng.normal(0.2, 0.2, y.size), 0, 1)
    p_b = np.clip(0.5 * y + rng.normal(0.25, 0.25, y.size), 0, 1)
    kw = {"mean_primary_sources": ("ghana_point",)}
    ev_a = ce.evaluate(es, p_a, draws, {"own_t_star": 0.5, "matched_area": 0.45}, **kw)
    ev_b = ce.evaluate(es, p_b, draws, {"kalischek_065": 0.65, "matched_area": 0.55}, **kw)
    d = ce.paired_delta(
        e4.rename_ops(ev_a, {"own_t_star": "cmp"}), e4.rename_ops(ev_b, {"kalischek_065": "cmp"})
    )
    m = e4.delta_metrics(d, "unit_primary")
    ha = e4.headline_metrics(ev_a.summary, "own_t_star")
    hb = e4.headline_metrics(ev_b.summary, "kalischek_065")
    assert m["detection"]["point"] == pytest.approx(
        ha["detection"]["point"] - hb["detection"]["point"]
    )
    assert m["commission"]["point"] == pytest.approx(
        ha["commission"]["point"] - hb["commission"]["point"]
    )
    lo, hi = m["detection"]["ci95"]
    assert lo <= m["detection"]["point"] <= hi
    # the original evaluations are untouched
    assert set(ev_a.summary["operating_points"]) == {"own_t_star", "matched_area"}


@pytest.mark.parametrize(
    ("det", "com", "expected", "note"),
    [
        ([-0.01, 0.02], [-0.03, 0.01], "comparable", False),
        ([0.01, 0.05], [-0.02, 0.03], "higher on these units", False),
        ([0.01, 0.05], [-0.05, -0.01], "higher on these units", False),
        ([0.01, 0.05], [0.01, 0.04], "lower on these units", False),  # more commission
        ([-0.05, -0.01], [-0.02, 0.02], "lower on these units", False),
        ([-0.01, 0.02], [0.01, 0.03], "lower on these units", False),
        ([-0.01, 0.02], [-0.04, -0.01], "lower on these units", True),  # rule gap flagged
        ([0.0, 0.05], [-0.02, 0.02], "comparable", False),  # lo == 0 includes zero
    ],
)
def test_verdict(det, com, expected, note):
    v = e4.verdict(det, com)
    assert v["verdict"] == expected
    assert ("note" in v) == note


def test_verdict_undefined():
    assert e4.verdict(None, [0.0, 1.0])["verdict"] == "undefined"
    assert e4.verdict([None, 0.1], [0.0, 1.0])["verdict"] == "undefined"
