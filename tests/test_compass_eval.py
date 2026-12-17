"""scripts/compass_eval.py on synthetic data: unit aggregation, weighted bootstrap metrics
against sklearn (with ties), paired deltas, matched area and the result writer."""

import json

import compass_eval as ce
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


def _sk(score, pred, y, w=None) -> dict[str, float]:
    """sklearn reference for every metric of weighted_metrics."""
    neg = y == 0
    wn = np.ones(len(y)) if w is None else w
    fp = np.sum(wn[neg & pred])
    tn = np.sum(wn[neg & ~pred])
    return {
        "auroc": roc_auc_score(y, score, sample_weight=w),
        "auprc": average_precision_score(y, score, sample_weight=w),
        "precision": precision_score(y, pred, sample_weight=w, zero_division=0),
        "recall": recall_score(y, pred, sample_weight=w, zero_division=0),
        "f1": f1_score(y, pred, sample_weight=w, zero_division=0),
        "fpr": fp / (fp + tn),
        "specificity": tn / (fp + tn),
    }


def _pixels(seed=0, n_units=120, n_cells=15, ties=True) -> dict[str, np.ndarray]:
    """Synthetic polygons: 1-9 pixels each, one class per unit, cells per unit."""
    rng = np.random.default_rng(seed)
    classes = np.array(["cocoa", "oil_palm", "rubber", "forest"])
    ucls = rng.choice(classes, n_units, p=[0.4, 0.2, 0.2, 0.2])
    ucell = rng.integers(0, n_cells, n_units)
    usrc = rng.choice(["ghana", "coldci"], n_units)
    size = rng.integers(1, 10, n_units)
    uidx = np.repeat(np.arange(n_units), size)
    y = (ucls[uidx] == "cocoa").astype(int)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.25), 0, 1)
    if ties:
        p = np.round(p, 1)
    return {
        "y": y,
        "unit": np.array([f"u{i}" for i in uidx]),
        "source": usrc[uidx],
        "cell": np.array([f"86{c:03d}ffff" for c in ucell[uidx]]),
        "cls": ucls[uidx],
        "proba": p,
    }


# ---------------------------------------------------------------- I2: aggregation
def test_majority_vote_tie_goes_to_not_cocoa_and_mean_prob():
    es = ce.make_eval_set(
        y=[1, 1, 1, 1, 1, 0, 0, 0],
        unit=["a", "a", "b", "b", "b", "c", "c", "c"],
        source=["s"] * 8,
        cell=["x"] * 8,
    )
    t = ce.aggregate_units(es, np.array([0.9, 0.1, 0.6, 0.7, 0.2, 0.8, 0.8, 0.1]), THR)
    got = dict(
        zip(
            t["unit_id"],
            zip(t["vote"], t["n_above"], t["n_pixels"], t["mean_prob"], strict=True),
            strict=True,
        )
    )
    assert got["a"][:3] == (False, 1, 2)  # 1 of 2 above: tie -> not cocoa
    assert got["b"][:3] == (True, 2, 3)
    assert got["c"][:3] == (True, 2, 3)
    assert got["a"][3] == pytest.approx(0.5)
    assert got["b"][3] == pytest.approx(0.5)


def test_units_are_keyed_by_source_and_id():
    es = ce.make_eval_set(y=[1, 0], unit=["7", "7"], source=["ghana", "coldci"], cell=["x", "x"])
    assert es.n_units == 2
    assert sorted(es.unit_source) == ["coldci", "ghana"]


def test_mixed_label_or_class_in_one_unit_raises():
    with pytest.raises(ValueError, match="label"):
        ce.make_eval_set(y=[1, 0], unit=["a", "a"], source=["s", "s"], cell=["x", "x"])
    with pytest.raises(ValueError, match="class"):
        ce.make_eval_set(
            y=[0, 0], unit=["a", "a"], source=["s", "s"], cell=["x", "x"], cls=["rub", "palm"]
        )
    with pytest.raises(ValueError, match="both labels"):
        ce.make_eval_set(
            y=[0, 1], unit=["a", "b"], source=["s", "s"], cell=["x", "x"], cls=["k", "k"]
        )


def test_unit_cell_is_majority_cell_ties_smallest_id():
    es = ce.make_eval_set(
        y=[1] * 5,
        unit=["a", "a", "a", "b", "b"],
        source=["s"] * 5,
        cell=["z", "y", "z", "q", "p"],
    )
    t = ce.aggregate_units(es, np.full(5, 0.9), THR)
    cell = dict(zip(t["unit_id"], t["cell"], strict=True))
    assert cell == {"a": "z", "b": "p"}
    assert es.n_units_spanning_cells == 2
    assert list(es.cells) == ["p", "z"]  # only cells that hold a unit


# ---------------------------------------------------------------- I4: composition
def test_composition_counts_units_and_pixels_per_class_and_source():
    d = _pixels(1)
    es = ce.make_eval_set(d["y"], d["unit"], d["source"], d["cell"], d["cls"])
    comp = ce.composition(es)
    for k in np.unique(d["cls"]):
        m = d["cls"] == k
        assert comp["by_class"][k]["n_pixels"] == m.sum()
        assert comp["by_class"][k]["n_units"] == np.unique(d["unit"][m]).size
    assert comp["n_pixels"] == len(d["y"])
    assert sum(v["n_units"] for v in comp["by_label"].values()) == comp["n_units"]
    tot = sum(c["n_pixels"] for s in comp["by_source"].values() for c in s.values())
    assert tot == len(d["y"])


# ---------------------------------------------------------------- I3: kernel vs sklearn
@pytest.mark.parametrize("ties", [True, False])
def test_weighted_metrics_unit_weights_match_sklearn(ties):
    d = _pixels(2, ties=ties)
    cell = np.unique(d["cell"], return_inverse=True)[1]
    pred = d["proba"] >= THR
    got = ce.weighted_metrics(d["proba"], pred, d["y"], cell, np.ones((1, cell.max() + 1)))
    for k, v in _sk(d["proba"], pred, d["y"]).items():
        assert got[k][0] == pytest.approx(v, abs=1e-12), k


@pytest.mark.parametrize("ties", [True, False])
def test_weighted_metrics_integer_cell_weights_match_sklearn(ties):
    d = _pixels(3, ties=ties)
    cell = np.unique(d["cell"], return_inverse=True)[1]
    draws = ce.make_draws(np.unique(d["cell"]), n_draws=10, seed=5)
    pred = d["proba"] >= THR
    got = ce.weighted_metrics(d["proba"], pred, d["y"], cell, draws.weights, cls=d["cls"])
    for b in range(draws.n_draws):
        w = draws.weights[b][cell].astype(float)
        if w[d["y"] == 1].sum() == 0 or w[d["y"] == 0].sum() == 0:
            continue
        for k, v in _sk(d["proba"], pred, d["y"], w).items():
            assert got[k][b] == pytest.approx(v, abs=1e-12), (b, k)
        for k in np.unique(d["cls"]):
            m = d["cls"] == k
            exp = np.sum(w[m & pred]) / np.sum(w[m]) if np.sum(w[m]) else np.nan
            assert got["per_class"][k][b] == pytest.approx(exp, abs=1e-12, nan_ok=True)


def test_rank_metrics_nan_without_both_labels():
    got = ce.weighted_metrics(
        np.array([0.2, 0.8]), None, np.array([1, 1]), np.array([0, 1]), np.ones((1, 2))
    )
    assert np.isnan(got["auroc"][0])
    assert np.isnan(got["auprc"][0])


def test_draws_are_seeded_and_each_draws_n_cells():
    cells = [f"c{i}" for i in range(30)]
    a, b = ce.make_draws(cells, 50, seed=0), ce.make_draws(cells[::-1], 50, seed=0)
    assert np.array_equal(a.weights, b.weights)
    assert a.fingerprint == b.fingerprint
    assert (a.weights.sum(axis=1) == 30).all()
    assert not np.array_equal(a.weights, ce.make_draws(cells, 50, seed=1).weights)
    # mean draw count per cell is 1
    big = ce.make_draws(cells, 4000, seed=0)
    assert big.weights.mean(axis=0) == pytest.approx(np.ones(30), abs=0.1)


# ---------------------------------------------------------------- I3: evaluate
@pytest.fixture(scope="module")
def evset():
    d = _pixels(4, n_units=300, n_cells=40)
    es = ce.make_eval_set(d["y"], d["unit"], d["source"], d["cell"], d["cls"])
    draws = ce.make_draws(es.cells, n_draws=200, seed=0)
    return d, es, draws


def test_evaluate_points_match_sklearn_at_pixel_and_unit_level(evset):
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"own_t_star": THR, "matched_area": 0.6})
    s = ev.summary
    assert "composition" in s
    assert s["bootstrap"]["n_draws"] == 200
    px = s["threshold_free"]["pixel"]["point"]
    assert px["auroc"] == pytest.approx(roc_auc_score(d["y"], d["proba"]))
    assert px["auprc"] == pytest.approx(average_precision_score(d["y"], d["proba"]))
    for op, t in (("own_t_star", THR), ("matched_area", 0.6)):
        tab = ce.aggregate_units(es, d["proba"], t)
        blk = s["operating_points"][op]
        assert blk["threshold"] == t
        exp_v = _sk(tab["mean_prob"], tab["vote"], tab["y"])
        exp_m = _sk(tab["mean_prob"], tab["mean_prob"] >= t, tab["y"])
        exp_p = _sk(d["proba"], d["proba"] >= t, d["y"])
        for k in ce.THRESHOLD_METRICS:
            assert blk["unit_vote"]["point"][k] == pytest.approx(exp_v[k]), (op, k)
            assert blk["unit_mean"]["point"][k] == pytest.approx(exp_m[k]), (op, k)
            assert blk["pixel"]["point"][k] == pytest.approx(exp_p[k]), (op, k)
        for k in np.unique(tab["cls"]):
            m = tab["cls"] == k
            pc = blk["unit_vote"]["per_class_called_cocoa"][k]
            assert pc["point"] == pytest.approx(tab["vote"][m].mean())
            assert pc["ci95"][0] <= pc["point"] <= pc["ci95"][1]
    um = s["threshold_free"]["unit_mean"]["point"]
    tab = ce.aggregate_units(es, d["proba"], THR)
    assert um["auroc"] == pytest.approx(roc_auc_score(tab["y"], tab["mean_prob"]))


def test_evaluate_replicates_match_sklearn_with_cluster_weights(evset):
    """Replicate b of the unit row equals sklearn with each unit weighted by its
    cell's draw count, and pixels inherit their unit's cell."""
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"t": THR})
    tab = ce.aggregate_units(es, d["proba"], THR)
    ucell = np.searchsorted(draws.cells, tab["cell"])
    pcell = ucell[es.pixel_unit]
    for b in (0, 7, 199):
        wu = draws.weights[b][ucell].astype(float)
        exp = _sk(tab["mean_prob"], tab["vote"], tab["y"], wu)
        for k in ce.THRESHOLD_METRICS:
            assert ev.reps["operating_points"]["t"]["unit_vote"][k][b] == pytest.approx(exp[k])
        for k in ce.RANK_METRICS:
            assert ev.reps["threshold_free"]["unit_mean"][k][b] == pytest.approx(exp[k])
        wp = draws.weights[b][pcell].astype(float)
        exp = _sk(d["proba"], d["proba"] >= THR, d["y"], wp)
        for k in ce.RANK_METRICS:
            assert ev.reps["threshold_free"]["pixel"][k][b] == pytest.approx(exp[k])


def test_intervals_are_percentiles_and_cover_point(evset):
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"t": THR})
    blk = ev.summary["operating_points"]["t"]["unit_vote"]
    r = ev.reps["operating_points"]["t"]["unit_vote"]["recall"]
    assert blk["ci95"]["recall"] == pytest.approx(list(np.percentile(r, [2.5, 97.5])))
    for lvl in ("pixel", "unit_mean"):
        b = ev.summary["threshold_free"][lvl]
        for k in ce.RANK_METRICS:
            assert b["ci95"][k][0] <= b["point"][k] <= b["ci95"][k][1]


def test_paired_delta(evset):
    d, es, draws = evset
    rng = np.random.default_rng(9)
    p2 = np.clip(d["proba"] + rng.normal(0, 0.1, d["proba"].size), 0, 1)
    a = ce.evaluate(es, d["proba"], draws, {"t": THR})
    b = ce.evaluate(es, p2, draws, {"t": THR})
    self_delta = ce.paired_delta(a, a)
    assert self_delta["same_composition"]
    z = self_delta["delta"]["threshold_free"]["pixel"]["auroc"]
    assert z["point"] == 0
    assert z["ci95"] == [0, 0]
    dl = ce.paired_delta(a, b)["delta"]
    got = dl["operating_points"]["t"]["unit_vote"]["f1"]
    ra = a.reps["operating_points"]["t"]["unit_vote"]["f1"]
    rb = b.reps["operating_points"]["t"]["unit_vote"]["f1"]
    assert got["ci95"] == pytest.approx(list(np.percentile(ra - rb, [2.5, 97.5])))
    pa = a.summary["operating_points"]["t"]["unit_vote"]["point"]["f1"]
    pb = b.summary["operating_points"]["t"]["unit_vote"]["point"]["f1"]
    assert got["point"] == pytest.approx(pa - pb)
    assert "oil_palm" in dl["operating_points"]["t"]["unit_vote"]["per_class"]
    other = ce.evaluate(es, p2, ce.make_draws(es.cells, 200, seed=1), {"t": THR})
    with pytest.raises(ValueError, match="paired"):
        ce.paired_delta(a, other)


def test_draws_over_a_superset_of_cells_and_missing_cell(evset):
    d, es, _ = evset
    sup = ce.make_draws([*es.cells, "zzz_extra"], 20, seed=0)
    ev = ce.evaluate(es, d["proba"], sup, {"t": THR})
    assert ev.summary["bootstrap"]["n_cells"] == es.cells.size + 1
    with pytest.raises(ValueError, match="not in the draws"):
        ce.evaluate(es, d["proba"], ce.make_draws(es.cells[1:], 20), {"t": THR})


def test_evaluate_rejects_bad_proba(evset):
    d, es, draws = evset
    with pytest.raises(ValueError, match="shape"):
        ce.evaluate(es, d["proba"][:-1], draws, {"t": THR})
    p = d["proba"].copy()
    p[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ce.evaluate(es, p, draws, {"t": THR})


# ---------------------------------------------------------------- I5: matched area
def test_mapped_share_and_threshold_for_share_continuous():
    s = np.random.default_rng(0).random(10_000)
    assert ce.mapped_share(s, 0.0) == 1.0
    assert ce.mapped_share(s, 2.0) == 0.0
    t, share = ce.threshold_for_share(s, 0.3)
    assert share == pytest.approx(0.3, abs=1e-4)
    assert ce.mapped_share(s, t) == share
    np.testing.assert_allclose(ce.mapped_share(s, np.array([0.0, t])), [1.0, share])


def test_threshold_for_share_quantised_and_extremes():
    s = np.array([0.1] * 4 + [0.5] * 4 + [0.9] * 2)  # shares: 1.0, 0.6, 0.2, 0.0 (inf)
    assert ce.threshold_for_share(s, 0.6) == (0.5, 0.6)
    assert ce.threshold_for_share(s, 0.4) == (0.9, 0.2)  # tie 0.6 vs 0.2: higher threshold
    assert ce.threshold_for_share(s, 0.45) == (0.5, 0.6)
    assert ce.threshold_for_share(s, 0.0) == (np.inf, 0.0)
    assert ce.threshold_for_share(s, 1.0) == (0.1, 1.0)
    with pytest.raises(ValueError, match="target_share"):
        ce.threshold_for_share(s, 1.5)


def test_systematic_sample_and_stride():
    assert ce.sample_stride(100, 1_000_000) == 1
    assert ce.sample_stride(10_000 * 10_000, 1_000_000) == 10
    a = np.arange(100, dtype=np.uint8).reshape(10, 10)
    a[5, 5] = 255
    v = ce.systematic_sample(a, 5, nodata=255, scale=100.0)  # grid rows/cols 2, 7
    np.testing.assert_allclose(v, np.array([22, 27, 72, 77]) / 100)
    v = ce.systematic_sample(a, 5, offset=0, nodata=255, scale=100.0)
    np.testing.assert_allclose(v, np.array([0, 5, 50]) / 100)  # 55 is nodata
    f = np.array([[0.2, np.nan], [0.4, 0.6]])
    np.testing.assert_allclose(ce.systematic_sample(f, 1), [0.2, 0.4, 0.6])


def test_read_u8_sample_matches_in_memory_sample(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rng = np.random.default_rng(0)
    arrays, paths = [], []
    for i, shape in enumerate([(97, 130), (61, 45)]):
        a = rng.integers(0, 101, shape).astype(np.uint8)
        a[rng.random(shape) < 0.1] = 255
        p = tmp_path / f"prob_{i}.tif"
        with rasterio.open(
            p, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
            dtype="uint8", nodata=255, crs="EPSG:4326",
            transform=from_origin(-3, 7, 9e-5, 9e-5),
        ) as dst:  # fmt: skip
            dst.write(a, 1)
        arrays.append(a)
        paths.append(p)
    n = sum(a.size for a in arrays)
    sample, info = ce.read_u8_sample(paths, n_target=n // 16, block_rows=9)
    s = info["stride"]
    assert s == 4
    exp = np.concatenate([ce.systematic_sample(a, s, nodata=255, scale=100.0) for a in arrays])
    np.testing.assert_array_equal(sample, exp)
    assert info["n_valid"] == exp.size
    assert info["n_grid"] == sum(a[s // 2 :: s, s // 2 :: s].size for a in arrays)


# ---------------------------------------------------------------- result writer
def test_write_result(tmp_path, evset):
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"t": THR})
    payload = {"z_block": ev.summary, "a_nan": float("nan"), "arr": np.arange(3)}
    out = tmp_path / "res" / "metrics.json"
    doc = ce.write_result(out, payload, 1, {"aef": "/x/y"}, {"global": 0}, started=0.0)
    text = out.read_text()
    assert text.endswith("}\n")
    loaded = json.loads(text)
    assert text == json.dumps(loaded, indent=2, sort_keys=True) + "\n"
    for k in ("git_hash", "git_dirty", "spec_version", "data_paths", "seeds", "host"):
        assert k in loaded
    assert loaded["started"].startswith("1970-01-01")
    assert loaded["elapsed_s"] > 0
    assert loaded["a_nan"] is None
    assert loaded["arr"] == [0, 1, 2]
    assert loaded["composition"] == {"/z_block": loaded["z_block"]["composition"]}
    assert doc["spec_version"] == 1


def test_write_result_refuses_numbers_without_composition(tmp_path):
    with pytest.raises(ValueError, match="composition"):
        ce.write_result(tmp_path / "r.json", {"x": {"point": {"f1": 0.5}}}, 1, [], 0)
    with pytest.raises(ValueError, match="reserved"):
        ce.write_result(tmp_path / "r.json", {"seeds": 1}, 1, [], 0)


def test_write_result_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "_REPO_ROOT", tmp_path)  # not a repository
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    doc = ce.write_result(tmp_path / "r.json", {"ok": 1}, 1, [], 0)
    assert doc["git_hash"] is None
    assert doc["git_dirty"] is None


# ---------------------------------------------------------------- review F3, F4, F8, F9, F12
def test_composition_n_pixels_per_unit():
    d = _pixels(1)
    es = ce.make_eval_set(d["y"], d["unit"], d["source"], d["cell"], d["cls"])
    comp = ce.composition(es)
    for s in np.unique(d["source"]):
        n = es.unit_n_pixels[es.unit_source == s]
        st = comp["n_pixels_per_unit"][s]
        assert (st["min"], st["median"], st["max"]) == (n.min(), np.median(n), n.max())


def test_unit_primary_row_uses_mean_for_point_sources(evset):
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"t": THR}, mean_primary_sources={"coldci"})
    assert ev.summary["primary_level"] == "unit_primary"
    assert "coldci" in ev.summary["primary_rule"]
    t = ce.aggregate_units(es, d["proba"], THR)
    pred = np.where(t["source"] == "coldci", t["mean_prob"] >= THR, t["vote"])
    y = t["y"] == 1
    got = ev.summary["operating_points"]["t"]["unit_primary"]["point"]
    assert got["recall"] == pytest.approx(pred[y].mean())
    assert got["fpr"] == pytest.approx(pred[~y].mean())
    # unit_vote and unit_mean stay as they were
    plain = ce.evaluate(es, d["proba"], draws, {"t": THR})
    assert plain.summary["primary_level"] == "unit_vote"
    assert "unit_primary" not in plain.summary["operating_points"]["t"]
    for lvl in ("unit_vote", "unit_mean"):
        assert (
            ev.summary["operating_points"]["t"][lvl] == plain.summary["operating_points"]["t"][lvl]
        )
    none = ce.evaluate(es, d["proba"], draws, {"t": THR}, mean_primary_sources={"absent"})
    assert none.summary["primary_level"] == "unit_vote"


def test_wilson_interval_known_values():
    lo, hi = ce.wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.236593, 0.763407), abs=1e-6)
    lo, hi = ce.wilson_interval(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.277533, abs=1e-6)
    assert ce.wilson_interval(10, 10)[1] == 1.0
    assert ce.wilson_interval(0, 0) == (None, None)
    with pytest.raises(ValueError, match="outside"):
        ce.wilson_interval(11, 10)


def test_evaluate_wilson_block(evset):
    d, es, draws = evset
    ev = ce.evaluate(es, d["proba"], draws, {"t": THR}, wilson=True)
    op = ev.summary["operating_points"]["t"]
    assert "wilson95" not in op["pixel"]
    w = op["unit_vote"]["wilson95"]
    t = ce.aggregate_units(es, d["proba"], THR)
    k, n = int((t["vote"] & (t["y"] == 1)).sum()), int((t["y"] == 1).sum())
    assert w["counts"]["recall"] == {"k": k, "n": n}
    assert w["ci95"]["recall"] == pytest.approx(list(ce.wilson_interval(k, n)))
    kc = int((t["vote"] & (t["cls"] == "rubber")).sum())
    assert w["per_class_called_cocoa"]["rubber"]["k"] == kc
    assert "wilson95" in op["unit_mean"]
    assert (
        "wilson95"
        not in ce.evaluate(es, d["proba"], draws, {"t": THR}).summary["operating_points"]["t"][
            "unit_vote"
        ]
    )


def test_paired_delta_missing_operating_point_raises_or_is_listed(evset):
    d, es, draws = evset
    a = ce.evaluate(es, d["proba"], draws, {"t": THR, "matched_area": 0.6})
    b = ce.evaluate(es, d["proba"], draws, {"t": THR})
    with pytest.raises(ValueError, match="one side only"):
        ce.paired_delta(a, b)
    out = ce.paired_delta(a, b, on_missing="drop")
    assert out["dropped_operating_points"] == {"only_in_a": ["matched_area"], "only_in_b": []}
    assert set(out["delta"]["operating_points"]) == {"t"}
    assert "dropped_operating_points" not in ce.paired_delta(a, a)
    with pytest.raises(ValueError, match="on_missing"):
        ce.paired_delta(a, b, on_missing="ignore")
    # a level present on one side only is listed, not dropped silently
    c = ce.evaluate(es, d["proba"], draws, {"t": THR}, mean_primary_sources={"coldci"})
    out = ce.paired_delta(c, b)
    assert "/operating_points/t/unit_primary" in out["dropped_keys"]


def test_slim_evaluation_keeps_head_delta_metrics(evset):
    d, es, draws = evset
    rng = np.random.default_rng(3)
    p2 = np.clip(d["proba"] + rng.normal(0, 0.1, d["proba"].size), 0, 1)
    a = ce.evaluate(es, d["proba"], draws, {"t": THR})
    b = ce.evaluate(es, p2, draws, {"t": THR})
    full = ce.paired_delta(a, b)["delta"]
    sa, sb = ce.slim_evaluation(a), ce.slim_evaluation(b)
    assert sa.reps["threshold_free"]["pixel"]["auroc"].dtype == np.float32
    assert "per_class" not in sa.reps["operating_points"]["t"]["unit_vote"]
    slim = ce.paired_delta(sa, sb)
    assert "dropped_keys" not in slim
    for path in (
        ("threshold_free", "pixel", "auroc"),
        ("operating_points", "t", "unit_vote", "f1"),
    ):
        x, y = full, slim["delta"]
        for k in path:
            x, y = x[k], y[k]
        assert y["point"] == pytest.approx(x["point"], abs=1e-12)
        assert y["ci95"] == pytest.approx(x["ci95"], abs=1e-5)


def test_quantise_threshold_and_grid_search():
    assert ce.quantise_threshold(0.4137) == 0.42
    assert ce.quantise_threshold(0.49) == 0.49  # already on the grid (float noise tolerated)
    assert ce.quantise_threshold(0.29 * 1.0) == 0.29
    assert ce.quantise_threshold(np.inf) == np.inf
    s = np.random.default_rng(0).random(5_000)
    t, share = ce.threshold_for_share(s, 0.3071, step=0.01)
    assert round(t * 100) == pytest.approx(t * 100, abs=1e-9)
    assert share == ce.mapped_share(s, t)
    grid = np.round(np.arange(101) * 0.01, 10)
    best = np.min(np.abs(ce.mapped_share(s, grid) - 0.3071))
    assert abs(share - 0.3071) == pytest.approx(best)
    # a floor-written uint8 map calls the same pixels at a grid threshold
    u8 = np.floor(s * 100).astype(np.uint8)
    assert np.mean(u8 / 100.0 >= t - 1e-12) == pytest.approx(share)
