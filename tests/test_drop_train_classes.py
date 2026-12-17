"""Galamsey sensitivity (2026-11-01): aef_yearwindow_sweep.py --drop-train-classes removes the
training rows of a background class before the CV folds, the weights and the fits, and
leaves every held-out set as it is (rq1_eval --drop-classes drops the class there)."""

from __future__ import annotations

import json

import aef_yearwindow_sweep as sweep
import compass_common as cc
import numpy as np
import pytest
from test_c2_dataset_build import _stamps
from test_sweep_spec_b1 import synthetic_aoi  # noqa: F401 (fixture)


def _rows() -> tuple:
    """3 cocoa rows, then background: 2 galamsey points (units p1, p2; p2 has 2 px), one
    rubber point, one COLD-CI background polygon and a forest row."""
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0])
    units = np.array(["f:1", "f:1", "c:1", "ghana_point:1", "ghana_point:2", "ghana_point:2",
                      "ghana_point:3", "coldci:9", "forest:b1"], dtype=object)  # fmt: skip
    sources = np.array(["ghana_farm", "ghana_farm", "coldci", "ghana_point", "ghana_point",
                        "ghana_point", "ghana_point", "coldci", "forest"], dtype=object)  # fmt: skip
    point_cls = {"ghana_point:1": "Galamsey", "ghana_point:2": "Galamsey",
                 "ghana_point:3": "Rubber"}  # fmt: skip
    return y, units, sources, point_cls


def test_train_class_drop_names_rows_like_rq1_eval():
    y, units, sources, point_cls = _rows()
    keep, info = sweep.train_class_drop(y, units, sources, point_cls, ["Galamsey"])
    np.testing.assert_array_equal(keep, [1, 1, 1, 0, 0, 0, 1, 1, 1])
    assert info["classes"] == ["galamsey"]
    assert info["per_class"] == {"galamsey": {"rows": 3, "units": 2}}
    assert (info["rows_before"], info["rows_after"]) == (9, 6)
    # COLD-CI background is 'background', map-derived rows their source tag
    keep, info = sweep.train_class_drop(y, units, sources, point_cls, ["background", "forest"])
    np.testing.assert_array_equal(keep, [1, 1, 1, 1, 1, 1, 1, 0, 0])
    with pytest.raises(SystemExit, match="match no training row"):
        sweep.train_class_drop(y, units, sources, point_cls, ["oil palm"])
    with pytest.raises(SystemExit, match="every positive"):
        sweep.train_class_drop(y, units, sources, point_cls, ["cocoa"])
    with pytest.raises(SystemExit, match="no background row"):
        sweep.train_class_drop(
            y, units, sources, point_cls, ["galamsey", "rubber", "background", "forest"]
        )


def test_apply_train_drop_filters_rows_and_never_copies_the_stacks():
    y, units, sources, point_cls = _rows()
    rng = np.random.default_rng(0)
    cocoa = rng.normal(size=(3, 2, 4)).astype(np.float32)
    bg = rng.normal(size=(6, 2, 4)).astype(np.float32)
    data = {
        "cocoa_stack": cocoa,
        "background_stack": bg,
        "groups": np.array([f"g{i}" for i in range(9)], dtype=object),
        "units": units,
        "sources": sources,
        "forty_class": np.array([-1] * 8 + [0], dtype=np.int8),
        "background_weights": np.arange(6, dtype=np.float64),
        "ghana_bg_holdout_units": np.array(["ghana_point:7"], dtype=object),
    }
    keep, _ = sweep.train_class_drop(y, units, sources, point_cls, ["galamsey"])
    rows = sweep.apply_train_drop(data, keep)
    assert rows[0] is None
    np.testing.assert_array_equal(rows[1], [3, 4, 5])
    assert data["groups"].tolist() == ["g0", "g1", "g2", "g6", "g7", "g8"]
    assert data["sources"].tolist()[3:] == ["ghana_point", "coldci", "forest"]
    np.testing.assert_array_equal(data["background_weights"], [3, 4, 5])
    np.testing.assert_array_equal(data["forty_class"], [-1, -1, -1, -1, -1, 0])
    assert data["ghana_bg_holdout_units"].tolist() == ["ghana_point:7"]  # held out: untouched
    X = sweep.StackedRows([cocoa, bg], chunk=2, rows=rows)
    assert X.shape == (6, 2, 4)
    want = np.concatenate([cocoa, bg[3:]])
    np.testing.assert_array_equal(X[:, [1], :], want[:, [1], :])
    np.testing.assert_array_equal(sweep.slice_window(X, [2020, 2021], [2020, 2021]),
                                  want.reshape(6, -1))  # fmt: skip
    np.testing.assert_array_equal(
        sweep.pool_window(X, [2020, 2021], [2020, 2021]),
        np.concatenate([want[:, 0], want[:, 1]]),
    )


def test_adjusted_shares_keep_the_no_drop_weights_of_kept_rows():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40, int), np.zeros(200, int)]
    sources = np.r_[rng.choice(["ghana_farm", "coldci"], 40),
                    rng.choice(["ghana_point", "coldci", "forest", "worldcover"], 200)]  # fmt: skip
    sources = sources.astype(object)
    ref = {"cocoa": {"ghana_farm": 0.3, "coldci": 0.7},
           "background": {"ghana_point": 0.1, "coldci": 0.6, "forest": 0.1,
                          "worldcover": 0.2}}  # fmt: skip
    # drop about half the point rows (a class of the points), nothing else
    keep = ~((sources == "ghana_point") & (rng.random(240) < 0.5))
    adj = sweep.adjust_reference_shares(ref, y, sources, keep)
    pts = sources == "ghana_point"
    frac = (keep & pts).sum() / pts.sum()
    assert adj["background"]["ghana_point"] == pytest.approx(0.1 * frac)
    assert adj["background"]["coldci"] == 0.6
    assert adj["cocoa"] == ref["cocoa"]
    w_full = cc.b1_share_weights(y, sources, ref)
    w_drop = cc.b1_share_weights(y[keep], sources[keep], adj)
    for c in (0, 1):
        m = y[keep] == c
        ratio = w_drop[m] / w_full[keep][m]
        np.testing.assert_allclose(ratio, ratio[0])  # one factor per class
        assert w_drop[m].mean() == pytest.approx(1.0)
    # the unadjusted shares would up-weight the remaining points against the rest
    w_naive = cc.b1_share_weights(y[keep], sources[keep], ref)
    m = y[keep] == 0
    ratio = w_naive[m] / w_full[keep][m]
    assert not np.allclose(ratio, ratio[0])


def test_stacked_rows_subset_reads_only_selected_years_identically(tmp_path):
    rng = np.random.default_rng(2)
    a = rng.normal(size=(7, 4, 3)).astype(np.float32)
    path = tmp_path / "b.npy"
    np.save(path, rng.normal(size=(9, 4, 3)).astype(np.float32))
    b = np.load(path, mmap_mode="r")
    rows = [None, np.array([0, 2, 3, 7, 8])]
    want = np.concatenate([a, np.asarray(b)[rows[1]]])
    X = sweep.StackedRows([a, b], chunk=2, rows=rows)
    for idx in ([1], [0, 3], [3, 1, 2], slice(1, 3), 2):
        np.testing.assert_array_equal(X[:, idx, :], want[:, idx, :])


def test_fit_only_drop_touches_training_rows_only(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    _stamps(monkeypatch, "20261101")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models", "lr"]
    with pytest.raises(SystemExit, match="not with --build-only"):
        sweep.main([*argv, "--build-only", "--drop-train-classes", "rubber"])
    sweep.main([*argv, "--build-only"])
    out = tmp_path / "out"
    cache = json.loads((out / "yrwindow_20261101_000000" / "run_config.json").read_text())[
        "dataset_cache"
    ]
    data = sweep.load_dataset_cache(cache, stacks=False)
    # a reference composition over the cache's own sources, equal shares per class
    ref = {"shares": {"cocoa": {}, "background": {}}}
    y = np.concatenate([np.ones(len(data["cocoa_stack"])), np.zeros(len(data["background_stack"]))])
    for c, name in ((1, "cocoa"), (0, "background")):
        srcs = sorted(set(data["sources"][y == c].tolist()))
        ref["shares"][name] = {k: 1 / len(srcs) for k in srcs}
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref))
    fit = ["--fit-only", "--cache", cache, "--models", "lr", "--windows", "2020-2020"]
    with pytest.raises(SystemExit, match="needs --weighting b1-shares"):
        sweep.main([*fit, "--drop-train-classes", "rubber"])
    fit += ["--weighting", "b1-shares", "--weighting-reference", str(ref_path)]
    with pytest.raises(SystemExit, match="match no training row"):
        sweep.main([*fit, "--drop-train-classes", "galamsey"])  # the fixture has rubber only
    runs = {}
    for drop in (None, "Rubber"):
        before = set(out.glob("yrwindow_*"))
        sweep.main(fit if drop is None else [*fit, "--drop-train-classes", drop])
        (runs[drop],) = set(out.glob("yrwindow_*")) - before
    assert runs["Rubber"].name.endswith("_drop-rubber")
    cfg = {d: json.loads((r / "run_config.json").read_text()) for d, r in runs.items()}
    assert cfg[None]["drop_train_classes"] is None
    assert "train_class_drop" not in cfg[None]
    assert cfg["Rubber"]["drop_train_classes"] == ["rubber"]
    # the cache, and so its key, is the same for both fits
    assert cfg[None]["dataset_cache"] == cfg["Rubber"]["dataset_cache"]
    n_pts = int((data["sources"] == "ghana_point").sum())
    assert n_pts > 0
    d = cfg["Rubber"]["train_class_drop"]
    assert d["classes"] == ["rubber"]
    assert d["per_class"]["rubber"]["rows"] == n_pts
    assert d["rows_before"] - d["rows_after"] == n_pts
    # the dropped source is renormalised away; the file's shares are kept as given
    adj = d["reference_shares_adjusted"]
    assert adj["background"]["ghana_point"] == 0.0  # every fixture point is rubber
    assert {k: v for k, v in adj["background"].items() if k != "ghana_point"} == {
        k: v for k, v in ref["shares"]["background"].items() if k != "ghana_point"
    }
    assert cfg["Rubber"]["weighting_reference_shares"] == ref["shares"]
    meta = json.loads((runs["Rubber"] / "model_2020-2020.meta.json").read_text())
    assert meta["drop_train_classes"] == ["rubber"]
    assert "drop_train_classes" not in json.loads(
        (runs[None] / "model_2020-2020.meta.json").read_text()
    )
    m = {d: json.loads((r / "metrics.json").read_text()) for d, r in runs.items()}
    # held-out sets unchanged
    assert m[None]["holdout_coverage"] == m["Rubber"]["holdout_coverage"]
    w = {d: m[d]["windows"]["2020-2020"] for d in m}
    for k in ("ghana_same_window", "coldci_same_window"):
        assert (w[None][k]["n_pos"], w[None][k]["n_neg"]) == (
            w["Rubber"][k]["n_pos"],
            w["Rubber"][k]["n_neg"],
        )
