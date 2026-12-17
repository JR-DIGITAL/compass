"""scripts/training_window.py: the training rows and b1-shares weights of the main fits
(sweep --fit-only --weighting b1-shares --drop-train-classes) for the downstream scripts
x2_transfer.py, l_ablation.py and e0_multiclass.py, on synthetic caches."""

import json
import sys
from pathlib import Path
from typing import Any

import aef_yearwindow_sweep as sweep
import compass_common as cc
import e0_multiclass as e0
import numpy as np
import p_aef_tessera
import pytest
import training_window as tw
import x2_transfer as xt
from test_c2_dataset_build import _stamps
from test_l_ablation import TRAIN, YEARS, _rows
from test_sweep_spec_b1 import synthetic_aoi  # noqa: F401 (fixture)

REF = {
    "cocoa": {"coldci": 0.5, "ghana_farm": 0.3, "cssvd": 0.2},
    "background": {"coldci": 0.4, "ghana_point": 0.1, "forest": 0.25, "worldcover": 0.25},
}


def write_cache(path: Path) -> dict:
    """test_l_ablation's rows with unit_attrs_json: a third of the Ghana points Galamsey,
    the rest Rubber; stacks uncompressed (memory-mapped)."""
    units, sources, groups, y = _rows()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(y), len(YEARS), 3)).astype(np.float32)
    X[y == 1] += 0.8
    pts = sorted(set(units[sources == "ghana_point"].tolist()))
    recs = [{"unit_id": u, "CLASS": "Galamsey" if i % 3 == 0 else "Rubber"}
            for i, u in enumerate(pts)]  # fmt: skip
    n_c = int(y.sum())
    np.savez(path, cocoa_stack=X[:n_c], background_stack=X[n_c:], units=units,
             sources=sources, groups=groups,
             unit_attrs_json=np.array(json.dumps(recs)))  # fmt: skip
    gal = np.isin(units, [r["unit_id"] for r in recs if r["CLASS"] == "Galamsey"])
    return {"X": X, "units": units, "sources": sources, "groups": groups, "y": y, "gal": gal}


def run_cfg(drop: list[str] | None = None, weighting: str = "b1-shares") -> dict:
    return {
        "class_weight": "balanced",
        "weighting": weighting,
        "weighting_reference_shares": REF if weighting == "b1-shares" else None,
        "drop_train_classes": drop,
    }


def test_rows_drop_and_weights(tmp_path: Path) -> None:
    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    setup = tw.setup_from_run(run_cfg(["galamsey"]))
    rows = tw.load_training_rows(cache, YEARS, TRAIN, setup, chunk=37)
    keep = ~d["gal"]
    assert not np.isin(rows.units, d["units"][d["gal"]]).any()
    np.testing.assert_array_equal(rows.units, d["units"][keep])
    np.testing.assert_array_equal(rows.y, d["y"][keep])
    want_X = d["X"][keep][:, [YEARS.index(t) for t in TRAIN]].reshape(keep.sum(), -1)
    np.testing.assert_array_equal(rows.X, want_X)
    assert rows.X.dtype == np.float32
    # the sweep's drop and shares
    with np.load(cache, allow_pickle=True) as z:
        point_cls = sweep.point_classes({"unit_attrs_json": z["unit_attrs_json"]})
    k2, info = sweep.train_class_drop(d["y"], d["units"], d["sources"], point_cls, ["galamsey"])
    np.testing.assert_array_equal(k2, keep)
    adj = sweep.adjust_reference_shares(REF, d["y"], d["sources"], keep)
    assert rows.reference_shares == adj
    assert rows.train_class_drop["per_class"] == info["per_class"]
    assert rows.train_class_drop["reference_shares_adjusted"] == adj
    # full set: the sweep's weights
    w = rows.weights()
    np.testing.assert_allclose(w, cc.b1_share_weights(d["y"][keep], d["sources"][keep], adj))
    for c in (0, 1):
        assert w[rows.y == c].mean() == pytest.approx(1.0)
    # a CIV-only subset: the same source weights renormalised over the sources present
    civ = np.isin(rows.sources, ["coldci", "cssvd"])
    ws = rows.weights(civ)
    assert len(ws) == civ.sum()
    ys, ss = rows.y[civ], rows.sources[civ]
    for c, cname in ((1, "cocoa"), (0, "background")):
        m = ys == c
        assert ws[m].mean() == pytest.approx(1.0)
        present = {s: adj[cname][s] for s in set(ss[m].tolist())}
        tot = sum(present.values())
        for s, v in present.items():
            assert ws[m & (ss == s)].sum() / ws[m].sum() == pytest.approx(v / tot)
        # within a source of the subset, the ratio to the full-set weights is one factor
        for s in present:
            r = ws[m & (ss == s)] / w[civ][m & (ss == s)]
            np.testing.assert_allclose(r, r[0])
    rec = rows.record()
    assert rec["drop_train_classes"] == ["galamsey"]
    assert rec["reference_shares_adjusted"] == adj
    assert rec["threshold"] == "OOF F1-max, weighted F1"


def test_unweighted_and_max_rows(tmp_path: Path) -> None:
    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    rows = tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(None, "none")))
    assert rows.weights() is None
    assert rows.weights(rows.y == 1) is None
    assert rows.train_class_drop is None
    assert len(rows.y) == len(d["y"])
    # parity with x2_transfer.load_training (all years in RAM) without a drop
    ref = xt.load_training(cache, YEARS, TRAIN, None, 0)
    for a, b in zip((rows.X, rows.units, rows.sources, rows.groups, rows.y), ref, strict=True):
        np.testing.assert_array_equal(a, b)
    setup = tw.setup_from_run(run_cfg(["galamsey"]))
    sub = tw.load_training_rows(cache, YEARS, TRAIN, setup, max_rows=100, seed=3)
    assert len(sub.y) == 100
    assert not np.isin(sub.units, d["units"][d["gal"]]).any()
    assert sub.record()["max_rows"] == 100


def test_setup_checks() -> None:
    s = tw.setup_from_run(run_cfg(["galamsey"]), "Galamsey")
    assert s.drop_train_classes == ["galamsey"]
    assert s.weighting == "b1-shares"
    with pytest.raises(SystemExit, match="differs from the run"):
        tw.setup_from_run(run_cfg(["galamsey"]), "rubber")
    with pytest.raises(SystemExit, match="differs from the run"):
        tw.setup_from_run(run_cfg(None), "galamsey")
    with pytest.raises(SystemExit, match="balanced only"):
        tw.setup_from_run({**run_cfg(), "class_weight": "stratified"})
    with pytest.raises(SystemExit, match="without weighting_reference_shares"):
        tw.setup_from_run({**run_cfg(), "weighting_reference_shares": None})
    old = tw.setup_from_run({"class_weight": "balanced"})  # a run before C2.6
    assert (old.weighting, old.reference_shares, old.drop_train_classes) == ("none", None, None)
    assert tw.eval_drop(None, s) == ["galamsey"]
    assert tw.eval_drop("none", s) == []
    assert tw.eval_drop("Oil Palm", s) == ["oil_palm"]
    assert tw.eval_drop(None, old) == []


def test_check_heads_and_results(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "model_2019-2021_xgb.meta.json").write_text(json.dumps(
        {"model": "xgb", "mode": "concat", "years": TRAIN, "config_key": "2019-2021_xgb"}
    ))  # fmt: skip
    (run / "model_2019-2021.meta.json").write_text(json.dumps(
        {"model": "lr", "mode": "concat", "years": [2019], "config_key": "2019-2021"}
    ))  # fmt: skip
    summ = {"reference_shares": {"xgb": {"share": 0.3}}}
    assert set(tw.check_heads(run, ["xgb"], TRAIN, summ)) == {"xgb"}
    with pytest.raises(SystemExit, match=r"heads \['lr'\]"):
        tw.check_heads(run, ["xgb", "lr"], TRAIN, None)
    with pytest.raises(SystemExit, match="no reference_shares"):
        tw.check_heads(run, ["xgb"], TRAIN, {"reference_shares": {}})
    tw.check_results_drop({"data_paths": {"drop_classes": ["galamsey"]}}, ["galamsey"], "r")
    with pytest.raises(SystemExit, match="dropped held-out classes"):
        tw.check_results_drop({"data_paths": {"drop_classes": None}}, ["galamsey"], "r")


def test_provenance_pairs_like_rq1_eval(tmp_path: Path) -> None:
    cache = tmp_path / "c.npz"
    write_cache(cache)
    rows = {
        k: tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(drop)))
        for k, drop in (("drop", ["galamsey"]), ("all", None))
    }
    a = tw.provenance(rows["drop"], ["galamsey"], None)
    assert a["train_class_drop"]["classes"] == ["galamsey"]
    assert a["data_paths"]["drop_classes"] == ["galamsey"]
    assert a["train_eval_drop_mismatch"] is False
    p_aef_tessera.check_same_drop(a, dict(a), "x")
    b = tw.provenance(rows["all"], [], None)
    assert b["data_paths"]["drop_classes"] is None
    assert b["train_class_drop"] is None
    with pytest.raises(SystemExit, match="differ"):
        p_aef_tessera.check_same_drop(a, b, "x")
    assert tw.provenance(rows["drop"], [], None)["train_eval_drop_mismatch"] is True


def test_e0_classes_after_drop(tmp_path: Path) -> None:
    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    names = e0.class_names_after_drop(["galamsey"])
    assert "galamsey" not in names
    assert names[0] == "cocoa"
    assert len(names) == 7
    assert e0.class_names_after_drop(None) == e0.CLASS_NAMES
    with pytest.raises(SystemExit, match="no E0 class"):
        e0.class_names_after_drop(["cocoa_like"])
    rows = tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(["galamsey"])),
                                 keep_attrs=True)  # fmt: skip
    attrs = cc.unit_attrs_frame(rows.extra)
    # the synthetic cache has no COLD-CI 'cls' attribute: give it one
    for u in set(rows.units[(rows.sources == "coldci") & (rows.y == 0)].tolist()):
        attrs.loc[u, "cls"] = "background"
    yc = e0.training_classes(attrs, rows.y, rows.units, rows.sources, names)
    assert set(np.unique(yc).tolist()) == set(range(len(names))) - {names.index("oil_palm"),
                                                                    names.index("degraded_forest")}  # fmt: skip
    assert (yc[rows.y == 1] == 0).all()
    # with the galamsey rows still in, the reduced class list refuses them
    full = tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(None)))
    with pytest.raises(SystemExit, match="class galamsey"):
        e0.training_classes(attrs, full.y, full.units, full.sources, names)
    assert d["gal"].any()


def test_parity_with_sweep_fit(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    """The sweep's --fit-only fit with b1-shares and a class drop sees the helper's rows,
    labels, groups and weights (cc.run_cv recorded), and selects t* with the weights."""
    _stamps(monkeypatch, "20261103")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2021", "--models", "lr"]
    sweep.main([*argv, "--build-only"])
    out = tmp_path / "out"
    cache = json.loads((out / "yrwindow_20261103_000000" / "run_config.json").read_text())[
        "dataset_cache"
    ]
    data = sweep.load_dataset_cache(cache, stacks=False)
    y = np.r_[np.ones(len(data["cocoa_stack"])), np.zeros(len(data["background_stack"]))]
    ref = {"shares": {}}
    for c, name in ((1, "cocoa"), (0, "background")):
        srcs = sorted(set(data["sources"][y == c].tolist()))
        ref["shares"][name] = {k: (i + 1) / 10 for i, k in enumerate(srcs)}  # unequal
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref))
    seen = {}
    real = cc.run_cv

    def spy(X: Any, y: Any, *a: Any, **k: Any) -> Any:
        seen.update(X=np.array(X), y=np.array(y), sw=k["sample_weight"], tw=k["threshold_weighted"])
        return real(X, y, *a, **k)

    monkeypatch.setattr(sweep.cc, "run_cv", spy)
    sweep.main(["--fit-only", "--cache", cache, "--models", "lr", "--windows", "2020-2021",
                "--weighting", "b1-shares", "--weighting-reference", str(ref_path),
                "--drop-train-classes", "rubber"])  # fmt: skip
    (run,) = out.glob("yrwindow_*_drop-rubber")
    cfg = json.loads((run / "run_config.json").read_text())
    setup = tw.setup_from_run(cfg, "rubber")
    rows = tw.load_training_rows(cache, cfg["years"], [2020, 2021], setup, chunk=7)
    np.testing.assert_array_equal(rows.X, seen["X"])
    np.testing.assert_array_equal(rows.y, seen["y"])
    np.testing.assert_allclose(rows.weights(), seen["sw"])
    assert seen["tw"] is True
    assert rows.train_class_drop["per_class"] == cfg["train_class_drop"]["per_class"]
    assert rows.reference_shares == cfg["train_class_drop"]["reference_shares_adjusted"]
    assert not (rows.sources == "ghana_point").any()  # every fixture point is rubber


def test_x2_main_fits_weighted_subsets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """x2_transfer.main: drop, per-subset renormalised weights, eval drop, provenance
    (fits and scoring stubbed)."""
    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps(
        {**run_cfg(["galamsey"]), "dataset_cache": str(cache), "years": YEARS,
         "windows": ["2019-2021"]}
    ))  # fmt: skip
    (run / "model_2019-2021_xgb.meta.json").write_text(json.dumps(
        {"model": "xgb", "mode": "concat", "years": TRAIN, "config_key": "2019-2021_xgb"}
    ))  # fmt: skip
    res = tmp_path / "res"
    res.mkdir()
    summ = {"reference_shares": {"xgb": {"share": 0.3, "grid": 0.01}},
            "data_paths": {"drop_classes": ["galamsey"]}}  # fmt: skip
    (res / "rq1_eval_summary.json").write_text(json.dumps(summ))
    fits: dict = {}

    def fake_fit(*a: Any, head_seed: Any = None, **_k: Any) -> tuple:  # fit_config's arguments
        name, X, y = a[0], a[2], a[3]
        fits[name] = (len(y), a[8] if len(a) > 8 else None, X[:, 0].copy(), head_seed)
        return None, {"t_star": 0.5, "n_rows": len(y)}

    scored: dict = {}

    def fake_score(models: dict, *a: Any, **k: Any) -> tuple:
        scored.update(models)
        return {}, {}

    country = {"civ": ["coldci", "cssvd"], "ghana": ["ghana_farm", "ghana_point"]}

    def fake_country(units: np.ndarray, sources: np.ndarray) -> tuple:
        out = np.full(len(units), "none", dtype=object)
        for c, srcs in country.items():
            out[np.isin(sources, srcs)] = c
        return out, {}

    drops = []
    monkeypatch.setattr(xt, "fit_config", fake_fit)
    monkeypatch.setattr(xt, "row_country", fake_country)
    monkeypatch.setattr(xt, "b1_reference_models", lambda *a, **k: {})
    monkeypatch.setattr(xt.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(xt.rq1_eval, "drop_classes", lambda h, c, k: drops.append(c) or {"c": c})
    monkeypatch.setattr(xt.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(xt.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", fake_score)
    out = tmp_path / "out"
    argv = ["x2", "--run", str(run), "--results", str(res), "--out", str(out), "--heads", "xgb",
            "--ladder", "0.5", "--ladder-seeds", "0", "--drop-train-classes", "galamsey"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    xt.main()
    keep = ~d["gal"]
    adj = sweep.adjust_reference_shares(REF, d["y"], d["sources"], keep)
    for sub, srcs in country.items():
        m = np.isin(d["sources"][keep], srcs)
        n, w, _, hs = fits[sub]
        assert n == m.sum()
        assert hs == 0  # the run's head seed (none recorded: --seed)
        np.testing.assert_allclose(
            w, cc.b1_share_weights(d["y"][keep][m], d["sources"][keep][m], adj)
        )
        assert scored[f"{sub}:xgb"]["meta"]["weight_mode"] == tw.RENORM
    # ladder rung: the full-set row weights of its rows, mean 1 per class
    yk, sk = d["y"][keep], d["sources"][keep]
    full = cc.b1_share_weights(yk, sk, adj)
    col = d["X"][keep][:, YEARS.index(TRAIN[0]), 0]
    n, w, x0, _ = fits["ladder_50_s0"]
    rows_ = np.array([int(np.flatnonzero(col == v)[0]) for v in x0])
    want = full[rows_].copy()
    for c in (0, 1):
        m = yk[rows_] == c
        want[m] /= want[m].mean()
    np.testing.assert_allclose(w, want)
    assert not np.allclose(w, cc.b1_share_weights(yk[rows_], sk[rows_], adj))
    assert scored["ladder_50_s0:xgb"]["meta"]["weight_mode"] == tw.RESTRICT
    # f = 0 rung: the civ rows, weighted like the rungs (civ stays RENORM for the 2x2)
    np.testing.assert_array_equal(fits["ladder_0"][2], fits["civ"][2])
    assert scored["ladder_0:xgb"]["meta"]["weight_mode"] == tw.RESTRICT
    assert scored["ladder_0:xgb"]["meta"]["ghana_cell_fraction"] == 0.0
    civ = np.isin(sk, country["civ"])
    want0 = full[civ].copy()
    for c in (0, 1):
        m = yk[civ] == c
        want0[m] /= want0[m].mean()
    np.testing.assert_allclose(fits["ladder_0"][1], want0)
    assert drops == [["galamsey"]]
    doc = json.loads((out / "x2_result.json").read_text())
    assert doc["data_paths"]["drop_classes"] == ["galamsey"]
    assert doc["train_class_drop"]["classes"] == ["galamsey"]
    assert doc["training"]["weighting"] == "b1-shares"
    # a results folder evaluated without the drop is refused
    monkeypatch.setattr(sys, "argv", [*argv, "--seed", "1"])
    xt.main()  # the run records no seed: nothing to check against
    cfg = json.loads((run / "run_config.json").read_text())
    (run / "run_config.json").write_text(json.dumps({**cfg, "seed": 0, "head_seed": 2}))
    with pytest.raises(SystemExit, match="differs from the run's seed"):
        xt.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--seed", "1", "--allow-seed-override"])
    xt.main()
    assert fits["civ"][3] == 2  # the run's head seed
    monkeypatch.setattr(sys, "argv", argv)
    xt.main()
    with pytest.raises(SystemExit, match="not the run's dataset cache"):
        monkeypatch.setattr(sys, "argv", [*argv, "--cache", str(tmp_path / "other.npz")])
        xt.main()
    monkeypatch.setattr(sys, "argv", argv)
    (res / "rq1_eval_summary.json").write_text(json.dumps({**summ, "data_paths": {}}))
    with pytest.raises(SystemExit, match="dropped held-out classes"):
        xt.main()
    monkeypatch.setattr(sys, "argv", ["x2", "--results", str(res)])
    with pytest.raises(SystemExit):  # --run is required
        xt.main()


def test_seeds_cache_and_memory(tmp_path: Path) -> None:
    run = {"seed": 0, "head_seed": 1}
    assert tw.resolve_seeds(run, 0, None, False) == (0, 1)
    assert tw.resolve_seeds(run, 0, 1, False) == (0, 1)
    with pytest.raises(SystemExit, match="head_seed"):
        tw.resolve_seeds(run, 0, 0, False)
    with pytest.raises(SystemExit, match="seed 0"):
        tw.resolve_seeds(run, 3, None, False)
    assert tw.resolve_seeds(run, 3, 5, True) == (3, 5)
    assert tw.resolve_seeds({"seed": 0}, 0, None, False) == (0, 0)
    cache = tmp_path / "c.npz"
    write_cache(cache)
    tw.check_cache({"dataset_cache": "/elsewhere/c.npz"}, cache)  # file name only
    with pytest.raises(SystemExit, match="no dataset_cache"):
        tw.check_cache({}, cache)
    with pytest.raises(SystemExit, match="not the run's"):
        tw.setup_from_run({**run_cfg(), "dataset_cache": "/x/d.npz"}, None, cache)
    rows = tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(["galamsey"])))
    assert rows.y.dtype == np.int8
    assert len(rows.units) == len(rows.sources) == len(rows.groups) == len(rows.y)
    full = rows.weights()
    m = rows.sources != "cssvd"
    w = rows.weights(m, tw.RESTRICT)
    for c in (0, 1):
        k = rows.y[m] == c
        assert w[k].mean() == pytest.approx(1.0)
        r = w[k] / full[m][k]
        np.testing.assert_allclose(r, r[0])
    with pytest.raises(ValueError, match="weight mode"):
        rows.weights(m, "other")


def test_e0_multiclass_gets_b1_binary_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every multiclass fit receives B1's effective binary row weights (balanced binary x
    b1-shares, on its own rows), no multiclass class weights; t* weighted with b1."""
    import compass_models as cm
    from sklearn.utils.class_weight import compute_sample_weight

    cache = tmp_path / "c.npz"
    write_cache(cache)
    rows = tw.load_training_rows(cache, YEARS, TRAIN, tw.setup_from_run(run_cfg(["galamsey"])),
                                 keep_attrs=True)  # fmt: skip
    names = e0.class_names_after_drop(["galamsey"])
    rng = np.random.default_rng(0)
    y_class = np.where(rows.y == 1, 0, rng.integers(1, len(names), len(rows.y))).astype(np.int8)
    b1 = rows.weights()
    seen: list = []
    thr: list = []
    real_fit, real_thr = e0.fit, cc.select_threshold

    def spy_fit(pipe: Any, X: Any, y: Any, w: Any) -> Any:
        seen.append((len(y), np.array(w), pipe.named_steps["clf"]))
        return real_fit(pipe, X, y, w)

    def spy_thr(p: Any, y: Any, method: str = "f1", sample_weight: Any = None) -> float:
        thr.append(sample_weight)
        return real_thr(p, y, method, sample_weight)

    monkeypatch.setattr(e0, "fit", spy_fit)
    monkeypatch.setattr(e0.cc, "select_threshold", spy_thr)
    splits = cc.make_cv_splits(rows.y, rows.groups, "grouped", seed=0)
    _, info = e0.fit_multiclass("lr", rows.X, y_class, rows.y, splits, b1, 0,
                                   la_cost(), names)  # fmt: skip
    assert len(seen) == len(splits) + 1
    for (tr, _), (n, w, _) in zip(splits, seen[:-1], strict=False):
        assert n == len(tr)
        np.testing.assert_allclose(w, compute_sample_weight("balanced", rows.y[tr]) * b1[tr])
    np.testing.assert_allclose(seen[-1][1], compute_sample_weight("balanced", rows.y) * b1)
    np.testing.assert_allclose(seen[-1][1], cm.balanced_row_weights(rows.y, "balanced", b1))
    assert all(clf.class_weight is None for *_, clf in seen)
    assert len(thr) == 1
    np.testing.assert_array_equal(thr[0], b1)
    assert info["t_star_weighted"] is True
    assert info["row_weights"] == "binary balanced x b1-shares"


def la_cost() -> Any:
    import contextlib

    class _Cost:
        def stage(self, *a: Any, **k: Any) -> Any:
            return contextlib.nullcontext()

    return _Cost()


def test_ladder_points_f0_is_ladder_0() -> None:
    import rq1_paper_tables as pt

    def cres(r: float, frac: float | None = None) -> dict:
        row = {"point": {"recall": r, "fpr": r / 10},
               "ci95": {"recall": [0.0, 1.0], "fpr": [0.0, 1.0]}}  # fmt: skip
        sm = {"primary_level": "unit_vote", "operating_points": {"own_t_star": {"unit_vote": row}}}
        out = {"windows": {"2019-2021": {"sets": {"ghana": {"summary": sm}}}}}
        return out if frac is None else {**out, "ghana_cell_fraction": frac}

    configs = {"civ:xgb": cres(0.1), "ladder_0:xgb": cres(0.2, 0.0),
               "ladder_50_s0:xgb": cres(0.5, 0.5), "all:xgb": cres(0.9)}  # fmt: skip
    pts, ref = pt.ladder_points({"configs": configs}, "x", "xgb", "2019-2021", "own_t_star")
    assert pts[0.0] == [(0.2, 0.02)]
    assert pts[0.5] == [(0.5, 0.05)]
    assert ref == (0.9, 0.09)
    del configs["ladder_0:xgb"]  # an older x2 output: civ is the f = 0 point
    pts, _ = pt.ladder_points({"configs": configs}, "x", "xgb", "2019-2021", "own_t_star")
    assert pts[0.0] == [(0.1, 0.01)]


def test_l_labels_needs_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    import l_labels

    monkeypatch.setattr(sys, "argv", ["l_labels"])
    with pytest.raises(SystemExit, match="--legacy"):
        l_labels.main()


def test_l_ablation_main_weighted_with_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """l_ablation.main on a b1-shares run with galamsey dropped: every share/px config gets
    the run's weights renormalised over its rows, w_none none; eval drop and provenance."""
    import l_ablation as la

    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps(
        {**run_cfg(["galamsey"]), "dataset_cache": str(cache), "years": YEARS,
         "windows": ["2019-2021"]}
    ))  # fmt: skip
    (run / "model_2019-2021_xgb.meta.json").write_text(json.dumps(
        {"model": "xgb", "mode": "concat", "years": TRAIN, "config_key": "2019-2021_xgb"}
    ))  # fmt: skip
    res = tmp_path / "res"
    res.mkdir()
    (res / "rq1_eval_summary.json").write_text(json.dumps(
        {"reference_shares": {"xgb": {"share": 0.3, "grid": 0.01}},
         "data_paths": {"drop_classes": ["galamsey"]}}
    ))  # fmt: skip
    fits: dict = {}

    def fake_fit(*a: Any, head_seed: Any = None) -> tuple:  # fit_config's arguments
        name, head, y, out = a[0], a[1], a[3], a[7]
        fits[name] = (np.array(y), a[8] if len(a) > 8 else None)
        meta = out / f"model_{name}_{head}.meta.json"
        meta.write_text(json.dumps({"config": name, "head": head}))
        return None, {"t_star": 0.5, "n_rows": len(y)}

    def fake_score(models: dict, *a: Any, **k: Any) -> tuple:
        return {key: {**m["meta"], "windows": {w: {"sets": {}} for w in xt.WINDOWS}}
                for key, m in models.items()}, {}  # fmt: skip

    drops = []
    monkeypatch.setattr(la.xt, "fit_config", fake_fit)
    monkeypatch.setattr(la.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(la.rq1_eval, "drop_classes", lambda h, c, k: drops.append(c) or {"c": c})
    monkeypatch.setattr(la.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(la.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(la.xt, "score_configs", fake_score)
    monkeypatch.setattr(la.xt, "add_deltas", lambda *a, **k: None)
    out = tmp_path / "out"
    argv = ["l_ablation", "--run", str(run), "--results", str(res), "--out", str(out),
            "--shares", "0.25,1.0", "--seeds", "0", "--px-per-polygon", "3,all"]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    la.main()
    keep = ~d["gal"]
    yk, sk = d["y"][keep], d["sources"][keep]
    adj = sweep.adjust_reference_shares(REF, d["y"], d["sources"], keep)
    assert set(fits) == {"base", "share25_s0", "px3_s0", "w_none"}
    np.testing.assert_allclose(fits["base"][1], cc.b1_share_weights(yk, sk, adj))
    assert fits["w_none"][1] is None
    assert len(fits["base"][0]) == keep.sum()
    for name in ("share25_s0", "px3_s0"):
        y_c, w_c = fits[name]
        assert len(w_c) == len(y_c) < keep.sum()
        for c in (0, 1):
            assert w_c[y_c == c].mean() == pytest.approx(1.0)
    assert drops == [["galamsey"]]
    doc = json.loads((out / "ablation_result.json").read_text())
    assert doc["train_class_drop"]["classes"] == ["galamsey"]
    assert doc["data_paths"]["drop_classes"] == ["galamsey"]
    assert doc["weighting_shares"] == adj
    assert {e["value"]: e["config"] for e in doc["entries"] if e["axis"] == "weighting"} == {
        "none": "w_none", "b1-shares": "base"}  # fmt: skip
    monkeypatch.setattr(sys, "argv", [*argv, "--reference-composition", str(cache)])
    with pytest.raises(SystemExit, match="brings its own"):
        la.main()


def test_release_rows_keeps_values(tmp_path: Path) -> None:
    """release_rows drops mapped pages only: the memmap reads the same values afterwards,
    and arrays in memory are left alone."""
    a = np.arange(5000 * 3 * 8, dtype=np.float32).reshape(5000, 3, 8)
    f = tmp_path / "s.npy"
    np.save(f, a)
    mm = np.load(f, mmap_mode="r")
    assert isinstance(mm, np.memmap)
    before = np.array(mm[100:4000])
    tw.release_rows(mm, 0, 5000)
    tw.release_rows(mm, 123, 124)
    tw.release_rows(mm, 10, 10)
    np.testing.assert_array_equal(mm[100:4000], before)
    np.testing.assert_array_equal(np.asarray(mm), a)
    tw.release_rows(a, 0, 10)  # in memory: no-op


@pytest.mark.parametrize("offset", [0, 4, 4108])
def test_release_rows_offset_view_and_copy_on_write(tmp_path: Path, offset: int) -> None:
    """Non-aligned offsets and views read the same values after a release; a copy-on-write
    map keeps its edits (release_rows leaves mode "c" alone)."""
    a = np.arange(3000 * 16, dtype=np.float32).reshape(3000, 16)
    f = tmp_path / "raw.bin"
    f.write_bytes(b"\0" * offset + a.tobytes())
    mm = np.memmap(f, np.float32, "r", offset=offset, shape=a.shape)
    v = mm[100:2000]
    tw.release_rows(v, 0, len(v))
    tw.release_rows(mm, 500, 2500)
    np.testing.assert_array_equal(v, a[100:2000])
    np.testing.assert_array_equal(mm, a)
    c = np.memmap(f, np.float32, "c", offset=offset, shape=a.shape)
    c[7, 3] = -1.0
    tw.release_rows(c, 0, len(c))
    assert c[7, 3] == -1.0


def test_fill_window_with_release_matches_slice(tmp_path: Path) -> None:
    """fill_window over memory-mapped stacks (with the per-chunk release) gives the same X as
    sweep.slice_window, with and without a row subset."""
    rng = np.random.default_rng(0)
    stacks = [rng.normal(size=(n, len(YEARS), 4)).astype(np.float32) for n in (301, 177)]
    mms = []
    for i, s in enumerate(stacks):
        np.save(tmp_path / f"p{i}.npy", s)
        mms.append(np.load(tmp_path / f"p{i}.npy", mmap_mode="r"))
    for rows in ([None, None], [np.sort(rng.choice(301, 120, replace=False)), None]):
        want = np.concatenate(
            [tw.sweep.slice_window(s if r is None else s[r], YEARS, TRAIN)
             for s, r in zip(stacks, rows, strict=True)]
        )  # fmt: skip
        out = np.empty_like(want)
        tw.fill_window(mms, rows, YEARS, TRAIN, out, chunk=29)
        np.testing.assert_array_equal(out, want)
