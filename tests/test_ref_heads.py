"""scripts/ref_heads.py: grid choice, kNN scoring and reference set, refusals, and main()
on a synthetic cache with the held-out scoring stubbed."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import compass_common as cc
import numpy as np
import pytest
import ref_heads as rh
from test_l_ablation import TRAIN, YEARS
from test_training_window import run_cfg, write_cache


def test_choose_best_mean_ties_first() -> None:
    assert rh.choose({1: [0.7, 0.8], 2: [0.9, 0.85], 3: [0.6, 0.99]}) == 2
    assert rh.choose({5: [0.8, 0.8], 10: [0.8, 0.8]}) == 5
    assert rh.choose({5: [float("nan"), 0.7], 10: [0.6, 0.6]}) == 5  # nan-mean
    with pytest.raises(SystemExit):
        rh.choose({5: [float("nan")]})


def _blobs(n: int = 600, d: int = 4, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(np.int8)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[y == 1, 0] += 1.5
    groups = np.array([f"g{i % 30}" for i in range(n)])
    return X, y, groups


def test_tune_lr_picks_the_best_cv_value() -> None:
    X, y, groups = _blobs()
    w = np.ones(len(y))
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    rec, oof = rh.tune_lr(X, y, w, splits, [1e-4, 1.0], head_seed=0)
    means = {v: r["mean_auroc_weighted"] for v, r in rec["per_value"].items()}
    assert rec["chosen"] == max([1e-4, 1.0], key=lambda c: means[str(c)])
    assert set(oof) == {1e-4, 1.0}
    assert not np.isnan(oof[rec["chosen"]]).any()
    assert len(rec["per_value"]["1.0"]["fold_auroc_weighted"]) == len(splits)
    # the per-fold fit equals the main heads' pipeline at that C on the same rows
    tr, te = splits[0]
    pipe = rh.lr_pipeline(1.0, 0).fit(X[tr], y[tr], clf__sample_weight=w[tr])
    np.testing.assert_allclose(oof[1.0][te], pipe.predict_proba(X[te])[:, 1], atol=1e-5)


def test_knn_score_distance_weighted() -> None:
    sims = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]], np.float32)
    labs = np.array([[1, 0, 0], [1, 0, 1]], np.float32)
    p = rh.knn_score(sims, labs, 3)
    assert p[0] > 0.999  # an exact match dominates
    assert p[1] == pytest.approx(2 / 3)
    assert rh.knn_score(sims, labs, 1)[1] == pytest.approx(1.0)


def test_knn_head_cosine_and_standardise() -> None:
    ref = np.array([[1, 0], [0, 1], [2, 0.1], [0.1, 3]], np.float32)
    yref = np.array([1, 0, 1, 0])
    h = rh.KNNHead(2, standardise=False).fit(ref, yref)
    sims, labs = h.neighbours(np.array([[5, 0.2]], np.float32), 2)
    assert (labs == 1).all()  # cosine: scale-free
    assert sims[0, 0] >= sims[0, 1]
    p = h.predict_proba(np.array([[5, 0.2], [0.1, 4]], np.float32))
    assert p.shape == (2, 2)
    assert p[0, 1] == pytest.approx(1.0)
    assert p[1, 1] == pytest.approx(0.0)
    hs = rh.KNNHead(2, standardise=True).fit(ref, yref)
    np.testing.assert_allclose(hs.mean_, ref.mean(0), rtol=1e-6)
    assert np.allclose(np.linalg.norm(hs.ref_, axis=1), 1.0)
    assert rh.KNNHead(10, False).fit(ref, yref).neighbours(ref, 10)[0].shape == (4, 4)


def test_reference_rows_balanced_and_by_share() -> None:
    y = np.r_[np.ones(1000, np.int8), np.zeros(1200, np.int8)]
    sources = np.array(["coldci"] * 600 + ["ghana_farm"] * 400 + ["coldci"] * 900
                       + ["forest"] * 300)  # fmt: skip
    shares = {"cocoa": {"coldci": 0.5, "ghana_farm": 0.5, "cssvd": 0.2},
              "background": {"coldci": 0.75, "forest": 0.25}}  # fmt: skip
    idx, info = rh.reference_rows(y, sources, shares, max_ref=10_000, seed=0)
    comp = info["rows_per_source"]
    # cssvd absent: cocoa shares renormalised to 0.5/0.5 (of 1.2), limited by ghana_farm 400
    assert comp["cocoa"] == {"coldci": 400, "ghana_farm": 400}
    assert comp["background"] == {"coldci": 600, "forest": 200}
    assert len(idx) == len(np.unique(idx)) == 1600
    assert (np.diff(idx) > 0).all()
    assert (y[idx] == 1).sum() == (y[idx] == 0).sum()
    idx2, info2 = rh.reference_rows(y, sources, shares, max_ref=200, seed=0)
    assert info2["rows_per_source"]["cocoa"] == {"coldci": 50, "ghana_farm": 50}
    pool = np.arange(0, 2200, 2)
    idx3, _ = rh.reference_rows(y, sources, shares, max_ref=200, seed=1, pool=pool)
    assert np.isin(idx3, pool).all()
    idx4, _ = rh.reference_rows(y, sources, shares, max_ref=200, seed=0)
    np.testing.assert_array_equal(idx2, idx4)  # seeded


def test_tune_knn_picks_the_best_cv_value() -> None:
    X, y, groups = _blobs(800)
    sources = np.where(y == 1, "coldci", "forest")
    shares = {"cocoa": {"coldci": 1.0}, "background": {"forest": 1.0}}
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    rec, oof = rh.tune_knn(X, y, sources, None, shares, splits, [1, 50], True, 10_000, 0,
                           "cpu", 0.01, chunk=97)  # fmt: skip
    means = {k: r["mean_auroc_weighted"] for k, r in rec["per_value"].items()}
    assert rec["chosen"] == max([1, 50], key=lambda k: means[str(k)]) == 50
    assert not np.isnan(oof[50]).any()
    assert len(rec["fold_reference_sets"]) == len(splits)


def test_refusals(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="old B1"):
        rh.refuse_run({"weighting": "none", "spec_b1": True, "windows": ["2019-2021"]})
    with pytest.raises(SystemExit, match="old B1"):
        rh.refuse_run({"weighting": "b1-shares", "drop_train_classes": None, "spec_b1": True})
    with pytest.raises(SystemExit, match="spec-b1"):
        rh.refuse_run({"weighting": "b1-shares", "drop_train_classes": ["galamsey"]})
    rh.refuse_run({"weighting": "b1-shares", "drop_train_classes": ["galamsey"],
                   "spec_b1": True, "windows": ["2019-2021"]})  # fmt: skip
    aoi = tmp_path / "aoi.npz"
    aoi.write_bytes(b"x")
    with pytest.raises(SystemExit, match="not the AOI sample"):
        rh.check_aoi(aoi, {"aoi_sample_sha256": "0" * 64})
    res = tmp_path / "res"
    res.mkdir()
    sha = rh.unit_ids_sha256(np.array(["u1", "u2"]))
    dp = {"run": "x/runA", "drop_classes": ["galamsey"], "units_from": "a/G_aef & b/G_olmo"}
    (res / "rq1_eval_summary.json").write_text(
        json.dumps({"data_paths": dp, "units_restriction": {"unit_ids_sha256": sha}})
    )
    with pytest.raises(SystemExit, match="units-from"):
        rh.check_results(res, Path("runA"), ["galamsey"], None)  # GS output without units
    rh.check_results(res, Path("runA"), ["galamsey"], sha)  # same unit ids, any paths
    with pytest.raises(SystemExit, match="differ from those"):
        rh.check_results(res, Path("runA"), ["galamsey"], rh.unit_ids_sha256(np.array(["u1"])))
    with pytest.raises(SystemExit, match="not on --run"):
        rh.check_results(res, Path("runB"), ["galamsey"], sha)


def _run_folder(tmp_path: Path, cfg: dict) -> tuple[Path, Path, Path]:
    cache = tmp_path / "c.npz"
    write_cache(cache)
    run = tmp_path / "runA"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps(
        {**cfg, "dataset_cache": str(cache), "years": YEARS, "windows": ["2019-2021"],
         "spec_b1": True, "embedding": "olmo", "seed": 0, "head_seed": 0}
    ))  # fmt: skip
    for head, key in (("xgb", "2019-2021_xgb"), ("lr", "2019-2021")):
        (run / f"model_{key}.meta.json").write_text(json.dumps(
            {"model": head, "mode": "concat", "years": TRAIN, "config_key": key}
        ))  # fmt: skip
    res = tmp_path / "res"
    res.mkdir()
    summ = {"reference_shares": {h: {"share": 0.3, "grid": 0.01} for h in ("xgb", "lr")},
            "data_paths": {"drop_classes": ["galamsey"], "run": "data/aef/runA"},
            "seeds": {"bootstrap": 0, "n_draws": 50}}  # fmt: skip
    (res / "rq1_eval_summary.json").write_text(json.dumps(summ))
    return cache, run, res


def test_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache, run, res = _run_folder(tmp_path, run_cfg(["galamsey"]))
    scored: dict = {}
    seen: dict = {}

    def fake_score(models: dict, hold: Any, sets: Any, aoi: Any, shares: dict, *a: Any) -> tuple:
        scored.update(models)
        seen["shares"] = shares
        return {k: {"windows": {}} for k in models}, {}

    monkeypatch.setattr(rh.xt, "b1_reference_models", lambda *a, **k: {})
    monkeypatch.setattr(rh.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(rh.rq1_eval, "drop_classes", lambda h, c, k: {"c": c})
    monkeypatch.setattr(
        rh.rq1_eval, "build_sets", lambda h, n, s: seen.update(draws=(n, s)) or ({}, {}, [])
    )
    monkeypatch.setattr(rh.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(rh.xt, "score_configs", fake_score)
    out = tmp_path / "out"
    argv = ["--run", str(run), "--results", str(res), "--cache", str(cache), "--aoi-sample",
            str(tmp_path / "aoi.npz"), "--out", str(out), "--lr-grid", "0.01,1",
            "--k-grid", "3,7", "--matched-share", "xgb", "--knn-device", "cpu",
            "--knn-max-ref", "300", "--allow-cpu-knn"]  # fmt: skip
    rh.main(argv)
    doc = json.loads((out / "ref_heads_result.json").read_text())
    assert set(scored) == {"ref:lrtuned", "ref:knn"}
    assert scored["ref:knn"]["meta"]["map_head_eligible"] is False
    assert doc["config"]["lrtuned"]["C"] in (0.01, 1.0)
    assert doc["config"]["knn"]["k"] in (3, 7)
    assert doc["config"]["knn"]["standardise"] is True  # olmo
    assert doc["config"]["knn"]["reference_set"]["n_rows"] <= 300
    assert doc["data_paths"]["drop_classes"] == ["galamsey"]
    assert seen["draws"] == (50, 0)
    assert seen["shares"]["knn"]["share"] == 0.3
    assert (out / "model_ref_lrtuned.joblib").is_file()
    ridx = np.load(out / "knn_reference_rows.npz")["rows"]
    assert len(ridx) == doc["config"]["knn"]["reference_set"]["n_rows"]
    # refusals through main
    with pytest.raises(SystemExit, match="CPU at full scale"):
        rh.main([a for a in argv if a != "--allow-cpu-knn"])
    rh.main([*[a for a in argv if a != "--allow-cpu-knn"], "--max-rows", "500"])  # smoke: ok
    with pytest.raises(SystemExit, match="--matched-share xgb"):
        rh.main([*[a for a in argv if a not in ("--matched-share", "xgb")],
                 "--units-from", str(tmp_path)])  # fmt: skip
    with pytest.raises(SystemExit, match="--bootstrap"):
        rh.main([*argv, "--bootstrap", "10"])
    with pytest.raises(SystemExit, match="--seed"):
        rh.main([*argv, "--seed", "1"])
    with pytest.raises(SystemExit):  # --cache is required
        rh.main([a for a in argv if a not in ("--cache", str(cache))])
    cfg = json.loads((run / "run_config.json").read_text())
    (run / "run_config.json").write_text(json.dumps({**cfg, "weighting": "none"}))
    with pytest.raises(SystemExit, match="old B1"):
        rh.main(argv)


def test_main_refuses_unknown_matched_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--matched-share naming a head without a share in --results is refused."""
    cache, run, res = _run_folder(tmp_path, run_cfg(["galamsey"]))
    monkeypatch.setattr(rh.xt, "b1_reference_models", lambda *a, **k: {})
    monkeypatch.setattr(rh.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(rh.rq1_eval, "drop_classes", lambda h, c, k: {})
    monkeypatch.setattr(rh.rq1_eval, "build_sets", lambda *a: ({}, {}, []))
    monkeypatch.setattr(rh.rq1_eval, "AoiSample", lambda *a, **k: None)
    argv = ["--run", str(run), "--results", str(res), "--cache", str(cache), "--aoi-sample",
            str(tmp_path / "aoi.npz"), "--out", str(tmp_path / "o"), "--heads", "lr",
            "--lr-grid", "1", "--matched-share", "rf"]  # fmt: skip
    with pytest.raises(SystemExit, match="matched-share rf"):
        rh.main(argv)


def test_knn_nodata_rows_excluded_and_scored_neutral() -> None:
    X, y, groups = _blobs(400, d=4)
    X[:7, 2:] = 0.0  # year 2 of 2 (block 2) all zero: nodata
    sources = np.where(y == 1, "coldci", "forest")
    shares = {"cocoa": {"coldci": 1.0}, "background": {"forest": 1.0}}
    bad = rh.nodata_rows(X, 2)
    assert bad[:7].all()
    assert not bad[7:].any()
    with pytest.raises(ValueError, match="nodata"):
        rh.KNNHead(3, False, block=2).fit(X, y)
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    rec, oof = rh.tune_knn(X, y, sources, None, shares, splits, [3], False, 10_000, 0, "cpu",
                           None, 50, block=2, valid=~bad)  # fmt: skip
    assert (oof[3][:7] == rh.NODATA_SCORE).all()
    assert sum(r["n_nodata_test_rows"] for r in rec["fold_reference_sets"]) == 7
    h = rh.KNNHead(3, False, block=2).fit(X[~bad], y[~bad])
    p = h.predict_proba(X[:10])[:, 1]
    assert (p[:7] == rh.NODATA_SCORE).all()
    assert h.n_nodata_ == 7


def test_own_share_and_pair_deltas_unstubbed(tmp_path: Path) -> None:
    """matched_shares('own'), score_configs, grid_mapped_shares and add_pair_deltas on a
    synthetic held-out set and AOI sample (nothing stubbed)."""
    import compass_eval as ce
    import rq1_eval
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1)
    years, train, D = [2019, 2020, 2021, 2022, 2023, 2024, 2025], [2019, 2020, 2021], 3
    n = 400
    yy = np.r_[np.ones(n // 2, np.int8), np.zeros(n // 2, np.int8)]
    Xh = rng.normal(size=(n, len(years), D)).astype(np.float32)
    Xh[yy == 1] += 1.0
    keys = {"ghana_cocoa_holdout": yy == 1, "ghana_bg_holdout": yy == 0}
    hold = rq1_eval.Holdout(
        X={k: Xh[m] for k, m in keys.items()},
        meta={k: {} for k in keys},
        years=years,
    )
    units = np.array([f"u{i // 4}" for i in range(n)])
    cells = np.array([f"c{i // 16}" for i in range(n)])
    order = np.r_[np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)]
    es = ce.make_eval_set(yy[order], units[order], np.where(yy[order] == 1, "ghana_farm",
                          "ghana_point"), cells[order])  # fmt: skip
    sets = {"ghana": rq1_eval.ESet("ghana", "field sets", tuple(keys), es,
                                   ce.make_draws(es.cells, 30, 0))}  # fmt: skip
    aoi_path = tmp_path / "aoi.npz"
    np.savez(aoi_path, embeddings=rng.normal(size=(500, len(years), D)).astype(np.float32),
             years=np.array(years))  # fmt: skip
    aoi = rh.CachedAoi(rq1_eval.AoiSample(aoi_path))
    Xtr = Xh[:, :3].reshape(n, -1)
    lr = rh.refit_lr(Xtr, yy, None, 1.0, 0, chunk=64)
    knn = rh.KNNHead(5, True, block=D).fit(Xtr, yy)
    other = LogisticRegression().fit(Xtr[:, : D * 3], yy)
    from sklearn.pipeline import Pipeline

    models = {
        "ref:lrtuned": {"pipe": lr, "meta": {"t_star": 0.437, "model_path": None}},
        "ref:knn": {"pipe": knn, "meta": {"t_star": 0.5, "model_path": None}},
        "all:xgb": {"pipe": Pipeline([("clf", other)]), "meta": {"t_star": 0.5}},
    }
    summ = {"xgb": {"share": 0.4, "grid": 0.01}}
    shares = rh.matched_shares(models, summ, "own", aoi, train, 0.01, 128)
    assert shares["lrtuned"]["t_star_on_map_grid"] == pytest.approx(0.44)
    sample = aoi.samples[("ref_lrtuned", "window_2019-2021")][0]
    assert shares["lrtuned"]["share"] == pytest.approx(ce.mapped_share(sample, 0.44))
    import compass_cost

    out = tmp_path / "out"
    out.mkdir()
    configs, evals = rh.xt.score_configs(models, hold, sets, aoi, shares, 0.01,
                                         compass_cost.CostLog(), out, years, 128)  # fmt: skip
    rh.grid_mapped_shares(configs, aoi, 0.01)
    w = configs["ref:lrtuned"]["windows"]["2019-2021"]
    assert w["mapped_share"]["own_t_star"] == pytest.approx(ce.mapped_share(sample, 0.44))
    rh.add_pair_deltas(configs, evals, sets, ["xgb"])
    for key in ("ref:lrtuned", "ref:knn"):
        for win in rh.xt.WINDOWS:
            d = configs[key]["windows"][win]["sets"]["ghana"]["delta_vs_all_xgb"]
            assert d["same_composition"] is True
    assert "delta_vs_all_xgb" not in configs["all:xgb"]["windows"]["2019-2021"]["sets"]["ghana"]


def test_aef_dequantise_and_input_transform() -> None:
    q = np.array([[127, -64, 0, 1]], np.float32)
    e = rh.aef_dequantise(q)
    np.testing.assert_allclose(
        e, [[(127 / 127.5) ** 2, -((64 / 127.5) ** 2), 0.0, (1 / 127.5) ** 2]], rtol=1e-6
    )
    assert e.dtype == np.float32
    X = np.arange(12, dtype=np.float32).reshape(3, 4) - 6
    np.testing.assert_allclose(rh.dequantise_rows(X.copy(), chunk=2), rh.aef_dequantise(X))
    ro = X.copy()
    ro.flags.writeable = False
    np.testing.assert_allclose(rh.dequantise_rows(ro, chunk=2), rh.aef_dequantise(X))
    Xb, yb, _ = _blobs()
    pipe = rh.lr_pipeline(1.0, 0).fit(rh.aef_dequantise(Xb), yb)
    wrapped = rh.with_input_transform(pipe, True)
    assert wrapped.steps[0][0] == "dequantise"
    np.testing.assert_allclose(
        wrapped.predict_proba(Xb), pipe.predict_proba(rh.aef_dequantise(Xb)), atol=1e-6
    )
    assert rh.with_input_transform(pipe, False) is pipe


def test_knn_dequantised_input() -> None:
    """--dequantise-aef for kNN: the head is fitted on e, the wrapper maps the raw q of the
    held-out and AOI rows to e before KNNHead._prep (dequantise, then L2-normalise), and the
    unwrapped head (default, no flag) stays the bare KNNHead."""
    rng = np.random.default_rng(3)
    q = rng.integers(-127, 128, size=(80, 6)).astype(np.float32)
    y = (rng.random(80) < 0.5).astype(np.int8)
    q[y == 1, 0] = np.abs(q[y == 1, 0])
    e = rh.aef_dequantise(q)
    head = rh.KNNHead(5, standardise=False).fit(e, y)
    e_unit = e / np.linalg.norm(e, axis=1, keepdims=True)
    np.testing.assert_allclose(head.ref_, e_unit, rtol=1e-5)  # cosine on e, not on q
    wrapped = rh.with_input_transform(head, True)
    assert isinstance(wrapped, rh.DequantisedInput)
    assert wrapped.head is head
    qt = rng.integers(-127, 128, size=(30, 6)).astype(np.float32)
    np.testing.assert_allclose(
        wrapped.predict_proba(qt), head.predict_proba(rh.aef_dequantise(qt)), atol=1e-7
    )
    # q and e give different neighbours (the warp is not a rescaling), so the wrapper matters
    raw = rh.KNNHead(5, standardise=False).fit(q, y)
    assert not np.allclose(raw.predict_proba(qt), wrapped.predict_proba(qt))
    # nodata rows (an all-zero year block) stay zero after dequantisation: same rule, same count
    hb = rh.KNNHead(5, standardise=False, block=3).fit(e, y)
    qn = qt.copy()
    qn[:4, :3] = 0
    pn = rh.with_input_transform(hb, True).predict_proba(qn)[:, 1]
    assert (pn[:4] == rh.NODATA_SCORE).all()
    assert hb.n_nodata_ == 4
    assert rh.with_input_transform(head, False) is head


def test_cv_mlp_grouped_early_stopping() -> None:
    X, y, groups = _blobs(n=900)
    w = np.ones(len(y))
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    rec, oof = rh.cv_mlp(X, y, w, groups, splits, head_seed=0, chunk=128)
    assert rec["chosen"] == rh.MLP_SETTING
    fits = rec["per_value"][rh.MLP_SETTING]["fits"]
    assert len(fits) == len(splits)
    assert all(f["es_split_used"] == "groups" for f in fits)
    assert all(1 <= f["best_epoch"] <= f["n_epochs_run"] for f in fits)
    assert not np.isnan(oof).any()
    assert rec["per_value"][rh.MLP_SETTING]["mean_auroc"] > 0.75  # separable blobs
    pipe = rh.fit_mlp(X, y, w, groups, None, head_seed=0, chunk=128)
    clf = pipe.named_steps["clf"]
    assert (clf.n_hidden_layers, clf.hidden_dim, clf.batch_size) == (2, 256, 1024)
    assert clf.class_weight == "balanced"


def test_main_mlp_and_dequantise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache, run, res = _run_folder(tmp_path, run_cfg(["galamsey"]))
    scored: dict = {}

    def fake_score(models: dict, *a: Any) -> tuple:
        scored.clear()
        scored.update(models)
        return {k: {"windows": {}} for k in models}, {}

    paired = object()  # the run's own head: must reach scoring untouched (raw q input)
    monkeypatch.setattr(
        rh.xt, "b1_reference_models", lambda *a, **k: {"all:xgb": {"pipe": paired, "meta": {}}}
    )
    monkeypatch.setattr(rh.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(rh.rq1_eval, "drop_classes", lambda h, c, k: {"c": c})
    monkeypatch.setattr(rh.rq1_eval, "build_sets", lambda *a: ({}, {}, []))
    monkeypatch.setattr(rh.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(rh.xt, "score_configs", fake_score)
    out = tmp_path / "out"
    argv = ["--run", str(run), "--results", str(res), "--cache", str(cache), "--aoi-sample",
            str(tmp_path / "aoi.npz"), "--out", str(out), "--heads", "lr,mlp",
            "--lr-grid", "0.01,1", "--matched-share", "xgb", "--max-rows", "600"]  # fmt: skip
    rh.main(argv)
    doc = json.loads((out / "ref_heads_result.json").read_text())
    assert set(scored) == {"ref:lrtuned", "ref:mlp", "all:xgb"}
    assert scored["all:xgb"]["pipe"] is paired
    assert doc["config"]["mlp"]["map_head_eligible"] is False
    assert doc["config"]["mlp"]["n_fits_row_split_fallback"] == 0
    assert doc["config"]["mlp"]["devices"]
    raw_var = scored["ref:lrtuned"]["pipe"].named_steps["scaler"].var_
    assert doc["config"]["mlp"]["input"] == "as_cached"
    assert doc["config"]["mlp"]["params"] == rh.MLP_PARAMS
    assert (out / "model_ref_mlp.joblib").is_file()
    # --dequantise-aef: refused on a non-AEF run
    with pytest.raises(SystemExit, match="dequantise-aef"):
        rh.main([*argv, "--dequantise-aef"])
    cfg = json.loads((run / "run_config.json").read_text())
    (run / "run_config.json").write_text(json.dumps({**cfg, "embedding": "aef"}))
    # kNN with --dequantise-aef (2026-11-26): fitted on e, scored through the wrapper; the
    # same seeds draw the same reference rows, so the final fit rows are e = deq(q)
    fits: list = []
    orig_fit = rh.KNNHead.fit
    monkeypatch.setattr(
        rh.KNNHead, "fit", lambda self, X, y: fits.append(np.array(X)) or orig_fit(self, X, y)
    )
    knn_argv = [*argv[: argv.index("--heads")], "--heads", "knn", "--k-grid", "3,5",
                "--knn-device", "cpu", "--knn-max-ref", "200",
                *argv[argv.index("--heads") + 2 :]]  # fmt: skip
    rh.main(knn_argv)
    knn_q = json.loads((out / "ref_heads_result.json").read_text())["config"]["knn"]
    assert isinstance(scored["ref:knn"]["pipe"], rh.KNNHead)  # default: unwrapped, as before
    assert knn_q["input"] == "as_cached"
    assert knn_q["standardise"] is False
    fit_q = fits[-1]
    rh.main([*knn_argv, "--dequantise-aef"])
    doc = json.loads((out / "ref_heads_result.json").read_text())
    knn_e = doc["config"]["knn"]
    assert doc["reference_input"] == "aef_dequantised"
    assert knn_e["input"] == "aef_dequantised"
    assert knn_e["standardise"] is False
    assert knn_e["reference_set"]["n_rows"] == knn_q["reference_set"]["n_rows"]
    np.testing.assert_allclose(fits[-1], rh.aef_dequantise(fit_q), rtol=1e-6)
    pipe = scored["ref:knn"]["pipe"]
    assert isinstance(pipe, rh.DequantisedInput)
    assert isinstance(pipe.head, rh.KNNHead)
    assert scored["all:xgb"]["pipe"] is paired
    rh.main([*argv, "--dequantise-aef"])
    doc = json.loads((out / "ref_heads_result.json").read_text())
    assert doc["reference_input"] == "aef_dequantised"
    assert doc["config"]["lrtuned"]["input"] == "aef_dequantised"
    for key in ("ref:lrtuned", "ref:mlp"):
        assert scored[key]["pipe"].steps[0][0] == "dequantise"
    assert scored["all:xgb"]["pipe"] is paired  # the run's head is not wrapped
    # the heads were trained on e, not q: e = q^2 / 127.5^2 shrinks the variance by far
    deq_var = scored["ref:lrtuned"]["pipe"].named_steps["scaler"].var_
    assert deq_var.max() < 1e-3 * raw_var.max()
    # the saved pipeline loads in another process (aef_dequantise pickled from compass_models)
    code = ("import sys; sys.path.insert(0, 'scripts'); import joblib; "
            "p = joblib.load(sys.argv[1]); print(p.steps[0][0])")  # fmt: skip
    for name in ("model_ref_lrtuned.joblib", "model_ref_mlp.joblib"):
        got = subprocess.run(
            [sys.executable, "-c", code, str(out / name)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )  # fmt: skip
        assert got.returncode == 0, got.stderr
        assert got.stdout.strip() == "dequantise"
    # MLP on the CPU at full scale is refused
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(SystemExit, match="MLP on the CPU"):
        rh.main([a for a in argv if a not in ("--max-rows", "600")])
