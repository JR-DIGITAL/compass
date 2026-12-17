"""Operational chapter scripts on synthetic data: oof_rerun.py (CV-only rerun of a G run's
window model, t* assertion), operating_threshold.py (pi, t_op rule and ties, map
binarisation, held-out line-up check) and o1_curves.py (FPR against recall curves)."""

import json
from pathlib import Path

import aef_yearwindow_sweep as sweep
import compass_common as cc
import compass_eval as ce
import numpy as np
import o1_curves as o1
import oof_rerun as orr
import operating_threshold as ot
import pandas as pd
import pytest
from test_l_ablation import TRAIN, YEARS
from test_rq1_eval import fake  # noqa: F401 (module fixture)
from test_training_window import REF, write_cache

# --------------------------------------------------------------------------------------
# operating_threshold: rates, t_op, recall thresholds, pi
# --------------------------------------------------------------------------------------


def brute_rates(p, y, w, t):
    y = y.astype(bool)
    rec = np.array([w[y & (p >= x)].sum() / w[y].sum() for x in t])
    fpr = np.array([w[~y & (p >= x)].sum() / w[~y].sum() for x in t])
    return rec, fpr


def test_weighted_rates_match_brute_force() -> None:
    rng = np.random.default_rng(1)
    p = np.round(rng.random(500), 3)  # ties and grid hits
    p[:5] = [0.0, 0.01, 0.5, 1.0, 0.29]
    y = (rng.random(500) < 0.4).astype(np.int8)
    w = rng.random(500) * 3
    r = ot.weighted_rates(p, y, w)
    rec, fpr = brute_rates(p, y, w, ot.GRID)
    np.testing.assert_allclose(r["recall"], rec, atol=1e-12)
    np.testing.assert_allclose(r["fpr"], fpr, atol=1e-12)
    assert r["recall"][0] == pytest.approx(1.0)
    assert r["fpr"][0] == pytest.approx(1.0)
    # scaling the weights of one class leaves its rates unchanged (normalised per class)
    w2 = np.where(y == 1, 5 * w, w)
    np.testing.assert_allclose(ot.weighted_rates(p, y, w2)["recall"], r["recall"])


def test_t_op_argmin_and_ties() -> None:
    grid = np.array([0.1, 0.2, 0.3, 0.4])
    rec = np.array([1.0, 0.9, 0.8, 0.5])
    fpr = np.array([0.5, 0.2, 0.1, 0.0])
    # pi = 0.5: loss 0.25, 0.15, 0.15, 0.25 -> tie at 0.2 and 0.3 goes to the higher t
    i, loss = ot.cost_threshold(rec, fpr, 0.5, grid)
    assert i == 2
    assert loss[1] == pytest.approx(loss[2])
    # small pi weighs FPR more: higher threshold
    i, _ = ot.cost_threshold(rec, fpr, 0.1, grid)
    assert grid[i] == 0.4
    # large pi weighs FNR more: lower threshold
    i, _ = ot.cost_threshold(rec, fpr, 0.9, grid)
    assert grid[i] == 0.1
    with pytest.raises(ValueError, match="pi"):
        ot.cost_threshold(rec, fpr, 0.0, grid)
    assert ot.recall_threshold(rec, 0.9) == 1
    assert ot.recall_threshold(rec, 0.95) == 0
    assert ot.recall_threshold(rec, 1.01) is None


def test_operating_points_on_synthetic_oof() -> None:
    rng = np.random.default_rng(2)
    n = 4000
    y = (rng.random(n) < 0.6).astype(np.int8)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.15), 0, 1)
    w = np.where(rng.random(n) < 0.5, 0.5, 1.5)
    res = ot.operating_points(p, y, w, pi=0.23, t_star=0.41)
    t = res["t_op"]["threshold"]
    rec, fpr = brute_rates(p, y, w, ot.GRID)
    loss = 0.77 * fpr + 0.23 * (1 - rec)
    assert t == pytest.approx(ot.GRID[np.flatnonzero(loss <= loss.min() + 1e-12)[-1]])
    assert round(t * 100) == pytest.approx(t * 100)  # on the map grid
    # pi < 0.5 penalises false positives more than Youden: t_op >= Youden's threshold
    assert t >= res["sensitivity"]["youden_j"]["threshold"]
    r90 = res["sensitivity"]["oof_recall_90"]
    r95 = res["sensitivity"]["oof_recall_95"]
    assert r90["recall_w"] >= 0.9
    assert r95["recall_w"] >= 0.95
    assert r95["threshold"] <= r90["threshold"]
    nxt = ot.GRID[int(np.argmin(np.abs(ot.GRID - r90["threshold"]))) + 1]
    assert brute_rates(p, y, w, [nxt])[0][0] < 0.9  # the highest such t
    assert res["own_t_star"]["threshold"] == 0.41
    thr = ot.thresholds_of(res)
    assert set(thr) == {"t_op", "youden_j", "oof_recall_90", "oof_recall_95"}


def test_kalischek_share() -> None:
    k = np.array([0, 64, 65, 100, 255, 255, 70, 10], dtype=np.uint8)
    r = ot.kalischek_share(k)
    assert (r["n_valid"], r["n_nodata"], r["n_cocoa"]) == (6, 2, 3)
    assert r["pi"] == pytest.approx(0.5)
    assert r["pi_over_all_sample_pixels"] == pytest.approx(3 / 8)
    with pytest.raises(ValueError, match="uint8"):
        ot.kalischek_share(k.astype(np.int16))
    with pytest.raises(ValueError, match="no Kalischek"):
        ot.kalischek_share(np.full(3, 255, np.uint8))


def test_pi_main_reads_sample_once(tmp_path: Path, monkeypatch) -> None:
    import kalischek_band_check as kb

    tile = np.array(["A", "A", "B", "B", "B"])
    np.savez(tmp_path / "s.npz", tile=tile, row=np.arange(5), col=np.arange(5))
    vals = np.array([70, 10, 255, 66, 0], np.uint8)
    monkeypatch.setattr(kb, "read_kalischek", lambda t, r, c: vals[r])
    out = tmp_path / "pi.json"
    ref = tmp_path / "meta.json"
    ref.write_text(json.dumps({"kalischek_share_065": 0.5}))
    argv = ["pi", "--aoi-sample", str(tmp_path / "s.npz"), "--expect-n", "5",
            "--kalischek-dir", str(tmp_path), "--check-against", str(ref), "--out", str(out)]  # fmt: skip
    ot.main(argv)
    doc = json.loads(out.read_text())
    assert doc["pi"] == pytest.approx(0.5)
    assert doc["n_valid"] == 4
    with pytest.raises(SystemExit, match="computed once"):
        ot.main(argv)
    with pytest.raises(SystemExit, match="expected"):
        ot.main([*argv[:3], "--expect-n", "7", "--out", str(tmp_path / "x.json")])


def test_binarise_and_map_tile(tmp_path: Path, monkeypatch) -> None:
    import map_aoi_shares as mas
    import rasterio
    from rasterio.transform import from_origin

    prob = np.array([[0, 29, 30, 31], [255, 100, 50, 30]], np.uint8)
    b = ot.binarise(prob, 0.30)
    np.testing.assert_array_equal(b, [[0, 0, 1, 1], [255, 1, 1, 1]])
    with pytest.raises(ValueError, match="grid"):
        ot.binarise(prob, 0.305)
    d = tmp_path / "job" / "window_2019-2021"
    d.mkdir(parents=True)
    prof = {"driver": "GTiff", "height": 2, "width": 4, "count": 1, "dtype": "uint8",
            "crs": "EPSG:4326", "transform": from_origin(0, 1, 0.1, 0.1), "nodata": 255}  # fmt: skip
    with rasterio.open(d / "prob_T1.tif", "w", **prof) as f:
        f.write(prob, 1)
    with rasterio.open(d / "bin_tstar_T1.tif", "w", **prof) as f:
        f.write(ot.binarise(prob, 0.31), 1)
    monkeypatch.setattr(mas, "aoi_mask", lambda *a: np.ones((2, 4), bool))
    jobs = {"x/window_2019-2021": {"dir": str(d), "t_op": 0.30, "t_star_on_map_grid": 0.31}}
    r = ot.map_tile("T1", jobs, {}, str(tmp_path / "out"))
    j = r["jobs"]["x/window_2019-2021"]
    assert (j["n_valid_aoi"], j["n_op"], j["n_tstar"]) == (7, 5, 3)
    with rasterio.open(tmp_path / "out" / "x" / "window_2019-2021" / "bin_op_T1.tif") as f:
        np.testing.assert_array_equal(f.read(1), b)
    jobs["x/window_2019-2021"]["t_star_on_map_grid"] = 0.5  # disagrees with bin_tstar
    with pytest.raises(SystemExit, match="bin_tstar"):
        ot.map_tile("T1", jobs, {}, None)


def synthetic_set(seed: int = 0):
    rng = np.random.default_rng(seed)
    cells = np.array(["8675" + f"{i:011x}" for i in range(12)])
    n_u = 60
    unit = np.repeat([f"u{i}" for i in range(n_u)], 3)
    y = np.repeat((np.arange(n_u) % 3 != 0).astype(int), 3)
    cell = np.repeat(cells[np.arange(n_u) % 12], 3)
    src = np.repeat(np.where(np.arange(n_u) % 3 != 0, "ghana_farm", "ghana_point"), 3)
    es = ce.make_eval_set(y, unit, src, cell)
    p = np.clip(rng.normal(0.3 + 0.4 * es.y, 0.2), 0, 1)
    return es, p


def test_check_line_up() -> None:
    es, p = synthetic_set()
    d = ce.make_draws(es.cells, 50, 0)
    thr = {"own_t_star": 0.45, "t_op": 0.5}
    ev = ce.evaluate(es, p, d, thr, mean_primary_sources=("ghana_point",))
    ref = {k: ev.summary[k] for k in ("bootstrap", "primary_level", "operating_points")}
    ot.check_line_up(ev.summary, ref, "x")
    c = ot.compact(ev.summary, list(thr))
    assert c["t_op"]["pixel"]["recall"]["point"] is not None
    other = ce.evaluate(es, p, ce.make_draws(es.cells, 50, 1), thr)
    with pytest.raises(SystemExit, match="fingerprint"):
        ot.check_line_up(other.summary, ref, "x")
    moved = ce.evaluate(es, p, d, {"own_t_star": 0.6}, mean_primary_sources=("ghana_point",))
    with pytest.raises(SystemExit, match="own-t"):
        ot.check_line_up(moved.summary, ref, "x")


# --------------------------------------------------------------------------------------
# oof_rerun: a tiny synthetic G run
# --------------------------------------------------------------------------------------


def fake_g_run(tmp_path: Path, cache: Path) -> tuple[Path, dict]:
    """A run folder whose metrics.json holds the t* of the sweep's own code path (the
    main() block of aef_yearwindow_sweep from the drop to run_cv), xgb, n_jobs 1."""
    with np.load(cache, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    y = np.concatenate([np.ones(len(data["cocoa_stack"])), np.zeros(len(data["background_stack"]))]).astype(int)  # fmt: skip
    keep, drop_info = sweep.train_class_drop(y, data["units"], data["sources"],
                                             sweep.point_classes(data), ["galamsey"])  # fmt: skip
    shares = sweep.adjust_reference_shares(REF, y, data["sources"], keep)
    data["background_weights"] = np.ones(len(data["background_stack"]))
    rows = sweep.apply_train_drop(data, keep)
    y = y[keep]
    X_raw = sweep.StackedRows([data["cocoa_stack"], data["background_stack"]], rows=rows)
    w = cc.b1_share_weights(y, np.asarray(data["sources"]), shares)
    splits = cc.make_cv_splits(y, data["groups"], "grouped", seed=0, fold_map=None)
    X_w = sweep.slice_window(X_raw, YEARS, TRAIN)
    res = cc.run_cv(X_w, y, None, splits, "f1", class_weight="balanced", sample_weight=w,
                    model="xgb", model_params={"random_state": 0, "n_jobs": 1},
                    threshold_weighted=True)  # fmt: skip
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"class_weight": "balanced", "weighting": "b1-shares",
           "weighting_reference_shares": REF, "drop_train_classes": ["galamsey"],
           "seed": 0, "head_seed": 0, "years": YEARS, "windows": ["2019-2021"],
           "dataset_cache": str(cache)}  # fmt: skip
    (run / "run_config.json").write_text(json.dumps(cfg))
    metrics = {"windows": {"2019-2021_xgb": {
        "threshold": res["oof_threshold"], "threshold_source": "oof",
        "oof_threshold": res["oof_threshold"],
        "cv": {"per_fold": res["per_fold"]}}}}  # fmt: skip
    (run / "metrics.json").write_text(json.dumps(metrics))
    return run, {"res": res, "y": y, "w": w, "drop": drop_info}


def test_oof_rerun_reproduces_t_star(tmp_path: Path, small_heads) -> None:
    cache = tmp_path / "c.npz"
    write_cache(cache)
    run, ref = fake_g_run(tmp_path, cache)
    out = tmp_path / "oof"
    assert orr.main(["--run", str(run), "--cache", str(cache), "--out", str(out),
                     "--n-jobs", "1"]) == 0  # fmt: skip
    z = np.load(out / "oof_window_2019-2021_xgb.npz")
    meta = json.loads(str(z["meta_json"]))
    assert meta["t_star_check"]["status"] == "passed"
    assert meta["t_star"] == ref["res"]["oof_threshold"]
    np.testing.assert_array_equal(z["oof"], ref["res"]["oof_proba"])
    np.testing.assert_array_equal(z["fold"], ref["res"]["fold_id"])
    np.testing.assert_array_equal(z["y"], ref["y"])
    np.testing.assert_allclose(z["weight"], ref["w"])
    assert z["group_names"][z["group"]].shape == z["y"].shape
    # t_op on the rerun file
    pi = tmp_path / "pi.json"
    pi.write_text(json.dumps({"pi": 0.23}))
    ot.main(["t-op", "--oof", str(out / "oof_window_2019-2021_xgb.npz"), "--pi", str(pi),
             "--product", "x", "--out", str(tmp_path / "t_op.json")])  # fmt: skip
    doc = json.loads((tmp_path / "t_op.json").read_text())
    assert doc["config_key"] == "2019-2021_xgb"
    assert 0 <= doc["t_op"]["threshold"] <= 1


def test_oof_rerun_refuses(tmp_path: Path, small_heads) -> None:
    cache = tmp_path / "c.npz"
    write_cache(cache)
    run, _ = fake_g_run(tmp_path, cache)
    out = tmp_path / "oof"
    m = json.loads((run / "metrics.json").read_text())
    m["windows"]["2019-2021_xgb"]["oof_threshold"] += 1e-6
    (run / "metrics.json").write_text(json.dumps(m))
    rc = orr.main(["--run", str(run), "--cache", str(cache), "--out", str(out), "--n-jobs", "1"])
    assert rc == 1
    assert not (out / "oof_window_2019-2021_xgb.npz").exists()
    assert (out / "oof_window_2019-2021_xgb.refused.json").exists()
    # --max-rows: the check is skipped and the file named for it
    assert orr.main(["--run", str(run), "--cache", str(cache), "--out", str(out),
                     "--n-jobs", "1", "--max-rows", "300"]) == 0  # fmt: skip
    p = out / "oof_window_2019-2021_xgb_maxrows300.npz"
    meta = json.loads(str(np.load(p)["meta_json"]))
    assert meta["t_star_check"]["status"] == "skipped"
    with pytest.raises(SystemExit, match="not 'passed'"):
        ot.load_oof(p)
    # an old B1 run (no drop) and an unweighted run are refused
    cfg = json.loads((run / "run_config.json").read_text())
    for bad, msg in (
        ({"drop_train_classes": None}, "old B1"),
        ({"weighting": "none"}, "b1-shares"),
    ):
        (run / "run_config.json").write_text(json.dumps({**cfg, **bad}))
        with pytest.raises(SystemExit, match=msg):
            orr.main(["--run", str(run), "--cache", str(cache), "--out", str(out)])
    (run / "run_config.json").write_text(json.dumps(cfg))
    m["windows"]["2019-2021_xgb"]["threshold_source"] = "train_median"
    (run / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="not 'oof'"):
        orr.main(["--run", str(run), "--cache", str(cache), "--out", str(out)])


def test_model_params() -> None:
    assert orr.model_params({"seed": 0, "head_seed": 0}, None) == {"random_state": 0}
    assert orr.model_params({"seed": 0, "head_seed": 2}, 4) == {"random_state": 2, "n_jobs": 4}
    assert orr.model_params({"seed": cc.RANDOM_STATE}, None) is None


# --------------------------------------------------------------------------------------
# o1_curves
# --------------------------------------------------------------------------------------


def test_curves_match_brute_force_and_are_monotone() -> None:
    rng = np.random.default_rng(3)
    n, n_cells = 400, 9
    y = (rng.random(n) < 0.5).astype(int)
    score = np.round(np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1), 3)
    cell = rng.integers(0, n_cells, n)
    W = rng.integers(0, 3, size=(20, n_cells))
    W[0] = 1
    r = o1.rate_curves(score, y, cell, W)
    wi = W[5][cell].astype(float)
    rec, fpr = brute_rates(score, y, wi, o1.THR[::50])
    np.testing.assert_allclose(r["recall"][5, ::50], rec, atol=1e-12)
    np.testing.assert_allclose(r["fpr"][5, ::50], fpr, atol=1e-12)
    for k in ("recall", "fpr"):
        v = r[k][np.isfinite(r[k]).all(axis=1)]
        assert (np.diff(v, axis=1) <= 1e-12).all()  # non-increasing in t
    f, t = o1.fpr_at_recall(r["recall"], r["fpr"], o1.RECALL_TARGETS)
    ok = np.isfinite(f).all(axis=1)
    assert (np.diff(f[ok], axis=1) >= -1e-12).all()  # non-decreasing in the recall level
    assert (np.diff(t[ok], axis=1) <= 1e-12).all()
    # the point at 90 %: highest grid t with recall >= 0.9
    i = list(o1.RECALL_TARGETS).index(0.9)
    j = np.flatnonzero(r["recall"][0] >= 0.9)[-1]
    assert t[0, i] == o1.THR[j]
    assert f[0, i] == r["fpr"][0, j]


def write_gs(tmp_path: Path, name: str, seed: int, n_draws: int = 40) -> Path:
    """A GS-like rq1_eval output: units parquet and result JSON (thresholds,
    fingerprints of the draws of every set) for both windows."""
    rng = np.random.default_rng(seed)
    rows = []
    comps = [("ghana_cocoa_holdout", 1, "ghana_farm", "cocoa", 30),
             ("ghana_bg_holdout", 0, "ghana_point", "rubber", 15),
             ("cssvd_cocoa_holdout", 1, "cssvd", "cocoa", 5),
             ("coldci_cocoa_holdout", 1, "coldci", "cocoa", 25),
             ("coldci_bg_holdout", 0, "coldci", "background", 25),
             ("forest_bg_holdout", 0, "forest", "forest", 12),
             ("worldcover_bg_holdout", 0, "worldcover", "worldcover", 8)]  # fmt: skip
    for comp, yv, src, cls, n in comps:
        rows += [{"component": comp, "unit_id": f"{src}:{comp}:{i}", "source": src,
                         "cls": cls, "y": yv, "cell": f"8675{(i * 7 + len(comp)) % 11:011x}",
                  "mean_prob": float(np.clip(rng.normal(0.3 + 0.4 * yv, 0.2), 0, 1))}
                 for i in range(n)]  # fmt: skip
    df = pd.DataFrame(rows)
    out = tmp_path / name
    (out / "2019-2021_xgb").mkdir(parents=True)
    for w in o1.WINDOWS:
        df.to_parquet(out / f"units_2019-2021_xgb_window_{w}.parquet")
        sets = {}
        for ds, cps in o1.DRAW_SETS.items():
            cells = df[df.component.isin(cps)]["cell"].to_numpy()
            sets[ds] = {"bootstrap": ce.make_draws(cells, n_draws, 0).info()}
        doc = {"thresholds": {"own_t_star": 0.45, "matched_area": 0.5}, "sets": sets}
        (out / "2019-2021_xgb" / f"window_{w}.json").write_text(json.dumps(doc))
    return out


def test_o1_main_on_synthetic_gs(tmp_path: Path) -> None:
    a = write_gs(tmp_path, "GS_a", 0)
    b = write_gs(tmp_path, "GS_b", 1)
    tj = tmp_path / "t_op.json"
    tj.write_text(json.dumps({"t_op": {"threshold": 0.4}}))
    out = tmp_path / "o1"
    o1.main(["--product", f"A={a}", "--product", f"B={b}", "--t-op", f"B={tj}",
             "--bootstrap", "40", "--out", str(out)])  # fmt: skip
    cv = pd.read_csv(out / "o1_curves.csv")
    pts = pd.read_csv(out / "o1_points.csv")
    # no --pixels: the forest panel (pixel level only) is omitted
    assert set(cv["set"]) == {"field_sets", "coldci"}
    for _, g in cv.groupby(["product", "window", "set"]):
        f = g.sort_values("recall_target")["fpr"].to_numpy()
        assert (np.diff(f[np.isfinite(f)]) >= -1e-12).all()
    assert set(pts[pts["product"] == "B"]["op"]) == {"own_t_star", "matched_area", "t_op"}
    assert "t_op" not in set(pts[pts["product"] == "A"]["op"])
    assert (out / "o1_curves_sites.pdf").exists()
    # other draws than the GS file: refused
    with pytest.raises(SystemExit, match="fingerprint"):
        o1.main(["--product", f"A={a}", "--bootstrap", "41", "--out", str(out)])


def write_pixels(gs: Path, pix: Path) -> None:
    """eval --save-pixels and o2_eval.json files for a write_gs output: two pixels per
    unit around its mean probability, the unit's cell; ForTy rows for the forest."""
    rng = np.random.default_rng(5)
    pix.mkdir()
    comp_names = np.array(list(o1.DRAW_SETS["field_sets"]) + list(o1.DRAW_SETS["coldci"])
                          + list(o1.DRAW_SETS["map_derived"]))  # fmt: skip
    doc = {"windows": {}}
    for w in o1.WINDOWS:
        df = pd.read_parquet(gs / f"units_2019-2021_xgb_window_{w}.parquet")
        arrays = {}
        for ds, comps in o1.DRAW_SETS.items():
            u = df[df.component.isin(comps)]
            cells = np.unique(u["cell"].to_numpy().astype(str))
            p = np.clip(
                np.repeat(u["mean_prob"].to_numpy(), 2) + rng.normal(0, 0.05, 2 * len(u)), 0, 1
            )
            comp = np.repeat([list(comp_names).index(c) for c in u["component"]], 2)
            arrays |= {f"{ds}__proba": p.astype(np.float32),
                       f"{ds}__y": np.repeat(u["y"].to_numpy(), 2).astype(np.int8),
                       f"{ds}__cell": np.repeat(np.searchsorted(cells, u["cell"].astype(str)), 2),
                       f"{ds}__cells": cells, f"{ds}__component": comp.astype(np.int8)}  # fmt: skip
        np.savez(pix / f"pixels_2019-2021_xgb_window_{w}.npz", component_names=comp_names, **arrays)
        fpr = {"primary": {"point": 0.1, "ci95": [0.05, 0.2]},
               "naturally_regenerating": {"point": 0.3, "ci95": [0.2, 0.4]}}  # fmt: skip
        ops = {op: {"threshold": 0.5, "fpr": fpr} for op in ("t_op", "own_t_star", "youden_j")}
        doc["windows"][w] = {
            "sets": {"map_derived": {"forest_forty_class": {"operating_points": ops}}}
        }
    (pix / "o2_eval.json").write_text(json.dumps(doc))


def test_o1_forest_pixel_level_only(tmp_path: Path) -> None:
    a = write_gs(tmp_path, "GS_a", 0)
    write_pixels(a, tmp_path / "pix")
    out = tmp_path / "o1"
    o1.main(["--product", f"A={a}", "--pixels", f"A={tmp_path / 'pix'}", "--bootstrap", "40",
             "--out", str(out)])  # fmt: skip
    cv = pd.read_csv(out / "o1_curves.csv")
    pts = pd.read_csv(out / "o1_points.csv")
    forest = cv[cv["set"] == "forest"]
    assert set(forest["level"]) == {"pixels"}
    assert (forest["recall_from"] == "field_sets").all()
    assert forest["band_note"].str.startswith("joint bootstrap").all()
    assert set(cv[cv["level"] == "sites"]["set"]) == {"field_sets", "coldci"}
    assert set(cv[cv["level"] == "pixels"]["set"]) == {"field_sets", "coldci", "forest"}
    fy = pts[pts["set"].str.startswith("forest_forty_")]
    assert set(fy["set"]) == {"forest_forty_primary", "forest_forty_naturally_regenerating"}
    assert set(fy["op"]) == {"t_op", "own_t_star"}  # the fixed points only (no youden_j)
    assert (out / "o1_curves_pixels.pdf").exists()


def test_config_key_checks(tmp_path: Path) -> None:
    n = 200
    rng = np.random.default_rng(0)
    meta = {"t_star_check": {"status": "passed"}, "config_key": "2019-2021_lr"}
    np.savez(tmp_path / "o.npz", oof=rng.random(n).astype(np.float32),
             y=(rng.random(n) < 0.5).astype(np.int8), weight=np.ones(n),
             meta_json=np.array(json.dumps(meta)))  # fmt: skip
    (tmp_path / "pi.json").write_text(json.dumps({"pi": 0.23}))
    with pytest.raises(SystemExit, match="2019-2021_xgb"):
        ot.main(["t-op", "--oof", str(tmp_path / "o.npz"), "--pi", str(tmp_path / "pi.json"),
                 "--product", "x", "--out", str(tmp_path / "t.json")])  # fmt: skip
    tj = tmp_path / "t_op.json"
    tj.write_text(json.dumps({"t_op": {"threshold": 0.5}, "config_key": "2019-2021_pooled_xgb"}))
    with pytest.raises(SystemExit, match="2019-2021_xgb"):
        ot.main(["maps", "--job", f"x={tmp_path}:{tj}", "--out", str(tmp_path / "m.json")])
    tj.write_text(json.dumps({"t_op": {"threshold": 0.5}, "config_key": "2019-2021_xgb"}))
    d = tmp_path / "window_2019-2021"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"config_key": "2019-2021_lr"}))
    with pytest.raises(SystemExit, match="manifest"):
        ot.main(["maps", "--job", f"x={tmp_path}:{tj}", "--out", str(tmp_path / "m.json")])


# --------------------------------------------------------------------------------------
# operating_threshold eval and o1 pixels, end to end on test_rq1_eval's fixture run
# --------------------------------------------------------------------------------------


def test_eval_lines_up_with_rq1_eval_and_feeds_o1(fake, tmp_path):  # noqa: F811
    import rq1_eval

    run = fake["tmp"] / "run"
    base = ["--run", str(run), "--cache", str(fake["cache_path"]), "--bootstrap", "10",
            "--heads", "lr", "--spec", str(fake["tmp"] / "spec.yaml")]  # fmt: skip
    res = tmp_path / "res"
    rq1_eval.main([*base, "--out", str(res), "--drop-classes", "galamsey"])
    tj = tmp_path / "t_op.json"
    tj.write_text(json.dumps({"t_op": {"threshold": 0.5}, "config_key": "2019-2021",
                              "run": str(run),
                              "sensitivity": {"youden_j": {"threshold": 0.4},
                                              "oof_recall_90": {"threshold": None}}}))  # fmt: skip
    out = tmp_path / "o2"
    argv = ["eval", "--run", str(run), "--cache", str(fake["cache_path"]), "--results",
            str(res), "--t-op", str(tj), "--head", "lr", "--windows", "2019-2021,2020-2022",
            "--bootstrap", "10", "--save-pixels", "--out", str(out)]  # fmt: skip
    ot.main(argv)
    doc = json.loads((out / "o2_eval.json").read_text())
    for w in ("2019-2021", "2020-2022"):
        ref = json.loads((res / "2019-2021" / f"window_{w}.json").read_text())
        fs = doc["windows"][w]["sets"]["field_sets"]
        want_fp = ref["sets"]["field_sets"]["bootstrap"]["fingerprint"]
        assert fs["bootstrap"]["fingerprint"] == want_fp
        assert set(doc["windows"][w]["thresholds"]) >= {"own_t_star", "t_op", "youden_j"}
        lvl = fs["summary"]["primary_level"]
        own = fs["summary"]["own_t_star"][lvl]["recall"]["point"]
        want = ref["sets"]["field_sets"]["operating_points"]["own_t_star"][lvl]["point"]
        assert own == pytest.approx(want["recall"])
        assert "per_class_called_cocoa" in fs["summary"]["t_op"]["pixel"]
        assert (out / f"pixels_2019-2021_window_{w}.npz").exists()
    # other draws: refused
    with pytest.raises(SystemExit, match="fingerprint"):
        ot.main([*argv[:-5], "--bootstrap", "11", "--out", str(tmp_path / "x")])
    # a drop that differs from the results': refused
    with pytest.raises(SystemExit, match="dropped"):
        ot.main([*argv[:-2], "--drop-classes", "rubber", "--out", str(tmp_path / "y")])
    # O1 on the rq1_eval output with the pixel file
    o1_out = tmp_path / "o1"
    o1.main(["--product", f"P={res}", "--pixels", f"P={out}", "--config", "2019-2021",
             "--windows", "2019-2021,2020-2022", "--bootstrap", "10", "--out", str(o1_out)])  # fmt: skip
    cv = pd.read_csv(o1_out / "o1_curves.csv")
    assert set(cv["level"]) == {"sites", "pixels"}
    assert set(cv["set"]) == {"field_sets", "coldci"}
    assert (o1_out / "o1_curves_pixels.pdf").exists()
