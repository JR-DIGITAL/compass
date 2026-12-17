"""scripts/u1_yearly_update.py (O3, the yearly update with the 2024/2025 Ghana labels) on
synthetic caches: added rows only from training cells, f = 0 is the base fit, RESTRICT
weights over base + added rows, one fold per cell, target-window embeddings."""

import json
import sys
from pathlib import Path
from typing import Any

import compass_common as cc
import numpy as np
import pytest
import training_window as tw
import u1_yearly_update as u1
import x2_transfer as xt
from rq1_eval import awe

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
TRAIN = [2019, 2020, 2021]
TARGET = [2023, 2024, 2025]
D = 2
REF = {
    "cocoa": {"coldci": 0.6, "ghana_farm": 0.4},
    "background": {"coldci": 0.5, "ghana_point": 0.2, "forest": 0.3},
}
HELD_CELL = "c99"


def rq_cells(groups: np.ndarray) -> list[str]:
    return awe.h3_cell_ids(np.asarray(groups)).tolist()


def _rows() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = [  # (source, class, n units, rows per unit)
        ("coldci", 1, 10, 6),
        ("ghana_farm", 1, 30, 3),
        ("coldci", 0, 10, 5),
        ("ghana_point", 0, 30, 1),
        ("forest", 0, 6, 8),
    ]
    units, sources, groups, y = [], [], [], []
    for src, c, n_u, n_px in spec:
        for i in range(n_u):
            units += [f"{src}:{c}:{i}"] * n_px
            sources += [src] * n_px
            groups += [f"h3_c{(i * 7 + c) % 20}"] * n_px  # cocoa and background share cells
            y += [c] * n_px
    return np.array(units), np.array(sources), np.array(groups), np.array(y, np.int8)


def write_cache(
    path: Path, held_cell: str = HELD_CELL, farm_cell: str | None = None,
    forest_cell: str | None = None, block_units: bool = False,
) -> dict:  # fmt: skip
    """Stacks whose value encodes the row and the year (row * 10000 + year), uncompressed;
    two held-out arrays in `held_cell` (default: a cell with no training row).
    farm_cell puts every Ghana farm row into that one cell."""
    units, sources, groups, y = _rows()
    if farm_cell is not None:
        groups[sources == "ghana_farm"] = f"h3_{farm_cell}"
    if forest_cell is not None:
        groups[sources == "forest"] = f"h3_{forest_cell}"
    if block_units:  # 2 km block unit ids as the build writes them (forest:blk_<i>_<j>)
        fo = sources == "forest"
        units = units.astype(object)
        units[fo] = [f"forest:blk_{int(u.rsplit(':', 1)[1])}_7" for u in units[fo]]
        units = units.astype(str)
    n = len(y)
    X = np.zeros((n, len(YEARS), D), np.float32)
    X += (np.arange(n)[:, None, None] * 10000 + np.array(YEARS)[None, :, None]).astype(np.float32)
    n_c = int(y.sum())
    extra = {}
    if block_units:
        extra = {"forest_bg_holdout_units": np.array(["forest:blk_100_7", "forest:blk_0_7"]),
                 "forest_bg_holdout_groups": np.array(["forest_neg_c98", "forest_neg_c98"])}  # fmt: skip
    np.savez(
        path, cocoa_stack=X[:n_c], background_stack=X[n_c:], units=units, sources=sources,
        groups=groups, **extra,
        ghana_cocoa_holdout_units=np.array(["ghana_farm:1:999"]),
        ghana_cocoa_holdout_groups=np.array([f"ghana_pos_{held_cell}"]),
        ghana_bg_holdout_units=np.array(["ghana_point:0:999"]),
        ghana_bg_holdout_groups=np.array([f"ghana_neg_{held_cell}"]),
    )  # fmt: skip
    return {"X": X, "units": units, "sources": sources, "groups": groups, "y": y}


def setup() -> tw.TrainingSetup:
    return tw.TrainingSetup("b1-shares", REF, None)


def load(tmp_path: Path, max_rows: int | None = None) -> tuple[dict, tw.TrainingRows, Path]:
    cache = tmp_path / "c.npz"
    d = write_cache(cache)
    rows = tw.load_training_rows(cache, YEARS, TRAIN, setup(), chunk=17, max_rows=max_rows)
    return d, rows, cache


@pytest.mark.parametrize("max_rows", [None, 150])
def test_target_window_rows(tmp_path: Path, max_rows: int | None) -> None:
    d, rows, cache = load(tmp_path, max_rows)
    np.testing.assert_array_equal(d["units"][rows.cache_index], rows.units)
    cand, _ = u1.candidate_rows(rows.sources, rows.groups, ["ghana_farm", "ghana_point"])
    assert set(rows.sources[cand]) == {"ghana_farm", "ghana_point"}
    Xa = tw.load_window_rows(cache, YEARS, TARGET, rows.cache_index[cand], chunk=7)
    assert Xa.shape == (len(cand), len(TARGET) * D)
    src = rows.cache_index[cand]
    want = np.repeat(src[:, None] * 10000 + np.array(TARGET)[None, :], D, axis=1)
    np.testing.assert_array_equal(Xa, want.astype(np.float32))
    # the base rows hold the training window of the same rows
    base = rows.X[cand]
    np.testing.assert_array_equal(
        base, np.repeat(src[:, None] * 10000 + np.array(TRAIN)[None, :], D, axis=1)
    )
    with pytest.raises(ValueError, match="sorted"):
        tw.load_window_rows(cache, YEARS, TARGET, src[::-1])


def test_never_adds_heldout(tmp_path: Path) -> None:
    _, rows, cache = load(tmp_path)
    held_u, held_c = u1.heldout_keys(cache)
    assert held_c == {HELD_CELL}
    cand, cells = u1.candidate_rows(rows.sources, rows.groups, ["ghana_farm", "ghana_point"])
    u1.check_not_heldout(rows.units[cand], rows.groups[cand], held_u, held_c)
    for f in (0.01, 0.1, 0.5, 1.0):
        for s in (0, 1, 2):
            sel, drawn = u1.draw_added(rows.groups[cand], cells, f, s)
            assert not set(rows.units[cand[sel]]) & held_u
            assert set(rows.groups[cand[sel]]) == set(drawn)
            assert len(drawn) == round(f * len(cells))
            assert set(rows.sources[cand[sel]]) <= {"ghana_farm", "ghana_point"}
    # the ladder's draw: same cells for the same (f, seed)
    sel, drawn = u1.draw_added(rows.groups[cand], cells, 0.25, 1)
    assert set(drawn) == set(xt.ladder_cells(cells, 0.25, 1))
    # a cache whose held-out cell also holds Ghana training rows (and forest rows)
    bad = tmp_path / "bad.npz"
    write_cache(bad, held_cell="c3")
    hu, hc = u1.heldout_keys(bad)
    assert hc == {"c3"}
    assert (rows.groups[cand] == "h3_c3").any()
    with pytest.raises(SystemExit, match="held out"):
        u1.check_not_heldout(rows.units[cand], rows.groups[cand], hu, hc)
    # map negatives are candidates too, and checked the same way
    cand2, cells2 = u1.candidate_rows(
        rows.sources, rows.groups, ["ghana_farm", "ghana_point"], ["forest"]
    )
    np.testing.assert_array_equal(cells2, cells)
    fo = cand2[rows.sources[cand2] == "forest"]
    assert len(fo) > 0
    assert set(rows.groups[fo]) <= set(cells)
    with pytest.raises(SystemExit, match="held out"):
        u1.check_not_heldout(
            rows.units[fo], rows.groups[fo], hu, set(rq_cells(rows.groups[fo][:1]))
        )
    with pytest.raises(SystemExit, match="held out"):
        u1.check_not_heldout(rows.units[cand], rows.groups[cand], {rows.units[cand[0]]}, set())


LAB = ["ghana_farm", "ghana_point"]


def split(rows: tw.TrainingRows, reembed: str = "all") -> tuple:
    """(re-embedded positions, Ghana label positions, cells) as main() builds them."""
    re_src = u1.reembed_sources(rows.sources, LAB, reembed, ["forest"])
    cand, cells = u1.candidate_rows(rows.sources, rows.groups, LAB, re_src)
    lab = np.isin(rows.sources[cand], LAB)
    return cand[~lab], cand[lab], cells


def test_f0_and_source_weights(tmp_path: Path) -> None:
    """update_0 = the base rows with the main weights exactly; with copies every source
    keeps its reference share per class (renormalised over the present sources), and a
    row and its copy weigh the same."""
    _, rows, _ = load(tmp_path)
    re_pos, lab_pos, cells = split(rows)
    idx, is_added = u1.config_rows("update", len(rows.y), re_pos, lab_pos[:0], False)
    np.testing.assert_array_equal(idx, np.arange(len(rows.y)))
    assert not is_added.any()
    w0 = u1.source_weights(rows.y[idx], rows.sources[idx], rows.reference_shares)
    np.testing.assert_array_equal(w0, rows.weights())
    sel, _ = u1.draw_added(rows.groups[lab_pos], cells, 0.5, 0)
    for arm in ("update", "update_only"):
        idx, is_added = u1.config_rows(arm, len(rows.y), re_pos, lab_pos[sel], True)
        y, src = rows.y[idx], rows.sources[idx]
        w = u1.source_weights(y, src, rows.reference_shares)
        for c, cname in ((1, "cocoa"), (0, "background")):
            m = y == c
            assert w[m].mean() == pytest.approx(1.0)
            present = sorted(set(src[m]))
            tot = sum(rows.reference_shares[cname][q] for q in present)
            for q in present:
                got = w[m & (src == q)].sum() / w[m].sum()
                assert got == pytest.approx(rows.reference_shares[cname][q] / tot)
                assert np.ptp(w[m & (src == q)]) == pytest.approx(0)  # rows share equally
        rec = u1.weight_record(w, y, src, is_added)
        assert 0 < rec["target_cocoa_share_weighted"] < 1
        assert sum(rec["source_weight_shares"]["cocoa"].values()) == pytest.approx(1)
        if arm == "update":
            base_of = idx[is_added]
            np.testing.assert_allclose(w[is_added], w[base_of])  # copy = its base row
    assert u1.source_weights(rows.y, rows.sources, None) is None


def test_buffer_views_equal_concatenation(tmp_path: Path) -> None:
    """The buffer path (rows read into block 1, old labels into block 2, Ghana copies
    into block 3, views per config) gives the same rows as concatenating."""
    cache = tmp_path / "c.npz"
    write_cache(cache)
    ref = tw.load_training_rows(cache, YEARS, TRAIN, setup(), chunk=17)
    sizes = {}

    def extra(y_k: np.ndarray, src_k: np.ndarray) -> int:
        sizes["n_re"] = int((~np.isin(src_k, LAB)).sum())
        sizes["n_lab"] = int(np.isin(src_k, LAB).sum())
        return sizes["n_re"] + sizes["n_lab"]

    rows = tw.load_training_rows(cache, YEARS, TRAIN, setup(), chunk=17, extra_rows=extra)
    buf = rows.extra.pop("buffer")
    n = len(rows.y)
    np.testing.assert_array_equal(rows.X, ref.X)
    assert rows.X.base is buf or np.shares_memory(rows.X, buf)
    re_pos, lab_pos, cells = split(rows)
    assert len(re_pos) == sizes["n_re"]
    tw.load_window_rows(cache, YEARS, TARGET, rows.cache_index[re_pos], 7,
                        out=buf[n : n + len(re_pos)])  # fmt: skip
    X_re = tw.load_window_rows(cache, YEARS, TARGET, rows.cache_index[re_pos])
    X_lab = tw.load_window_rows(cache, YEARS, TARGET, rows.cache_index[lab_pos])
    for f, arm, reembed in ((0.0, "update", False), (0.0, "update", True), (0.25, "update", True),
                            (1.0, "update", True), (0.25, "update_only", True)):  # fmt: skip
        sel, _ = u1.draw_added(rows.groups[lab_pos], cells, f, 1)
        X = u1.buffer_view(buf, arm, n, len(re_pos), X_lab, sel, reembed)
        parts = ([ref.X] if arm == "update" else []) + ([X_re] if reembed else []) + [X_lab[sel]]
        np.testing.assert_array_equal(X, np.concatenate(parts))
        idx, _ = u1.config_rows(arm, n, re_pos, lab_pos[sel], reembed)
        assert len(idx) == len(X)
        assert np.shares_memory(X, buf)
    with pytest.raises(ValueError, match=r"broadcast|rows"):
        tw.fill_window([np.zeros((3, len(YEARS), D))], [None], YEARS, TARGET,
                       np.zeros((2, len(TARGET) * D)))  # fmt: skip


def test_folds_by_cell(tmp_path: Path) -> None:
    _, rows, _ = load(tmp_path)
    re_pos, lab_pos, cells = split(rows)
    sel, _ = u1.draw_added(rows.groups[lab_pos], cells, 1.0, 0)
    idx, is_added = u1.config_rows("update", len(rows.y), re_pos, lab_pos[sel], True)
    groups, y = rows.groups[idx], rows.y[idx]
    splits = cc.make_cv_splits(y, groups, "grouped", seed=0)
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(splits):
        fold[te] = k
    assert (fold >= 0).all()
    for g in np.unique(groups):
        assert len(np.unique(fold[groups == g])) == 1  # one cell, one fold
    added_pos = np.flatnonzero(is_added)
    np.testing.assert_array_equal(fold[added_pos], fold[idx[added_pos]])


def test_fpr_at_recall_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    n = 60
    score = np.round(rng.random(n), 1)  # ties
    y = (rng.random(n) < 0.4).astype(np.int8)
    cell = rng.integers(0, 12, n)
    W = rng.integers(0, 3, size=(5, 12))
    W[:, 0] += 1

    def brute(wrow: np.ndarray, t: float) -> tuple[float, float]:
        w = wrow[cell].astype(float)
        for thr in sorted(np.unique(score), reverse=True):
            call = score >= thr
            rec = (w * call * y).sum() / (w * y).sum()
            if rec >= t - 1e-12:
                return (w * call * (1 - y)).sum() / (w * (1 - y)).sum(), thr
        raise AssertionError

    out = u1.fpr_at_recall(score, y, cell, W, [0.9, 0.95], block=2)
    for b in range(len(W)):
        for t in (0.9, 0.95):
            if (W[b][cell] * y).sum() == 0 or (W[b][cell] * (1 - y)).sum() == 0:
                assert np.isnan(out[t]["fpr"][b])
                continue
            f, thr = brute(W[b], t)
            assert out[t]["fpr"][b] == pytest.approx(f)
            assert out[t]["threshold"][b] == thr
            assert out[t]["recall"][b] >= t - 1e-12


def test_main_plan_and_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main: configs per arm, fraction and seed, weight mode, target-window rows for the
    added part, references gh and gt4 (fits real lr heads; scoring stubbed)."""
    d, _, cache = load(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"class_weight": "balanced", "weighting": "b1-shares",
           "weighting_reference_shares": REF, "drop_train_classes": None,
           "dataset_cache": str(cache), "years": YEARS, "windows": ["2019-2021"], "seed": 0,
           "holdout_cells_sha256": "abc"}  # fmt: skip
    (run / "run_config.json").write_text(json.dumps(cfg))
    (run / "model_2019-2021_lr.meta.json").write_text(json.dumps(
        {"model": "lr", "mode": "concat", "years": TRAIN, "config_key": "2019-2021_lr"}))  # fmt: skip
    gt4 = tmp_path / "gt4"
    gt4.mkdir()
    (gt4 / "run_config.json").write_text(json.dumps({**cfg, "windows": ["2023-2025"]}))
    (gt4 / "model_2023-2025_lr.meta.json").write_text(json.dumps(
        {"model": "lr", "mode": "concat", "years": TARGET, "config_key": "2023-2025_lr"}))  # fmt: skip
    summ = {"reference_shares": {"lr": {"share": 0.3, "grid": 0.01}}, "data_paths": {}}
    res, gres = tmp_path / "res", tmp_path / "gres"
    for p in (res, gres):
        p.mkdir()
        (p / "rq1_eval_summary.json").write_text(json.dumps(summ))
    fits: dict = {}
    real_fit = xt.fit_config

    weights: dict = {}

    def spy_fit(name: str, head: str, X: np.ndarray, y: np.ndarray, *a: Any, **k: Any) -> tuple:
        fits[name] = X[:, 0].copy()
        weights[name] = a[4]
        return real_fit(name, head, X, y, *a, **k)

    scored: dict = {}

    def fake_score(models: dict, *a: Any, **k: Any) -> tuple:
        scored.update(models)
        assert k["windows"] == ("2023-2025",)
        return {}, {}

    monkeypatch.setattr(xt, "fit_config", spy_fit)
    monkeypatch.setattr(
        u1, "reference_model", lambda name, *a: {"pipe": None, "meta": {"arm": name}}
    )
    monkeypatch.setattr(u1.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(u1.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(u1.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", fake_score)
    out = tmp_path / "out"
    argv = ["--run", str(run), "--results", str(res), "--gt4-run", str(gt4), "--gt4-results",
            str(gres), "--out", str(out), "--heads", "lr", "--fractions", "0,0.1,0.25,1.0",
            "--seeds", "0,1", "--arms", "update,update_only", "--fit-update-0", "--base", "full",
            "--no-hansen"]  # fmt: skip
    u1.main(argv)
    want = {"update_0", "reembed_0", "update_10_s0", "update_10_s1", "update_25_s0",
            "update_25_s1", "update_100_s0", "update_only_10_s0", "update_only_10_s1",
            "update_only_25_s0", "update_only_25_s1", "update_only_100_s0"}  # fmt: skip
    assert set(fits) == want
    assert {k.split(":")[0] for k in scored} == want | {"gh", "target_only"}
    # reembed_0: every non-Ghana training row twice (training and target window), the
    # Ghana label rows once; a copy weighs as its base row (before the per-class rescale)
    re = fits["reembed_0"]
    n_base = len(d["y"])
    rid, yr = (re // 10000).astype(int), (re % 10000).astype(int)
    old = np.flatnonzero(~np.isin(d["sources"], ["ghana_farm", "ghana_point"]))
    fo = np.flatnonzero(d["sources"] == "forest")
    np.testing.assert_array_equal(np.sort(rid[yr == 2023]), old)
    np.testing.assert_array_equal(np.sort(rid[yr == 2019]), np.arange(n_base))
    np.testing.assert_array_equal(np.bincount(rid, minlength=n_base)[old], 2)
    w_re = weights["reembed_0"]
    np.testing.assert_allclose(w_re[n_base:], w_re[old])
    mre = scored["reembed_0:lr"]["meta"]
    assert mre["n_added_ghana_rows"] == 0
    assert mre["n_added_reembedded_rows"] == len(old)
    assert mre["added_cocoa_share"] == pytest.approx(d["y"][old].mean())
    assert mre["reembed"] == "all"
    assert mre["reembed_sources"] == ["coldci", "forest"]
    assert set(mre["reembed_label_epoch"]) == {"coldci", "forest"}
    # f = 0 is the main fit exactly: same rows, the main weights unchanged, same model
    rows = tw.load_training_rows(cache, YEARS, TRAIN, setup())
    np.testing.assert_array_equal(weights["update_0"], rows.weights())
    cost = __import__("compass_cost").CostLog(what="t")
    base, ib = real_fit("base", "lr", rows.X, rows.y, rows.groups, 0, cost, tmp_path,
                        rows.weights(), head_seed=0)  # fmt: skip
    m0 = __import__("joblib").load(out / "model_update_0_lr.joblib")
    np.testing.assert_array_equal(m0.predict_proba(rows.X), base.predict_proba(rows.X))
    assert scored["update_0:lr"]["meta"]["t_star"] == ib["t_star"]
    year = fits["update_0"] % 10000
    assert len(year) == n_base
    assert (year == 2019).all()
    up = fits["update_10_s0"]
    assert (up[:n_base] % 10000 == 2019).all()
    assert (up[n_base:] % 10000 == 2023).all()
    only = fits["update_only_25_s0"]
    np.testing.assert_array_equal(only, fits["update_25_s0"][n_base:])  # one draw, two arms
    meta = scored["update_25_s1:lr"]["meta"]
    assert meta["weight_mode"] == u1.WEIGHT_MODE
    assert (meta["arm"], meta["update_fraction"], meta["cell_seed"]) == ("update", 0.25, 1)
    assert meta["n_added_rows"] == len(fits["update_only_25_s1"])
    # every old label comes along in every rung
    assert scored["update_10_s0:lr"]["meta"]["n_added_by_source"]["forest"] == len(fo)
    m100 = scored["update_100_s0:lr"]["meta"]
    assert m100["n_added_rows"] == n_base  # f = 1: every training row, target window
    assert m100["added_cocoa_share"] == pytest.approx(d["y"].mean())
    assert m100["n_added_nodata"] == 0
    mj = json.loads((out / "model_update_10_s1_lr.meta.json").read_text())
    assert mj["weight_mode"] == u1.WEIGHT_MODE
    assert len(mj["cells"]) == mj["cells_drawn"] == 2
    doc = json.loads((out / "u1_result.json").read_text())
    assert (doc["target_window"], doc["weight_mode"]) == ("2023-2025", u1.WEIGHT_MODE)
    assert doc["candidate_reembedded_rows"] == len(old)
    # the re-embedded old labels give even the f = 0.1 update-only rungs both classes
    assert doc["skipped_configs"] == {}
    assert doc["reembed"] == "all"
    # the earlier variant: only the map negatives re-embedded
    fits.clear()
    u1.main([*argv, "--reembed", "map"])
    assert scored["reembed_0:lr"]["meta"]["n_added_by_source"] == {"forest": len(fo)}
    fits.clear()
    u1.main([*argv, "--reembed", "none", "--arms", "update", "--fractions", "0"])
    assert set(fits) == {"update_0"}
    # a held-out cell holding training map negatives is refused
    (tmp_path / "bad").mkdir()
    bad = tmp_path / "bad" / "c.npz"  # the run's cache name
    write_cache(bad, held_cell="c50", forest_cell="c50")
    with pytest.raises(SystemExit, match="held out"):
        u1.main([*argv, "--cache", str(bad)])
    # refusals: a target window of another length, a GT4 run on another cache
    with pytest.raises(SystemExit, match="target-window"):
        u1.main([*argv, "--target-window", "2024-2025"])
    (gt4 / "run_config.json").write_text(json.dumps({**cfg, "holdout_cells_sha256": "zzz"}))
    with pytest.raises(SystemExit, match="held-out cells"):
        u1.main(argv)
    # an update-only rung with one class is skipped, not fitted
    (gt4 / "run_config.json").write_text(json.dumps({**cfg, "windows": ["2023-2025"]}))
    fits.clear()
    u1.main([*argv, "--added-sources", "ghana_farm", "--arms", "update_only",
             "--reembed", "none"])  # fmt: skip
    assert not fits
    doc = json.loads((out / "u1_result.json").read_text())
    assert "classes" in doc["skipped_configs"]["update_only_25_s0"]
    monkeypatch.setattr(sys, "argv", ["u1"])
    with pytest.raises(SystemExit):
        u1.main(["--run", str(run), "--results", str(res), "--gt4-run", str(gt4)])


def test_folds_ok_and_failing_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_heads: Any
) -> None:
    """All Ghana cocoa in one cell: the update-only rungs leave folds without cocoa and
    are skipped with the reason (xgb and lr); a fit that raises is recorded and the run
    goes on."""
    cache = tmp_path / "c.npz"
    write_cache(cache, farm_cell="c0")
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"class_weight": "balanced", "weighting": "b1-shares",
           "weighting_reference_shares": REF, "drop_train_classes": None,
           "dataset_cache": str(cache), "years": YEARS, "windows": ["2019-2021"], "seed": 0}  # fmt: skip
    (run / "run_config.json").write_text(json.dumps(cfg))
    for h in ("lr", "xgb"):
        (run / f"model_2019-2021_{h}.meta.json").write_text(json.dumps(
            {"model": h, "mode": "concat", "years": TRAIN, "config_key": f"2019-2021_{h}"}))  # fmt: skip
    res = tmp_path / "res"
    res.mkdir()
    (res / "rq1_eval_summary.json").write_text(json.dumps(
        {"reference_shares": {h: {"share": 0.3} for h in ("lr", "xgb")}, "data_paths": {}}))  # fmt: skip
    y = np.r_[np.ones(10), np.zeros(10)]
    g = np.r_[["a"] * 10, [f"g{i}" for i in range(10)]]
    assert "one class" in u1.folds_ok(y, g, 0)
    real_fit = xt.fit_config
    fitted: list = []

    def fit(name: str, head: str, *a: Any, **k: Any) -> tuple:
        if name == "update_25_s0" and head == "lr":
            raise RuntimeError("boom")
        fitted.append((name, head))
        return real_fit(name, head, *a, **k)

    scored: dict = {}
    monkeypatch.setattr(xt, "fit_config", fit)
    monkeypatch.setattr(u1, "reference_model", lambda name, *a: {"pipe": None, "meta": {}})
    monkeypatch.setattr(u1.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(u1.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(u1.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", lambda m, *a, **k: scored.update(m) or ({}, {}))
    out = tmp_path / "out"
    u1.main(["--run", str(run), "--results", str(res), "--out", str(out), "--heads", "lr,xgb",
             "--fractions", "0.25,1.0", "--seeds", "0", "--n-jobs", "1",
             "--arms", "update,update_only", "--base", "full", "--no-hansen",
             "--reembed", "none"])  # fmt: skip
    doc = json.loads((out / "u1_result.json").read_text())
    sk = doc["skipped_configs"]
    assert "one class" in sk["update_only_25_s0"]
    assert "one class" in sk["update_only_100_s0"]
    assert sk["update_25_s0:lr"].startswith("fit failed: RuntimeError")
    assert not any(n.startswith("update_only") for n, _ in fitted)
    assert ("update_25_s0", "xgb") in fitted
    assert "update_25_s0:xgb" in scored
    assert "update_25_s0:lr" not in scored

    # running out of memory stops the run (never a skipped config)
    def oom(*a: Any, **k: Any) -> tuple:
        raise MemoryError("no room")

    monkeypatch.setattr(xt, "fit_config", oom)
    with pytest.raises(MemoryError):
        u1.main(["--run", str(run), "--results", str(res), "--out", str(out), "--heads", "lr",
                 "--fractions", "1.0", "--reembed", "none", "--no-hansen", "--base", "full"])  # fmt: skip


def test_score_configs_with_on_eval(tmp_path: Path) -> None:
    """score_configs for real on a synthetic holdout: the on_eval blocks (site FPR at the
    target recalls, background-class FPR) and their paired deltas."""
    import compass_cost
    import h3
    import rq1_eval

    rng = np.random.default_rng(0)
    cells = [h3.latlng_to_cell(6.0 + 0.3 * i, -2.0, 6) for i in range(8)]

    def comp(n_u: int, n_px: int, c: int, cls: list[str]) -> tuple:
        units = np.repeat([f"u{c}_{i}" for i in range(n_u)], n_px)
        cl = np.repeat([cls[i % len(cls)] for i in range(n_u)], n_px)
        ce_ = np.repeat([cells[i % len(cells)] for i in range(n_u)], n_px)
        X = rng.normal(size=(len(units), len(YEARS), D)).astype(np.float32) + 0.8 * c
        src = np.repeat(["ghana_farm" if c else "ghana_point"], len(units))
        return X, {"units": units, "sources": src, "cells": ce_.astype(object), "cls": cl}

    Xc, mc = comp(24, 3, 1, ["cocoa"])
    Xb, mb = comp(24, 1, 0, ["Rubber", "Forest"])
    hold = rq1_eval.Holdout(X={"ghana_cocoa_holdout": Xc, "ghana_bg_holdout": Xb},
                            meta={"ghana_cocoa_holdout": mc, "ghana_bg_holdout": mb},
                            years=YEARS)  # fmt: skip
    sets, _, _ = rq1_eval.build_sets(hold, 40, 0)
    sets = {k: v for k, v in sets.items() if k == "ghana"}
    np.savez(tmp_path / "aoi.npz", embeddings=rng.normal(size=(300, len(YEARS), D)),
             years=np.array(YEARS))  # fmt: skip
    aoi = rq1_eval.AoiSample(tmp_path / "aoi.npz")
    Xt = rng.normal(size=(200, len(TARGET) * D))
    yt = (rng.random(200) < 0.5).astype(int)
    Xt[yt == 1] += 0.8
    models = {}
    for name, noise in (("a", 0.0), ("gh", 2.0)):
        pipe = xt.make_pipe("lr", 0).fit(Xt + noise * rng.normal(size=Xt.shape), yt)
        models[f"{name}:lr"] = {"pipe": pipe, "meta": {"t_star": 0.5}}

    def on_eval(ev: Any, s: Any, p: np.ndarray) -> None:
        u1.add_fpr_at_recall(ev, s, p, [0.9, 0.95])
        u1.add_background_fpr(ev, s)

    cost = compass_cost.CostLog(what="t")
    configs, evals = xt.score_configs(
        models, hold, sets, aoi, {"lr": {"share": 0.3}}, 0.01, cost, tmp_path, YEARS, 1000,
        windows=("2023-2025",), on_eval=on_eval,
    )  # fmt: skip
    xt.add_deltas(configs, evals, sets, reference="gh", windows=("2023-2025",))
    a = configs["a:lr"]["windows"]["2023-2025"]["sets"]["ghana"]
    g = configs["gh:lr"]["windows"]["2023-2025"]["sets"]["ghana"]
    far_a, far_g = a["summary"]["fpr_at_recall"], g["summary"]["fpr_at_recall"]
    d90 = a["delta_vs_gh"]["delta"]["fpr_at_recall"]["unit_mean"]["recall_90"]
    want = far_a["recall_90"]["point"]["fpr"] - far_g["recall_90"]["point"]["fpr"]
    assert d90["point"] == pytest.approx(want)
    assert d90["ci95"][0] <= d90["ci95"][1]
    assert far_a["recall_90"]["point"]["recall"] >= 0.9
    bg = a["summary"]["fpr_by_background_class"]
    assert bg["classes"] == ["Forest", "Rubber"]
    lvl = bg["unit_level"]
    for op in ("own_t_star", "matched_area"):
        for c in ("Forest", "Rubber"):
            assert 0 <= bg[op][lvl][c]["point"] <= 1
    # background-class FPR deltas come from evaluate's per_class blocks
    per = a["delta_vs_gh"]["delta"]["operating_points"]["own_t_star"]["pixel"]["per_class"]
    assert set(per) >= {"Forest", "Rubber"}
    assert (tmp_path / "units_a_lr_2023-2025.parquet").exists()


def _unit_index(u: str) -> int:
    """'forest:0:3' -> 3, 'forest:blk_3_7' -> 3."""
    tail = u.split(":", 1)[1]
    return int(tail.rsplit("_", 2)[1]) if tail.startswith("blk_") else int(u.rsplit(":", 1)[1])


def fake_country(units: np.ndarray, sources: np.ndarray) -> tuple:
    """row_country stand-in: CIV labels civ, Ghana labels ghana, forest blocks by index
    (i % 3: 0 civ, 1 ghana, 2 neither)."""
    out = np.full(len(units), "none", dtype=object)
    out[np.isin(sources, ["coldci", "cssvd"])] = "civ"
    out[np.isin(sources, LAB)] = "ghana"
    fo = np.flatnonzero(np.asarray(sources) == "forest")
    out[fo] = np.array(["civ", "ghana", "none"], dtype=object)[
        [_unit_index(u) % 3 for u in np.asarray(units)[fo].tolist()]
    ]
    return out, {}


def _run_dirs(tmp_path: Path, cache: Path) -> tuple[Path, Path]:
    run = tmp_path / "run"
    run.mkdir()
    cfg = {"class_weight": "balanced", "weighting": "b1-shares",
           "weighting_reference_shares": REF, "drop_train_classes": None,
           "dataset_cache": str(cache), "years": YEARS, "windows": ["2019-2021"], "seed": 0}  # fmt: skip
    (run / "run_config.json").write_text(json.dumps(cfg))
    (run / "model_2019-2021_lr.meta.json").write_text(json.dumps(
        {"model": "lr", "mode": "concat", "years": TRAIN, "config_key": "2019-2021_lr"}))  # fmt: skip
    res = tmp_path / "res"
    res.mkdir()
    (res / "rq1_eval_summary.json").write_text(json.dumps(
        {"reference_shares": {"lr": {"share": 0.3}}, "data_paths": {}}))  # fmt: skip
    return run, res


def test_base_no_ghana_hansen_and_oof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default base without the Ghana labels; the Hansen filter drops forest copies with
    loss (base rows keep them); OOF files per config; Ghana counts."""
    from types import SimpleNamespace

    d, _, cache = load(tmp_path)
    run, res = _run_dirs(tmp_path, cache)
    n = len(d["y"])
    coords = tmp_path / "coords.npz"
    np.savez(coords, train_lon=np.arange(n, dtype=float), train_lat=np.zeros(n))
    monkeypatch.setattr(u1.cc, "hansen_loss_after", lambda lon, lat, a, b, w: lon % 2 == 0)
    monkeypatch.setattr(xt, "row_country", fake_country)
    fits: dict = {}
    real_fit = xt.fit_config

    def spy(name: str, head: str, X: np.ndarray, *a: Any, **k: Any) -> tuple:
        fits[name] = X[:, 0].copy()
        return real_fit(name, head, X, *a, **k)

    hold = SimpleNamespace(X={}, meta={}, nodata_rows={}, years=YEARS)
    monkeypatch.setattr(xt, "fit_config", spy)
    monkeypatch.setattr(u1, "reference_model", lambda name, *a: {"pipe": None, "meta": {}})
    monkeypatch.setattr(u1.rq1_eval, "load_holdout", lambda *a, **k: hold)
    monkeypatch.setattr(u1.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(u1.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", lambda m, *a, **k: ({}, {}))
    out = tmp_path / "out"
    argv = ["--run", str(run), "--results", str(res), "--out", str(out), "--heads", "lr",
            "--fractions", "0.25,1.0", "--seeds", "0,1", "--map-coords", str(coords),
            "--fit-update-0"]  # fmt: skip
    u1.main(argv)
    assert set(fits) == {"update_0", "reembed_0", "update_25_s0", "update_25_s1", "update_100_s0"}
    country = fake_country(d["units"], d["sources"])[0]
    civ = country == "civ"
    rid0 = (fits["update_0"] // 10000).astype(int)
    np.testing.assert_array_equal(rid0, np.flatnonzero(civ))  # XG's ladder_0 rows
    re = fits["reembed_0"]
    rid, yr = (re // 10000).astype(int), (re % 10000).astype(int)
    np.testing.assert_array_equal(np.sort(rid[yr == 2019]), np.flatnonzero(civ))
    lost = (d["sources"] == "forest") & (np.arange(n) % 2 == 0)
    np.testing.assert_array_equal(np.sort(rid[yr == 2023]), np.flatnonzero(civ & ~lost))
    # f = 1: every Ghana row (labels and Ghana blocks) in the target window only
    up = fits["update_100_s0"]
    rid1, yr1 = (up // 10000).astype(int), (up % 10000).astype(int)
    assert not set(np.flatnonzero(country == "ghana")) & set(rid1[yr1 == 2019])
    assert set(np.flatnonzero(country == "ghana")) <= set(rid1[yr1 == 2023])
    assert not set(np.flatnonzero(country == "none")) & set(rid1)
    doc = json.loads((out / "u1_result.json").read_text())
    assert doc["base"] == "no-ghana"
    assert doc["hansen_filter"]["applied"]
    assert doc["hansen_filter"]["reembedded_dropped"] == {"forest": int((lost & civ).sum())}
    assert "renorm_by_source" in doc["comparison_with_rq3_ladder"]
    assert "RESTRICT" in doc["comparison_with_rq3_ladder"]
    assert doc["hansen_filter"]["heldout_dropped"] == {}
    # OOF of every config
    z = np.load(out / "oof" / "update_25_s0_lr.npz")
    assert set(z.files) >= {"oof", "y", "weights", "groups", "fold", "source", "t_star"}
    assert len(z["oof"]) == len(fits["update_25_s0"]) == len(z["source"])
    assert (z["fold"] >= 0).all()
    assert np.isfinite(z["oof"]).all()
    meta = json.loads((out / "model_update_100_s0_lr.meta.json").read_text())
    assert meta["ghana_polygons"] == len(set(d["units"][d["sources"] == "ghana_farm"]))
    assert meta["ghana_points"] == len(set(d["units"][d["sources"] == "ghana_point"]))
    assert meta["ghana_cells"] == meta["cells_drawn"]
    assert meta["oof_path"].endswith("update_100_s0_lr.npz")
    # without coordinates the block mode needs 2 km block unit ids
    with pytest.raises(ValueError, match="2 km block"):
        u1.main([a for a in argv if a not in ("--map-coords", str(coords))])


def test_hansen_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    ly = np.array([-1, 0, 20, 21, 24, 25])
    got = u1.cc.hansen_loss_after(np.zeros(6), np.zeros(6), 2021, 2025, lossyear=ly)
    np.testing.assert_array_equal(got, [False, False, False, True, True, True])
    hold = SimpleNamespace(
        X={"forest_bg_holdout": np.zeros((4, len(YEARS), D)),
           "ghana_bg_holdout": np.zeros((2, len(YEARS), D))},
        meta={"forest_bg_holdout": {"units": np.array(list("abcd")),
                                    "cls": np.array(["forest"] * 4)},
              "ghana_bg_holdout": {"units": np.array(list("xy")),
                                   "cls": np.array(["Rubber"] * 2)}},
        nodata_rows={}, years=YEARS,
    )  # fmt: skip
    coords = {"forest_bg_holdout_lon": np.array([0.0, 1, 2, np.nan]),
              "forest_bg_holdout_lat": np.zeros(4)}  # fmt: skip
    monkeypatch.setattr(u1.cc, "hansen_loss_after", lambda lon, lat, a, b, w: lon >= 1)
    counts = u1.hansen_filter_holdout(hold, coords, 2021, 2025, 1, 10)
    assert counts == {"forest_bg_holdout": 2}
    np.testing.assert_array_equal(hold.meta["forest_bg_holdout"]["units"], ["a", "d"])
    assert len(hold.X["ghana_bg_holdout"]) == 2
    del hold.X["forest_bg_holdout"]
    hold.X["worldcover_bg_holdout"] = np.zeros((1, len(YEARS), D))
    with pytest.raises(SystemExit, match="worldcover"):
        u1.hansen_filter_holdout(hold, coords, 2021, 2025, 1, 10)


def test_compact_counts_and_min_max() -> None:
    buf = np.arange(20, dtype=np.float32).reshape(10, 2)
    keep = np.array([1, 2, 5, 9])
    want = buf[keep].copy()
    assert u1.compact_rows(buf, keep, chunk=3) == 4
    np.testing.assert_array_equal(buf[:4], want)
    c = u1.ghana_counts(np.array(["f1", "f1", "f2", "p1", "x"]),
                        np.array(["ghana_farm"] * 3 + ["ghana_point", "coldci"]),
                        np.array(["c1", "c1", "c2", "c2", "c9"]))  # fmt: skip
    assert c == {"ghana_rows": 4, "ghana_units": 3, "ghana_polygons": 2, "ghana_points": 1,
                 "ghana_cells": 2}  # fmt: skip

    def cfg(f: float, auc: float, fpr: float) -> dict:
        sm = {"primary_level": "unit_vote",
              "threshold_free": {"unit_mean": {"point": {"auroc": auc}},
                                 "pixel": {"point": {"auroc": auc}}},
              "operating_points": {"own_t_star": {"unit_vote": {"point": {"recall": 0.9,
                                                                           "fpr": fpr}}}},
              "fpr_at_recall": {"recall_90": {"point": {"fpr": fpr}}}}  # fmt: skip
        return {"arm": "update", "update_fraction": f,
                "windows": {"2023-2025": {"sets": {"ghana": {"summary": sm}}}}}  # fmt: skip

    mm = u1.min_max_over_seeds(
        {"update_25_s0:xgb": cfg(0.25, 0.9, 0.2), "update_25_s1:xgb": cfg(0.25, 0.8, 0.3),
         "reembed_0:xgb": cfg(0.0, 0.5, 0.5)},
        "2023-2025", [0.9],
    )  # fmt: skip
    g = mm["update:xgb:0.25"]
    assert g["configs"] == ["update_25_s0", "update_25_s1"]
    assert g["ghana"]["site_auroc"] == [0.8, 0.9]
    assert g["ghana"]["site_fpr_at_recall_90"] == [0.2, 0.3]
    assert len(mm) == 1


def fake_block_loss(bi: np.ndarray, bj: np.ndarray, a: int, b: int) -> tuple:
    """Loss share 20 % for even i, 5 % for odd i divisible by 3, else 0."""
    share = np.where(bi % 2 == 0, 0.2, np.where(bi % 3 == 0, 0.05, 0.0))
    return np.full(len(bi), 100), (share * 100).astype(int), share


def test_hansen_block_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block proxy (default without --map-coords): forest copies of blocks with loss share
    >= 1 % are dropped, the base rows keep them; sensitivity "any loss" is recorded; the
    held-out map-derived blocks are filtered the same way."""
    from types import SimpleNamespace

    cache = tmp_path / "c.npz"
    d = write_cache(cache, block_units=True)
    run, res = _run_dirs(tmp_path, cache)
    monkeypatch.setattr(u1.cc, "hansen_block_loss", fake_block_loss)
    monkeypatch.setattr(xt, "row_country", fake_country)
    fits: dict = {}
    real_fit = xt.fit_config

    def spy(name: str, head: str, X: np.ndarray, *a: Any, **k: Any) -> tuple:
        fits[name] = X[:, 0].copy()
        return real_fit(name, head, X, *a, **k)

    hold = SimpleNamespace(
        X={"forest_bg_holdout": np.zeros((2, len(YEARS), D))},
        meta={"forest_bg_holdout": {"units": np.array(["forest:blk_100_7", "forest:blk_1_7"]),
                                    "sources": np.array(["forest", "forest"]),
                                    "cls": np.array(["forest", "forest"])}},
        nodata_rows={}, years=YEARS,
    )  # fmt: skip
    monkeypatch.setattr(xt, "fit_config", spy)
    monkeypatch.setattr(u1, "reference_model", lambda name, *a: {"pipe": None, "meta": {}})
    monkeypatch.setattr(u1.rq1_eval, "load_holdout", lambda *a, **k: hold)
    monkeypatch.setattr(u1.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(u1.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", lambda m, *a, **k: ({}, {}))
    out = tmp_path / "out"
    u1.main(["--run", str(run), "--results", str(res), "--out", str(out), "--heads", "lr",
             "--fractions", "1.0"])  # fmt: skip
    fo_all = np.flatnonzero(d["sources"] == "forest")
    bi_all = np.array([int(u.split("_")[1]) for u in d["units"][fo_all]])
    fo, bi = fo_all[bi_all % 3 == 0], bi_all[bi_all % 3 == 0]  # the base (civ) blocks
    lost = fo[bi % 2 == 0]
    re = fits["reembed_0"]
    rid, yr = (re // 10000).astype(int), (re % 10000).astype(int)
    assert set(lost) <= set(rid[yr == 2019])  # base rows keep them
    assert not set(lost) & set(rid[yr == 2023])  # copies dropped
    assert set(fo[bi % 2 == 1]) <= set(rid[yr == 2023])
    # Ghana blocks of the rung: 20 % loss dropped, the rest added in the target window
    gh_fo, gh_bi = fo_all[bi_all % 3 == 1], bi_all[bi_all % 3 == 1]
    up = fits["update_100_s0"]
    rid1, yr1 = (up // 10000).astype(int), (up % 10000).astype(int)
    assert not set(gh_fo[gh_bi % 2 == 0]) & set(rid1)
    assert set(gh_fo[gh_bi % 2 == 1]) <= set(rid1[yr1 == 2023])
    doc = json.loads((out / "u1_result.json").read_text())
    h = doc["hansen_filter"]
    assert h["mode"] == "block"
    assert h["block_min_share"] == 0.10
    r = h["reembedded"]["forest"]
    assert r["blocks"] == len(set(bi))
    assert r["blocks_dropped"] == len(set(bi[bi % 2 == 0]))
    assert r["rows_dropped"] == len(lost)
    assert r["sensitivity_any_loss"]["rows"] == len(fo)  # every civ block (i % 3 == 0) has loss
    assert h["ghana_blocks"]["forest"]["rows_dropped"] == int((gh_bi % 2 == 0).sum())
    assert r["loss_share"]["max"] == pytest.approx(0.2)
    # the held-out arrays are never filtered in place (the thresholds are separate sets)
    assert len(hold.meta["forest_bg_holdout"]["units"]) == 2


def test_hansen_eval_sets(tmp_path: Path) -> None:
    """map_derived at several block thresholds without refitting: one set per threshold,
    its pixel mask, kept counts; score_configs scores the subset."""
    import compass_cost
    import h3
    import rq1_eval

    rng = np.random.default_rng(1)
    cells = [h3.latlng_to_cell(6.0 + 0.3 * i, -2.0, 6) for i in range(6)]
    units = np.repeat([f"forest:blk_{i}_7" for i in range(6)], 3)  # i = 0..5
    X = rng.normal(size=(len(units), len(YEARS), D)).astype(np.float32)
    meta = {"units": units, "sources": np.repeat("forest", len(units)),
            "cells": np.repeat(cells, 3).astype(object), "cls": np.repeat("forest", len(units))}  # fmt: skip
    hold = rq1_eval.Holdout(X={"forest_bg_holdout": X}, meta={"forest_bg_holdout": meta},
                            years=YEARS)  # fmt: skip
    shares = u1.unit_block_shares(units, 2021, 2024, block_loss=fake_block_loss)
    sets, rec = u1.hansen_eval_sets(hold, shares, [0, 0.01, 0.1], 30, 0)
    assert set(sets) == {"map_derived_h01", "map_derived_h10"}
    # i even: 20 % (dropped at 1 % and 10 %); i = 3: 5 % (dropped at 1 % only)
    np.testing.assert_array_equal(
        sets["map_derived_h01"].pixel_mask, np.repeat([0, 1, 0, 0, 0, 1], 3) == 1
    )
    np.testing.assert_array_equal(
        sets["map_derived_h10"].pixel_mask, np.repeat([0, 1, 0, 1, 0, 1], 3) == 1
    )
    assert rec["map_derived"]["components"]["forest_bg_holdout"]["forest"]["rows_dropped"] == 0
    r10 = rec["map_derived_h10"]["components"]["forest_bg_holdout"]["forest"]
    assert (r10["blocks"], r10["blocks_dropped"], r10["rows_dropped"]) == (6, 3, 9)
    # score_configs takes the subset of the probabilities
    pipe = xt.make_pipe("lr", 0).fit(
        rng.normal(size=(40, len(TARGET) * D)), np.r_[np.zeros(20), np.ones(20)]
    )
    np.savez(
        tmp_path / "aoi.npz", embeddings=rng.normal(size=(50, len(YEARS), D)), years=np.array(YEARS)
    )
    aoi = rq1_eval.AoiSample(tmp_path / "aoi.npz")
    configs, _ = xt.score_configs({"a:lr": {"pipe": pipe, "meta": {"t_star": 0.5}}}, hold, sets, aoi,
                                  {"lr": {"share": 0.3}}, 0.01, compass_cost.CostLog(what="t"),
                                  tmp_path, YEARS, 100, windows=("2023-2025",))  # fmt: skip
    comp = configs["a:lr"]["windows"]["2023-2025"]["sets"]["map_derived_h10"]["summary"][
        "composition"
    ]
    assert "9" in json.dumps(comp)


def test_hansen_block_loss_on_a_raster(tmp_path: Path) -> None:
    """cc.hansen_block_loss on a synthetic 0.00025 deg raster: per 2 km block the share of
    land pixels with loss in the years, ignoring water and other years."""
    import rasterio
    from rasterio.transform import from_origin

    bd = u1.cc.BLOCK_DEG
    res = 0.00025
    npx = round(bd / res)  # 72 pixels per block side
    left, top = 10 * bd, 3 * bd  # blocks i 10..11, j 1..2
    ly = np.zeros((2 * npx, 2 * npx), np.uint8)
    dm = np.ones_like(ly)
    # block (10, 2) = top-left: 36 px lost in 2022, 10 px lost in 2019 (outside the years)
    ly[0, :36] = 22
    ly[1, :10] = 19
    # block (11, 1) = bottom-right: half water, all land pixels lost in 2024
    dm[npx:, npx + npx // 2 :] = 2
    ly[npx:, npx : npx + npx // 2] = 24
    tr = from_origin(left, top, res, res)
    paths = {}
    for name, arr in (("lossyear", ly), ("datamask", dm)):
        pth = tmp_path / f"{name}.tif"
        with rasterio.open(pth, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                           count=1, dtype="uint8", crs="EPSG:4326", transform=tr) as dst:  # fmt: skip
            dst.write(arr, 1)
        paths[name] = [pth]
    n_land, n_loss, share = u1.cc.hansen_block_loss(
        np.array([10, 11, 10, 11, 50]), np.array([2, 1, 1, 2, 2]), 2021, 2024, paths=paths
    )
    np.testing.assert_array_equal(n_land, [npx * npx, npx * npx // 2, npx * npx, npx * npx, 0])
    np.testing.assert_array_equal(n_loss, [36, npx * npx // 2, 0, 0, 0])
    assert share[0] == pytest.approx(36 / npx**2)
    assert share[1] == pytest.approx(1.0)
    assert np.isnan(share[4])
    i, j = u1.cc.block_index(np.array(["forest:blk_-3_5", "worldcover:cblk_4_-1"]))
    np.testing.assert_array_equal(i, [-3, 4])
    np.testing.assert_array_equal(j, [5, -1])


def test_base_and_rungs_equal_xg_ladder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the real row_country (block centre in a country geometry; here boxes): U1's
    base rows are XG's ladder_0 rows and a rung adds exactly XG's rung rows beyond
    ladder_0 (as a set), in the target window only."""
    from shapely.geometry import box

    bd = u1.cc.BLOCK_DEG
    monkeypatch.setitem(u1.cc._COUNTRY_GEOM_CACHE, "civ", box(0, 0, 2 * bd, 1))
    monkeypatch.setitem(u1.cc._COUNTRY_GEOM_CACHE, "gha", box(2 * bd, 0, 4 * bd, 1))
    cache = tmp_path / "c.npz"
    d = write_cache(cache, block_units=True)  # forest blk_0..5: 0,1 civ; 2,3 gha; 4,5 none
    run, res = _run_dirs(tmp_path, cache)
    country, counts = xt.row_country(d["units"], d["sources"])
    assert counts["blocks_none"] == 2
    fits: dict = {}
    real_fit = xt.fit_config

    def spy(name: str, head: str, X: np.ndarray, *a: Any, **k: Any) -> tuple:
        fits[name] = X[:, 0].copy()
        return real_fit(name, head, X, *a, **k)

    monkeypatch.setattr(xt, "fit_config", spy)
    monkeypatch.setattr(u1, "reference_model", lambda name, *a: {"pipe": None, "meta": {}})
    monkeypatch.setattr(u1.rq1_eval, "load_holdout", lambda *a, **k: "hold")
    monkeypatch.setattr(u1.rq1_eval, "build_sets", lambda *a, **k: ({}, {}, []))
    monkeypatch.setattr(u1.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(xt, "score_configs", lambda m, *a, **k: ({}, {}))
    u1.main(["--run", str(run), "--results", str(res), "--out", str(tmp_path / "out"),
             "--heads", "lr", "--fractions", "0.25", "--seeds", "0", "--fit-update-0",
             "--no-hansen"])  # fmt: skip
    ladder_0 = country == "civ"
    np.testing.assert_array_equal((fits["update_0"] // 10000).astype(int), np.flatnonzero(ladder_0))
    cells = np.unique(d["groups"][np.isin(d["sources"], list(xt.GHANA_SOURCES))])
    rung = xt.ladder_rung_mask(country, d["groups"], xt.ladder_cells(cells, 0.25, 0))
    up = fits["update_25_s0"]
    rid, yr = (up // 10000).astype(int), (up % 10000).astype(int)
    base_ids = set(np.flatnonzero(ladder_0))
    np.testing.assert_array_equal(np.sort(rid[yr == 2019]), np.flatnonzero(ladder_0))
    added_ghana = set(rid[yr == 2023]) - base_ids
    assert added_ghana == set(np.flatnonzero(rung & ~ladder_0))
    assert set(rid[yr == 2023]) & base_ids == base_ids  # the base re-embedded
