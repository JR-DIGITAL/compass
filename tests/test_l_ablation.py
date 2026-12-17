"""scripts/l_ablation.py and the x2_transfer.py weight / n_jobs hooks on synthetic data."""

import contextlib
import json
import sys
from pathlib import Path

import compass_common as cc
import l_ablation as la
import numpy as np
import pytest
import training_window as tw
import x2_transfer as xt

YEARS = [2019, 2020, 2021, 2022]
TRAIN = [2019, 2020, 2021]
D = 3
UNWEIGHTED = tw.TrainingSetup("none", None, None)


def _rows() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """units, sources, groups, y of a small training set (cocoa rows first), rows of a
    unit contiguous like the raster-order extraction."""
    spec = [  # (source, class, n units, rows per unit)
        ("coldci", 1, 20, 12),
        ("ghana_farm", 1, 40, 5),
        ("cssvd", 1, 6, 30),
        ("coldci", 0, 20, 10),
        ("ghana_point", 0, 30, 1),
        ("forest", 0, 8, 25),
        ("worldcover", 0, 8, 25),
    ]
    units, sources, groups, y = [], [], [], []
    for src, c, n_u, n_px in sorted(spec, key=lambda r: -r[1]):
        for i in range(n_u):
            uid = f"{src}:{c}:{i}"
            units += [uid] * n_px
            sources += [src] * n_px
            groups += [f"cell{(i * 7 + c) % 15}"] * n_px
            y += [c] * n_px
    return np.array(units), np.array(sources), np.array(groups), np.array(y, np.int8)


def write_cache(path: Path, compressed: bool = False, seed: int = 0) -> dict:
    units, sources, groups, y = _rows()
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(y), len(YEARS), D)).astype(np.float32)
    X[y == 1] += 0.8
    n_c = int(y.sum())
    arrays = {
        "cocoa_stack": X[:n_c],
        "background_stack": X[n_c:],
        "units": units,
        "sources": sources,
        "groups": groups,
    }
    (np.savez_compressed if compressed else np.savez)(path, **arrays)
    return {"X": X, "units": units, "sources": sources, "groups": groups, "y": y}


@pytest.mark.parametrize("compressed", [False, True])
def test_load_training_window_matches_x2(tmp_path: Path, compressed: bool) -> None:
    cache = tmp_path / "cache.npz"
    write_cache(cache, compressed)
    assert (la.npz_member(cache, "cocoa_stack") is None) is compressed
    rows = tw.load_training_rows(cache, YEARS, TRAIN, UNWEIGHTED, chunk=50)
    got = (rows.X, rows.units, rows.sources, rows.groups, rows.y)
    ref = xt.load_training(cache, YEARS, TRAIN, None, 0)
    for a, b in zip(got, ref, strict=True):
        np.testing.assert_array_equal(a, b)
    assert got[0].dtype == np.float32
    assert got[0].shape[1] == len(TRAIN) * D
    assert la.stack_rows(cache, "cocoa_stack") == int(got[4].sum())


def test_reference_composition(tmp_path: Path) -> None:
    cache = tmp_path / "cache.npz"
    d = write_cache(cache)
    doc = la.reference_composition(cache)
    assert doc["rows"]["cocoa"] == {"coldci": 240, "cssvd": 180, "ghana_farm": 200}
    assert doc["units"]["background"]["forest"] == 8
    assert doc["n_rows"] == len(d["y"])
    for cname in ("cocoa", "background"):
        assert sum(doc["shares"][cname].values()) == pytest.approx(1.0)
    assert doc["shares"]["cocoa"]["cssvd"] == pytest.approx(180 / 620)


def test_share_mask_per_source_and_class() -> None:
    units, sources, _, y = _rows()
    u = la.Units(units, sources, y)
    m05, kept = la.share_mask(u, 0.25, seed=0)
    assert kept["cocoa"] == {"coldci": 5, "cssvd": 2, "ghana_farm": 10}
    assert kept["background"] == {"coldci": 5, "forest": 2, "ghana_point": 8, "worldcover": 2}
    for (src, c), k in {("coldci", 1): 5, ("coldci", 0): 5, ("ghana_point", 0): 8}.items():
        sel = m05 & (sources == src) & (y == c)
        assert len(np.unique(units[sel])) == k
    # whole units only
    for uid in np.unique(units[m05]):
        assert m05[units == uid].all()
    # nested in share for one seed, different across seeds
    m10, _ = la.share_mask(u, 0.5, seed=0)
    assert not (m05 & ~m10).any()
    assert not np.array_equal(m05, la.share_mask(u, 0.25, seed=1)[0])
    assert la.share_mask(u, 1.0, seed=3)[0].all()
    tiny, k_tiny = la.share_mask(u, 0.01, seed=0)
    assert all(v == 1 for c in k_tiny.values() for v in c.values())  # at least one unit
    assert tiny.any()


def test_px_mask_random_within_unit() -> None:
    units, sources, _, y = _rows()
    u = la.Units(units, sources, y)
    m = la.px_mask(u, 4, seed=0, sources=sources, skip={"forest", "worldcover"})
    for uid in np.unique(units):
        rows = np.flatnonzero(units == uid)
        k = int(m[rows].sum())
        src = sources[rows[0]]
        if src in ("forest", "worldcover"):
            assert k == len(rows)
        else:
            assert k == min(4, len(rows))
    # not the first k rows of the long units (raster order)
    cssvd0 = np.flatnonzero(units == "cssvd:1:0")
    assert not m[cssvd0[:4]].all()
    # nested in k
    m8 = la.px_mask(u, 8, seed=0, sources=sources, skip=set())
    m2 = la.px_mask(u, 2, seed=0, sources=sources, skip=set())
    assert not (m2 & ~m8).any()


def test_b1_share_weights() -> None:
    _, sources, _, y = _rows()
    ref = {
        "cocoa": {"coldci": 0.5, "ghana_farm": 0.3, "cssvd": 0.2},
        "background": {"coldci": 0.4, "ghana_point": 0.1, "forest": 0.25, "worldcover": 0.25},
    }
    w = la.b1_share_weights(y, sources, ref)
    for c, cname in la.CLASS_NAME.items():
        m = y == c
        assert w[m].mean() == pytest.approx(1.0)
        tot = w[m].sum()
        for src, share in ref[cname].items():
            assert w[m & (sources == src)].sum() / tot == pytest.approx(share)
    # renormalised over the sources present in a subset
    keep = sources != "cssvd"
    w2 = la.b1_share_weights(y[keep], sources[keep], ref)
    m = y[keep] == 1
    assert w2[m & (sources[keep] == "coldci")].sum() / w2[m].sum() == pytest.approx(0.5 / 0.8)
    with pytest.raises(SystemExit, match="not in the reference"):
        la.b1_share_weights(y, sources, {"cocoa": {"coldci": 1.0}, "background": ref["background"]})


def test_build_configs_entries() -> None:
    units, sources, _, y = _rows()
    u = la.Units(units, sources, y)
    ref = la.composition(sources, units, y)["shares"]
    args = (u, y, sources, [0.1, 1.0], [0, 1], [25, None], [0], {"forest"}, ["none", "b1-shares"])
    configs, entries = la.build_configs(*args, "none")
    assert list(configs) == ["base", "share10_s0", "share10_s1", "px25_s0", "w_b1shares"]
    assert len(entries) == 2 * 2 + 2 + 2
    assert [e["config"] for e in entries if e["axis"] == "share" and e["value"] == 1.0] == [
        "base",
        "base",
    ]
    assert {e["config"] for e in entries if e["value"] in ("all", "none")} == {"base"}
    assert {c["weighting"] for n, c in configs.items() if n != "w_b1shares"} == {"none"}
    w = la.config_weights(y, sources, None, "b1-shares", ref)
    np.testing.assert_allclose(w, 1.0)  # reference = this composition: weights all one
    with pytest.raises(SystemExit, match="needs reference shares"):
        la.config_weights(y, sources, None, "b1-shares", None)
    assert la.config_weights(y, sources, None, "none", ref) is None
    # a b1-shares run: every share and px config weighted, the other weighting is w_none
    configs, entries = la.build_configs(*args, "b1-shares")
    assert list(configs) == ["base", "share10_s0", "share10_s1", "px25_s0", "w_none"]
    assert {c["weighting"] for n, c in configs.items() if n != "w_none"} == {"b1-shares"}
    assert configs["w_none"]["weighting"] == "none"
    wmap = {e["value"]: e["config"] for e in entries if e["axis"] == "weighting"}
    assert wmap == {"none": "w_none", "b1-shares": "base"}
    m = configs["share10_s0"]["mask"]
    ws = la.config_weights(y, sources, m, "b1-shares", ref)
    np.testing.assert_allclose(ws, cc.b1_share_weights(y[m], sources[m], ref))
    with pytest.raises(SystemExit, match="unknown value"):
        la.build_configs(u, y, sources, [], [0], [], [0], set(), ["equal"], "none")
    assert la.pct_name(0.05) == "5"
    assert la.pct_name(0.025) == "2p5"


def test_make_pipe_n_jobs() -> None:
    assert xt.make_pipe("xgb", 0).named_steps["clf"].n_jobs == -1
    assert xt.make_pipe("xgb", 0, 3).named_steps["clf"].n_jobs == 3
    assert xt.make_pipe("rf", 0, 2).named_steps["clf"].n_jobs == 2
    assert xt.make_pipe("lr", 0, 2).named_steps["clf"].n_jobs is None


class _Cost:
    def stage(self, *a: object, **k: object) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()


def test_fit_config_weights(tmp_path: Path) -> None:
    cache = tmp_path / "cache.npz"
    write_cache(cache)
    rows = tw.load_training_rows(cache, YEARS, TRAIN, UNWEIGHTED)
    X, sources, groups, y = rows.X, rows.sources, rows.groups, rows.y
    p0, i0 = xt.fit_config("a", "lr", X, y, groups, 0, _Cost(), tmp_path)
    p1, i1 = xt.fit_config("b", "lr", X, y, groups, 0, _Cost(), tmp_path, np.ones(len(y)), 2)
    assert i1["t_star"] == pytest.approx(i0["t_star"], abs=1e-6)
    np.testing.assert_allclose(p0.predict_proba(X), p1.predict_proba(X), atol=1e-6)
    w = np.where(sources == "cssvd", 5.0, 0.5)
    p2, i2 = xt.fit_config("c", "lr", X, y, groups, 0, _Cost(), tmp_path, w)
    assert not np.allclose(p0.predict_proba(X), p2.predict_proba(X))
    assert "f1_oof_at_t_star_weighted" in i2["cv"]
    assert "f1_oof_at_t_star_weighted" not in i0["cv"]
    p = p0.predict_proba(X)[:, 1]
    assert xt.select_threshold_f1(p, y, None) == cc.select_threshold(p, y, "f1")
    assert xt.select_threshold_f1(p, y, np.ones(len(y))) == pytest.approx(
        cc.select_threshold(p, y, "f1")
    )


def test_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main() on a synthetic cache with the held-out scoring stubbed (it is l_labels')."""
    cache = tmp_path / "cache.npz"
    write_cache(cache)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(
        json.dumps({"dataset_cache": str(cache), "years": YEARS, "windows": ["2019-2021"]})
    )
    (run / "model_2019-2021.meta.json").write_text(
        json.dumps({"model": "lr", "mode": "concat", "years": TRAIN, "config_key": "2019-2021"})
    )
    res = tmp_path / "res"
    res.mkdir()
    (res / "rq1_eval_summary.json").write_text(
        json.dumps({"reference_shares": {"lr": {"share": 0.3, "grid": 0.01}}})
    )
    ref = tmp_path / "ref.json"
    monkeypatch.setattr(
        sys, "argv", ["l_ablation", "--write-reference", str(ref), "--run", str(run)]
    )
    la.main()
    assert json.loads(ref.read_text())["rows"]["background"]["forest"] == 200

    seen: dict = {}

    def fake_score(models: dict, *a: object, **k: object) -> tuple[dict, dict]:
        seen.update(models)
        cfgs = {}
        for key, mdl in models.items():
            summ = {
                "primary_level": "unit_vote",
                "operating_points": {"own_t_star": {"unit_vote": {"point": {"recall": 0.9}}}},
                "threshold_free": {"pixel": {"point": {"auroc": 0.8}}},
            }
            cfgs[key] = {
                **mdl["meta"],
                "windows": {w: {"sets": {"ghana": {"summary": summ}}} for w in xt.WINDOWS},
            }
        return cfgs, {}

    monkeypatch.setattr(la.rq1_eval, "load_holdout", lambda *a, **k: None)
    monkeypatch.setattr(la.rq1_eval, "build_sets", lambda *a, **k: ({}, [], None))
    monkeypatch.setattr(la.rq1_eval, "AoiSample", lambda *a, **k: None)
    monkeypatch.setattr(la.xt, "score_configs", fake_score)
    out = tmp_path / "out"
    argv = [
        "l_ablation",
        "--run", str(run), "--results", str(res), "--out", str(out), "--heads", "lr",
        "--shares", "0.5,1.0", "--seeds", "0", "--px-per-polygon", "4,all",
        "--reference-composition", str(ref), "--n-jobs", "1",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    la.main()
    doc = json.loads((out / "ablation_result.json").read_text())
    assert set(doc["configs"]) == {"base:lr", "share50_s0:lr", "px4_s0:lr", "w_b1shares:lr"}
    assert len(doc["entries"]) == 2 + 2 + 2
    base = doc["configs"]["base:lr"]
    assert base["n_rows"] == 1250
    assert doc["configs"]["share50_s0:lr"]["composition"]["units"]["cocoa"]["cssvd"] == 3
    px = doc["configs"]["px4_s0:lr"]["composition"]["rows"]["background"]
    assert px["forest"] == 200  # map-derived negatives keep every row
    assert px["coldci"] == 80
    assert (out / "model_px4_s0_lr.joblib").is_file()
    assert "share=0.5 s0 (share50_s0) lr" in (out / "ablation_summary.txt").read_text()
    # --resume reuses the model files
    monkeypatch.setattr(la.xt, "fit_config", lambda *a, **k: pytest.fail("refit on --resume"))
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    la.main()
    # a resume under another head seed or weighting is refused, not reused
    monkeypatch.setattr(sys, "argv", [*argv, "--resume", "--seed", "1"])
    with pytest.raises(SystemExit, match="fitted with another config"):
        la.main()
    meta_path = out / "model_base_lr.meta.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("config_hash")
    meta_path.write_text(json.dumps(meta))
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    with pytest.raises(SystemExit, match="no config_hash"):
        la.main()


def test_config_hash_identity() -> None:
    mask = np.array([True, False, True, True])
    cfg = {"mask": mask, "weights": None, "meta": {"axis": "share", "value": 0.5, "seed": 0}}
    h = la.config_hash("share50_s0", "xgb", 0, cfg, 3, Path("/a/cache.npz"))
    assert h == la.config_hash("share50_s0", "xgb", 0, cfg, 3, Path("/other/host/cache.npz"))
    assert h != la.config_hash("share50_s0", "xgb", 1, cfg, 3, Path("/a/cache.npz"))
    assert h != la.config_hash("share50_s0", "lr", 0, cfg, 3, Path("/a/cache.npz"))
    other_mask = {**cfg, "mask": np.array([True, True, False, True])}
    assert h != la.config_hash("share50_s0", "xgb", 0, other_mask, 3, Path("/a/cache.npz"))
    weighted = {**cfg, "weights": np.ones(4)}
    assert h != la.config_hash("share50_s0", "xgb", 0, weighted, 3, Path("/a/cache.npz"))


def test_write_reference_remapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--write-reference and the run's recorded cache path go through cc.remap_path."""
    cache = tmp_path / "new" / "cache.npz"
    cache.parent.mkdir()
    write_cache(cache)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(
        json.dumps({"dataset_cache": "/old/host/cache.npz", "years": YEARS})
    )
    monkeypatch.setenv("COMPASS_PATH_MAP", f"/old/host={tmp_path / 'new'}")
    argv = ["l_ablation", "--write-reference", "/old/host/ref.json", "--run", str(run)]
    monkeypatch.setattr(sys, "argv", argv)
    la.main()
    assert json.loads((tmp_path / "new" / "ref.json").read_text())["cache"] == str(cache)
