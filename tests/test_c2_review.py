"""C2 review fixes (OlmoEarth v1.3 plan, section 3): cache and spill directories with
a disk preflight, spill files freed as the cache is written, verify before rename, broken
caches renamed and never rebuilt, spill kept on failure, one build per key, the 64-dim
OlmoEarth cache derived from the 128-dim one (A5b), the sweep's --weighting b1-shares and
the weighted threshold. Synthetic data only; nothing from the data share is read.
"""

import json
import os
import sys

import compass_common as cc
import compass_embeddings as ce
import numpy as np
import pytest

if "aef_classifier" not in sys.modules:
    _orig_path, _orig_bounds = cc.aef_path, cc.aef_tile_bounds
    cc.aef_path = lambda year: f"/nonexistent/aef_{year}.tif"
    cc.aef_tile_bounds = dict
    try:
        import aef_classifier as aef
    finally:
        cc.aef_path, cc.aef_tile_bounds = _orig_path, _orig_bounds
else:
    import aef_classifier as aef

import aef_yearwindow_sweep as sweep
from test_c2_dataset_build import _stamps
from test_sweep_spec_b1 import (  # noqa: F401 (fixture)
    YEARS,
    _build,
    forty_stack,
    synthetic_aoi,
)

# ==========================================================================================
# Streaming write: verify before rename, release of consumed spill files
# ==========================================================================================


def test_save_npz_streaming_verifies_the_tmp_before_the_rename(tmp_path):
    out = tmp_path / "c.npz"
    a = np.arange(24, dtype=np.float32).reshape(4, 2, 3)
    with pytest.raises(RuntimeError, match="shape"):
        cc.save_npz_streaming(out, {"a": cc.RowStack([a])}, expected={"a": (5, 2, 3)})
    assert not out.exists()  # nothing under the real name
    assert (tmp_path / "c.npz.tmp").exists()  # kept for inspection
    cc.save_npz_streaming(out, {"a": cc.RowStack([a])}, expected={"a": (4, 2, 3)})
    assert out.exists()
    assert not (tmp_path / "c.npz.tmp").exists()


def test_spill_parts_are_released_after_their_last_row(tmp_path):
    spill = tmp_path / "x.spill-h-1"
    p0 = cc.spill_array(np.arange(60, dtype=np.float32).reshape(10, 2, 3), spill / "p0.npy")
    p1 = cc.spill_array(100 + np.arange(36, dtype=np.float32).reshape(6, 2, 3), spill / "p1.npy")
    held = cc.spill_array(np.ones((3, 2, 3), dtype=np.float32), spill / "held.npy")
    rows = np.array([12, 0, 3, 15, 1])  # unordered, part 1 first and last
    ref = np.concatenate([np.asarray(p0), np.asarray(p1)])[rows]
    released: list[str] = []

    def release(arr: np.ndarray) -> None:
        f = cc.release_spill_file(arr, spill)
        released.append(f.name if f else None)

    stack = cc.RowStack([p0, p1], rows)
    out = tmp_path / "c.npz"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cc, "NPZ_CHUNK_BYTES", 2 * 24)  # two rows per chunk
        cc.save_npz_streaming(out, {"s": stack, "held": held, "n": np.arange(3)}, release=release)
    with np.load(out) as z:
        np.testing.assert_array_equal(z["s"], ref)
        np.testing.assert_array_equal(z["held"], 1.0)
    # p0's last row (1) is at position 4, p1's (15) at position 3: p1 goes first.
    assert released[:3] == ["p1.npy", "p0.npy", "held.npy"]
    assert not list(spill.glob("*.npy"))
    # Arrays outside the spill folder are never touched.
    keep = tmp_path / "keep.npy"
    assert cc.release_spill_file(cc.spill_array(np.ones((2, 1)), keep), spill) is None
    assert keep.exists()


# ==========================================================================================
# Cache / spill directories, disk preflight, broken caches, failed builds, the lock
# ==========================================================================================


def test_cache_dir_follows_data_paths_root(monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "DATASET_CACHE_ROOT", None)
    assert sweep.dataset_cache_dir("aef") == cc.AEF_OUT_ROOT / "_dataset_cache"
    monkeypatch.setattr(cc, "DATASET_CACHE_ROOT", tmp_path / "share")
    assert sweep.dataset_cache_dir("aef") == tmp_path / "share" / cc.AEF_OUT_ROOT.name
    assert sweep.dataset_cache_dir("olmo64") == tmp_path / "share" / cc.OLMO_OUT_ROOT.name
    assert sweep.dataset_cache_dir("aef", root=tmp_path / "x") == tmp_path / "x" / "aef"


def test_disk_check_doubles_on_one_filesystem_and_refuses(monkeypatch, tmp_path):
    gib = 2**30
    monkeypatch.setattr(sweep.shutil, "disk_usage", lambda d: type("U", (), {"free": 30 * gib})())
    info = sweep.check_build_disk(10 * gib, tmp_path / "cache", tmp_path / "spill")
    assert info["same_filesystem"]
    assert list(info["need"].values()) == [20 * gib]
    with pytest.raises(SystemExit, match=r"not enough disk.*--cache-dir / --spill-dir"):
        sweep.check_build_disk(20 * gib, tmp_path / "cache", tmp_path / "spill")


def test_build_refuses_when_disk_is_short(synthetic_aoi, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(sweep.shutil, "disk_usage", lambda d: type("U", (), {"free": 10})())
    with pytest.raises(SystemExit, match="not enough disk"):
        _build(seed=0, holdout_cells=synthetic_aoi["cells"], cache_dir=tmp_path / "c")
    assert not list((tmp_path / "c").glob("*.npz"))
    assert not list((tmp_path / "c").glob("*.lock"))  # released on the way out


def test_estimate_build_rows_counts_areas_and_draws(synthetic_aoi):  # noqa: F811
    coldci = synthetic_aoi["coldci"]
    base = {"ghana_farms": None, "ghana_points": None, "cssvd": None, "holdout_frac": 0.2,
            "coldci_max_polygons": None, "coldci_max_px_per_polygon": None}  # fmt: skip
    n_maps = sweep.estimate_build_rows(coldci=None, n_forest=100, n_worldcover=60,
                                       map_holdout=True, **base)  # fmt: skip
    assert n_maps == 200  # 160 draws plus a quarter for the held-out blocks
    n_all = sweep.estimate_build_rows(coldci=coldci, n_forest=0, n_worldcover=0,
                                      map_holdout=False, **base)  # fmt: skip
    capped = {**base, "coldci_max_px_per_polygon": 10}
    n_cap = sweep.estimate_build_rows(coldci=coldci, n_forest=0, n_worldcover=0,
                                      map_holdout=False, **capped)  # fmt: skip
    assert n_cap <= 10 * len(coldci) < n_all  # the small patches (9 px) stay under the cap


def test_custom_cache_and_spill_dirs(synthetic_aoi, tmp_path):  # noqa: F811
    data = _build(seed=0, holdout_cells=synthetic_aoi["cells"], cache_dir=tmp_path / "c",
                  spill_dir=tmp_path / "s")  # fmt: skip
    cache = sweep.Path(str(data["_cache_path"]))
    assert cache.parent == tmp_path / "c"
    assert not list((tmp_path / "s").glob("*.spill*"))  # removed after success
    assert not list((tmp_path / "c").glob("*.lock"))
    info = json.loads(str(data["build_info_json"].item()))
    assert info["disk_check"]["est_rows"] > 0


def test_broken_cache_is_renamed_never_rebuilt(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    data = _build(seed=0, holdout_cells=synthetic_aoi["cells"], cache_dir=tmp_path / "c")
    cache = sweep.Path(str(data["_cache_path"]))
    good = cache.read_bytes()
    # MemoryError / OSError propagate and leave the file alone.
    for exc in (MemoryError, OSError):

        def fail(*a: object, exc: type = exc, **k: object) -> None:
            raise exc("boom")

        monkeypatch.setattr(sweep, "load_dataset_cache", fail)
        with pytest.raises(exc):
            _build(seed=0, holdout_cells=synthetic_aoi["cells"], cache_dir=tmp_path / "c")
        assert cache.read_bytes() == good
    monkeypatch.undo()
    cache.write_bytes(b"not a zip")
    monkeypatch.setattr(ce, "open_reader", lambda *a, **k: pytest.fail("rebuilt"))
    with pytest.raises(SystemExit, match="nothing was rebuilt"):
        sweep._load_found_cache(cache, True)
    assert not cache.exists()
    (bad,) = cache.parent.glob(cache.name + ".bad-*")
    assert bad.read_bytes() == b"not a zip"


def test_failed_build_keeps_its_spill(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    def fail(*a: object, **k: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(cc, "save_npz_streaming", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        _build(seed=0, holdout_cells=synthetic_aoi["cells"], cache_dir=tmp_path / "c")
    (spill,) = (tmp_path / "c").glob("*.spill-*")
    assert spill.name.endswith(f"-{os.getpid()}")
    assert list(spill.iterdir())  # the extractions are still there
    assert not list((tmp_path / "c").glob("*.lock"))


def test_second_build_of_a_key_is_refused(tmp_path):
    lock = sweep._BuildLock(tmp_path / "k.lock")
    try:
        with pytest.raises(SystemExit, match="another build"):
            sweep._BuildLock(tmp_path / "k.lock")
    finally:
        lock.release()
    sweep._BuildLock(tmp_path / "k.lock").release()  # free again


# ==========================================================================================
# A5b: the 64-dim OlmoEarth cache from the 128-dim one
# ==========================================================================================


def _fake_olmo_cache(cache_dir, cells) -> tuple:
    """A v4 128-dim OlmoEarth cache with the options build_wide_dataset uses by default."""
    n_f, n_w = sweep.default_map_neg_counts("balanced", None, None)
    cfg = sweep.build_config(
        YEARS, 0.2, "forty2020", "balanced", None, "all", coldci_min_background_ha=0.25,
        score_cssvd_holdout=True, seed=aef.RANDOM_STATE, h3_cv_groups=False,
        cross_source_buffer_m=None, exclude_drone_pluto=False, map_holdout=False,
        holdout_cells=cells, dedupe_tiles=False, embedding="olmo", store_fingerprint="fp1",
        coldci_max_polygons=None, coldci_max_px_per_polygon=sweep.COLDCI_MAX_PX_DEFAULT,
        n_forest_neg=n_f, n_worldcover_neg=n_w,
    )  # fmt: skip
    key = sweep.dataset_cache_key_from_config(cfg, cells)
    rng = np.random.default_rng(0)
    cocoa = rng.random((5, len(YEARS), 128), dtype=np.float32)
    bg = rng.random((7, len(YEARS), 128), dtype=np.float32)
    held = rng.random((3, len(YEARS), 128), dtype=np.float32)
    info = {"build_config": cfg, "cache_key": key, "embedding": "olmo", "n_dims": 128}
    arrays = {
        "cocoa_stack": cc.RowStack([cocoa]),
        "background_stack": cc.RowStack([bg]),
        "ghana_cocoa_holdout": held,
        "groups": np.array([f"g{i}" for i in range(12)], dtype=object),
        "units": np.array([f"coldci:{i}" for i in range(12)], dtype=object),
        "holdout_cell_ids": np.array(sorted(cells), dtype=object),
        "build_info_json": np.array(json.dumps(info)),
    }
    src = cache_dir / (key + ".npz")
    cache_dir.mkdir(parents=True)
    cc.save_npz_streaming(src, arrays)
    return src, cocoa, bg, held


def test_derive_olmo64_cache_is_found_by_an_olmo64_run(tmp_path, monkeypatch):
    cells = {"861f0000fffffff", "861f0001fffffff"}
    src, cocoa, bg, held = _fake_olmo_cache(tmp_path / "olmo128", cells)
    out = tmp_path / "olmo64"
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    sweep.main(["--embedding", "olmo64", "--derive-olmo64-from", str(src),
                "--cache-dir", str(out)])  # fmt: skip
    assert cc.MIRROR_GUARD == "--derive-olmo64-from"
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    (dest,) = out.glob("*.npz")
    assert "_embolmo64" in dest.name
    assert dest.name != src.name
    info = sweep.read_cache_build_info(dest)
    assert info["n_dims"] == 64
    assert info["build_config"]["embedding"] == "olmo64"
    assert info["derived_from"]["cache_key"] == src.stem
    # A later --embedding olmo64 run with the same options finds it and extracts nothing.
    monkeypatch.setattr(ce, "olmo_mirror_fingerprint", lambda years: "fp1")
    monkeypatch.setattr(ce, "open_reader", lambda *a, **k: pytest.fail("extracted"))
    data = _build(holdout_cells=cells, embedding="olmo64", cache_dir=out)
    assert sweep.Path(str(data["_cache_path"])) == dest
    np.testing.assert_array_equal(data["cocoa_stack"], cocoa[..., :64])
    np.testing.assert_array_equal(data["background_stack"], bg[..., :64])
    np.testing.assert_array_equal(data["ghana_cocoa_holdout"], held[..., :64])
    assert data["groups"].tolist() == [f"g{i}" for i in range(12)]
    with pytest.raises(SystemExit, match="exists already"):
        sweep.derive_olmo64_cache(src, cache_dir=out)
    with pytest.raises(SystemExit, match="128-dim OlmoEarth"):
        sweep.derive_olmo64_cache(dest, cache_dir=tmp_path / "again")


# ==========================================================================================
# --weighting b1-shares and the weighted threshold
# ==========================================================================================


def test_run_cv_weighted_threshold_matches_x2_transfer():
    import x2_transfer as xt

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + rng.normal(scale=1.0, size=300) > 0).astype(int)
    w = np.where(rng.random(300) < 0.3, 3.0, 0.5)
    splits = cc.make_cv_splits(y, np.arange(300) % 30, "grouped", seed=0)
    res = cc.run_cv(X, y, None, splits, "f1", sample_weight=w, threshold_weighted=True,
                    class_weight="balanced")  # fmt: skip
    oof = res["oof_proba"]
    assert res["oof_threshold"] == pytest.approx(xt.select_threshold_f1(oof, y, w))
    res0 = cc.run_cv(X, y, None, splits, "f1", class_weight="balanced")
    assert res0["oof_threshold"] == pytest.approx(cc.select_threshold(res0["oof_proba"], y))
    with pytest.raises(ValueError, match="needs sample_weight"):
        cc.run_cv(X, y, None, splits, "f1", threshold_weighted=True)


def test_sweep_fit_with_b1_share_weights(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    import l_ablation as la

    _stamps(monkeypatch, "20261030")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models", "lr"]
    sweep.main([*argv, "--build-only"])
    run = tmp_path / "out" / "yrwindow_20261030_000000"
    cache = json.loads((run / "run_config.json").read_text())["dataset_cache"]
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(la.reference_composition(sweep.Path(cache))))
    fit = ["--fit-only", "--cache", cache, "--models", "lr", "--windows", "2020-2020"]
    with pytest.raises(SystemExit, match="needs --weighting-reference"):
        sweep.main([*fit, "--weighting", "b1-shares"])
    with pytest.raises(SystemExit, match="needs --weighting b1-shares"):
        sweep.main([*fit, "--weighting-reference", str(ref)])
    sweep.main([*fit, "--weighting", "b1-shares", "--weighting-reference", str(ref)])
    out = tmp_path / "out" / "yrwindow_20261030_000001"
    cfg = json.loads((out / "run_config.json").read_text())
    assert cfg["weighting"] == "b1-shares"
    assert cfg["weighting_reference_shares"]["cocoa"]
    assert (out / "metrics.json").exists()
