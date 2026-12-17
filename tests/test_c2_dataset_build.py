"""C2 part A (OlmoEarth v1.3 plan, section 3): ForTy argmax forest rule with the
class per pixel, the CIV + Ghana mask, WorldCover classes 20/30, CSSVD dedupe, shuffle
before every trim, COLD-CI caps as flags, the v4 cache key, extraction spilled to disk and
the build/fit split. Synthetic data only; nothing from the data share is read.
"""

import json
import sys

import compass_common as cc
import compass_embeddings as ce
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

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
from test_sweep_spec_b1 import (  # noqa: F401 (fixture)
    BOTTOM,
    LEFT,
    RES,
    RIGHT,
    SIZE,
    TOP,
    YEARS,
    _build,
    forty_stack,
    synthetic_aoi,
)

# ==========================================================================================
# C2.1 labels and negatives
# ==========================================================================================


def test_forty2020_argmax_six_classes_ties_and_nodata():
    b = np.zeros((5, 1, 6), dtype=np.uint8)
    b[:, 0, 0] = [200, 10, 0, 0, 40]  # primary
    b[:, 0, 1] = [10, 200, 0, 0, 40]  # naturally regenerating
    b[:, 0, 2] = [0, 0, 0, 0, 249]  # tree crops
    b[:, 0, 3] = [0, 0, 0, 0, 0]  # other land = 250
    b[:, 0, 4] = [100, 0, 0, 0, 50]  # primary 100 vs other 100: tie goes to primary
    b[:, 0, 5] = [255, 0, 0, 0, 0]  # nodata
    assert cc.forty2020_argmax(b)[0].tolist() == [0, 1, 4, 5, 0, 255]
    with pytest.raises(ValueError, match="5"):
        cc.forty2020_argmax(b[:1])
    assert cc.FORTY2020_FOREST_CLASSES == (0, 1)


def _write(path, data) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[-1], height=data.shape[-2],
        count=data.shape[0], dtype=data.dtype, crs="EPSG:4326",
        transform=from_origin(LEFT, TOP, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(data)


@pytest.fixture
def forty_raster(tmp_path, monkeypatch):
    path = tmp_path / "forty.tif"
    stack = forty_stack(SIZE)
    _write(path, stack)
    monkeypatch.setattr(aef, "FORTY2020_PATH", str(path))
    for name, v in (("TILE_XMIN", LEFT), ("TILE_XMAX", RIGHT), ("TILE_YMIN", BOTTOM),
                    ("TILE_YMAX", TOP)):  # fmt: skip
        monkeypatch.setattr(cc, name, v)
    return path, cc.forty2020_argmax(stack)


def _class_at(classes, xs, ys) -> np.ndarray:
    cols = np.floor((xs - LEFT) / RES).astype(int)
    rows = np.floor((TOP - ys) / RES).astype(int)
    return classes[rows, cols]


def test_forty_sampler_draws_argmax_forest_with_classes_in_random_order(forty_raster):
    _, classes = forty_raster
    excl = box(10, 10, 11, 11)  # excludes nothing
    meta: dict = {}
    # A target above the pool: nothing is trimmed in the sampler, the order must still be random.
    xs, ys, w = aef.sample_forest_background_coords_forty2020(
        30_000, excl, country_geom=None, seed=0, meta_out=meta
    )
    assert len(xs) == len(meta["classes"]) == len(w) > 10_000
    at = _class_at(classes, xs, ys)
    assert set(at.tolist()) <= {0, 1}
    np.testing.assert_array_equal(at, meta["classes"])
    assert {0, 1} == set(meta["classes"].tolist())
    rows = np.floor((TOP - ys) / RES)
    assert not (np.diff(rows) >= 0).all()  # not raster scan order
    # Country mask: only the left half of the AOI.
    mid = (LEFT + RIGHT) / 2
    xs2, _, _ = aef.sample_forest_background_coords_forty2020(
        2000, excl, country_geom=box(LEFT, BOTTOM, mid, TOP), seed=0
    )
    assert len(xs2) > 0
    assert (xs2 < mid).all()


def test_forest_extractor_stores_forty_class_and_trims_randomly(forty_raster, monkeypatch):
    _, classes = forty_raster
    stack = None

    def fake_points(xs, ys, paths) -> np.ndarray:
        nonlocal stack
        stack = np.ones((len(xs), 2, 3), dtype=np.float32)
        return stack

    monkeypatch.setattr(aef, "lookup_all_years", fake_points)
    meta: dict = {}
    X, _, xs, ys, _ = aef.extract_forest_background_multiyear(
        500, box(10, 10, 11, 11), {2020: "a", 2021: "b"}, forest_source="forty2020",
        meta_out=meta, seed=3,
    )  # fmt: skip
    assert len(X) == len(meta["forty_class"]) == 500
    assert meta["forty_class"].dtype == np.int8
    np.testing.assert_array_equal(meta["forty_class"], _class_at(classes, xs, ys))
    # The 500 kept rows are spread over the raster, not its first rows.
    assert np.ptp(ys) > 0.5 * (TOP - BOTTOM)


def test_worldcover_classes_include_shrub_and_grassland():
    assert {20, 30, 40, 50, 60, 80} == set(cc.WORLDCOVER_NEG_CLASSES)


def test_load_cssvd_dedupes_coordinates_and_drops_unconfirmed(tmp_path, monkeypatch):
    rows = [  # (lon, lat, area, species_confirmed)
        (-5.0, 6.0, 1.0, 1.0),
        (-5.0, 6.0, 2.0, 1.0),  # same point as row 0: dropped
        (-5.1, 6.1, 1.0, 0.0),  # unconfirmed: dropped
        (-5.2, 6.2, 1.0, np.nan),  # missing stays
        (-5.3, 6.3, 0.2, 1.0),  # under 0.5 ha
        (-5.3, 6.3, 0.8, 1.0),  # same point as a too-small plot: kept
    ]
    gdf = gpd.GeoDataFrame(
        {"plot_longitude": [r[0] for r in rows], "plot_latitude": [r[1] for r in rows],
         "planted_area_ha": [r[2] for r in rows], "species_confirmed": [r[3] for r in rows]},
        geometry=[Point(r[0], r[1]) for r in rows], crs="EPSG:4326",
    )  # fmt: skip
    path = tmp_path / "cssvd.gpkg"
    gdf.to_file(path)
    monkeypatch.setattr(cc, "CSSVD_PATH", str(path))
    assert cc.load_cssvd().index.tolist() == [0, 3, 5]
    assert cc.load_cssvd(dedupe=False).index.tolist() == [0, 1, 2, 3, 5]


def test_coldci_caps_are_flags_on_both_sides(synthetic_aoi):  # noqa: F811
    cells = synthetic_aoi["cells"]
    full = _build(seed=0, holdout_cells=cells)
    capped = _build(seed=0, holdout_cells=cells, coldci_max_polygons=1, coldci_max_px_per_polygon=7)
    for key in ("coldci_cocoa_holdout", "coldci_bg_holdout"):
        n_full = len(set(full[f"{key}_units"].tolist()))
        n_cap = len(set(capped[f"{key}_units"].tolist()))
        assert n_cap == min(1, n_full)
        if n_cap:
            assert len(capped[key]) <= 7
    tr = capped["sources"] == "coldci"
    assert len(set(capped["units"][tr].tolist())) <= 2  # one per class
    assert len(set(full["units"][full["sources"] == "coldci"].tolist())) > 2
    info = json.loads(str(capped["build_info_json"].item()))
    assert info["build_config"]["coldci_max_polygons"] == 1
    assert info["build_config"]["coldci_max_px_per_polygon"] == 7


def test_build_country_mask_and_forty_class_in_cache(synthetic_aoi, monkeypatch):  # noqa: F811
    mid = (LEFT + RIGHT) / 2
    monkeypatch.setattr(cc, "load_study_countries_geom", lambda: box(LEFT, BOTTOM, mid, TOP))
    data = _build(seed=0, holdout_cells=synthetic_aoi["cells"], map_holdout=True)
    n_c = len(data["cocoa_stack"])
    src = data["sources"]
    fc = data["forty_class"]
    assert len(fc) == len(data["groups"])
    assert (fc[:n_c] == -1).all()
    assert set(fc[src == "forest"].tolist()) == {0, 1}
    assert (fc[src != "forest"] == -1).all()
    hfc = data["forest_bg_holdout_forty_class"]
    assert len(hfc) == len(data["forest_bg_holdout"])
    assert set(hfc.tolist()) <= {0, 1}
    # Map-derived units are 2 km blocks named by their lower-left corner: all west of mid.
    for units in (data["units"][np.isin(src, ["forest", "worldcover"])],
                  data["forest_bg_holdout_units"], data["worldcover_bg_holdout_units"]):  # fmt: skip
        bi = np.array([int(u.split("_")[-2]) for u in units.tolist()])
        assert len(bi)
        assert (bi * cc.BLOCK_DEG < mid).all()


# ==========================================================================================
# C2.3 cache key
# ==========================================================================================


def test_v4_key_tags_every_new_option_and_never_equals_v3():
    args = ([2019, 2020], 0.2, "forty2020", "balanced", None, "all")
    v3 = sweep.dataset_cache_key(*args)
    kw = {"scheme": "v4", "coldci_max_polygons": None, "coldci_max_px_per_polygon": 3000,
          "n_forest_neg": 1_000_000, "n_worldcover_neg": 1_000_000}  # fmt: skip
    v4 = sweep.dataset_cache_key(*args, **kw)
    assert v4 != v3
    assert "_v4_cpolyall_cpx3000_nf1000000_nw1000000_scheme" in v4
    assert v4.split("_years", 1)[1].split("_hf", 1)[0] == "2019-2020"
    for change in ({"coldci_max_polygons": 5000}, {"coldci_max_px_per_polygon": None},
                   {"n_forest_neg": 250_000}, {"n_worldcover_neg": 7}):  # fmt: skip
        assert sweep.dataset_cache_key(*args, **{**kw, **change}) != v4
    with pytest.raises(ValueError, match="no COLD-CI"):
        sweep.dataset_cache_key(*args, n_forest_neg=5)  # v3 takes no v4 values
    with pytest.raises(ValueError, match="needs"):
        sweep.dataset_cache_key(*args, scheme="v4")  # v4 needs the counts
    # The rule tags are hashed: changing a rule changes the key.
    orig = cc.WORLDCOVER_NEG_CLASSES
    try:
        cc.WORLDCOVER_NEG_CLASSES = {40: "cropland"}
        assert sweep.dataset_cache_key(*args, **kw) != v4
    finally:
        cc.WORLDCOVER_NEG_CLASSES = orig
    cfg = sweep.build_config(
        [2019, 2020], 0.2, "forty2020", "balanced", None, "all",
        coldci_min_background_ha=None, score_cssvd_holdout=False, seed=42,
        h3_cv_groups=False, cross_source_buffer_m=None, exclude_drone_pluto=False,
        map_holdout=False, holdout_cells=None, dedupe_tiles=False, embedding="aef",
        store_fingerprint=None, coldci_max_polygons=None, coldci_max_px_per_polygon=3000,
        n_forest_neg=1_000_000, n_worldcover_neg=1_000_000,
    )  # fmt: skip
    assert sweep.dataset_cache_key_from_config(cfg) == v4


def test_spec_b1_sets_years_windows_and_counts():
    a = sweep.resolve_spec_b1(sweep.parse_args(["--spec-b1"]))
    assert a.years == "2019,2020,2021,2022,2023,2024,2025"
    assert a.windows == "2019-2021"
    assert a.n_forest_neg == a.n_worldcover_neg == sweep.SPEC_B1_N_MAP_NEG == 1_000_000
    assert a.coldci_max_polygons is None
    assert a.coldci_max_px_per_polygon == 3000
    t4 = sweep.resolve_spec_b1(sweep.parse_args(["--spec-b1", "--windows", "2023-2025"]))
    assert t4.windows == "2023-2025"
    plain = sweep.resolve_spec_b1(sweep.parse_args([]))
    assert plain.windows == "2020-2022"
    assert plain.n_forest_neg is None
    assert sweep.default_map_neg_counts("balanced", None, None) == (250_000, 250_000)
    assert sweep.default_map_neg_counts("balanced", 10, None) == (10, 250_000)


# ==========================================================================================
# C2.4 spill to disk
# ==========================================================================================


def test_rowstack_take_and_chunks_match_numpy(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 2, 3)).astype(np.float32)
    b = cc.spill_array(rng.normal(size=(5, 2, 3)).astype(np.float32), tmp_path / "b.npy")
    assert isinstance(b, np.memmap)
    ref = np.concatenate([a, np.asarray(b)])
    st = cc.RowStack([a, b])
    np.testing.assert_array_equal(st.to_array(), ref)
    rows = np.array([11, 0, 3, 7, 7, 2])
    sel = st.take(rows)
    assert sel.shape == (6, 2, 3)
    np.testing.assert_array_equal(np.concatenate(list(sel.chunks(chunk_rows=4))), ref[rows])
    mask = np.zeros(6, dtype=bool)
    mask[[1, 4]] = True
    np.testing.assert_array_equal(sel.take(mask).to_array(), ref[rows][mask])
    sink = cc.RowSink(tmp_path / "s.bin", (2, 3))
    for chunk in (a[:3], a[3:]):
        sink.append(chunk)
    np.testing.assert_array_equal(sink.finish(), a)
    empty = cc.RowSink(tmp_path / "e.bin", (2, 3)).finish()
    assert empty.shape == (0, 2, 3)
    assert not (tmp_path / "e.bin").exists()


def test_streaming_npz_equals_savez_and_verify_catches_problems(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.normal(size=(9, 2, 3)).astype(np.float32)
    b = cc.spill_array(rng.normal(size=(4, 2, 3)).astype(np.float32), tmp_path / "b.npy")
    rows = np.array([12, 1, 5])
    arrays = {
        "stack": cc.RowStack([a, b], rows),
        "empty": cc.RowStack([np.zeros((0, 2, 3), np.float32)]),
        "held": b,
        "groups": np.array(["x", "y", "z"], dtype=object),
        "info": np.array(json.dumps({"k": 1})),
    }
    out = cc.save_npz_streaming(tmp_path / "c.npz", arrays)
    assert not (tmp_path / "c.npz.tmp").exists()
    ref = np.concatenate([a, np.asarray(b)])[rows]
    with np.load(out, allow_pickle=True) as z:
        np.testing.assert_array_equal(z["stack"], ref)
        assert z["empty"].shape == (0, 2, 3)
        np.testing.assert_array_equal(z["held"], b)
        assert z["groups"].tolist() == ["x", "y", "z"]
    shapes = cc.verify_npz(out, {"stack": (3, 2, 3), "groups": (3,)})
    assert shapes["stack"] == ((3, 2, 3), "float32")
    with pytest.raises(RuntimeError, match="shape"):
        cc.verify_npz(out, {"stack": (4, 2, 3)})
    with pytest.raises(RuntimeError, match="missing"):
        cc.verify_npz(out, {"nope": (1,)})
    raw = bytearray(out.read_bytes())
    i = raw.index(ref.tobytes()[:16])
    raw[i] ^= 0xFF
    bad = tmp_path / "bad.npz"
    bad.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="CRC"):
        cc.verify_npz(bad)


def test_build_spills_and_leaves_no_spill_dir(synthetic_aoi, tmp_path):  # noqa: F811
    data = _build(seed=0, holdout_cells=synthetic_aoi["cells"], map_holdout=True)
    cache = sweep.Path(str(data["_cache_path"]))
    assert cache.exists()
    assert not list(cache.parent.glob("*.spill*"))
    assert not list(cache.parent.glob("*.tmp"))
    assert isinstance(data["cocoa_stack"], np.ndarray)
    light = sweep.load_dataset_cache(cache, stacks=False)
    assert light["cocoa_stack"].shape == data["cocoa_stack"].shape
    assert light["cocoa_stack"].strides == (0, 0, 0)  # placeholder, no memory
    assert light["groups"].tolist() == data["groups"].tolist()
    # The training stack is the concatenation in source order: the cache rows of every
    # source equal a separate extraction of that source.
    info = json.loads(str(data["build_info_json"].item()))
    assert info["cache_key"] == cache.stem
    assert info["build_config"]["dataset_scheme"] == "v4"


# ==========================================================================================
# C2.5 build/fit split, path remap, mirror guard
# ==========================================================================================


def _stamps(monkeypatch, prefix) -> None:
    stamps = iter(f"{prefix}_0000{i:02d}" for i in range(60))
    real = sweep.time.strftime
    monkeypatch.setattr(
        sweep.time, "strftime",
        lambda fmt, *a: next(stamps) if fmt == "%Y%m%d_%H%M%S" else real(fmt, *a),
    )  # fmt: skip


def test_build_only_then_fit_only_without_mirrors(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    _stamps(monkeypatch, "20261029")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models", "lr"]
    sweep.main([*argv, "--build-only"])
    run = tmp_path / "out" / "yrwindow_20261029_000000"
    cfg = json.loads((run / "run_config.json").read_text())
    assert cfg["build_only"]
    assert not (run / "metrics.json").exists()
    assert not list(run.glob("model_*"))
    cache = sweep.Path(cfg["dataset_cache"])
    assert cache.exists()
    assert cfg["n_forest_neg"] == cfg["n_worldcover_neg"] == 2000

    # The fit host: no mirrors, no rasters, and the cache under another root.
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("the fit path read a mirror")

    monkeypatch.setattr(ce, "open_reader", boom)
    monkeypatch.setattr(ce, "olmo_mirror_fingerprint", boom)
    other = tmp_path / "otherhost"
    other.mkdir()
    moved = other / cache.name
    cache.rename(moved)
    monkeypatch.setenv("COMPASS_PATH_MAP", f"/nowhere/compass={other}")
    sweep.main(["--fit-only", "--cache", f"/nowhere/compass/{cache.name}", "--models", "lr",
                "--windows", "2020-2020"])  # fmt: skip
    assert cc.MIRROR_GUARD == "--fit-only"
    fit = tmp_path / "out" / "yrwindow_20261029_000001"
    fcfg = json.loads((fit / "run_config.json").read_text())
    assert fcfg["fit_only"]
    assert fcfg["dataset_cache"] == str(moved)
    assert fcfg["seed"] == 0  # taken from the cache's build_config
    assert fcfg["years"] == [2020, 2021]
    assert (fit / "metrics.json").exists()
    assert (fit / "model_2020-2020.joblib").exists()
    # Any mirror or raster read now fails loudly.
    with pytest.raises(RuntimeError, match="fit-only"):
        cc.guard_mirror_read("the AEF tiles")
    with pytest.raises(RuntimeError, match="fit-only"):
        aef.sample_forest_background_coords_forty2020(10, box(0, 0, 1, 1))
    # A contradicting build option is refused; a broken cache is reported, never deleted.
    with pytest.raises(SystemExit, match="region"):
        sweep.main(["--fit-only", "--cache", str(moved), "--region", "ghana"])
    broken = other / "broken.npz"
    broken.write_bytes(b"not a zip")
    with pytest.raises(Exception):  # noqa: B017, PT011 (np.load's own error)
        sweep.main(["--fit-only", "--cache", str(broken)])
    assert broken.exists()
    with pytest.raises(SystemExit, match="--cache"):
        sweep.main(["--fit-only"])


def test_remap_path(monkeypatch):
    monkeypatch.setenv("COMPASS_PATH_MAP", "/a/compass=/b/c; /a/compass/data=/fast/data")
    assert str(cc.remap_path("/a/compass/x.json")) == "/b/c/x.json"
    assert str(cc.remap_path("/a/compass/data/aef/c.npz")) == "/fast/data/aef/c.npz"
    assert str(cc.remap_path("/a/compassion/x")) == "/a/compassion/x"
    assert cc.remap_path(None) is None
    monkeypatch.delenv("COMPASS_PATH_MAP")
    monkeypatch.setattr(cc, "PATH_MAP", {"/old/": "/new"})
    assert str(cc.remap_path("/old/f")) == "/new/f"
