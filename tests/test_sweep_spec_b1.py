"""I12 options of the RQ1 sweep (experiments.yaml infrastructure.I12, review A4, A5, A9,
A10, A12, B1): unified H3 CV groups, persisted held-out cells, the cross-source unit
buffer, the drone/PLUTo exclusion, the held-out map-derived background, the seed and the
--spec-b1 checks. Synthetic data only; nothing from the data share is read.
"""

import json
import sys

import compass_common as cc
import geopandas as gpd
import h3
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

# Same import guard as tests/test_unit_ids.py: aef_classifier reads tile paths and bounds
# at import time.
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

DEG_PER_M = 1 / 111_320


# ==========================================================================================
# unit level
# ==========================================================================================


def test_unify_h3_groups_puts_every_source_of_a_cell_in_one_group():
    xs = np.array([0.0101, 0.0102, 0.0103, 0.0104, 0.15])
    ys = np.array([5.0101, 5.0102, 5.0103, 5.0104, 5.15])
    cell = h3.latlng_to_cell(ys[0], xs[0], 6)
    assert all(h3.latlng_to_cell(y, x, 6) == cell for x, y in zip(xs[:4], ys[:4], strict=True))
    groups = np.concatenate(
        [
            np.array([f"ghana_tile_{cell}", f"coldci_cocoa_tile_{cell}"], dtype=object),
            cc.h3_groups(xs[2:3], ys[2:3], prefix="forest_tile"),
            cc.h3_groups(xs[3:], ys[3:], prefix="worldcover_tile"),
        ]
    )
    assert len(set(groups.tolist())) == 5
    unified = cc.unify_h3_groups(groups)
    assert set(unified[:4].tolist()) == {f"h3_{cell}"}
    assert unified[4] != unified[0]
    assert all(g.startswith("h3_") for g in unified)


def test_worldcover_tile_groups_keep_block_units(monkeypatch):
    rng = np.random.default_rng(3)
    n = 40
    xs, ys = rng.uniform(0.0, 0.1, n), rng.uniform(5.0, 5.1, n)
    monkeypatch.setattr(
        cc, "sample_worldcover_background_coords",
        lambda n_target, excl, country_geom=None, seed=None: (xs, ys, np.ones(n)),
    )  # fmt: skip
    stack = rng.integers(1, 50, (n, 2, 64)).astype(np.float32)
    monkeypatch.setattr(aef, "lookup_all_years", lambda xs_, ys_, paths: stack.copy())
    mb: dict = {}
    _, g_block, *_ = aef.extract_worldcover_background_multiyear(
        40, None, {1: 0, 2: 0}, meta_out=mb
    )
    mt: dict = {}
    _, g_tile, *_ = aef.extract_worldcover_background_multiyear(
        40, None, {1: 0, 2: 0}, meta_out=mt, group_by="tile"
    )
    assert mb["units"].tolist() == mt["units"].tolist()
    assert all(g.startswith("worldcover_tile_") for g in g_tile)
    assert set(cc.unify_h3_groups(g_tile).tolist()) == {
        f"h3_{h3.latlng_to_cell(y, x, 6)}" for x, y in zip(xs, ys, strict=True)
    }
    assert g_block.tolist() == [u.removeprefix("worldcover:") for u in mb["units"]]


def test_holdout_cells_written_and_read_back_identically(tmp_path):
    cells = {h3.latlng_to_cell(5.0 + 0.05 * i, 0.05 * i, 6) for i in range(7)}
    path = tmp_path / "run" / "holdout_cells.json"
    params = {"seed": 0, "holdout_frac": 0.2, "region": "all"}
    sha = cc.write_holdout_cells(path, cells, h3_resolution=6, params=params)
    read, doc, sha_read = cc.read_holdout_cells(path, h3_resolution=6)
    assert read == cells
    assert sha_read == sha == cc.file_sha256(path)
    assert doc["cells"] == sorted(cells)
    assert doc["params"] == params
    # A second write of the same cells is byte-identical.
    assert cc.write_holdout_cells(tmp_path / "b.json", list(cells)[::-1], 6, params) == sha
    with pytest.raises(ValueError, match="resolution"):
        cc.read_holdout_cells(path, h3_resolution=5)
    with pytest.raises(ValueError, match="not valid"):
        cc.write_holdout_cells(tmp_path / "c.json", ["nonsense"], 6)
    doc["n_cells"] += 1
    (tmp_path / "d.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="n_cells"):
        cc.read_holdout_cells(tmp_path / "d.json")


def test_holdout_cells_diagnostics_count_points_in_the_cells():
    lat = np.array([5.01, 5.011, 5.3])
    lon = np.array([0.01, 0.011, 0.3])
    cells = {h3.latlng_to_cell(5.01, 0.01, 6)}
    diag = cc.holdout_cells_diagnostics({"a": (lat, lon)}, cells, 6)
    assert diag["per_dataset"]["a"]["n_holdout"] == 2
    assert diag["n_holdout_tiles_with_points"] == 1


def test_cross_source_buffer_drops_the_right_units():
    lat0, lon0 = 5.1, 0.1
    # Held-out pixels of two sources: a Ghana point and a COLD-CI polygon (2 pixels).
    held_x = np.array([lon0, lon0 + 0.01, lon0 + 0.0101])
    held_y = np.array([lat0, lat0, lat0])
    m = DEG_PER_M
    # Training: farm A has one pixel 60 m east of the held-out point (dropped, both rows),
    # farm B is 150 m away (kept), forest block C sits 50 m from the COLD-CI polygon
    # (dropped), WorldCover block D is 99 m north of the point (dropped), E at 101 m kept.
    train_x = np.array([lon0 + 60 * m, lon0 + 300 * m, lon0 + 150 * m, lon0 + 0.0101 + 50 * m,
                        lon0, lon0])  # fmt: skip
    train_y = np.array([lat0, lat0, lat0, lat0, lat0 + 99 * m, lat0 + 101 * m])
    units = np.array(["ghana_farm:A", "ghana_farm:A", "ghana_farm:B", "forest:C",
                      "worldcover:D", "worldcover:E"], dtype=object)  # fmt: skip
    drop = cc.cross_source_buffer_drop(train_x, train_y, units, held_x, held_y, 100.0)
    assert drop.tolist() == [True, True, False, True, True, False]
    assert not cc.cross_source_buffer_drop(
        train_x, train_y, units, held_x[:0], held_y[:0], 100
    ).any()


def test_dedupe_tiles_maps_duplicate_to_canonical(monkeypatch):
    assert cc.AEF_TILE_DUPLICATES == {"29PQJ": "29NQJ"}
    tiles = ["29NQH", "29NQJ", "29PQJ", "30NVN"]
    assert cc.distinct_aef_tiles(tiles) == ["29NQH", "29NQJ", "30NVN"]
    assert "29PQJ" not in cc.distinct_aef_tiles()
    b = (-7.1886, 7.2294, -6.2778, 8.138)
    # Duplicate first in the bounds dict, so the first-match loop picks it without dedupe.
    monkeypatch.setattr(aef, "_AEF_TILE_BOUNDS", {"29PQJ": b, "29NQJ": b, "X": (0, 0, 1, 1)})
    xs, ys = np.array([-7.0, 0.5, 5.0]), np.array([7.5, 0.5, 5.0])
    monkeypatch.setattr(aef, "DEDUPE_TILES", False)
    assert aef._tile_for_points(xs, ys).tolist() == ["29PQJ", "X", ""]
    monkeypatch.setattr(aef, "DEDUPE_TILES", True)
    assert aef._tile_for_points(xs, ys).tolist() == ["29NQJ", "X", ""]


def test_cache_key_default_unchanged_and_tagged():
    args = ([2019, 2020, 2021], 0.2, "forty2020", "balanced", None, "all")
    default = sweep.dataset_cache_key(*args)
    assert default == sweep.dataset_cache_key(*args, seed=aef.RANDOM_STATE)
    spec = sweep.dataset_cache_key(
        *args, coldci_min_background_ha=0.25, score_cssvd_holdout=True, seed=0,
        h3_cv_groups=True, cross_source_buffer_m=100.0, exclude_drone_pluto=True,
        map_holdout=True, dedupe_tiles=True,
    )  # fmt: skip
    assert "_seed0_h3grp_xbuf100_exdp_mapho_dedup_scheme" in spec
    cells = {h3.latlng_to_cell(5.0, 0.0, 6)}
    assert "_cells" in sweep.dataset_cache_key(*args, holdout_cells=cells)
    cfg = {"years": args[0], "holdout_frac": 0.2, "forest_source": "forty2020",
           "class_weight": "balanced", "ring_buffer": None, "region": "all"}  # fmt: skip
    assert sweep.dataset_cache_key_from_config(cfg) == default


def test_spec_b1_flags_and_seed_resolution():
    a = sweep.resolve_spec_b1(sweep.parse_args([]))
    b = sweep.resolve_spec_b1(sweep.parse_args(["--spec-b1"]))
    assert a.seed == cc.RANDOM_STATE
    for flag in ("h3_cv_groups", "map_holdout", "exclude_drone_pluto", "dedupe_tiles"):
        assert not getattr(a, flag)
        assert getattr(b, flag)
    assert a.cross_source_buffer_m is None
    assert a.coldci_min_background_ha is None
    assert b.seed == 0
    assert b.coldci_min_background_ha == 0.25
    assert b.score_cssvd_holdout
    assert b.pooled
    assert b.cross_source_buffer_m == 100.0
    assert sweep.resolve_spec_b1(sweep.parse_args(["--seed", "7"])).seed == 7
    with pytest.raises(SystemExit):
        sweep.resolve_spec_b1(sweep.parse_args(["--spec-b1", "--seed", "7"]))


def test_check_spec_b1_fails_on_missing_rules(tmp_path, monkeypatch):
    cssvd = tmp_path / "cssvd.gpkg"
    cssvd.write_bytes(b"")
    monkeypatch.setattr(sweep.cc, "CSSVD_PATH", str(cssvd))  # CSSVD present: empty set fails
    good = {
        "rule_counts": {"coldci_bg_train_small_dropped": 3, "coldci_bg_holdout_small_dropped": 0},
        "cv_group_counts": {"unified": True, "n_groups_before": 9, "n_groups_after": 4,
                            "n_groups_not_h3": 0},
    }  # fmt: skip
    data = {"cssvd_cocoa_holdout": np.zeros((5, 2, 64))}
    sweep.check_spec_b1(good, data)
    bad = json.loads(json.dumps(good))
    bad["rule_counts"]["coldci_bg_train_small_dropped"] = 0
    with pytest.raises(SystemExit, match="n_small_dropped"):
        sweep.check_spec_b1(bad, data)
    with pytest.raises(SystemExit, match="CSSVD"):
        sweep.check_spec_b1(good, {})
    bad = json.loads(json.dumps(good))
    bad["cv_group_counts"]["n_groups_not_h3"] = 2
    with pytest.raises(SystemExit, match="H3"):
        sweep.check_spec_b1(bad, data)
    # without the (unshared) CSSVD file, an empty CSSVD held-out set only warns
    monkeypatch.setattr(sweep.cc, "CSSVD_PATH", None)
    sweep.check_spec_b1(good, {})


# ==========================================================================================
# build_wide_dataset end to end on a synthetic 22 km x 22 km AOI
# ==========================================================================================

LEFT, BOTTOM, RES, SIZE = 0.0, 5.0, 5e-4, 400  # 400 x 400 px of ~55 m
TOP, RIGHT = BOTTOM + SIZE * RES, LEFT + SIZE * RES
TILE = "TST01"
YEARS = [2020, 2021]


def _raster(path, data, dtype) -> None:
    count = data.shape[0] if data.ndim == 3 else 1
    with rasterio.open(
        path, "w", driver="GTiff", width=SIZE, height=SIZE, count=count, dtype=dtype,
        crs="EPSG:4326", transform=from_origin(LEFT, TOP, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(data if data.ndim == 3 else data[None])


def forty_stack(size: int) -> np.ndarray:
    """(5, size, size) ForTy 2020 probability stack: a quarter of the pixels (even row and
    column) are forest by argmax, primary where the column is a multiple of 4, naturally
    regenerating otherwise; the rest is tree crops by argmax, except other land (all bands
    0) in the last 20 rows. Band 1 is never in {1, 2}, so the old band-1 rule finds nothing."""
    st = np.zeros((5, size, size), dtype=np.uint8)
    st[4] = 240
    st[3] = 6  # some mass on another band, as in the real file
    fr = np.zeros((size, size), dtype=bool)
    fr[::2, ::2] = True
    prim = fr & (np.arange(size)[None, :] % 4 == 0)
    st[4][fr] = 3
    st[0][prim] = 240
    st[1][fr & ~prim] = 240
    st[:, -20:, :] = 0
    return st


def _px_centre(v: float, origin: float) -> float:
    return origin + (np.floor((v - origin) / RES) + 0.5) * RES


def _sq(cx: float, cy: float, side_m: float) -> Polygon:
    h = side_m * DEG_PER_M / 2
    return box(cx - h, cy - h, cx + h, cy + h)


@pytest.fixture
def synthetic_aoi(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    paths = {}
    for yr in YEARS:
        paths[yr] = tmp_path / f"aef_{TILE}_{yr}.tif"
        _raster(paths[yr], rng.integers(1, 100, (64, SIZE, SIZE), dtype=np.int8), "int8")
    _raster(tmp_path / "forty.tif", forty_stack(SIZE), "uint8")
    wc_dir = tmp_path / "wc"
    wc_dir.mkdir()
    wc = np.full((SIZE, SIZE), 10, dtype=np.uint8)
    wc[1::2, 1::2] = np.array([20, 30, 40, 50, 60, 80], dtype=np.uint8)[
        np.arange(SIZE // 2)[:, None] % 6
    ].repeat(SIZE // 2, axis=1)
    _raster(wc_dir / "ESA_WorldCover_10m_2021_v200_TST_Map.tif", wc, "uint8")

    # Reference units on a 6 x 6 grid of sites 0.03 deg (3.3 km) apart, one per site.
    sites = [(0.02 + 0.03 * i, 5.02 + 0.03 * j) for j in range(6) for i in range(6)]
    kinds = ["farm", "coldci_cocoa", "coldci_bg", "point", "cssvd", "coldci_bg_small"]
    farms, pts, cssvd_rows, coldci_rows = [], [], [], []
    for k, (x, y) in enumerate(sites):
        kind = kinds[k % len(kinds)]
        if kind == "farm":
            farms.append((900 + k, _sq(x, y, 160)))
            # A second farm with a 70 m gap to the east, so the in-source buffer has something to do.
            farms.append((1900 + k, _sq(x + 230 * DEG_PER_M, y, 160)))
        elif kind == "point":
            pts.append((700 + k, Point(_px_centre(x, LEFT), _px_centre(y, BOTTOM))))
        elif kind == "cssvd":
            cssvd_rows.append((k, Point(x, y)))
        elif kind == "coldci_cocoa":
            coldci_rows.append(("cocoa", _sq(x, y, 220)))
        elif kind == "coldci_bg":
            coldci_rows.append(("background", _sq(x, y, 200)))
            # A second background polygon with a 60 m gap to the first.
            coldci_rows.append(("background", _sq(x + 260 * DEG_PER_M, y, 200)))
        else:
            coldci_rows.append(("background", _sq(x, y, 30)))  # 0.09 ha, under 0.25
    farm_gdf = gpd.GeoDataFrame(
        {"OBJECT_ID": [f[0] for f in farms], "Canopy_Sta": "closed", "Shd_Trees": "Yes",
         "No_Shd_Tre": 3, "Region": "R", "District": "D", "Date": "2024-11-01"},
        geometry=[f[1] for f in farms], crs="EPSG:4326",
    )  # fmt: skip
    pt_gdf = gpd.GeoDataFrame(
        {"OBJECT_ID": [p[0] for p in pts], "CLASS": "Rubber"},
        geometry=[p[1] for p in pts],
        crs="EPSG:4326",
    )
    gh = tmp_path / "ghana.gpkg"
    farm_gdf.to_file(gh, layer="cocoa_farms", driver="GPKG")
    pt_gdf.to_file(gh, layer="other_land_uses", driver="GPKG")
    cssvd = gpd.GeoDataFrame(
        {"area_ha": 1.0}, geometry=[c[1] for c in cssvd_rows], crs="EPSG:4326",
        index=[c[0] for c in cssvd_rows],
    )  # fmt: skip
    cssvd["r_deg"] = np.sqrt(cssvd["area_ha"] * 10_000 / np.pi) / 111_320
    coldci = gpd.GeoDataFrame(
        {"class": [c[0] for c in coldci_rows], "coldci_fid": np.arange(len(coldci_rows)) + 1},
        geometry=[c[1] for c in coldci_rows],
        crs="EPSG:4326",
    )
    poly273 = tmp_path / "p273.gpkg"
    gpd.GeoDataFrame(geometry=[_sq(3.0, 9.0, 100)], crs="EPSG:4326").to_file(poly273)
    drone = tmp_path / "drone.gpkg"
    gpd.GeoDataFrame(geometry=[_sq(0.19, 5.19, 100)], crs="EPSG:4326").to_file(drone)
    pluto = tmp_path / "pluto.gpkg"
    gpd.GeoDataFrame(
        {"driver": ["cocoa", "rubber", "cocoa"]},
        geometry=[Point(0.19, 5.01), Point(0.18, 5.01), Point(40.0, 5.0)],
        crs="EPSG:4326",
    ).to_file(pluto)

    monkeypatch.setattr(cc, "aef_path", lambda yr: str(paths[yr]))
    monkeypatch.setattr(cc, "aef_tile_year_path", lambda t, yr: paths[yr] if t == TILE else None)
    monkeypatch.setattr(aef, "AEF_TILES", [TILE])
    monkeypatch.setattr(aef, "_AEF_TILE_BOUNDS", {TILE: (LEFT, BOTTOM, RIGHT, TOP)})
    monkeypatch.setattr(cc, "load_cssvd", lambda log_note="": cssvd.copy())
    monkeypatch.setattr(cc, "load_coldci", lambda: coldci.copy())
    monkeypatch.setattr(aef, "GHANA_COCOA_GPKG", gh)
    monkeypatch.setattr(cc, "POLY273_PATH", str(poly273))
    monkeypatch.setattr(cc, "DRONE_PATH", str(drone))
    monkeypatch.setattr(cc, "PLUTO_DEFAULT", str(pluto))
    monkeypatch.setattr(aef, "FORTY2020_PATH", str(tmp_path / "forty.tif"))
    monkeypatch.setattr(cc, "WORLDCOVER_DIR", wc_dir)
    monkeypatch.setattr(cc, "AEF_OUT_ROOT", tmp_path / "out")
    for name, v in (("TILE_XMIN", LEFT), ("TILE_XMAX", RIGHT), ("TILE_YMIN", BOTTOM),
                    ("TILE_YMAX", TOP)):  # fmt: skip
        monkeypatch.setattr(cc, name, v)
    monkeypatch.setattr(aef, "NEG_SAMPLE_CAP_UNRATIOED", 4000)
    monkeypatch.setattr(sweep, "SPEC_B1_N_MAP_NEG", 2000)
    # The CIV + Ghana mask of the map-derived negatives: the whole synthetic AOI.
    monkeypatch.setattr(cc, "load_study_countries_geom", lambda: box(LEFT, BOTTOM, RIGHT, TOP))
    monkeypatch.setattr(aef, "DEDUPE_TILES", False)
    # Hold out the cells of every fourth site (farms, COLD-CI, points and CSSVD among them).
    cells = {h3.latlng_to_cell(y, x, 6) for k, (x, y) in enumerate(sites) if k % 4 == 0}
    return {"cells": cells, "coldci": coldci}


def _build(**kw: object) -> dict:
    return sweep.build_wide_dataset(
        YEARS, 0.2, "forty2020", "balanced", None, coldci_min_background_ha=0.25,
        score_cssvd_holdout=True, **kw,
    )  # fmt: skip


def _cell_of(groups) -> list[str]:
    return [g.rsplit("_", 1)[-1] for g in np.asarray(groups).tolist()]


def test_build_spec_b1_end_to_end(synthetic_aoi, tmp_path):
    cells = synthetic_aoi["cells"]
    data = _build(
        seed=0, h3_cv_groups=True, cross_source_buffer_m=100.0, exclude_drone_pluto=True,
        map_holdout=True, holdout_cells=cells, dedupe_tiles=True,
    )  # fmt: skip
    info = json.loads(str(data["build_info_json"].item()))
    assert info["holdout_cells_source"] == "read"
    assert set(data["holdout_cell_ids"].tolist()) == cells
    assert info["exclusion_extra_positives"] == {"drone": 1, "pluto": 1}

    # Groups unified: every training group is an H3 cell, none of them held out.
    groups = data["groups"]
    assert all(g.startswith("h3_") for g in groups.tolist())
    gc = info["cv_group_counts"]
    assert gc["unified"]
    assert gc["n_groups_not_h3"] == 0
    assert gc["n_groups_after"] < gc["n_groups_before"]
    assert not set(_cell_of(groups)) & cells
    # Cocoa and background of one cell share the group.
    n_c = len(data["cocoa_stack"])
    shared = set(groups[:n_c].tolist()) & set(groups[n_c:].tolist())
    assert shared

    # Held-out map-derived blocks: inside held-out cells, absent from training.
    for key, src in (("forest_bg_holdout", "forest"), ("worldcover_bg_holdout", "worldcover")):
        X = data[key]
        assert len(X) > 0
        assert len(data[f"{key}_groups"]) == len(data[f"{key}_units"]) == len(X)
        assert set(_cell_of(data[f"{key}_groups"])) <= cells
        assert set(data[f"{key}_sources"].tolist()) == {src}
        assert set(data[f"{key}_tiles"].tolist()) == {TILE}
        train_rows = {r.tobytes() for r in data["background_stack"]}
        assert not any(r.tobytes() in train_rows for r in X)
    assert not {"forest_bg_holdout", "worldcover_bg_holdout"} & set(data["sources"].tolist())

    # The small-patch rule and the CSSVD held-out set are both active (the B1 asserts).
    sweep.check_spec_b1(info, data)
    assert len(data["cssvd_cocoa_holdout"]) > 0
    assert info["cross_source_buffer"]["buffer_m"] == 100.0

    # Every COLD-CI unit of the cache has a side-table record with its area.
    table = cc.unit_attrs_frame(data)
    coldci_units = set(data["units"].tolist()) | set(data["coldci_bg_holdout_units"].tolist())
    coldci_units = {u for u in coldci_units if u.startswith("coldci:")}
    assert coldci_units <= set(table.index)
    assert (table.loc[sorted(coldci_units), "area_ha"] > 0.25).all()

    # The cache round-trips: a second call loads it and returns the same arrays.
    again = _build(
        seed=0, h3_cv_groups=True, cross_source_buffer_m=100.0, exclude_drone_pluto=True,
        map_holdout=True, holdout_cells=cells, dedupe_tiles=True,
    )  # fmt: skip
    np.testing.assert_array_equal(again["forest_bg_holdout"], data["forest_bg_holdout"])
    assert again["groups"].tolist() == groups.tolist()


def test_build_cross_source_buffer_drops_units_near_heldout(synthetic_aoi):
    cells = synthetic_aoi["cells"]
    base = _build(seed=0, holdout_cells=cells)
    buf = _build(seed=0, holdout_cells=cells, cross_source_buffer_m=5000.0)
    info = json.loads(str(buf["build_info_json"].item()))
    dropped = {k: v["units_dropped"] for k, v in info["cross_source_buffer"]["per_source"].items()}
    # A 5 km buffer reaches across sources from every held-out site to its neighbours.
    assert sum(dropped.values()) > 0
    assert len([k for k, v in dropped.items() if v > 0]) >= 2
    gone = set(base["units"].tolist()) - set(buf["units"].tolist())
    assert len(gone) == sum(v for k, v in dropped.items())
    assert set(buf["units"].tolist()) <= set(base["units"].tolist())
    # Held-out sets are untouched by the buffer.
    for key in sweep.HOLDOUT_SET_KEYS:
        np.testing.assert_array_equal(base[key], buf[key])
    # Default groups are the per-source keys, not unified.
    assert not all(g.startswith("h3_") for g in base["groups"].tolist())


def test_build_draws_and_persists_cells(synthetic_aoi, tmp_path):
    a = _build(seed=0)
    info = json.loads(str(a["build_info_json"].item()))
    assert info["holdout_cells_source"] == "drawn"
    assert info["holdout_params"]["seed"] == 0
    drawn = set(a["holdout_cell_ids"].tolist())
    assert drawn
    path = tmp_path / "holdout_cells.json"
    cc.write_holdout_cells(path, drawn, 6, info["holdout_params"])
    read, _, _ = cc.read_holdout_cells(path, 6)
    b = _build(seed=0, holdout_cells=read)
    for key in (*sweep.HOLDOUT_SET_KEYS, "cssvd_cocoa_holdout"):
        np.testing.assert_array_equal(a[key], b[key])
    assert a["units"].tolist() == b["units"].tolist()
    np.testing.assert_array_equal(a["cocoa_stack"], b["cocoa_stack"])


def test_seed_changes_the_bulk_draw(synthetic_aoi):
    cells = synthetic_aoi["cells"]
    a = _build(seed=0, holdout_cells=cells)
    b = _build(seed=1, holdout_cells=cells)
    fa = a["background_stack"][a["sources"][len(a["cocoa_stack"]) :] == "forest"]
    fb = b["background_stack"][b["sources"][len(b["cocoa_stack"]) :] == "forest"]
    assert len(fa)
    assert len(fb)
    assert not np.array_equal(fa, fb)
    np.testing.assert_array_equal(a["ghana_cocoa_holdout"], b["ghana_cocoa_holdout"])


def test_main_spec_b1_writes_cells_config_and_map_block(synthetic_aoi, tmp_path, monkeypatch):
    # Run folders are named by the second; give each run its own name.
    stamps = iter(f"20261008_0000{i:02d}" for i in range(60))
    real_strftime = sweep.time.strftime
    monkeypatch.setattr(
        sweep.time, "strftime",
        lambda fmt, *a: next(stamps) if fmt == "%Y%m%d_%H%M%S" else real_strftime(fmt, *a),
    )  # fmt: skip
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models", "lr"]
    sweep.main(argv)
    run = tmp_path / "out" / "yrwindow_20261008_000000"
    cfg = json.loads((run / "run_config.json").read_text())
    assert cfg["seed"] == 0
    assert cfg["spec_b1"]
    cells, _, sha = cc.read_holdout_cells(run / "holdout_cells.json", 6)
    assert cfg["holdout_cells_sha256"] == sha
    assert cfg["build_info"]["cv_group_counts"]["n_groups_not_h3"] == 0
    assert sweep.dataset_cache_key_from_config(cfg) in cfg["dataset_cache"]
    metrics = json.loads((run / "metrics.json").read_text())
    block = metrics["windows"]["2020-2020"]["map_derived"]
    assert set(block) == {
        "forest_same_window", "forest_shifted_window",
        "worldcover_same_window", "worldcover_shifted_window",
    }  # fmt: skip
    assert 0.0 <= block["forest_same_window"]["fpr"] <= 1.0
    assert "map_derived" in metrics["pooled"]["2020-2020_pooled"]["per_year"]["2021"]
    assert metrics["holdout_coverage"]["forest_bg"]["n_samples"] > 0

    # A second run reads the persisted cells and lands on the same held-out sets.
    sweep.main([*argv, "--holdout-cells", str(run / "holdout_cells.json")])
    run2 = tmp_path / "out" / "yrwindow_20261008_000001"
    cfg2 = json.loads((run2 / "run_config.json").read_text())
    assert cfg2["holdout_cells_sha256"] == sha
    assert not (run2 / "holdout_cells.json").exists()
    assert set(json.loads((run / "holdout_cells.json").read_text())["cells"]) == cells
