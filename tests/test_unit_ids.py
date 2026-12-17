"""Unit ids, source tags, Ghana attributes and the I10 label rules (synthetic data only).

The extractors in aef_classifier.py are run against two small synthetic GeoTIFF years and
a synthetic GeoPackage written to tmp_path; nothing from the data share is read.
"""

import json
import sys

import compass_common as cc
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

# aef_classifier reads the 30NVN path and every tile's bounds at import time. Stub both
# for the import so this file never touches the share (a no-op if another test module
# already imported it).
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

YEARS = [2020, 2021]
TILE = "TST01"
# 200 x 200 px at 1e-4 deg, lon 0.00..0.02, lat 5.00..5.02 (UTM 31N).
LEFT, TOP, RES, SIZE = 0.0, 5.02, 1e-4, 200
DEG_PER_M = 1 / 111_320


def _square(cx: float, cy: float, side_m: float) -> Polygon:
    h = side_m * DEG_PER_M / 2
    return box(cx - h, cy - h, cx + h, cy + h)


@pytest.fixture
def tile_srcs(tmp_path, monkeypatch):
    """{year: {TILE: dataset}} over two synthetic 64-band years, all pixels valid."""
    rng = np.random.default_rng(0)
    transform = from_origin(LEFT, TOP, RES, RES)
    srcs = {}
    for yr in YEARS:
        path = tmp_path / f"aef_{TILE}_{yr}.tif"
        data = rng.integers(1, 100, (64, SIZE, SIZE), dtype=np.int8)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=SIZE,
            height=SIZE,
            count=64,
            dtype="int8",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(data)
        srcs[yr] = {TILE: rasterio.open(path)}
    monkeypatch.setattr(aef, "_AEF_TILE_BOUNDS", {TILE: (LEFT, TOP - SIZE * RES, 0.02, TOP)})
    monkeypatch.setattr(aef, "AEF_TILES", [TILE])
    yield srcs
    for m in srcs.values():
        for s in m.values():
            s.close()


@pytest.fixture
def ghana_gpkg(tmp_path, monkeypatch):
    """Synthetic CERSGIS layers: 8 farms (40 m squares) and 6 other-land-use points."""
    farms = gpd.GeoDataFrame(
        {
            "OBJECT_ID": [101, 102, 103, 104, 105, 106, 107, 108],
            "Canopy_Sta": ["closed", "gaps", "open", "closed", "gaps", "open", None, "closed"],
            "Shd_Trees": ["Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No"],
            "No_Shd_Tre": [3, 0, 12, 0, 7, 0, 1, 0],
            "Region": ["Ashanti"] * 8,
            "District": ["D1", "D1", "D2", "D2", "D3", "D3", "D4", "D4"],
            "Date": pd.to_datetime(["2024-11-0" + str(i + 1) for i in range(8)]),
        },
        geometry=[_square(0.002 + 0.002 * i, 5.004, 40) for i in range(8)],
        crs="EPSG:4326",
    )
    pts = gpd.GeoDataFrame(
        {
            "OBJECT_ID": [201, 202, 203, 204, 205, 206],
            "CLASS": ["Oil Palm", "Rubber", "Galamsey", "Open/Degraded Forest", "Water", "Rubber"],
        },
        geometry=[Point(0.003 + 0.0025 * i, 5.012) for i in range(6)],
        crs="EPSG:4326",
    )
    path = tmp_path / "ghana.gpkg"
    farms.to_file(path, layer="cocoa_farms", driver="GPKG")
    pts.to_file(path, layer="other_land_uses", driver="GPKG")
    monkeypatch.setattr(aef, "GHANA_COCOA_GPKG", path)
    return farms, pts


@pytest.fixture
def coldci_all():
    """COLD-CI-like layer: 3 cocoa polygons, 6 background polygons of 0.1 / 0.2 / 0.3 /
    0.5 / 1.0 / 0.24 ha (square sides from area, so local-UTM area is close to nominal)."""
    bg_ha = [0.1, 0.2, 0.3, 0.5, 1.0, 0.24]
    geoms = [_square(0.003 + 0.004 * i, 5.016, 60) for i in range(3)]
    geoms += [_square(0.002 + 0.003 * i, 5.008, np.sqrt(a * 10_000)) for i, a in enumerate(bg_ha)]
    return gpd.GeoDataFrame(
        {
            "class": ["cocoa"] * 3 + ["background"] * 6,
            "coldci_fid": np.arange(1, 10) * 10,
            "nominal_ha": [np.nan] * 3 + bg_ha,
        },
        geometry=geoms,
        crs="EPSG:4326",
    )


def _all_cells(gdf: gpd.GeoDataFrame) -> set:
    cent = gdf.geometry.representative_point()
    return {cc.h3_groups(np.array([c.x]), np.array([c.y]), prefix="x")[0][2:] for c in cent}


def _check_aligned(
    X: np.ndarray, groups: np.ndarray, xs: np.ndarray, meta: dict, source: str
) -> None:
    assert len(meta["units"]) == len(meta["sources"]) == len(X) == len(groups) == len(xs)
    assert set(meta["sources"].tolist()) <= set(cc.SOURCE_TAGS)
    assert set(meta["sources"].tolist()) == {source}
    assert all(u.startswith(f"{source}:") for u in meta["units"].tolist())
    # A unit never spans two CV groups: every unit sits inside exactly one group.
    pairs = pd.DataFrame({"u": meta["units"], "g": groups})
    assert (pairs.groupby("u")["g"].nunique() == 1).all()


# ==========================================================================================
# compass_common helpers
# ==========================================================================================


def test_make_unit_ids_prefix_and_duplicates():
    ids = cc.make_unit_ids("ghana_farm", [5, 7, 5, 5])
    assert ids.tolist() == ["ghana_farm:5", "ghana_farm:7", "ghana_farm:5#1", "ghana_farm:5#2"]
    with pytest.raises(ValueError, match="unknown source tag"):
        cc.make_unit_ids("ghana", [1])
    assert cc.source_tags("coldci", 3).tolist() == ["coldci"] * 3
    assert cc.block_unit_ids("forest", np.array(["blk_1_2"])).tolist() == ["forest:blk_1_2"]


def test_local_utm_epsg_zones():
    lon = np.array([-8.5, -3.0, 0.5, 2.0])
    lat = np.array([6.0, 6.0, 6.0, -1.0])
    assert cc.local_utm_epsg(lon, lat).tolist() == [32629, 32630, 32631, 32731]


def test_small_polygon_mask_drops_exactly_under_threshold(coldci_all):
    bg = coldci_all[coldci_all["class"] == "background"].reset_index(drop=True)
    area = cc.area_ha_local_utm(bg)
    np.testing.assert_allclose(area, bg["nominal_ha"], rtol=0.02)
    small = cc.small_polygon_mask(bg, 0.25)
    assert small.tolist() == (area < 0.25).tolist()
    assert bg.loc[small, "nominal_ha"].tolist() == [0.1, 0.2, 0.24]


def test_area_uses_each_polygons_own_zone():
    """A 1 ha square near 8.5 W (zone 29) and one near 0.5 E (zone 31) both read ~1 ha."""
    gdf = gpd.GeoDataFrame(
        geometry=[_square(-8.5, 6.0, 100), _square(0.5, 6.0, 100)], crs="EPSG:4326"
    )
    np.testing.assert_allclose(cc.area_ha_local_utm(gdf), [1.0, 1.0], rtol=0.02)


def test_unit_attr_records_json_safe_and_missing_columns():
    df = pd.DataFrame(
        {
            "OBJECT_ID": np.array([1, 2], dtype=np.int64),
            "No_Shd_Tre": [np.nan, 4.0],
            "Date": pd.to_datetime(["2024-10-01", None]),
        }
    )
    recs = cc.unit_attr_records(df, np.array(["ghana_farm:1", "ghana_farm:2"]), cc.GHANA_FARM_ATTRS)
    json.dumps(recs)  # must serialise
    assert recs[0]["unit_id"] == "ghana_farm:1"
    assert recs[0]["OBJECT_ID"] == 1
    assert recs[0]["No_Shd_Tre"] is None
    assert recs[0]["Date"].startswith("2024-10-01")
    assert recs[1]["Date"] is None
    assert recs[1]["Canopy_Sta"] is None  # column absent from the layer


# ==========================================================================================
# extractors
# ==========================================================================================


def test_ghana_farm_units_align_and_attrs_one_row_per_unit(tile_srcs, ghana_gpkg):
    farms, _ = ghana_gpkg
    meta: dict = {}
    X, groups, xs, _ = aef.extract_ghana_cocoa_multiyear(
        tile_srcs, holdout_tile_ids=set(), meta_out=meta
    )
    assert X.shape[1:] == (len(YEARS), 64)
    assert len(X) > 0
    _check_aligned(X, groups, xs, meta, "ghana_farm")
    units = set(meta["units"].tolist())
    assert units == {f"ghana_farm:{i}" for i in farms["OBJECT_ID"]}
    attrs = pd.DataFrame(meta["attrs"])
    assert len(attrs) == attrs["unit_id"].nunique() == len(units)
    assert set(attrs["unit_id"]) == units
    assert list(attrs.columns) == ["unit_id", *cc.GHANA_FARM_ATTRS, "area_ha"]
    # 40 m squares: about 0.16 ha each, measured in the local UTM zone.
    np.testing.assert_allclose(attrs["area_ha"], 0.16, rtol=0.03)
    row = attrs.set_index("unit_id").loc["ghana_farm:103"]
    assert row["Canopy_Sta"] == "open"
    assert row["No_Shd_Tre"] == 12
    assert row["District"] == "D2"

    _, counts = np.unique(meta["units"], return_counts=True)
    assert counts.sum() == len(X)


def test_ghana_farm_holdout_side_and_return_unchanged(tile_srcs, ghana_gpkg):
    farms, _ = ghana_gpkg
    cells = _all_cells(farms)
    meta: dict = {}
    X_h, g_h, xs_h, _ = aef.extract_ghana_cocoa_multiyear(
        tile_srcs, holdout=True, holdout_tile_ids=cells, meta_out=meta
    )
    X_ref, g_ref, xs_ref, _ = aef.extract_ghana_cocoa_multiyear(
        tile_srcs, holdout=True, holdout_tile_ids=cells
    )
    np.testing.assert_array_equal(X_h, X_ref)
    np.testing.assert_array_equal(g_h, g_ref)
    np.testing.assert_array_equal(xs_h, xs_ref)
    _check_aligned(X_h, g_h, xs_h, meta, "ghana_farm")
    assert len(set(meta["units"].tolist())) == len(farms)


def test_ghana_point_units_carry_class(tile_srcs, ghana_gpkg):
    _, pts = ghana_gpkg
    meta: dict = {}
    X, groups, xs, _ = aef.extract_ghana_background_multiyear(
        tile_srcs, holdout_tile_ids=set(), meta_out=meta
    )
    _check_aligned(X, groups, xs, meta, "ghana_point")
    kept = pts[pts["CLASS"].isin(aef.GHANA_NEG_CLASSES)]
    assert set(meta["units"].tolist()) == {f"ghana_point:{i}" for i in kept["OBJECT_ID"]}
    attrs = pd.DataFrame(meta["attrs"]).set_index("unit_id")
    assert attrs.index.is_unique
    assert attrs.loc["ghana_point:203", "CLASS"] == "Galamsey"
    assert attrs["area_ha"].isna().all()


def test_coldci_units_and_small_patch_rule(tile_srcs, coldci_all):
    kw = {"holdout_tile_ids": set()}
    base: dict = {}
    X0, g0, xs0, _ = aef.extract_coldci_multiyear(
        coldci_all, tile_srcs, class_filter="background", meta_out=base, **kw
    )
    _check_aligned(X0, g0, xs0, base, "coldci")
    bg_fids = coldci_all.loc[coldci_all["class"] == "background", "coldci_fid"]
    assert set(base["units"].tolist()) == {f"coldci:{f}" for f in bg_fids}
    assert base["n_small_dropped"] == 0
    rec = pd.DataFrame(base["attrs"]).set_index("unit_id")
    assert set(rec.index) == set(base["units"].tolist())
    assert (rec["cls"] == "background").all()
    nominal = coldci_all.set_index(coldci_all["coldci_fid"].map(lambda f: f"coldci:{f}"))[
        "nominal_ha"
    ]
    np.testing.assert_allclose(rec["area_ha"], nominal.loc[rec.index], rtol=0.02)

    ruled: dict = {}
    X1, g1, xs1, _ = aef.extract_coldci_multiyear(
        coldci_all, tile_srcs, class_filter="background", min_background_ha=0.25,
        meta_out=ruled, **kw,
    )  # fmt: skip
    _check_aligned(X1, g1, xs1, ruled, "coldci")
    small_fids = coldci_all.loc[
        (coldci_all["class"] == "background") & (coldci_all["nominal_ha"] < 0.25), "coldci_fid"
    ]
    assert ruled["n_small_dropped"] == len(small_fids) == 3
    dropped = set(base["units"].tolist()) - set(ruled["units"].tolist())
    assert dropped == {f"coldci:{f}" for f in small_fids}
    # Big polygons keep exactly the pixels they had without the rule.
    keep0 = ~np.isin(base["units"], list(dropped))
    np.testing.assert_array_equal(X0[keep0], X1)

    # The rule never touches cocoa.
    c0: dict = {}
    c1: dict = {}
    Xc0, *_ = aef.extract_coldci_multiyear(
        coldci_all, tile_srcs, class_filter="cocoa", meta_out=c0, **kw
    )
    Xc1, *_ = aef.extract_coldci_multiyear(
        coldci_all, tile_srcs, class_filter="cocoa", min_background_ha=0.25, meta_out=c1, **kw
    )
    np.testing.assert_array_equal(Xc0, Xc1)
    assert c0["units"].tolist() == c1["units"].tolist()


def test_coldci_rule_applies_on_holdout_side(tile_srcs, coldci_all):
    cells = _all_cells(coldci_all)
    meta: dict = {}
    aef.extract_coldci_multiyear(
        coldci_all, tile_srcs, class_filter="background", holdout=True,
        holdout_tile_ids=cells, min_background_ha=0.25, meta_out=meta,
    )  # fmt: skip
    assert meta["n_small_dropped"] == 3
    assert len(set(meta["units"].tolist())) == 3


def test_cssvd_units_use_row_index(tile_srcs):
    srcs = {yr: m[TILE] for yr, m in tile_srcs.items()}
    cssvd = gpd.GeoDataFrame(
        {"area_ha": [0.5, 0.8, 1.0]},
        geometry=[Point(0.004, 5.004), Point(0.010, 5.010), Point(0.016, 5.016)],
        crs="EPSG:4326",
        index=[3, 7, 9],
    )
    cssvd["r_deg"] = np.sqrt(cssvd["area_ha"] * 10_000 / np.pi) / 111_320
    meta: dict = {}
    X, groups, xs, _ = aef.extract_cssvd_multiyear(
        cssvd, srcs, holdout=False, holdout_tile_ids=set(), meta_out=meta
    )
    _check_aligned(X, groups, xs, meta, "cssvd")
    assert set(meta["units"].tolist()) == {"cssvd:3", "cssvd:7", "cssvd:9"}
    # The unit is the plot, exactly like the existing 'plot_<idx>' CV group.
    assert [u.split(":")[1] for u in meta["units"]] == [g.split("_")[1] for g in groups]


def test_bulk_negative_units_are_blocks(monkeypatch):
    rng = np.random.default_rng(1)
    n = 50
    xs = rng.uniform(0.0, 0.1, n)
    ys = rng.uniform(5.0, 5.1, n)
    monkeypatch.setattr(
        aef, "sample_forest_background_coords_forty2020",
        lambda n_target, excl, country_geom=None, meta_out=None: (xs, ys, np.ones(n)),
    )  # fmt: skip
    monkeypatch.setattr(
        cc, "sample_worldcover_background_coords",
        lambda n_target, excl, country_geom=None: (xs, ys, np.ones(n)),
    )  # fmt: skip
    stack = rng.integers(1, 50, (n, 2, 64)).astype(np.float32)
    stack[[4, 9]] = 0  # two no-data pixels are filtered out
    monkeypatch.setattr(aef, "lookup_all_years", lambda xs_, ys_, paths: stack.copy())
    paths = {2020: "a", 2021: "b"}

    mf: dict = {}
    X, groups, xs_k, _, _ = aef.extract_forest_background_multiyear(
        40, None, paths, forest_source="forty2020", meta_out=mf
    )
    _check_aligned(X, groups, xs_k, mf, "forest")
    assert [u.removeprefix("forest:") for u in mf["units"]] == groups.tolist()

    mw: dict = {}
    X, groups, xs_k, _, _ = aef.extract_worldcover_background_multiyear(
        40, None, paths, meta_out=mw
    )
    _check_aligned(X, groups, xs_k, mw, "worldcover")
    assert [u.removeprefix("worldcover:") for u in mw["units"]] == groups.tolist()


# ==========================================================================================
# dataset cache
# ==========================================================================================


def test_cache_key_unchanged_by_default_and_tagged_by_rules():
    args = ([2020, 2021, 2022], 0.2, "forty2020", "balanced", None, "all")
    default = sweep.dataset_cache_key(*args)
    assert default == sweep.dataset_cache_key(
        *args, coldci_min_background_ha=None, score_cssvd_holdout=False
    )
    assert "_cbgmin" not in default
    assert "_cssvdho" not in default
    ruled = sweep.dataset_cache_key(*args, coldci_min_background_ha=0.25, score_cssvd_holdout=True)
    assert "_cbgmin0.25_cssvdho_scheme" in ruled
    assert ruled.split("_years", 1)[1].split("_hf", 1)[0] == "2020-2021-2022"


def test_cache_roundtrip_units_and_side_table(tmp_path):
    units = cc.make_unit_ids("ghana_farm", [1, 2])
    data = {
        "groups": np.array(["g_a", "g_a", "g_b"], dtype=object),
        "units": np.array([units[0], units[0], units[1]], dtype=object),
        "sources": cc.source_tags("ghana_farm", 3),
        "unit_attrs_json": np.array(
            json.dumps(
                cc.unit_attr_records(
                    pd.DataFrame({"OBJECT_ID": [1, 2], "Canopy_Sta": ["open", "closed"]}),
                    units,
                    cc.GHANA_FARM_ATTRS,
                )
            )
        ),
    }
    path = tmp_path / "c.npz"
    np.savez(path, **data)
    with np.load(path, allow_pickle=True) as z:
        loaded = {k: z[k] for k in z.files}
    assert loaded["units"].tolist() == data["units"].tolist()
    table = cc.unit_attrs_frame(loaded)
    assert table.index.is_unique
    assert set(table.index) == set(loaded["units"].tolist())
    assert table.loc["ghana_farm:2", "Canopy_Sta"] == "closed"
    assert cc.unit_attrs_frame({}).empty
