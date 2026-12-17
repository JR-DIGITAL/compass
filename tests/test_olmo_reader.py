"""OlmoEarth v1.3 reader (scripts/olmo_store.py, compass_embeddings.OlmoReader) on a tiny
synthetic Zarr v3 store with the published layout: one group per UTM zone (29, 30), the
real zone grid and attributes (spatial:transform edge affine, EPSG:326NN), int8 embeddings
(time 2017..2025, band 128, y, x), sharded with zstd inner chunks of 64 bands and fill
-128. Shards are small here (128 x 128 px, inner 32 x 32) so a write stays cheap; the
published 2048 / 256 sizes only change the numbers. Values are written with zarr and read
back with zarr as the reference; nothing from the data share is read. The fixture writes
a mirror_manifest.json listing the written shards (2021: no window published), so the
store is complete; the mirror-state tests work on copies.
"""

import io
import json
import shutil
import sys
from pathlib import Path

import compass_common as cc
import compass_embeddings as ce
import numpy as np
import olmo_store as ost
import pyproj
import pytest
import zarr
from shapely.geometry import Polygon, box
from shapely.ops import transform as shp_transform

if "aef_classifier" not in sys.modules:  # same import guard as test_embedding_reader.py
    _orig_path, _orig_bounds = cc.aef_path, cc.aef_tile_bounds
    cc.aef_path = lambda year: f"/nonexistent/aef_{year}.tif"
    cc.aef_tile_bounds = dict
    try:
        import aef_classifier as aef
    finally:
        cc.aef_path, cc.aef_tile_bounds = _orig_path, _orig_bounds
else:
    import aef_classifier as aef

Y0 = 9_502_720
SHAPE = (9, 128, 1_867_776, 98_304)
SHARD = (1, 128, 128, 128)
INNER = (1, 64, 32, 32)
LAT = 6.5
SEAM = -6.0  # between zone 29 (west) and zone 30 (east)
H = W = 200  # written block per zone and year


def _rc(zone: int, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """README's to_index: (row, col) = (int((y - f) / e), int((x - c) / a))."""
    x, y = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True).transform(lon, lat)
    return np.floor((Y0 - np.asarray(y)) / 10).astype(int), np.floor(np.asarray(x) / 10).astype(int)


def _write_zone(root, zone: int, blocks: dict) -> None:
    g = zarr.open_group(root / f"utm{zone:02d}", mode="w", zarr_format=3)
    g.attrs.update(
        {
            "proj:code": f"EPSG:326{zone:02d}",
            "spatial:transform": [10, 0.0, 0, 0.0, -10, Y0],
            "spatial:registration": "pixel",
        }
    )
    g.create_array("time", data=np.arange(2017, 2026, dtype=np.int32))
    arr = g.create_array(
        "embeddings",
        shape=SHAPE,
        dtype="int8",
        chunks=INNER,
        shards=SHARD,
        compressors=zarr.codecs.ZstdCodec(level=3),
        fill_value=-128,
        dimension_names=("time", "band", "y", "x"),
    )
    for (t, r0, c0), block in blocks.items():
        arr[t, :, r0 : r0 + block.shape[1], c0 : c0 + block.shape[2]] = block


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Zones 29 and 30, years 2019 (t=2) and 2020 (t=3) written around (SEAM, LAT); 2021
    has no shard at all. Block origin offset so that shard and inner-chunk edges fall
    inside. Special pixels (offsets in the block): (5, 5) nodata in 2019 in both zones;
    (6, 6) band 70 only is -128 (partial: valid at 64 dims, dropped at 128); in zone 30
    block columns < 150 (up to ~500 m east of the seam, inside zone 30's wedge) are nodata
    in 2019, so the seam fallback must take zone 29's values there."""
    root = tmp_path_factory.mktemp("olmo") / "embeddings.zarr"
    zarr.open_group(root, mode="w", zarr_format=3)
    rng = np.random.default_rng(0)
    blocks, origin = {}, {}
    for zone in (29, 30):
        r, c = _rc(zone, SEAM, LAT)
        r0, c0 = int(r) - H // 2, int(c) - W // 2
        origin[zone] = (r0, c0)
        zb = {}
        for t in (2, 3):
            b = rng.integers(-127, 128, size=(128, H, W), dtype=np.int16).astype(np.int8)
            if t == 2:
                b[:, 5, 5] = -128
                b[70, 6, 6] = -128
                if zone == 30:
                    b[:, :, :150] = -128
            zb[(t, r0, c0)] = b
        _write_zone(root, zone, zb)
        blocks[zone] = zb
    expected = {y: ost.local_shards(root, [y]) for y in (2019, 2020, 2021)}
    assert expected[2019]
    assert expected[2020]
    assert not expected[2021]
    _write_manifest(root, expected)
    return {"root": root, "blocks": blocks, "origin": origin}


def _write_manifest(root, expected: dict, old_format: bool = False) -> None:
    """mirror_manifest.json next to root with one run listing `expected` {year: {key: size}};
    old_format: only etags (keys) and absent, as the first mirror run writes it."""
    years = {}
    for y, exp in expected.items():
        e = {"shards": len(exp), "absent": [], "etags": dict.fromkeys(exp, "x")}
        if not old_format:
            e["expected"] = exp
        years[str(y)] = e
    (root.parent / ost.MANIFEST_NAME).write_text(json.dumps({"runs": [{"years": years}]}))


def _copy_store(store: dict, tmp_path: Path) -> Path:
    """A writable copy of the fixture store (manifest included); returns its zarr root."""
    dst = tmp_path / "mirror"
    shutil.copytree(store["root"].parent, dst)
    return dst / "embeddings.zarr"


def _expected(store, zone: int, t: int, lon, lat) -> np.ndarray:
    """int8 (N, 128) by direct zarr indexing (README rule), -128 outside the block."""
    arr = zarr.open_array(store["root"] / f"utm{zone:02d}" / "embeddings", mode="r")
    rows, cols = _rc(zone, lon, lat)
    return np.stack([arr[t, :, r, c] for r, c in zip(rows, cols, strict=True)])


def _points_in_block(
    store, zone: int, n: int, seed: int, margin_px: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """n random WGS84 points inside the written block of `zone` (and inside its wedge)."""
    r0, c0 = store["origin"][zone]
    rng = np.random.default_rng(seed)
    x = (c0 + margin_px + rng.uniform(0, W - 2 * margin_px, n)) * 10
    y = Y0 - (r0 + margin_px + rng.uniform(0, H - 2 * margin_px, n)) * 10
    return pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform(x, y)


def test_dequantize_matches_readme_formula():
    q = np.arange(-127, 128, dtype=np.int16).astype(np.int8)[None, :]
    v = q.astype("float32")
    readme = (np.abs(v) / 127.5) ** 2.0 * np.sign(v)
    got = ost.dequantize(q)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, readme)  # bit-identical
    assert got.min() >= -1.0
    assert got.max() <= 1.0
    # any -128 in a vector -> the whole vector is zero
    q2 = np.array([[1, 2, 3], [5, -128, 7], [-128, -128, -128]], dtype=np.int8)
    out = ost.dequantize(q2)
    assert out[0].all()
    assert not out[1].any()
    assert not out[2].any()


def test_point_reads_equal_direct_indexing_and_nodata_is_zero(store):
    st = ost.OlmoStore([2019, 2020], store["root"], workers=4, verbose=False)
    # zone 29 points west of the seam, spanning shard and inner-chunk edges
    lon, lat = _points_in_block(store, 29, 400, seed=1, margin_px=1)
    keep = lon < SEAM
    lon, lat = lon[keep], lat[keep]
    for t, year in ((2, 2019), (3, 2020)):
        got = st.read_int8(lon, lat, year)
        np.testing.assert_array_equal(got, _expected(store, 29, t, lon, lat))
    r0, c0 = store["origin"][29]
    rows, cols = _rc(29, lon, lat)
    assert len(np.unique(rows // SHARD[2])) > 1  # crosses a shard edge
    assert len(np.unique(cols // INNER[3])) > 1  # and inner-chunk edges
    # float path: dequantised, nodata pixel (5, 5) in 2019 all zero, 2020 not
    x = (c0 + 5 + 0.5) * 10
    y = Y0 - (r0 + 5 + 0.5) * 10
    plon, plat = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform(x, y)
    out = st.extract_coords_multiyear(np.array([plon, lon[0]]), np.array([plat, lat[0]]))
    assert out.shape == (2, 2, 128)
    assert out.dtype == np.float32
    assert not out[0, 0].any()
    assert out[0, 1].any()
    np.testing.assert_array_equal(
        out[1, 0], ost.dequantize(_expected(store, 29, 2, lon[:1], lat[:1]))[0]
    )
    assert ce.embedded_mask(out).tolist() == [[False, True], [True, True]]
    st.close()


def test_point_on_shard_edge_pixels(store):
    """The four pixels around a shard corner inside the block, read by their centres."""
    st = ost.OlmoStore([2019], store["root"], workers=2, verbose=False)
    r0, c0 = store["origin"][29]
    rs = (r0 // SHARD[2] + 1) * SHARD[2]
    cs = (c0 // SHARD[3] + 1) * SHARD[3]
    rows = np.array([rs - 1, rs - 1, rs, rs])
    cols = np.array([cs - 1, cs, cs - 1, cs])
    x, y = cols * 10 + 5.0, Y0 - rows * 10 - 5.0
    lon, lat = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform(x, y)
    got = st.read_int8(lon, lat, 2019)
    block = store["blocks"][29][(2, r0, c0)]
    np.testing.assert_array_equal(got, block[:, rows - r0, cols - c0].T)
    st.close()


def test_zone_by_longitude_and_seam_fallback(store):
    st = ost.OlmoStore([2019, 2020], store["root"], workers=2, verbose=False)
    # points east of the seam (zone 30's wedge), inside both zones' blocks
    lon, lat = _points_in_block(store, 30, 300, seed=2, margin_px=2)
    lon, lat = lon[lon > SEAM], lat[lon > SEAM]
    assert len(lon) > 20
    e30 = _expected(store, 30, 2, lon, lat)
    e29 = _expected(store, 29, 2, lon, lat)
    nod30 = (e30 == -128).any(axis=1)
    assert nod30.any()
    assert (~nod30).any()
    got = st.read_int8(lon, lat, 2019)
    # home zone (30) where it has a value; zone 29 where zone 30 is nodata near the seam
    np.testing.assert_array_equal(got[~nod30], e30[~nod30])
    np.testing.assert_array_equal(got[nod30], e29[nod30])
    assert st.seam_fallback_px[2019] == int((nod30 & ~(e29 == -128).any(axis=1)).sum())
    # 2020: zone 30 holds values everywhere, no fallback
    np.testing.assert_array_equal(st.read_int8(lon, lat, 2020), _expected(store, 30, 3, lon, lat))
    assert st.seam_fallback_px[2020] == 0
    st.close()


def test_no_seam_retry_outside_the_seam_band(store, monkeypatch):
    """With a zero-width seam band the nodata strip of zone 30 stays nodata."""
    monkeypatch.setattr(ost, "SEAM_DEGREES", 0.0)
    st = ost.OlmoStore([2019], store["root"], workers=2, verbose=False)
    lon, lat = _points_in_block(store, 30, 300, seed=2, margin_px=2)
    lon, lat = lon[lon > SEAM], lat[lon > SEAM]
    nod30 = (_expected(store, 30, 2, lon, lat) == -128).any(axis=1)
    got = st.read_int8(lon, lat, 2019)
    assert nod30.any()
    assert (got[nod30] == -128).all()
    assert st.seam_fallback_px[2019] == 0
    st.close()


def test_absent_year_reads_as_unembedded_and_is_counted(store):
    st = ost.OlmoStore([2019, 2021], store["root"], workers=2, verbose=False)
    lon, lat = _points_in_block(store, 29, 50, seed=3, margin_px=8)
    out = st.extract_coords_multiyear(lon, lat)
    assert not out[:, 1].any()
    assert st.absent_px[2021] == 50
    # 2019: zone 30's all-nodata chunks (east of the seam) are unwritten but not absent
    east = lon > SEAM
    assert east.any()
    assert st.absent_px[2019] == 0
    assert out[~east, 0].any(axis=1).all()
    with pytest.raises(ValueError, match="no time step"):
        ost.OlmoStore([2016], store["root"], verbose=False, allow_incomplete=True)
    st.close()


def test_64_dims_are_the_first_64_bands(store):
    lon, lat = _points_in_block(store, 29, 200, seed=4, margin_px=1)
    lon, lat = lon[lon < SEAM], lat[lon < SEAM]
    r0, c0 = store["origin"][29]
    # add the partial-nodata pixel (6, 6): band 70 is -128
    px, py = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform(
        (c0 + 6.5) * 10, Y0 - (r0 + 6.5) * 10
    )
    lon, lat = np.r_[lon, px], np.r_[lat, py]
    r128 = ce.OlmoReader([2019], backend=ost.OlmoStore([2019], store["root"], 128, verbose=False))
    r64 = ce.OlmoReader(
        [2019], dims=64, backend=ost.OlmoStore([2019], store["root"], 64, verbose=False)
    )
    assert (r128.name, r128.n_dims, r64.name, r64.n_dims) == ("olmo", 128, "olmo64", 64)
    a, b = r128.points(lon, lat), r64.points(lon, lat)
    assert b.shape == (len(lon), 1, 64)
    np.testing.assert_array_equal(b[:-1], a[:-1, :, :64])
    assert not a[-1].any()
    assert b[-1].all()
    np.testing.assert_array_equal(
        b[-1, 0], ost.dequantize(_expected(store, 29, 2, [px], [py])[:, :64])[0]
    )
    with pytest.raises(ValueError, match="dims"):
        ce.OlmoReader([2019], dims=64, backend=ost.OlmoStore([2019], store["root"], 128))
    # olmo64 with count_hi_nodata: reads 128 bands, returns the same 64, counts the
    # pixel-years valid in 0-63 with -128 in 64-127 (here only the (6, 6) pixel)
    st = ost.OlmoStore([2019], store["root"], 64, verbose=False, count_hi_nodata=True)
    r64c = ce.OlmoReader([2019], dims=64, backend=st)
    np.testing.assert_array_equal(r64c.points(lon, lat), b)
    assert st.hi_nodata_px == {2019: 1}
    assert r64._dc.hi_nodata_px is None
    assert r128._dc.hi_nodata_px == {2019: 1}
    r128.close()
    r64.close()
    r64c.close()


def _utm_polygon(store, zone: int) -> Polygon:
    """An irregular polygon well inside zone `zone`'s written block, in WGS84."""
    r0, c0 = store["origin"][zone]
    cx, cy = (c0 + 40.3) * 10, Y0 - (r0 + 140.7) * 10
    pts = [(cx, cy), (cx + 233, cy + 41), (cx + 187, cy + 262), (cx + 31, cy + 198)]
    to_wgs = pyproj.Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform
    return shp_transform(to_wgs, Polygon(pts))


def test_polygon_centres_match_brute_force_and_values(store):
    geom = _utm_polygon(store, 29)
    assert geom.centroid.x < SEAM
    st = ost.OlmoStore([2019, 2020], store["root"], workers=2, verbose=False)
    lon, lat = st._polygon_pixels(geom)
    rows, cols = _rc(29, lon, lat)
    got = set(zip(rows.tolist(), cols.tolist(), strict=True))
    # brute force: every pixel whose centre lies in the polygon (in UTM)
    to_utm = pyproj.Transformer.from_crs(4326, 32629, always_xy=True).transform
    g = shp_transform(to_utm, geom)
    x0, y0, x1, y1 = g.bounds
    from shapely import contains_xy

    cc_ = np.arange(int(x0 // 10) - 3, int(x1 // 10) + 4)
    rr_ = np.arange(int((Y0 - y1) // 10) - 3, int((Y0 - y0) // 10) + 4)
    C, R = np.meshgrid(cc_, rr_)
    inside = contains_xy(g, C * 10 + 5.0, Y0 - R * 10 - 5.0)
    want = set(zip(R[inside].tolist(), C[inside].tolist(), strict=True))
    assert got == want
    assert len(want) > 300
    # the reader returns those pixels' values (2019 nodata pixels dropped by full coverage)
    r = ce.OlmoReader([2019, 2020], backend=st, tile_routing=False)
    px, plon, plat = r.polygon(geom)
    assert px.shape[1:] == (2, 128)
    assert len(plon) == len(px)
    exp = np.stack([ost.dequantize(_expected(store, 29, t, plon, plat)) for t in (2, 3)], axis=1)
    np.testing.assert_array_equal(px, exp)
    r.close()


def test_polygon_cap_seeded_and_tile_routing(store, monkeypatch):
    geom = _utm_polygon(store, 29)
    st = ost.OlmoStore([2019], store["root"], workers=2, verbose=False)
    n_all = len(st._polygon_pixels(geom)[0])
    draws = []
    for _ in range(2):
        r = ce.OlmoReader(
            [2019],
            backend=ost.OlmoStore([2019], store["root"], verbose=False),
            max_polygon_px=50,
            seed=0,
            tile_routing=False,
        )
        r.prefetch([geom])
        _px, lon, _ = r.polygon(geom)
        assert r.n_polygons_capped == 1
        assert len(lon) <= 50 < n_all
        draws.append(lon)
        r.close()
    np.testing.assert_array_equal(draws[0], draws[1])
    # tile routing: centroid outside every AEF tile box -> None; inside -> clipped to the box
    c = geom.centroid
    monkeypatch.setattr(aef, "_AEF_TILE_BOUNDS", {"T": (c.x - 1, c.y - 1, c.x + 1e-6, c.y + 1)})
    r = ce.OlmoReader([2019], backend=st, max_polygon_px=None)
    with r.scope("coldci_background", "train"):
        _, lon, _ = r.polygon(geom)
        assert lon.max() <= c.x + 1e-6
        assert 0 < len(lon) < n_all
        assert r.polygon(box(c.x + 2, c.y, c.x + 2.001, c.y + 0.001)) is None
    assert r.n_units_outside_tiles == 1
    assert r.coverage_stats.entries["coldci_background/train"]["n_units_no_pixels"] == 1
    r.close()


def test_open_reader_and_store_path(store, monkeypatch):
    monkeypatch.setenv("COMPASS_OLMO13_STORE", str(store["root"].parent))
    assert ce.olmo_store_path() == store["root"].parent
    for name, d in (("olmo", 128), ("olmo64", 64)):
        r = ce.open_reader(name, [2020, 2019])
        assert (r.name, r.n_dims, r.years) == (name, d, [2019, 2020])
        assert isinstance(r, ce.EmbeddingReader)
        r.close()
    monkeypatch.delenv("COMPASS_OLMO13_STORE")
    monkeypatch.setitem(cc.DATA_PATHS, "olmo13_store", store["root"])
    assert ce.olmo_store_path() == store["root"]
    assert ce.N_DIMS["olmo"] == 128
    assert ce.N_DIMS["olmo64"] == 64


# ==========================================================================================
# mirror state: manifest check, fingerprint, absent shards and zones, seam polygons
# ==========================================================================================


def _shards(root, zone: int, t: int) -> list:
    return sorted(
        p for p in (root / f"utm{zone:02d}" / "embeddings" / "c" / str(t)).rglob("*") if p.is_file()
    )


def test_partial_mirror_refused_unless_opted_in(store, tmp_path, monkeypatch):
    root = _copy_store(store, tmp_path)
    ost.OlmoStore([2019, 2020, 2021], root, verbose=False).close()  # complete: opens
    victim = _shards(root, 30, 2)[0]
    victim_key = "embeddings.zarr/" + str(victim.relative_to(root))
    victim.unlink()
    with pytest.raises(RuntimeError, match="incomplete"):
        ost.OlmoStore([2019], root, verbose=False)
    ost.OlmoStore([2020], root, verbose=False).close()  # other years unaffected
    st = ost.OlmoStore([2019], root, verbose=False, allow_incomplete=True)
    assert not st.complete
    assert st.mirror_problems == [f"2019: missing {victim_key}"]
    st.close()
    monkeypatch.setenv(ost.ALLOW_INCOMPLETE_ENV, "1")
    ost.OlmoStore([2019], root, verbose=False).close()
    monkeypatch.delenv(ost.ALLOW_INCOMPLETE_ENV)
    # zone filter: zone 29 alone is complete
    ost.OlmoStore([2019], root, zones=(29,), verbose=False).close()
    # the first mirror run's format (etags keys, no 'expected') detects it too
    exp = {**ost.local_shards(root, [2019]), victim_key: 0}
    _write_manifest(root, {2019: exp}, old_format=True)
    with pytest.raises(RuntimeError, match="missing"):
        ost.OlmoStore([2019], root, verbose=False)
    # a year not in the manifest, a wrong size, no manifest
    with pytest.raises(RuntimeError, match="not mirrored yet"):
        ost.OlmoStore([2020], root, verbose=False)
    _write_manifest(root, {2020: {k: v + 1 for k, v in ost.local_shards(root, [2020]).items()}})
    with pytest.raises(RuntimeError, match="bytes, manifest"):
        ost.OlmoStore([2020], root, verbose=False)
    (root.parent / ost.MANIFEST_NAME).unlink()
    with pytest.raises(RuntimeError, match="no mirror_manifest"):
        ost.OlmoStore([2020], root, verbose=False)
    # a dry run's listing is not an expectation
    phantom = {"embeddings.zarr/utm30/embeddings/c/3/0/9/9": 5}
    runs = [
        {"dry_run": True, "years": {"2020": {"expected": phantom}}},
        {"years": {"2020": {"expected": ost.local_shards(root, [2020])}}},
    ]
    (root.parent / ost.MANIFEST_NAME).write_text(json.dumps({"runs": runs}))
    ost.OlmoStore([2020], root, verbose=False).close()


def test_fingerprint_changes_when_a_shard_is_added(store, tmp_path):
    import aef_yearwindow_sweep as sweep

    root = _copy_store(store, tmp_path)
    st = ost.OlmoStore([2019, 2020], root, verbose=False)
    fp = st.fingerprint
    reader = ce.OlmoReader([2019, 2020], backend=st)
    assert reader.store_fingerprint == fp
    reader.close()
    assert fp == ost.mirror_fingerprint(root.parent, [2020, 2019])
    assert fp == ce.olmo_mirror_fingerprint([2019, 2020], root.parent)
    assert fp != ost.mirror_fingerprint(root, [2019])
    src = _shards(root, 29, 2)[0]
    new = src.parent.parent / "999" / "0"
    new.parent.mkdir()
    shutil.copy(src, new)
    fp_added = ost.mirror_fingerprint(root, [2019, 2020])
    assert fp_added != fp
    new.unlink()
    (new.parent / "0.part").write_bytes(b"x")  # temp files are not shards
    assert ost.mirror_fingerprint(root, [2019, 2020]) == fp
    # the sweep puts it into the dataset cache key (OlmoEarth only)
    args = ([2019, 2020], 0.2, "forty2020", "balanced")
    k1 = sweep.dataset_cache_key(*args, embedding="olmo", store_fingerprint=fp)
    k2 = sweep.dataset_cache_key(*args, embedding="olmo", store_fingerprint=fp_added)
    assert f"_embolmo_m{fp}_scheme" in k1
    assert k1 != k2
    assert sweep.dataset_cache_key(*args, embedding="olmo") == k1.replace(f"_m{fp}", "")
    cfg = {
        "years": [2019, 2020], "holdout_frac": 0.2, "forest_source": "forty2020",
        "class_weight": "balanced", "embedding": "olmo", "store_fingerprint": fp,
    }  # fmt: skip
    assert sweep.dataset_cache_key_from_config(cfg) == k1
    assert sweep.store_fingerprint("tessera", [2019]) is None
    assert sweep.store_fingerprint("aef", [2019]) is None


def _east_points(store: dict) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = _points_in_block(store, 30, 300, seed=2, margin_px=2)
    keep = lon > SEAM
    return lon[keep], lat[keep]


def test_no_seam_fallback_when_home_shard_is_absent(store, tmp_path):
    root = _copy_store(store, tmp_path)
    for p in _shards(root, 30, 2):
        p.unlink()
    st = ost.OlmoStore([2019], root, workers=2, verbose=False, allow_incomplete=True)
    lon, lat = _east_points(store)
    e29 = _expected(store, 29, 2, lon, lat)
    assert (~(e29 == -128).any(axis=1)).sum() > 10  # zone 29 would have values for these
    got = st.read_int8(lon, lat, 2019)
    assert (got == -128).all()  # not filled from zone 29
    assert st.absent_px[2019] == len(lon)
    assert st.seam_fallback_px[2019] == 0
    st.close()


def test_missing_zone_dir_counts_absent(store, tmp_path):
    root = _copy_store(store, tmp_path)
    shutil.rmtree(root / "utm30")
    with pytest.raises(RuntimeError, match="utm30"):
        ost.OlmoStore([2019], root, verbose=False)
    st = ost.OlmoStore([2019, 2020], root, workers=2, verbose=False, allow_incomplete=True)
    assert st.zone_ids == [29]
    lon, lat = _east_points(store)
    out = st.extract_coords_multiyear(lon, lat)
    assert not out.any()
    assert st.absent_px == {2019: len(lon), 2020: len(lon)}
    assert st.seam_fallback_px == {2019: 0, 2020: 0}
    st.close()


def test_polygon_across_the_zone_seam(store):
    """Current behaviour (TESSERA's design): pixel centres on the grid of the centroid's
    zone (29 here), each centre then read in the zone of its own longitude. No centre is
    duplicated and every value comes from the pixel containing the centre in its zone.
    On zone 30's grid (rotated ~0.7 deg against zone 29's here) the 1,525 east centres hit
    1,525 distinct pixels (no repeats in this case; the rotation could make a pixel take
    two centres elsewhere); the set differs from zone 30's own centre-in-polygon set only
    along the polygon edge (22 pixels each way), as for TESSERA."""
    to_wgs = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform
    sx, sy = pyproj.Transformer.from_crs(4326, 32629, always_xy=True).transform(SEAM, LAT)
    geom = shp_transform(to_wgs, box(sx - 420.3, sy - 300.7, sx + 250.9, sy + 310.2))
    assert geom.centroid.x < SEAM < geom.bounds[2]
    st = ost.OlmoStore([2019, 2020], store["root"], workers=2, verbose=False)
    lon, lat = st._polygon_pixels(geom)
    rows, cols = _rc(29, lon, lat)
    assert len(set(zip(rows.tolist(), cols.tolist(), strict=True))) == len(lon)  # unique
    east = lon > SEAM
    assert east.sum() > 100
    assert (~east).sum() > 100
    got = st.read_int8(lon, lat, 2020)
    np.testing.assert_array_equal(got[~east], _expected(store, 29, 3, lon[~east], lat[~east]))
    np.testing.assert_array_equal(got[east], _expected(store, 30, 3, lon[east], lat[east]))
    assert st.seam_fallback_px[2020] == 0
    # 2019: zone 30 is nodata in this strip, so the east centres take zone 29's pixel
    got19 = st.read_int8(lon, lat, 2019)
    np.testing.assert_array_equal(got19[east], _expected(store, 29, 2, lon[east], lat[east]))
    # zone 30 pixels behind the east centres: repeats come from the grid rotation only
    r30, c30 = _rc(30, lon[east], lat[east])
    n_dup = int(east.sum()) - len(set(zip(r30.tolist(), c30.tolist(), strict=True)))
    assert n_dup < 0.05 * east.sum()
    st.close()


def test_mirror_window_selection_includes_aef_box_windows(tmp_path, monkeypatch):
    """A provenance window touching only an AEF tile box is selected; no network."""
    import geopandas as gpd
    import mirror_olmo as mo

    aoi = gpd.GeoDataFrame(geometry=[box(-3.0, 6.0, -2.0, 7.0)], crs=4326)
    aoi.to_file(tmp_path / "aoi.gpkg")
    win = gpd.GeoDataFrame(
        {"zone": [30, 30, 30, 29], "row": [1, 2, 3, 4], "col": [1, 2, 3, 4]},
        geometry=[
            box(-2.5, 6.5, -2.4, 6.6),  # inside the AOI
            box(-1.95, 6.5, -1.85, 6.6),  # outside the AOI, touches the AEF box
            box(5.0, 5.0, 5.1, 5.1),  # neither
            box(-2.2, 6.2, -2.1, 6.3),  # inside the AOI, zone 29
        ],
        crs=4326,
    )
    buf = io.BytesIO()
    win.to_parquet(buf)

    class _Resp:
        def bytes(self) -> bytes:
            return buf.getvalue()

    asked = []
    monkeypatch.setattr(mo.obstore, "get", lambda store, key: asked.append(key) or _Resp())
    boxes = [(-1.9, 6.4, -1.8, 6.7)]
    every, aoi_only = mo.aoi_windows(None, str(tmp_path / "aoi.gpkg"), 2025, boxes)
    assert asked == ["provenance/windows/2025.parquet"]
    assert aoi_only == {(30, 1, 1), (29, 4, 4)}
    assert every == aoi_only | {(30, 2, 2)}
    assert mo.aoi_windows(None, str(tmp_path / "aoi.gpkg"), 2025)[0] == aoi_only


@pytest.mark.parametrize("dims", [128, 64])
def test_dense_reads_equal_point_reads_across_the_seam(store, dims):
    """extract_coords_dense on map windows (a regular lon/lat grid like an AEF tile's,
    straddling the zone seam, shard and inner-chunk edges, read in 2 x 2 windows with the
    chunk cache on) equals extract_coords_multiyear of the same points, value for value,
    including the seam fallback (zone 30's nodata strip in 2019), the absent year 2021
    and the counters; the cache serves chunks shared by neighbouring windows."""
    years = [2019, 2020, 2021]
    step = 8.983e-5  # ~ the AEF grid spacing in degrees
    n = 150
    lon0, lat0 = SEAM - n / 2 * step, LAT + n / 2 * step
    lon_axis = lon0 + (np.arange(n) + 0.5) * step
    lat_axis = lat0 - (np.arange(n) + 0.5) * step
    ref = ost.OlmoStore(years, store["root"], dims=dims, workers=2, verbose=False)
    st = ost.OlmoStore(
        years, store["root"], dims=dims, workers=3, verbose=False, chunk_cache_bytes=64 << 20
    )
    half = n // 2
    for r0 in (0, half):
        for c0 in (0, half):
            lon = np.tile(lon_axis[c0 : c0 + half], half)
            lat = np.repeat(lat_axis[r0 : r0 + half], half)
            got = st.extract_coords_dense(lon, lat)
            want = ref.extract_coords_multiyear(lon, lat)
            assert got.shape == (half * half, 3, dims)
            np.testing.assert_array_equal(got, want)
    assert st.absent_px == ref.absent_px
    assert st.absent_px[2021] == n * n
    assert st.seam_fallback_px == ref.seam_fallback_px
    assert st.seam_fallback_px[2019] > 0  # the seam retry was exercised
    io = st.io_stats()
    assert io["cache_hits"] > 0
    assert io["bytes_read"] < sum(z.reader.bytes_read for z in ref._zones.values())
    # both sides of the seam are in the grid
    assert (lon_axis < SEAM).any()
    assert (lon_axis > SEAM).any()
    st.close_files()
    assert st._cache.nbytes == 0
    # a second pass after close_files reopens the shards and gives the same values
    lon = np.tile(lon_axis[:half], half)
    lat = np.repeat(lat_axis[:half], half)
    np.testing.assert_array_equal(
        st.extract_coords_dense(lon, lat, workers=3), ref.extract_coords_multiyear(lon, lat)
    )
    st.close()
    ref.close()


def test_dense_workers_must_match_the_pool(store):
    st = ost.OlmoStore([2019], store["root"], workers=2, verbose=False)
    lon, lat = _points_in_block(store, 29, 5, seed=7, margin_px=2)
    st.extract_coords_dense(lon, lat, workers=2)
    with pytest.raises(ValueError, match="threads"):
        st.extract_coords_dense(lon, lat, workers=3)
    st.close()


def test_chunk_cache_keeps_only_the_last_row_and_column(store):
    """Only the chunks of a read's last chunk row and column are put; a hit does not
    refresh an entry (oldest put evicted first)."""
    st = ost.OlmoStore([2020], store["root"], workers=2, verbose=False, chunk_cache_bytes=1 << 30)
    r0, c0 = store["origin"][29]
    z = st._zones[29]
    cy, cx = z.reader.inner[2:]
    # pixel centres of rows r0+40..r0+139, cols c0+5..c0+90 (zone 29, west of the seam)
    rr, cc_ = np.meshgrid(np.arange(r0 + 40, r0 + 140), np.arange(c0 + 5, c0 + 90), indexing="ij")
    x, y = (cc_.ravel() + 0.5) * 10, Y0 - (rr.ravel() + 0.5) * 10
    lon, lat = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform(x, y)
    st.extract_coords_dense(lon, lat)
    kys, kxs = rr.ravel() // cy, cc_.ravel() // cx
    want = {
        (29, 3, b, int(ky), int(kx))
        for ky, kx in set(zip(kys.tolist(), kxs.tolist(), strict=True))
        if ky == kys.max() or kx == kxs.max()
        for b in range(2)
    }
    assert set(st._cache._d) == want
    c = ost.ChunkCache(3 * 10)
    for k in "abc":
        c.put(k, np.zeros(10, np.int8))
    assert c.get("a") is not None  # hit, not refreshed
    c.put("d", np.zeros(10, np.int8))
    assert c.get("a") is None
    assert list(c._d) == ["b", "c", "d"]
    st.close()


def test_c2_maps_olmo64_nodata_follows_the_training_cache(store, tmp_path):
    """olmo64 maps decide nodata on 128 bands when the run's cache was derived from the
    128-dim one (pixel (6, 6): band 70 is -128, so it is unembedded there), on 64 bands
    when the cache was extracted at 64 dims; a run_config without build_info is refused."""
    import c2_maps

    def run_with(name: str, info) -> Path:
        d = tmp_path / name
        d.mkdir()
        cfg = {"embedding": "olmo64"} if info is None else {"build_info": info}
        (d / "run_config.json").write_text(json.dumps(cfg))
        return d

    derived = run_with("d", {"derived_from": {"path": "x.npz", "cache_key": "k", "dims": [0, 64]}})
    extracted = run_with("e", {"embedding": "olmo64", "n_dims": 64})
    assert c2_maps.olmo_nodata_dims("olmo64", derived) == 128
    assert c2_maps.olmo_nodata_dims("olmo64", extracted) == 64
    assert c2_maps.olmo_nodata_dims("olmo", extracted) == 128
    with pytest.raises(SystemExit, match="build_info"):
        c2_maps.olmo_nodata_dims("olmo64", run_with("n", None))
    with pytest.raises(SystemExit, match="dims"):
        c2_maps.olmo_nodata_dims("olmo64", run_with("b", {"derived_from": {"dims": [0, 32]}}))

    r0, c0 = store["origin"][29]
    px, py = pyproj.Transformer.from_crs(32629, 4326, always_xy=True).transform(
        (c0 + 6.5) * 10, Y0 - (r0 + 6.5) * 10
    )
    lon, lat = _points_in_block(store, 29, 100, seed=8, margin_px=2)
    west = lon < SEAM
    lon, lat = np.r_[lon[west], px], np.r_[lat[west], py]
    years = [2019, 2020]
    s128 = ost.OlmoStore(years, store["root"], 128, workers=2, verbose=False)
    s64 = ost.OlmoStore(years, store["root"], 64, workers=2, verbose=False)
    pref = c2_maps.PrefixReader(ost.OlmoStore(years, store["root"], 128, workers=2), 64)
    full = s128.extract_coords_multiyear(lon, lat)
    got = pref.extract_coords_dense(lon, lat)
    assert got.shape == (len(lon), 2, 64)
    assert got.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(got, full[:, :, :64])  # = derive_olmo64_cache's slice
    assert not got[-1, 0].any()  # unembedded in 2019 (band 70), as in the derived cache
    plain = s64.extract_coords_dense(lon, lat)
    assert plain[-1, 0].all()  # embedded at 64 dims
    np.testing.assert_array_equal(plain[:-1], got[:-1])
    vals, _, _ = c2_maps.predict_window(_ConstPipe(), got)
    assert vals[-1] == c2_maps.NODATA
    assert (vals[:-1] != c2_maps.NODATA).all()
    assert pref.read_dims == 128  # passthrough (sizes the chunk cache)
    assert pref.dims == 64
    for s in (s128, s64, pref):
        s.close()


class _ConstPipe:
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile([0.5, 0.5], (len(x), 1))


def test_olmo_cache_bytes_covers_one_row_of_windows():
    import c2_maps

    b = c2_maps.olmo_cache_bytes(1024, 11071, 3, 128)
    assert 3.5 * (1 << 30) < b < 5 * (1 << 30)
    assert c2_maps.olmo_cache_bytes(1024, 11071, 1, 64) * 6 == pytest.approx(b, abs=8)
