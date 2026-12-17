"""Fast TESSERA dClimate point reads (scripts/tessera_dclimate.py ShardChunkReader and
chunk_point_reader) on a tiny local sharded zarr v3 store written here with the mirror's
codecs: one read per inner chunk, unwritten chunks as fill values, and geotessera's
_bulk_sample giving the same values and nodata causes as with its own xarray reader
(NaN scale, inf scale, points off the grid). DclimateReader on a synthetic two-zone
store: the fast path, serial and one year per process, equals geotessera's own
sample_points(search_px=0) bit for bit, cross-zone seam retry included. The dense path of
the full-AOI maps (chunk_run_reader, coalesced byte-range reads; extract_coords_dense) gives
the same values as the point path on both stores."""

import warnings

import geotessera.store as gs
import numpy as np
import pytest
import xarray as xr
import zarr
from tessera_dclimate import ShardChunkReader, chunk_point_reader, chunk_run_reader
from zarr.codecs import BloscCodec

T, B, H, W = 2, 4, 96, 96  # two years, 4 bands, 3 x 3 inner chunks of 32, shards of 64


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(0)
    emb = zarr.create_array(
        store=str(tmp_path / "embeddings"), shape=(T, B, H, W), dtype="int8",
        chunks=(1, B, 32, 32), shards=(1, B, 64, 64), fill_value=0,
        compressors=BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"),
    )  # fmt: skip
    sc = zarr.create_array(
        store=str(tmp_path / "scales"), shape=(T, H, W), dtype="float32",
        chunks=(1, 32, 32), shards=(1, 64, 64), fill_value=float("nan"),
        compressors=BloscCodec(cname="zstd", clevel=3, shuffle="shuffle"),
    )  # fmt: skip
    e = rng.integers(-127, 127, (T, B, H, W), dtype=np.int8)
    s = rng.uniform(0.01, 0.1, (T, H, W)).astype(np.float32)
    s[:, 5:25, 40:60] = np.nan  # water / unembedded
    s[1, 70:90, 10:30] = np.inf  # no data
    # Year 1 leaves the inner chunk (y 32-63, x 64-95) unwritten: fill values there.
    e_true, s_true = e.copy(), s.copy()
    e_true[1, :, 32:64, 64:96] = 0
    s_true[1, 32:64, 64:96] = np.nan
    emb[0] = e[0]
    sc[0] = s[0]
    for y0, y1, x0, x1 in ((0, 32, 0, 96), (32, 64, 0, 64), (64, 96, 0, 96)):
        emb[1, :, y0:y1, x0:x1] = e[1, :, y0:y1, x0:x1]
        sc[1, y0:y1, x0:x1] = s[1, y0:y1, x0:x1]
    return tmp_path, e_true, s_true


def test_chunk_reader_matches_the_array_and_reads_each_chunk_once(store):
    path, e_true, s_true = store
    er, sr = ShardChunkReader(path / "embeddings"), ShardChunkReader(path / "scales")
    assert er.inner == (1, B, 32, 32)
    assert er.per_shard == (1, 1, 2, 2)
    calls: list = []
    orig = er.chunk
    er.chunk = lambda idx: calls.append(idx) or orig(idx)
    rng = np.random.default_rng(1)
    yi, xi = rng.integers(0, H, 500), rng.integers(0, W, 500)
    for ti in range(T):
        calls.clear()
        e, s = chunk_point_reader(er, sr, ti, workers=4)(xi, yi)
        np.testing.assert_array_equal(e, e_true[ti][:, yi, xi].T)
        np.testing.assert_array_equal(s, s_true[ti][yi, xi])  # NaN and inf positions too
        n_chunks = len({(y // 32, x // 32) for y, x in zip(yi, xi, strict=True)})
        assert len(calls) == len(set(calls)) == n_chunks
    e, s = chunk_point_reader(er, sr, 0)(np.array([], int), np.array([], int))
    assert e.shape == (0, B)
    assert s.shape == (0,)
    er.close()
    sr.close()


@pytest.mark.parametrize("max_gap", [0, 1 << 20])
def test_chunk_run_reader_equals_the_point_reader(store, max_gap):
    """Coalesced reads (runs of chunks in file order, gaps read through or not) return
    what one read per chunk returns, unwritten chunks included; each run is one pread."""
    from concurrent.futures import ThreadPoolExecutor

    path, e_true, s_true = store
    er, sr = ShardChunkReader(path / "embeddings"), ShardChunkReader(path / "scales")
    rng = np.random.default_rng(6)
    yi, xi = rng.integers(0, H, 3000), rng.integers(0, W, 3000)
    with ThreadPoolExecutor(3) as pool:
        for ti in range(T):
            e, s = chunk_run_reader(er, sr, ti, pool, max_gap=max_gap)(xi, yi)
            np.testing.assert_array_equal(e, e_true[ti][:, yi, xi].T)
            np.testing.assert_array_equal(s, s_true[ti][yi, xi])
        e, s = chunk_run_reader(er, sr, 0, pool)(np.array([], int), np.array([], int))
    assert e.shape == (0, B)
    assert s.shape == (0,)
    # 9 chunks in 4 shards per array and year, so at most 4 runs each (fewer with gaps)
    assert 0 < er.n_preads <= 2 * 4
    assert er.bytes_read > 0
    idx = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 2]])
    runs, fill = er.plan_runs(idx, max_gap=1 << 20)
    assert len(runs) == 1  # one shard file: one run when the gaps are read through
    assert fill.tolist() == [4]  # year 1, chunk (1, 2) is unwritten
    runs, _ = er.plan_runs(idx[:4], max_gap=0)
    assert sum(len(r[3]) for r in runs) == 4
    er.close()
    sr.close()


def _dataset(e_true, s_true, mask_source=None) -> xr.Dataset:
    x = 500_005.0 + 10.0 * np.arange(W)
    y = 1_000_005.0 - 10.0 * np.arange(H)
    attrs = {
        "proj:code": "EPSG:32630",
        "spatial:transform": [10.0, 0, 500_000.0, 0, -10.0, 1_000_010.0],
    }
    if mask_source:
        attrs["geotessera:mask_source"] = mask_source
    return xr.Dataset(
        {
            "embeddings": (("time", "band", "y", "x"), e_true),
            "scales": (("time", "y", "x"), s_true),
        },
        coords={"time": [2020, 2021], "x": x, "y": y},
        attrs=attrs,
    )


@pytest.mark.parametrize("mask_source", [None, "source_nodata"])
def test_bulk_sample_same_values_and_causes_as_geotessera(store, mask_source):
    path, e_true, s_true = store
    ds = _dataset(e_true, s_true, mask_source)
    er, sr = ShardChunkReader(path / "embeddings"), ShardChunkReader(path / "scales")
    rng = np.random.default_rng(2)
    es = rng.uniform(499_990.0, 501_000.0, 800)  # a few off the grid on both sides
    ns = rng.uniform(999_020.0, 1_000_020.0, 800)
    es[:3] = np.nan
    for ti, year in enumerate((2020, 2021)):
        ref_v, ref_c = gs._bulk_sample(ds, es, ns, year)
        v, c = gs._bulk_sample(ds, es, ns, year, read=chunk_point_reader(er, sr, ti, workers=4))
        np.testing.assert_array_equal(np.isnan(v), np.isnan(ref_v))
        np.testing.assert_array_equal(np.nan_to_num(v), np.nan_to_num(ref_v))
        np.testing.assert_array_equal(c, ref_c)
        assert (c == gs._OUT).any()
        assert (c != gs._OK).sum() > (c == gs._OUT).sum()  # NaN / inf scales were hit
    assert (c == gs._HOLE).any()


# ---------------------------------------------------------------------------
# DclimateReader on a synthetic two-zone store: UTM 30 and 31 meet at lon 0. Each
# zone's grid runs past the seam, and each has a no-data strip on its own side of it
# that the other zone covers, so points there only get a value through the cross-zone
# retry. 100 m pixels keep the store small.

YEARS = [2020, 2021]
NB, NPX, PX = 128, 128, 100.0


def _write_zone(root, zone: int, lon_min: float, rng) -> None:
    import pyproj

    crs = f"EPSG:326{zone:02d}"
    tr = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    e0, n1 = tr.transform(lon_min, 6.06)
    x = np.floor(e0 / PX) * PX + PX / 2 + PX * np.arange(NPX)
    y = np.floor(n1 / PX) * PX + PX / 2 - PX * np.arange(NPX)
    lon, _ = tr.transform(*np.meshgrid(x, y), direction="INVERSE")
    e = rng.integers(-127, 127, (len(YEARS), NB, NPX, NPX), dtype=np.int8)
    s = rng.uniform(0.01, 0.1, (len(YEARS), NPX, NPX)).astype(np.float32)
    home = (lon < 0) if zone == 30 else (lon >= 0)
    strip = home & (np.abs(lon) < 0.03)  # this zone's own side, unembedded here
    s[0][strip] = np.inf
    s[1][strip] = np.nan  # NaN = no data in a source_nodata store
    s[:, :6, :6] = np.nan
    ds = xr.Dataset(
        {
            "embeddings": (("time", "band", "y", "x"), e),
            "scales": (("time", "y", "x"), s),
        },
        coords={"time": np.array(YEARS, np.int64), "x": x, "y": y},
        attrs={
            "proj:code": crs,
            "spatial:transform": [PX, 0, x[0] - PX / 2, 0, -PX, y[0] + PX / 2],
            "geotessera:mask_source": "source_nodata",
        },
    )
    comp = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    ds.to_zarr(
        str(root), group=f"utm{zone:02d}", zarr_format=3, consolidated=False, mode="w",
        encoding={
            "embeddings": {"chunks": (1, NB, 32, 32), "shards": (1, NB, 64, 64), "compressors": comp},
            "scales": {"chunks": (1, 32, 32), "shards": (1, 64, 64), "compressors": comp},
        },
    )  # fmt: skip


@pytest.fixture(scope="module")
def two_zone_store(tmp_path_factory):
    root = tmp_path_factory.mktemp("dclimate")
    zarr.open_group(str(root), mode="w", zarr_format=3, attributes={"geoemb:dimensions": NB})
    rng = np.random.default_rng(3)
    _write_zone(root, 30, -0.08, rng)
    _write_zone(root, 31, -0.06, rng)
    with warnings.catch_warnings():  # consolidated metadata is not in the v3 spec
        warnings.simplefilter("ignore")
        zarr.consolidate_metadata(str(root))
    return root


def _seam_points() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    lon = rng.uniform(-0.09, 0.09, 400)  # all within SEAM_DEGREES of lon 0
    lat = rng.uniform(5.95, 6.07, 400)  # a few off both grids
    lon = np.r_[lon, -1.0, np.nan, 0.01]  # off the grid away from a seam; non-finite
    lat = np.r_[lat, 6.0, 6.0, np.nan]
    return lon, lat


def test_parallel_years_equal_serial_and_geotessera_across_a_seam(two_zone_store):
    from tessera_dclimate import DclimateReader

    lon, lat = _seam_points()
    ref = DclimateReader(YEARS, store=str(two_zone_store), fast=False)
    serial = DclimateReader(YEARS, store=str(two_zone_store), fast=True, procs=1)
    par = DclimateReader(YEARS, store=str(two_zone_store), fast=True, procs=2)
    try:
        want = ref.extract_coords_multiyear(lon, lat)
        got_1 = serial.extract_coords_multiyear(lon, lat)
        got_2 = par.extract_coords_multiyear(lon, lat)
        got_2b = par.extract_coords_multiyear(lon[::-1], lat[::-1])  # pool reused
    finally:
        par.close()
    assert got_1.dtype == got_2.dtype == np.float32
    assert np.array_equal(got_1, want)
    assert np.array_equal(got_2, want)
    assert np.array_equal(got_2b, want[::-1])
    assert ref.coverage_stats == serial.coverage_stats
    twice = par.coverage_stats  # two reads of the same points
    assert twice["requested"] == 2 * ref.coverage_stats["requested"]
    assert twice["embedded_all_years"] == 2 * ref.coverage_stats["embedded_all_years"]
    assert twice["embedded_per_year"] == {
        y: 2 * n for y, n in ref.coverage_stats["embedded_per_year"].items()
    }
    # The fixture exercises what it is meant to: unembedded rows, and rows only the
    # neighbour zone fills (inside a zone's own no-data strip but embedded here).
    unembedded = np.all(want == 0, axis=2)
    assert unembedded.any()
    assert (~unembedded).any()
    strip = np.abs(lon) < 0.03
    assert (~unembedded[strip]).sum() > 20


def test_procs_env_var(monkeypatch, two_zone_store):
    from tessera_dclimate import DclimateReader, tessera_procs

    monkeypatch.setenv("COMPASS_TESSERA_PROCS", "3")
    assert tessera_procs(7) == 3
    assert tessera_procs(2) == 2  # never more processes than years
    assert DclimateReader(YEARS, store=str(two_zone_store)).procs == 2
    assert DclimateReader([2020], store=str(two_zone_store)).procs == 1
    monkeypatch.setenv("COMPASS_TESSERA_PROCS", "1")
    assert DclimateReader(YEARS, store=str(two_zone_store)).procs == 1
    monkeypatch.delenv("COMPASS_TESSERA_PROCS")
    assert tessera_procs(7) == 1  # default serial: the share link, not the GIL, is the limit
    assert DclimateReader(YEARS, store=str(two_zone_store)).procs == 1


def test_polygon_pixels_keep_every_centre_inside(two_zone_store):
    """Every grid centre inside the polygon is returned: compare with a brute-force count
    over a generous window, for off-grid circles of 0.6 and 1.5 pixel widths radius."""
    import pyproj
    import rasterio.transform
    import shapely
    import shapely.ops
    from tessera_dclimate import DclimateReader

    dc = DclimateReader(YEARS, store=str(two_zone_store), verbose=False)
    rng = np.random.default_rng(5)
    checked = 0
    nonzero = 0
    for r_m in (0.6 * PX, 1.5 * PX):
        for _ in range(40):
            lon, lat = rng.uniform(0.02, 0.08), rng.uniform(0.02, 0.08)  # inside zone 31
            crs, tf = dc._grid(lon)
            to_utm = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            to_wgs = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            circle = shapely.Point(*to_utm.transform(lon, lat)).buffer(r_m, 64)
            geom = shapely.ops.transform(to_wgs.transform, circle)
            got = dc._polygon_pixels(geom)
            # brute force: centres of a 20 px window around the circle
            cx, cy = ~tf * (circle.centroid.x, circle.centroid.y)
            cols = np.arange(int(cx) - 10, int(cx) + 11)
            rows = np.arange(int(cy) - 10, int(cy) + 11)
            cc_, rr_ = np.meshgrid(cols, rows)
            xs, ys = rasterio.transform.xy(tf, rr_.ravel(), cc_.ravel())
            inside = shapely.contains_xy(circle, np.asarray(xs), np.asarray(ys))
            expected = int(inside.sum())
            n_got = 0 if got is None else len(got[0])
            assert n_got == expected, (r_m, lon, lat, n_got, expected)
            checked += 1
            nonzero += expected > 0
    assert checked == 80
    assert nonzero > 40


def test_dense_equals_point_reads_across_a_seam(two_zone_store):
    """extract_coords_dense (one projection for all years, coalesced reads, years side by
    side) equals geotessera's sample_points and the fast point path, on scattered seam
    points and on a dense grid that straddles the seam, coverage counters included."""
    from tessera_dclimate import DclimateReader

    lon_s, lat_s = _seam_points()
    gx, gy = np.meshgrid(np.linspace(-0.07, 0.07, 40), np.linspace(5.96, 6.06, 30))
    lon = np.r_[lon_s, gx.ravel()]
    lat = np.r_[lat_s, gy.ravel()]
    ref = DclimateReader(YEARS, store=str(two_zone_store), fast=False, verbose=False)
    fast = DclimateReader(YEARS, store=str(two_zone_store), fast=True, procs=1, verbose=False)
    try:
        want = ref.extract_coords_multiyear(lon, lat)
        got = fast.extract_coords_dense(lon, lat, workers=3)
        got_again = fast.extract_coords_dense(lon[::-1], lat[::-1], workers=2)  # new pool size
        assert fast.io_stats()["n_preads"] > 0
        fast.close_files()
        assert fast.io_stats()["n_preads"] > 0  # kept after the files are closed
        got_reopened = fast.extract_coords_dense(lon, lat)
    finally:
        fast.close()
    assert got.dtype == np.float32
    assert np.array_equal(got, want)
    assert np.array_equal(got_again, want[::-1])
    assert np.array_equal(got_reopened, want)
    assert fast.coverage_stats["requested"] == 3 * ref.coverage_stats["requested"]
    assert fast.coverage_stats["embedded_all_years"] == 3 * ref.coverage_stats["embedded_all_years"]
    # The grid exercises the seam retry: rows only the neighbour zone fills
    unembedded = np.all(want == 0, axis=2)
    strip = np.abs(lon) < 0.03
    assert (~unembedded[strip]).sum() > 100
    assert unembedded.any()
    with pytest.raises(ValueError, match="local mirror"):
        ref.extract_coords_dense(lon, lat)
