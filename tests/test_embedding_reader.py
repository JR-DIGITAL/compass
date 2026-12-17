"""I11 (experiments.yaml infrastructure): the embedding reader protocol
(scripts/compass_embeddings.py), the extractors and the year-window sweep on a reader
with D != 64, the dataset cache key per product and the coverage block. A fake reader
with D = 5 on synthetic data only; nothing from the data share is read.
"""

import json
import sys

import compass_common as cc
import compass_embeddings as ce
import geopandas as gpd
import h3
import numpy as np
import pytest
from shapely.geometry import Point, box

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
from test_sweep_spec_b1 import synthetic_aoi  # noqa: F401 (fixture)

D = 5
RES = 5e-4


class FakeReader(ce.ReaderBase):
    """D = 5 reader on a 5e-4 deg grid: pixel centres inside the polygon, values from the
    coordinates and the year; a pixel is unembedded (zeros) in year index 1 when its
    column index is a multiple of 7, and in every year when its row index is a multiple
    of 11, so both the any-year drop and the all-lost polygon case occur."""

    name = "tessera"
    n_dims = D

    def __init__(self, years: list[int]) -> None:
        super().__init__(years)
        self.prefetched: list = []
        self.polygon_calls = 0

    def _values(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        col = np.floor(lon / RES).astype(int)
        row = np.floor(lat / RES).astype(int)
        out = np.zeros((len(lon), len(self.years), D), dtype=np.float32)
        for t in range(len(self.years)):
            for d in range(D):
                out[:, t, d] = 1.0 + (col % 13) + 3 * (row % 17) + 100 * t + 1000 * d
        out[col % 7 == 0, 1 % len(self.years), :] = 0
        out[row % 11 == 0, :, :] = 0
        return out

    def points(self, lon, lat):
        stack = self._values(lon, lat)
        self._count_points(stack)
        return stack

    def prefetch(self, geoms, ats=None):
        self.prefetched.extend(g.wkb for g in geoms)

    def polygon(self, geom_wgs84, at=None):
        self.polygon_calls += 1
        x0, y0, x1, y1 = geom_wgs84.bounds
        xs = (np.arange(np.floor(x0 / RES), np.ceil(x1 / RES)) + 0.5) * RES
        ys = (np.arange(np.floor(y0 / RES), np.ceil(y1 / RES)) + 0.5) * RES
        gx, gy = np.meshgrid(xs, ys)
        gx, gy = gx.ravel(), gy.ravel()
        inside = np.array([geom_wgs84.contains(Point(x, y)) for x, y in zip(gx, gy, strict=True)])
        if not inside.any():
            self.coverage_stats.add_failed_unit(self._scope)
            return None
        lon, lat = gx[inside], gy[inside]
        stack = self._values(lon, lat)
        emb = ce.embedded_mask(stack)
        self.coverage_stats.add_pixels(self._scope, emb, unit=True)
        full = emb.all(axis=1)
        if not full.any():
            return None
        return stack[full], lon[full], lat[full]


# ==========================================================================================
# protocol, counters, coverage block
# ==========================================================================================


def test_fake_reader_satisfies_protocol_and_legacy_dicts_wrap():
    r = FakeReader([2020, 2021])
    assert isinstance(r, ce.EmbeddingReader)
    assert ce.as_reader(r, "srcs") is r
    for kind in ("srcs", "tile_srcs", "paths"):
        w = ce.as_reader({2021: None, 2020: None}, kind)
        assert isinstance(w, ce.AefReader)
        assert w.years == [2020, 2021]
        assert w.n_dims == 64
        assert w.name == "aef"
    with pytest.raises(TypeError):
        ce.as_reader([1, 2], "srcs")
    with pytest.raises(ValueError, match="embedding"):
        ce.open_reader("prithvi", [2020])


def test_points_and_polygon_shapes_zero_for_missing():
    r = FakeReader([2020, 2021, 2022])
    lon = np.array([0.0001, 0.00351, 0.0201])
    lat = np.array([5.0201, 5.0202, 5.0203])
    with r.scope("forest", "train"):
        stack = r.points(lon, lat)
    assert stack.shape == (3, 3, D)
    assert stack.dtype == np.float32
    assert not stack[0, 1].any()  # column 0: unembedded in year index 1
    assert stack[0, 0].all()
    e = r.coverage_stats.entries["forest/train"]
    assert e["kind"] == "points"
    assert e["n_px_requested"] == 3
    assert e["n_px_embedded_per_year"][1] == 3 - int((~ce.embedded_mask(stack)[:, 1]).sum())
    with r.scope("coldci_cocoa", "holdout"):
        px, plon, plat = r.polygon(box(0.0101, 5.0101, 0.0161, 5.0161))
    assert px.shape[1:] == (3, D)
    assert len(px) == len(plon) == len(plat)
    assert (np.abs(px).sum(axis=2) > 0).all()  # only pixels embedded in every year
    # Pixel centres in WGS84 lie on the grid centres.
    np.testing.assert_allclose((plon / RES) % 1, 0.5, atol=1e-6)


def test_coverage_stats_counts_and_windows():
    st = ce.CoverageStats([2019, 2020, 2021])
    emb = np.array(
        [[1, 1, 1], [1, 0, 1], [0, 1, 1], [1, 1, 0]],
        dtype=bool,
    )
    st.add_pixels("ghana_farm/train", emb, unit=True)
    st.add_pixels("ghana_farm/train", np.array([[0, 1, 1]], dtype=bool), unit=True)
    st.add_failed_unit("ghana_farm/train")
    e = st.entries["ghana_farm/train"]
    assert e["n_units"] == 3
    assert e["n_units_no_pixels"] == 1
    assert e["n_units_all_lost"] == 1
    assert e["n_px_requested"] == 5
    assert e["n_px_embedded_per_year"] == [3, 4, 4]
    assert e["n_px_embedded_all_years"] == 1
    years = [2019, 2020, 2021]
    assert ce.embedded_in_window(e, years, [2020, 2021]) == 3
    assert ce.embedded_in_window(e, years, [2019]) == 3
    summary = ce.extraction_summary(st.to_dict(), [[2019, 2020, 2021], (2020, 2021)])
    s = summary["ghana_farm/train"]
    assert s["share_px_embedded_all_years"] == pytest.approx(0.2)
    assert s["share_units_lost_every_pixel"] == pytest.approx(2 / 3)
    assert s["n_px_embedded_window"] == {"2019-2021": 1, "2020-2021": 3}
    assert "patterns" not in s
    back = ce.CoverageStats.from_dict(json.loads(json.dumps(st.to_dict())))
    assert back.entries == st.entries
    st.drop("ghana_farm/train")
    assert not st.entries


def test_coverage_block_tessera_per_year_and_aef(tmp_path, monkeypatch):
    doc = {
        "per_year": {
            "2020": {
                "unembedded_land_pct": 2.9,
                "unembedded_tree_pct": 2.8,
                "by_zone": {"30": {"unembedded_pct": 3.5, "px": 10}},
            }
        }
    }
    path = tmp_path / "cov.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(ce, "TESSERA_COVERAGE_JSON", path)
    st = ce.CoverageStats([2019, 2020])
    st.add_pixels("forest/train", np.array([[1, 1], [0, 1]], dtype=bool), unit=False)
    block = ce.coverage_block("tessera", 128, [2019, 2020], [[2019, 2020]], st.to_dict())
    assert block["per_year"]["2019"] is None
    assert block["per_year"]["2020"] == {
        "unembedded_land_pct": 2.9,
        "unembedded_tree_pct": 2.8,
        "by_zone": {"30": 3.5},
    }
    assert block["n_dims"] == 128
    assert block["years_required"] == [2019, 2020]
    ex = block["extraction"]["forest/train"]
    assert ex["n_units"] is None
    assert ex["n_px_requested"] == 2
    assert ex["share_px_embedded_all_years"] == 0.5
    assert block["extraction_from_cache"] is None
    aef_block = ce.coverage_block("aef", 64, [2019], [[2019]], None, fallback={"x": 1})
    assert aef_block["per_year"] is None
    assert aef_block["extraction"] is None
    assert aef_block["extraction_from_cache"] == {"x": 1}


def test_tessera_store_is_dclimate_not_cambridge(monkeypatch, tmp_path):
    monkeypatch.setitem(cc.DATA_PATHS, "tessera_dclimate_store", tmp_path / "Tessera_v1.1-dclimate")
    assert ce.tessera_store_path().name == "Tessera_v1.1-dclimate"
    monkeypatch.setitem(
        cc.DATA_PATHS, "tessera_dclimate_store", tmp_path / "tessera_v1.1-cambridge"
    )
    with pytest.raises(SystemExit, match="cambridge"):
        ce.tessera_store_path()


class _FakeDclimate:
    """Stand-in for DclimateReader: four pixels per polygon, zeros for the second one."""

    def __init__(self, years: list[int]) -> None:
        self.years = years
        self.calls = []
        self.source = "fake"

    def _polygon_pixels(self, geom: object) -> tuple[np.ndarray, np.ndarray] | None:
        if geom.area == 0:
            return None
        c = geom.centroid
        return np.array([c.x] * 4) + np.arange(4) * 1e-4, np.array([c.y] * 4)

    def extract_coords_multiyear(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        self.calls.append(len(xs))
        out = np.ones((len(xs), len(self.years), 128), dtype=np.float32)
        out[1::4] = 0
        return out


def test_tessera_reader_batches_prefetched_polygons():
    dc = _FakeDclimate([2020, 2021])
    r = ce.TesseraReader([2020, 2021], batch_px=8, dclimate=dc, tile_routing=False)
    geoms = [box(i, 5, i + 0.001, 5.001) for i in range(5)]
    r.prefetch(geoms + [Point(0, 0).buffer(0)])
    with r.scope("coldci_cocoa", "train"):
        out = [r.polygon(g) for g in geoms]
        assert r.polygon(Point(0, 0).buffer(0)) is None
    assert dc.calls == [8, 8, 4]  # two polygons per batch of 8 px
    for px, lon, _ in out:
        assert px.shape == (3, 2, 128)
        assert len(lon) == 3
    e = r.coverage_stats.entries["coldci_cocoa/train"]
    assert e["n_units"] == 6
    assert e["n_units_no_pixels"] == 1
    assert e["n_px_requested"] == 20
    assert e["n_px_embedded_all_years"] == 15
    assert not r._loaded
    assert not r._pix
    # Not prefetched: read on its own.
    assert r.polygon(box(9, 5, 9.001, 5.001))[0].shape == (3, 2, 128)
    assert dc.calls[-1] == 4


class _FakeBigDclimate(_FakeDclimate):
    """One polygon with 1,000 pixel centres."""

    def _polygon_pixels(self, geom: object) -> tuple[np.ndarray, np.ndarray] | None:
        c = geom.centroid
        return c.x + np.arange(1000) * 1e-5, np.full(1000, c.y)

    def extract_coords_multiyear(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        self.calls.append(len(xs))
        return np.ones((len(xs), len(self.years), 128), dtype=np.float32)


def test_tessera_reader_caps_huge_polygon_before_the_read():
    big = box(0, 5, 0.01, 5.001)
    other = box(2, 5, 2.01, 5.001)
    draws = []
    for _ in range(2):
        dc = _FakeBigDclimate([2020])
        r = ce.TesseraReader(
            [2020], batch_px=50, dclimate=dc, tile_routing=False, max_polygon_px=10, seed=0
        )
        r.prefetch([big])
        with r.scope("coldci_background", "train"):
            px, lon, _ = r.polygon(big)
        assert dc.calls == [10]  # read 10 px, not 1,000
        assert len(lon) == 10
        assert px.shape[0] == 10
        assert r.n_polygons_capped == 1
        draws.append(lon)
    np.testing.assert_array_equal(draws[0], draws[1])  # seeded by the polygon, not by order
    # A different polygon or seed gives a different subset; no cap leaves the polygon whole.
    dc = _FakeBigDclimate([2020])
    r = ce.TesseraReader([2020], dclimate=dc, tile_routing=False, max_polygon_px=10, seed=1)
    _, lon1, _ = r.polygon(big)
    assert not np.array_equal(lon1 - 0, draws[0])
    _, lon_other, _ = r.polygon(other)
    assert not np.array_equal(lon_other - 2, draws[0])
    dc = _FakeBigDclimate([2020])
    r = ce.TesseraReader([2020], dclimate=dc, tile_routing=False, max_polygon_px=None)
    assert r.polygon(big)[0].shape[0] == 1000
    assert r.n_polygons_capped == 0


def test_tessera_reader_routes_and_clips_polygons_like_aef(monkeypatch):
    """Centroid in no AEF tile box -> None (failed unit); pixels clipped to the tile box."""
    monkeypatch.setattr(aef, "_AEF_TILE_BOUNDS", {"T": (0.0, 4.0, 1.0, 6.0)})
    dc = _FakeBigDclimate([2020])  # 1,000 centres from the centroid eastwards, 1e-5 apart
    r = ce.TesseraReader([2020], dclimate=dc, max_polygon_px=None)
    inside = box(0.4, 5, 0.41, 5.001)
    outside = box(2.0, 5, 2.01, 5.001)  # east of the only tile
    edge = box(0.994, 5, 1.004, 5.001)  # centroid 0.999 inside, centres run past lon 1.0
    with r.scope("coldci_background", "train"):
        assert r.polygon(inside)[0].shape[0] == 1000
        assert r.polygon(outside) is None
        px, lon, _ = r.polygon(edge)
    assert r.n_units_outside_tiles == 1
    assert lon.max() <= 1.0
    assert 0 < len(lon) < 1000
    assert px.shape[0] == len(lon)
    e = r.coverage_stats.entries["coldci_background/train"]
    assert e["n_units"] == 3
    assert e["n_units_no_pixels"] == 1
    # The explicit routing point wins over the centroid, as in AefReader.
    assert r.polygon(inside, at=(5.0, 5.0)) is None
    # prefetch routes by the centroid and never reads an outside polygon
    dc.calls.clear()
    r.prefetch([outside, inside])
    assert r.polygon(outside) is None
    assert r.polygon(inside)[0].shape[0] == 1000
    assert dc.calls == [1000]
    # routing off: everything is read whole
    r2 = ce.TesseraReader(
        [2020], dclimate=_FakeBigDclimate([2020]), max_polygon_px=None, tile_routing=False
    )
    assert r2.polygon(outside)[0].shape[0] == 1000


# ==========================================================================================
# extractors and sweep helpers with D = 5
# ==========================================================================================


def test_cssvd_extractor_routes_each_plot_by_its_point():
    """Plots are routed like Ghana farms (at=plot point), not read from one default file:
    73 of the 607 CSSVD plots lie south of the 30NVN file and were skipped before."""

    class RecordingReader(FakeReader):
        def __init__(self, years: list[int]) -> None:
            super().__init__(years)
            self.ats: list = []

        def polygon(self, geom_wgs84, at=None):  # noqa: ANN202
            self.ats.append(at)
            return super().polygon(geom_wgs84, at)

    pts = [Point(0.004, 5.004), Point(0.010, 5.010), Point(0.016, 5.016)]
    cssvd = gpd.GeoDataFrame({"area_ha": [0.5, 0.8, 1.0]}, geometry=pts, crs="EPSG:4326")
    cssvd["r_deg"] = np.sqrt(cssvd["area_ha"] * 10_000 / np.pi) / 111_320
    r = RecordingReader([2020, 2021])
    X, groups, _, _ = aef.extract_cssvd_multiyear(cssvd, r, holdout=False, holdout_tile_ids=set())
    assert len(X) == len(groups) > 0
    assert r.ats == [(p.x, p.y) for p in pts]


def test_extractors_take_a_reader_with_any_width(monkeypatch):
    rng = np.random.default_rng(1)
    n = 60
    xs, ys = rng.uniform(0.0, 0.1, n), rng.uniform(5.0, 5.1, n)
    monkeypatch.setattr(
        cc, "sample_worldcover_background_coords",
        lambda n_target, excl, country_geom=None, seed=None: (xs, ys, np.ones(n)),
    )  # fmt: skip
    r = FakeReader([2020, 2021])
    X, groups, xk, _, w = aef.extract_worldcover_background_multiyear(
        n, None, r, meta_out={}, split="holdout"
    )
    assert X.shape[1:] == (2, D)
    assert len(X) == len(groups) == len(xk) == len(w)
    assert (np.abs(X).sum(axis=2) > 0).all()
    assert r.coverage_stats.entries["worldcover/holdout"]["n_px_requested"] == n

    coldci = gpd.GeoDataFrame(
        {"class": ["cocoa"] * 3 + ["background"], "coldci_fid": [1, 2, 3, 4]},
        geometry=[box(0.01 + 0.02 * i, 5.01, 0.016 + 0.02 * i, 5.016) for i in range(4)],
        crs="EPSG:4326",
    )
    meta: dict = {}
    Xc, _, cx, _ = aef.extract_coldci_multiyear(
        coldci, r, class_filter="cocoa", holdout_tile_ids=set(), meta_out=meta
    )
    assert Xc.shape[1:] == (2, D)
    assert len(Xc) == len(cx) == len(meta["units"])
    assert len(r.prefetched) == 3
    assert r.coverage_stats.entries["coldci_cocoa/train"]["n_units"] == 3
    # The per-polygon pixel cap draws among the full-coverage rows.
    monkeypatch.setattr(aef, "COLDCI_MAX_PX_PER_POLYGON", 5)
    Xcap, *_ = aef.extract_coldci_multiyear(coldci, r, class_filter="cocoa", holdout_tile_ids=set())
    assert len(Xcap) == 15
    assert {r_.tobytes() for r_ in Xcap} <= {r_.tobytes() for r_ in Xc}
    # Nothing on this side of the split: empty stack of the reader's width.
    Xe, *_ = aef.extract_coldci_multiyear(
        coldci, r, class_filter="cocoa", holdout=True, holdout_tile_ids=set()
    )
    assert Xe.shape == (0, 2, D)


@pytest.mark.parametrize("d", [5, 64, 128])
def test_sweep_window_helpers_follow_the_width(d):
    years = [2019, 2020, 2021, 2022]
    X = np.arange(3 * 4 * d, dtype=np.float32).reshape(3, 4, d)
    w = sweep.slice_window(X, years, [2020, 2021])
    assert w.shape == (3, 2 * d)
    np.testing.assert_array_equal(w[:, :d], X[:, 1])
    p = sweep.pool_window(X, years, [2020, 2021])
    assert p.shape == (6, d)
    np.testing.assert_array_equal(p[3:], X[:, 2])
    assert sweep.year_slice(X, years, 2022).shape == (3, d)
    assert sweep.slice_window(np.zeros((0, 4, d)), years, [2019, 2020, 2021]).shape == (0, 3 * d)


# ==========================================================================================
# cache key and directory per product
# ==========================================================================================

B1_KEY = (
    "bin_yrwindow_years2019-2020-2021-2022-2023-2024-2025_hf0.2_forty2020_cwbalanced_regionall_"
    "cbgmin0.25_cssvdho_seed0_h3grp_xbuf100_exdp_mapho_dedup_scheme411d3173"
)


def test_cache_key_aef_unchanged_tessera_distinct(monkeypatch, tmp_path):
    cfg = {
        "years": list(range(2019, 2026)), "holdout_frac": 0.2, "forest_source": "forty2020",
        "class_weight": "balanced", "ring_buffer": None, "region": "all",
        "coldci_min_background_ha": 0.25, "score_cssvd_holdout": True, "seed": 0,
        "h3_cv_groups": True, "cross_source_buffer_m": 100.0, "exclude_drone_pluto": True,
        "map_holdout": True, "dedupe_tiles": True,
    }  # fmt: skip
    # The B1 cache (run_config.json written before I11, no 'embedding') keeps its name.
    assert sweep.dataset_cache_key_from_config(cfg) == B1_KEY
    assert sweep.dataset_cache_key_from_config({**cfg, "embedding": "aef"}) == B1_KEY
    tess = sweep.dataset_cache_key_from_config({**cfg, "embedding": "tessera"})
    assert tess != B1_KEY
    assert tess.endswith("_embtessera_scheme411d3173")
    cells = {h3.latlng_to_cell(5.0, 0.0, 6)}
    with_cells = sweep.dataset_cache_key_from_config({**cfg, "embedding": "tessera"}, cells)
    assert "_cells" in with_cells
    assert "_embtessera" in with_cells
    with pytest.raises(ValueError, match="embedding"):
        sweep.dataset_cache_key([2020], 0.2, "forty2020", "balanced", embedding="prithvi")
    olmo = sweep.dataset_cache_key_from_config({**cfg, "embedding": "olmo"})
    olmo64 = sweep.dataset_cache_key_from_config({**cfg, "embedding": "olmo64"})
    assert olmo.endswith("_embolmo_scheme411d3173")
    assert olmo64.endswith("_embolmo64_scheme411d3173")
    monkeypatch.setattr(cc, "AEF_OUT_ROOT", tmp_path / "aef")
    monkeypatch.setattr(cc, "TESSERA_OUT_ROOT", tmp_path / "tessera")
    monkeypatch.setattr(cc, "OLMO_OUT_ROOT", tmp_path / "olmo")
    assert sweep.dataset_cache_dir() == tmp_path / "aef" / "_dataset_cache"
    assert sweep.dataset_cache_dir("tessera") == tmp_path / "tessera" / "_dataset_cache"
    assert sweep.dataset_cache_dir("olmo") == tmp_path / "olmo" / "_dataset_cache"
    assert sweep.out_root("olmo64") == tmp_path / "olmo"


def test_embedding_flag_parses():
    assert sweep.parse_args([]).embedding == "aef"
    assert sweep.parse_args(["--embedding", "tessera"]).embedding == "tessera"
    assert sweep.parse_args(["--embedding", "olmo"]).embedding == "olmo"
    assert sweep.parse_args(["--embedding", "olmo64"]).embedding == "olmo64"
    with pytest.raises(SystemExit):
        sweep.parse_args(["--embedding", "prithvi"])


# ==========================================================================================
# the sweep end to end on a D = 5 reader, same held-out cells as an AEF run
# ==========================================================================================


def test_main_tessera_with_fake_reader_shares_cells(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    stamps = iter(f"20261009_0000{i:02d}" for i in range(60))
    real_strftime = sweep.time.strftime
    monkeypatch.setattr(
        sweep.time, "strftime",
        lambda fmt, *a: next(stamps) if fmt == "%Y%m%d_%H%M%S" else real_strftime(fmt, *a),
    )  # fmt: skip
    monkeypatch.setattr(cc, "TESSERA_OUT_ROOT", tmp_path / "tess")
    opened: list = []

    def fake_open(embedding: str, years: list[int], tiles: object = None) -> ce.ReaderBase:
        if embedding == "aef":
            return ce.AefReader.open(years, tiles=tiles)
        opened.append(FakeReader(years))
        return opened[-1]

    monkeypatch.setattr(ce, "open_reader", fake_open)
    argv = ["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models", "lr"]
    sweep.main(argv)
    aef_run = tmp_path / "out" / "yrwindow_20261009_000000"
    aef_cfg = json.loads((aef_run / "run_config.json").read_text())
    assert aef_cfg["embedding"] == "aef"
    assert aef_cfg["n_dims"] == 64
    aef_cov = aef_cfg["coverage"]["extraction"]
    assert aef_cov["ghana_farm/train"]["share_px_embedded_all_years"] == 1.0
    assert aef_cov["ghana_farm/train"]["n_units"] > 0

    sweep.main([*argv, "--embedding", "tessera", "--holdout-cells",
                str(aef_run / "holdout_cells.json")])  # fmt: skip
    run = tmp_path / "tess" / "yrwindow_20261009_000001"
    cfg = json.loads((run / "run_config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    assert cfg["embedding"] == metrics["embedding"] == "tessera"
    assert cfg["n_dims"] == metrics["n_dims"] == D
    assert metrics["windows"]["2020-2020"]["n_dims"] == D
    assert cfg["dataset_cache"].startswith(str(tmp_path / "tess" / "_dataset_cache"))
    assert "_embtessera" in cfg["dataset_cache"]
    assert (
        sweep.dataset_cache_key_from_config(
            cfg, set(cc.read_holdout_cells(cfg["holdout_cells_path"])[0])
        )
        in cfg["dataset_cache"]
    )
    assert cfg["holdout_cells_sha256"] == aef_cfg["holdout_cells_sha256"]
    cov = metrics["coverage"]
    assert cov == cfg["coverage"]
    assert set(cov["per_year"]) == {"2020", "2021"}
    ex = cov["extraction"]
    for key in ("ghana_farm/train", "ghana_farm/holdout", "coldci_cocoa/train", "forest/train",
                "worldcover/holdout", "cssvd/holdout"):  # fmt: skip
        assert key in ex
    assert ex["forest/train"]["share_px_embedded_all_years"] < 1.0
    assert "2020-2020" in ex["forest/train"]["n_px_embedded_window"]
    # Held-out pixels are the cells of the AEF run, read from the same file.
    data = np.load(cfg["dataset_cache"], allow_pickle=True)
    assert set(data["holdout_cell_ids"].tolist()) == set(
        cc.read_holdout_cells(aef_run / "holdout_cells.json")[0]
    )
    assert data["ghana_cocoa_holdout"].shape[1:] == (2, D)
    assert data["cocoa_stack"].shape[2] == D
    meta = json.loads((run / "model_2020-2020.meta.json").read_text())
    assert meta["embedding"] == "tessera"
    assert meta["n_features_in"] == D
