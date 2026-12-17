"""aoi_sample.py on two tiny synthetic tiles (two years, nodata pixels, a half-plane country)."""

import json
from collections.abc import Callable
from typing import Any

import aoi_sample as aoi
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

H = W = 600  # three 256-blocks per axis, last one partial
PX = 0.001
YEARS = [2020, 2021]


def _write(path, arr, x0, y0) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=64,
        dtype="int8",
        crs="EPSG:4326",
        transform=from_origin(x0, y0, PX, PX),
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(arr)


@pytest.fixture
def tiles(tmp_path):
    rng = np.random.default_rng(0)
    origins = {"T1": (0.0, 10.0), "T2": (1.0, 10.0)}  # T2 lies east of T1
    paths = {}
    for t, (x0, y0) in origins.items():
        for y in YEARS:
            arr = rng.integers(1, 100, size=(64, H, W), dtype=np.int8)
            if (t, y) == ("T1", 2020):
                arr[:, 5, 5] = 0  # sample node (offset 5, stride 10) nodata in 2020 only
                arr[:, 5, 15] = 0
            if (t, y) == ("T1", 2021):
                arr[:, 5, 15] = 0  # nodata in both years
                arr[:, 25, 35] = 0  # nodata in 2021 only
                arr[:, 6, 6] = 0  # off the grid: must not matter
            p = tmp_path / f"{t}_{y}.tif"
            _write(p, arr, x0, y0)
            paths[(t, y)] = (p, arr)
    return paths


def _path_fn(paths) -> Callable:
    return lambda t, y: paths[(t, y)][0]


# "country": T1 completely, T2 only where lon < 1.3 (half of T2 is 0.3 deg = 300 px)
GEOMS = {"civ": box(-1, 9, 1.3, 11), "gha": None}


def test_sample(tiles, tmp_path):
    out = tmp_path / "s.npz"
    meta = aoi.build_sample(
        ["T1", "T2"],
        YEARS,
        _path_fn(tiles),
        GEOMS,
        stride=10,
        target_n=0,
        out=out,
        manifest=tmp_path / "none.json",
        partition=False,
    )
    z = np.load(out, allow_pickle=False)
    emb = z["embeddings"]
    assert emb.dtype == np.int8
    assert emb.shape[1:] == (2, 64)
    assert list(z["years"]) == YEARS
    # stride respected: offset 5, step 10 in both axes
    assert set(z["row"] % 10) == {5}
    assert set(z["col"] % 10) == {5}
    # country mask: T2 keeps only columns with centre lon < 1.3, i.e. col < 300
    t2 = z["tile"] == "T2"
    assert z["col"][t2].max() < 300
    assert z["col"][t2].max() >= 295
    assert (z["lon"][t2] < 1.3).all()
    # grid: 60 x 60 nodes per tile; T1 all, T2 30 columns; minus 3 distinct nodata nodes
    assert meta["grid_nodes"] == 2 * 60 * 60
    assert (z["tile"] == "T1").sum() == 3600 - 3
    assert t2.sum() == 60 * 30
    # nodata counted per year, dropped when zero in any year
    t1 = meta["tiles"]["T1"]
    assert t1["nodata_by_year"] == {"2020": 2, "2021": 2}
    assert t1["dropped_nodata_any_year"] == 3
    assert not (emb == 0).all(axis=2).any()
    assert meta["nodata_by_year"] == {"2020": 2, "2021": 2}
    # same positions and the right values in both years
    for i in np.random.default_rng(1).choice(len(emb), 50, replace=False):
        t, r, c = z["tile"][i], z["row"][i], z["col"][i]
        for k, y in enumerate(YEARS):
            np.testing.assert_array_equal(emb[i, k], tiles[(t, y)][1][:, r, c])
    # coordinates are pixel centres
    i = int(np.flatnonzero(t2)[0])
    assert z["lon"][i] == pytest.approx(1.0 + (z["col"][i] + 0.5) * PX)
    assert z["lat"][i] == pytest.approx(10.0 - (z["row"][i] + 0.5) * PX)
    # side file
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["stride"] == 10
    assert side["offset"] == 5
    assert side["n_samples"] == len(emb)
    assert side["tiles"]["T2"]["kept"] == int(t2.sum())
    assert side["country_counts"]["civ"] == len(emb)
    assert "git_hash" in side
    assert "aef_manifest_hash" in side


def test_dry_run_and_stride_from_target(tiles, tmp_path):
    out = tmp_path / "d.npz"
    meta = aoi.build_sample(
        ["T1", "T2"],
        YEARS,
        _path_fn(tiles),
        GEOMS,
        stride=None,
        target_n=7200,
        out=out,
        dry_run=True,
        manifest=tmp_path / "none.json",
    )
    assert meta["stride"] == 10  # isqrt(720000 // 7200)
    assert not out.exists()


def test_both_countries_union(tiles, tmp_path):
    geoms = {"civ": box(-1, 9, 0.5, 11), "gha": box(0.5, 9, 2.5, 11)}
    r = aoi.sample_tile("T1", YEARS, _path_fn(tiles), geoms, 10, 5)
    assert r["counts"]["country"]["civ"] + r["counts"]["country"]["gha"] == r["counts"]["kept"]
    assert r["counts"]["country"]["civ"] > 0
    assert r["counts"]["country"]["gha"] > 0


def _bounds(x0_t2: float) -> dict:
    return {
        "T1": (0.0, 10.0 - H * PX, W * PX, 10.0),
        "T2": (x0_t2, 10.0 - H * PX, x0_t2 + W * PX, 10.0),
    }


@pytest.fixture
def overlapping(tmp_path):
    """T2 starts at lon 0.4, so lon 0.4..0.6 (200 columns) lies in both tiles."""
    rng = np.random.default_rng(3)
    paths = {}
    for t, x0 in {"T1": 0.0, "T2": 0.4}.items():
        for y in YEARS:
            arr = rng.integers(1, 100, size=(64, H, W), dtype=np.int8)
            p = tmp_path / f"{t}_{y}.tif"
            _write(p, arr, x0, 10.0)
            paths[(t, y)] = (p, arr)
    return paths


GEOMS_ALL = {"civ": box(-1, 9, 3, 11), "gha": None}


def _build(paths, out, tmp_path, **kw: Any) -> dict:
    return aoi.build_sample(
        ["T1", "T2"],
        YEARS,
        _path_fn(paths),
        GEOMS_ALL,
        stride=10,
        target_n=0,
        out=out,
        manifest=tmp_path / "none.json",
        **kw,
    )


def test_partition_overlap_once_first_tile(overlapping, tmp_path):
    out = tmp_path / "p.npz"
    meta = _build(overlapping, out, tmp_path, bounds=_bounds(0.4))
    z = np.load(out, allow_pickle=False)
    # no lon/lat appears twice, and every node in 0.4..0.6 belongs to T1
    key = {(round(a, 9), round(b, 9)) for a, b in zip(z["lon"], z["lat"], strict=True)}
    assert len(key) == len(z["lon"])
    in_ov = (z["lon"] >= 0.4) & (z["lon"] <= 0.6)
    assert in_ov.any()
    assert (z["tile"][in_ov] == "T1").all()
    # T2 lost its 20 overlap columns x 60 rows
    assert meta["tiles"]["T1"]["dropped_overlap"] == 0
    assert meta["tiles"]["T2"]["dropped_overlap"] == 20 * 60
    assert meta["dropped_overlap"] == 1200
    assert meta["n_samples"] == 2 * 3600 - 1200
    assert meta["partition_overlap"] is True
    # old behaviour keeps both copies
    old = _build(overlapping, tmp_path / "o.npz", tmp_path, partition=False)
    assert old["n_samples"] == 2 * 3600
    assert old["dropped_overlap"] == 0


def test_partition_existing_matches_partitioned_run(overlapping, tmp_path):
    a = tmp_path / "a.npz"
    _build(overlapping, a, tmp_path, bounds=_bounds(0.4))
    b = tmp_path / "b.npz"
    _build(overlapping, b, tmp_path, partition=False)
    meta = aoi.partition_existing(b, bounds=_bounds(0.4))
    za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
    assert sorted(za.files) == sorted(zb.files)
    for k in za.files:
        np.testing.assert_array_equal(za[k], zb[k])
    side_a = json.loads(a.with_suffix(".json").read_text())
    side_b = json.loads(b.with_suffix(".json").read_text())
    assert meta["dropped_overlap"] == side_a["dropped_overlap"] == 1200
    assert side_b["n_samples"] == side_a["n_samples"]
    assert side_b["tiles"]["T2"]["dropped_overlap"] == 1200
    assert side_b["tiles"]["T2"]["kept"] == side_a["tiles"]["T2"]["kept"]
    assert side_b["partitioned_post_hoc"] is True
    with pytest.raises(SystemExit):
        aoi.partition_existing(b, bounds=_bounds(0.4))


def test_owner_tiles_duplicate_maps_to_canonical():
    bounds = {"29NQJ": (0.0, 0.0, 1.0, 1.0), "29PQJ": (0.0, 0.0, 1.0, 1.0)}
    got = aoi.owner_tiles(np.array([0.5, 2.0]), np.array([0.5, 0.5]), bounds)
    assert list(got) == ["29NQJ", ""]
