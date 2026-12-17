"""
CoMPASS P1a - AEF (AlphaEarth Foundations) linear-probe classifier.

Four aggregation modes, identical target-crop/background/LogReg head:
  A  single_year     AEF 2025 only            64 dims   PCA-8         LogReg
  B  mean            AEF mean --years         64 dims   PCA-8         LogReg
  C  concat          AEF concat --years       6*64 dims PCA sweep     LogReg
  D  concat_recent   AEF concat 2023-2025     192 dims  PCA sweep     LogReg
(--years defaults to 2020-2025, the range all 44 tiles have)

Target crop : CSSVD circular buffers (plots >= 0.5 ha) - pixel-level AEF embeddings
Background  : GEM-Forest forest-class pixels + WorldCover cropland/built-up/bare-
            sparse-veg/water pixels (50/50, classes quota-balanced so cropland
            isn't drowned out by the far more abundant built-up), restricted to
            pixels with data in every AEF year used - or, with --matched-sample,
            the exact background coordinates + fold assignment
            tessera_classifier.py --export-matched used (forest-only, 1:1 balanced)
Test set  : 9 drone-field polygons

Optional  : --forest-source selects which product defines the forest half of the
            negative pool: "gem" (default) = GEM-Forest forest-class pixels;
            "gfc" = JRC GFC2020 V3 forest-class pixels (stricter, excludes
            agroforestry, but a much smaller forest area in this landscape);
            "forty2020" = ForTy2020 forest-typology classes {1,2}
            --use-tcd appends Copernicus LCFM Tree Cover Density 2020 (TCD_PATH,
            see download_tcd2020.py) as one extra feature column alongside the AEF
            embedding, for every mode config. Matching  inference flag:
            aef_predict_tile.py --use-tcd.
            --use-chm likewise appends Meta/WRI CHMv2 canopy height (CHM_PATH) as
            an extra feature column; combinable with --use-tcd (AEF, then TCD,
            then CHM columns). Matching inference flag: --use-chm.

Usage:
  uv run python scripts/aef_classifier.py
  uv run python scripts/aef_classifier.py --modes single_year
  uv run python scripts/aef_classifier.py --matched-sample <path/to/matched.npz>
  uv run python scripts/aef_classifier.py --forest-source gfc
  uv run python scripts/aef_classifier.py --forest-source forty2020
  uv run python scripts/aef_classifier.py --use-tcd
  uv run python scripts/aef_classifier.py --use-chm
"""

from __future__ import annotations

import argparse
import json
import sys
import time

# ensure UTF-8 output on Windows (avoids cp1252 encoding errors for arrows, ellipsis, etc.)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import compass_common as cc
import compass_embeddings as ce
import compass_models as cm
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import box as shapely_box
from shapely.geometry import mapping
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

# Resolved in cc.AEF_DIR (data_paths.local.yaml's aef_dir, or COMPASS_AEF_DIR
# override), tolerating both the clean and legacy-typo naming - see cc.aef_path().
# None on a host without the AEF files (the sweep's --fit-only on the fit machine).
try:
    AEF_PATH = cc.aef_path(2025)
except FileNotFoundError:
    AEF_PATH = None
GEM_PATH = cc.GEM_PATH
GFC_PATH = cc.GFC_PATH  # JRC GFC2020 (V3 in the paper, V4 online), 10m - see download_gfc2020.py
FORTY2020_PATH = cc.FORTY2020_PATH  # ForTy2020 forest typology, 10m, cocoa-tile mosaic
DRONE_PATH = cc.DRONE_PATH
TCD_PATH = cc.TCD_PATH  # Copernicus LCFM Tree Cover Density 2020, 10m - see download_tcd2020.py
CHM_PATH = cc.CHM_PATH  # Meta/WRI CHMv2 canopy height, mosaicked to 10m - see mosaic_chm.py

# 30NVN tile extent (lon/lat)
TILE_XMIN, TILE_XMAX = cc.TILE_XMIN, cc.TILE_XMAX
TILE_YMIN, TILE_YMAX = cc.TILE_YMIN, cc.TILE_YMAX

FOREST_CLASS = cc.FOREST_CLASS  # GEM-Forest integer for forest (verified at runtime)
GFC_FOREST_CLASS = cc.GFC_FOREST_CLASS  # JRC GFC2020 integer for forest (binary map)
# ForTy2020 argmax classes counting as forest (0 primary, 1 naturally regenerating)
FORTY2020_FOREST_CLASSES = cc.FORTY2020_FOREST_CLASSES
TREE_CROP_CLASS = 2  # excluded from both pools
RANDOM_STATE = cc.RANDOM_STATE
NEG_OVERSAMPLE = cc.NEG_OVERSAMPLE  # sample 1.5x negatives relative to positives, then trim
NEG_SAMPLE_CAP_UNRATIOED = cc.NEG_SAMPLE_CAP_UNRATIOED
NEG_STRATIFIED_SAMPLE_SIZE = cc.NEG_STRATIFIED_SAMPLE_SIZE

# COLD-CI polygons are much larger than CSSVD/Ghana's (~300 px/polygon vs
# ~40-400), so extracting every full-coverage pixel from all eligible
# polygons per class can produce tens of millions of rows -- capped by
# randomly subsampling polygons (not thinning each polygon's interior), so
# kept polygons still have their full real texture. Default of
# extract_coldci_multiyear's max_polygons for the older callers; the RQ1 sweep
# passes its --coldci-max-polygons (default: no cap) since 2026-10-28.
COLDCI_MAX_POLYGONS = 5000

# Caps any single polygon's contributed pixel count -- independent of
# COLDCI_MAX_POLYGONS, which only limits how many polygons are used, not how
# large any one of them is. Without this, one outlier polygon (some are
# ~1.35M px, vs the ~190-300 px/polygon typical density) can single-handedly
# dominate its CV group and skew a fold's size/class balance.
COLDCI_MAX_PX_PER_POLYGON = 3000

AEF_YEARS = list(range(2017, 2026))  # full available range, 2017-2025 inclusive
# Only the original 5 tiles have 2017-2019; the other 39 (all of COLD-CI and the newer
# Ghana tiles) start at 2020, and the multi-year extractors drop any point whose tile
# lacks a requested year -- so the default must be 2020-2025 to use all 44 tiles.
DEFAULT_YEARS = list(range(2020, 2026))
HEADLINE_CONFIG = "single_year_pca8"  # carries the paper's back-compat/single-year artifacts

# Multi-tile AOI (see cc.AEF_TILES comment): resolves a point to whichever
# tile contains it, for callers whose data can fall anywhere in the widened
# AOI (Ghana positives/negatives, negative-coordinate sampling in
# aef_lookup_coords below) rather than just the original 30NVN tile.
AEF_TILES = cc.AEF_TILES
# {tile_id: (left, bottom, right, top)}, read from the AEF files on first use
# (tile_bounds()), not at import: a fit from a copied cache never opens the AEF tiles.
_AEF_TILE_BOUNDS: dict | None = None


def tile_bounds() -> dict[str, tuple[float, float, float, float]]:
    """_AEF_TILE_BOUNDS, read once from the AEF tiles (cc.aef_tile_bounds)."""
    global _AEF_TILE_BOUNDS
    if _AEF_TILE_BOUNDS is None:
        _AEF_TILE_BOUNDS = cc.aef_tile_bounds()
    return _AEF_TILE_BOUNDS


def _tile_for_points(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Resolve each (lon, lat) point to whichever AEF_TILES entry contains it,
    or '' if none do (caller treats '' as no-coverage/skip)."""
    tile_ids = np.full(len(xs), "", dtype=object)
    for tile_id, (left, bottom, right, top) in tile_bounds().items():
        unresolved = tile_ids == ""
        inside = unresolved & (xs >= left) & (xs <= right) & (ys >= bottom) & (ys <= top)
        tile_ids[inside] = tile_id
    if DEDUPE_TILES:
        # A point inside a duplicate tile's box resolves to the canonical tile, whose
        # files are the same cut; AEF_TILES lists 29NQJ before 29PQJ, so the first-match
        # loop above already picks the canonical tile and this changes nothing there.
        tile_ids = cc.canonical_aef_tiles(tile_ids)
    if BUILD_TILES is not None:
        # Timing-only builds (the sweep's --build-tiles): a point routed to any other tile
        # counts as outside every tile, so nothing of it is read.
        tile_ids[~np.isin(tile_ids, sorted(BUILD_TILES))] = ""
    return tile_ids


# Set by the RQ1 sweep's --dedupe-tiles (see cc.AEF_TILE_DUPLICATES). Off by default.
DEDUPE_TILES = False
# Set by the RQ1 sweep's --build-tiles (C1 cost measurement only): the set of AEF tiles a
# build may read; None (default) routes to every tile.
BUILD_TILES: frozenset[str] | None = None


OUT_ROOT = cc.AEF_OUT_ROOT
RUN_DIR = OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")

OSM_CACHE = cc.OSM_CACHE
OSM_TAGS = {
    "building": True,
    "landuse": ["residential", "commercial", "industrial", "retail", "construction"],
    "aeroway": ["aerodrome", "runway"],
}

WORLDCOVER_DIR = cc.WORLDCOVER_DIR
WORLDCOVER_NEG_CLASSES = cc.WORLDCOVER_NEG_CLASSES  # ESA WorldCover 2021 background classes

# Ghana cocoa reference dataset (CERSGIS/WRI, zenodo.org/records/16579443),
# clipped to this tile's bbox (+0.05deg margin) and saved locally. Western Ghana's
# "Western North" region falls inside the 30NVN tile, giving farm boundaries as positives
# and real labeled Oil Palm/Rubber/Open-Degraded-Forest/Galamsey points as negatives.
# `homogeneous_cocoa_farm` (the dataset's second polygon layer) is skipped here.
GHANA_COCOA_GPKG = cc.GHANA_COCOA_GPKG
GHANA_NEG_CLASSES = ["Oil Palm", "Rubber", "Open/Degraded Forest", "Galamsey"]
GHANA_POINT_BUFFER_M = 10.0  # other_land_uses has no plot-area data, unlike cocoa_farms polygons

# Spatial (not random) held-out split, see cc.spatial_holdout_mask. H3
# hexagonal cells (equidistant neighbors, see Spatial_Sampling_Strategy_
# Ghana.pdf) at resolution 6 -- a ring-adjacency buffer and a variogram-
# derived buffer were both tried and rejected (each dropped most training
# farms), so uses a 100m metres-based distance buffer instead. Resolution 4
# works fine standalone but skews holdout fractions badly once
# compute_shared_holdout_tiles() unifies datasets onto one tile assignment,
# so resolution 6 is the default everywhere.
GHANA_HOLDOUT_H3_RESOLUTION = 6
GHANA_HOLDOUT_BUFFER_M = 100.0

# Same spatial-holdout mechanism, for CSSVD's cocoa field-survey plots (Cote
# d'Ivoire, tiles 30NVN and 30NVM) -- a distinct region/source from Ghana's
# farms, reported as its own held-out eval rather than merged into Ghana's.
CSSVD_HOLDOUT_H3_RESOLUTION = 6
CSSVD_HOLDOUT_BUFFER_M = 100.0

# Aggregation modes: (mode, [PCA dims]); None = no PCA (full dimensionality)
MODES: list[tuple[str, list[int | None]]] = [
    ("single_year", [8]),
    ("mean", [8]),
    ("concat", [16, 32, 64, 128, None]),
    ("concat_recent", [16, None]),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_log = cc._log


def extract_pixels(src: rasterio.DatasetReader, geom) -> np.ndarray | None:
    """Return valid (non-all-zero) pixel rows from geom in float32, or None."""
    try:
        data, _ = rio_mask(src, [mapping(geom)], crop=True, nodata=0, all_touched=False)
    except Exception:
        return None
    pixels = data.reshape(data.shape[0], -1).T.astype(np.float32)  # (N, 64)
    valid = ~np.all(pixels == 0, axis=1)
    pixels = pixels[valid]
    return pixels if len(pixels) > 0 else None


# ---------------------------------------------------------------------------
# Positive/negative extraction (single-year coordinate helpers - still used by
# scripts/coldci_experiment.py, and by the multi-year wrappers below)
# ---------------------------------------------------------------------------


def extract_cssvd_singleyear(cssvd: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract positive AEF 2025 pixels plus a parallel per-pixel plot-group array."""
    _log("Extracting positive AEF pixels …")
    chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    t0 = time.time()
    with rasterio.open(AEF_PATH) as src:
        for i, (idx, row) in enumerate(cssvd.iterrows()):
            buf = row.geometry.buffer(row.r_deg)
            px = extract_pixels(src, buf)
            if px is not None:
                chunks.append(px)
                group_chunks.append(np.full(len(px), f"plot_{idx}", dtype=object))
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                _log(
                    f"  {i + 1}/{len(cssvd)} plots, {sum(len(c) for c in chunks):,} px so far ({elapsed:.0f}s)"
                )
    X_cocoa = np.vstack(chunks)
    cocoa_groups = np.concatenate(group_chunks)
    _log(f"  Positives: {X_cocoa.shape[0]:,} pixels from {len(chunks)} plots")
    return X_cocoa, cocoa_groups


# lon/lat centres of the pixels kept from a rio_mask crop; lives with the AEF polygon
# reader now (compass_embeddings.AefReader), the name stays for older callers.
_crop_coords = ce.crop_coords


def tcd_lookup(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """(N,) lon/lat -> (N,) Tree Cover Density 2020 values (0-100), via
    compass_common.raster_lookup_1band. See TCD_PATH / download_tcd2020.py."""
    return cc.raster_lookup_1band(xs, ys, TCD_PATH)


def chm_lookup(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """(N,) lon/lat -> (N,) canopy height values (metres), via
    compass_common.raster_lookup_1band. See CHM_PATH / mosaic_chm.py."""
    return cc.raster_lookup_1band(xs, ys, CHM_PATH)


def _lookup_aef_tile_blocks(
    sub_xs: np.ndarray, sub_ys: np.ndarray, tile_path: str, log_prefix: str
) -> np.ndarray:
    """(N,) lon/lat inside tile_path -> (N, 64) AEF embeddings, reading each
    AEF 256x256 GDAL block exactly once - avoids repeated decompression that
    makes rasterio.sample() slow on large files."""
    from rasterio.transform import rowcol as rc

    with rasterio.open(tile_path) as aef_src:
        tile_h, tile_w = aef_src.block_shapes[0]
        n_bands = aef_src.count

        aef_rows, aef_cols = rc(aef_src.transform, sub_xs, sub_ys)
        aef_rows = np.clip(np.array(aef_rows), 0, aef_src.height - 1)
        aef_cols = np.clip(np.array(aef_cols), 0, aef_src.width - 1)

        block_key = (aef_rows // tile_h) * 100_000 + (aef_cols // tile_w)
        sub_vals = np.zeros((len(sub_xs), n_bands), dtype=np.float32)

        unique_keys = np.unique(block_key)
        _log(f"  Reading {len(unique_keys):,} AEF blocks from {log_prefix} …")
        for key in unique_keys:
            bmask = block_key == key
            tr = int(key // 100_000)
            tc = int(key % 100_000)
            row_off, col_off = tr * tile_h, tc * tile_w
            h = min(tile_h, aef_src.height - row_off)
            w = min(tile_w, aef_src.width - col_off)
            tile_data = aef_src.read(
                window=rasterio.windows.Window(col_off, row_off, w, h)
            )  # (64, h, w)
            local_r = np.clip(aef_rows[bmask] - row_off, 0, h - 1)
            local_c = np.clip(aef_cols[bmask] - col_off, 0, w - 1)
            sub_vals[bmask] = tile_data[:, local_r, local_c].T
    return sub_vals


def aef_lookup_coords(xs: np.ndarray, ys: np.ndarray, year: int = AEF_YEARS[-1]) -> np.ndarray:
    """AEF embedding lookup for scattered lon/lat coordinates, routed to
    whichever AEF_TILES entry contains each point (see _tile_for_points).

    Rows with nodata, or falling outside every downloaded tile, are returned
    as all-zero (caller filters)."""
    vals = np.zeros((len(xs), 64), dtype=np.float32)
    point_tiles = _tile_for_points(xs, ys)
    for tile_id in AEF_TILES:
        mask = point_tiles == tile_id
        if not mask.any():
            continue
        tile_path = cc.aef_tile_year_path(tile_id, year)
        if tile_path is None:
            continue
        vals[mask] = _lookup_aef_tile_blocks(xs[mask], ys[mask], tile_path, tile_id)
    return vals


STREAM_STRIP_ROWS = 1000
STREAM_NEG_OVERDRAW = 1.5  # first-round draw multiple, filtered down afterward
STREAM_MAX_ROUNDS = 4  # extra draw rounds if too few points survive the filter


def _stream_sample_forest_pixels(
    path: str,
    forest_test,
    n_target: int,
    excl,
    country_geom=None,
    log_label: str = "forest",
    seed: int | None = None,
    bands: list[int] | None = None,
    class_fn=None,
    meta_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared sampler behind the GEM/GFC/ForTy2020 forest samplers. Streams
    the study window in strips of STREAM_STRIP_ROWS rows (divided by the band count;
    one read of it is 5.6-6.6GB per band on the 44-tile AOI): pass 1 counts forest_test
    pixels per strip, pass 2 re-reads only the strips holding a sampled index.
    excl/country_geom are applied to the drawn sample afterward (shapely.contains), and
    the observed keep-rate scales the Horvitz-Thompson weight. The returned points are
    in random order (shuffled before any trim), never in raster scan order.

    bands: raster bands to read (default [1], a 2-D strip); several give a (bands, h, w)
    strip. class_fn: strip -> (h, w) class map (default: the strip itself, a single-band
    class raster). forest_test: class map -> same-shape bool mask. meta_out: optional
    dict, filled with 'classes', the class-map value of every returned point (aligned).
    country_geom doubles as the inclusion area of the held-out map-derived block (the
    held-out cell polygons). seed: None (default) uses RANDOM_STATE."""
    import shapely

    cc.guard_mirror_read(f"the {log_label} raster")
    bands = [1] if bands is None else list(bands)
    one_band = bands == [1]
    strip_rows = max(1, STREAM_STRIP_ROWS // len(bands))
    scan_xmin, scan_ymin, scan_xmax, scan_ymax = cc.restrict_scan_bounds(country_geom)

    with rasterio.open(path) as src:
        if max(bands) > src.count:
            raise ValueError(f"{path} has {src.count} band(s); the {log_label} rule needs {bands}")
        win = window_from_bounds(scan_xmin, scan_ymin, scan_xmax, scan_ymax, src.transform)
        win = win.round_lengths().round_offsets()
        col_off, row_off = int(win.col_off), int(win.row_off)
        width, height = int(win.width), int(win.height)

        strip_edges = list(range(0, height, strip_rows)) + [height]
        strip_ranges = list(pairwise(strip_edges))

        def strip_window(r0: int, r1: int) -> rasterio.windows.Window:
            return rasterio.windows.Window(col_off, row_off + r0, width, r1 - r0)

        def read_classes(sw: rasterio.windows.Window) -> np.ndarray:
            strip = src.read(1, window=sw) if one_band else src.read(bands, window=sw)
            return strip if class_fn is None else class_fn(strip)

        # Pass 1: per-strip counts
        counts = np.zeros(len(strip_ranges), dtype=np.int64)
        value_hist: dict[int, int] = {}
        for i, (r0, r1) in enumerate(strip_ranges):
            strip_cls = read_classes(strip_window(r0, r1))
            uv, uc = np.unique(strip_cls, return_counts=True)
            for v, c in zip(uv.tolist(), uc.tolist(), strict=False):
                value_hist[v] = value_hist.get(v, 0) + c
            counts[i] = int(forest_test(strip_cls).sum())
        _log(f"  {log_label} class values in tile: {value_hist}")
        total = int(counts.sum())
        _log(f"  {log_label} candidate pixels (pre-exclusion): {total:,}")

        rng = np.random.default_rng(RANDOM_STATE if seed is None else seed)
        target_n = int(n_target * NEG_OVERSAMPLE)
        cum = np.concatenate([[0], np.cumsum(counts)])

        def gather(sample_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Pass 2: lon/lat and class value of sorted global candidate indices."""
            xs = np.empty(len(sample_idx), dtype=np.float64)
            ys = np.empty(len(sample_idx), dtype=np.float64)
            cls = np.empty(len(sample_idx), dtype=np.int64)
            filled = 0
            for i, (r0, r1) in enumerate(strip_ranges):
                lo, hi = int(cum[i]), int(cum[i + 1])
                start = int(np.searchsorted(sample_idx, lo, side="left"))
                end = int(np.searchsorted(sample_idx, hi, side="left"))
                if start == end:
                    continue
                local_targets = sample_idx[start:end] - lo
                sw = strip_window(r0, r1)
                strip_cls = read_classes(sw)
                rows, cols = np.where(forest_test(strip_cls))
                rows, cols = rows[local_targets], cols[local_targets]
                sx, sy = rasterio.transform.xy(src.window_transform(sw), rows, cols)
                n = len(local_targets)
                xs[filled : filled + n] = sx
                ys[filled : filled + n] = sy
                cls[filled : filled + n] = strip_cls[rows, cols]
                filled += n
            return xs, ys, cls

        # Draw, then apply the exclusion/country filter to the draw; if too few
        # survive, draw more (unused indices only) sized by the keep-rate so far.
        used = np.array([], dtype=np.int64)
        xs_parts = [np.array([], dtype=np.float64)]
        ys_parts = [np.array([], dtype=np.float64)]
        cls_parts = [np.array([], dtype=np.int64)]
        n_drawn = n_kept = 0
        n_next = int(np.ceil(target_n * STREAM_NEG_OVERDRAW))
        for _ in range(STREAM_MAX_ROUNDS):
            n_next = min(n_next, total - len(used))
            if n_next <= 0:
                break
            cand = rng.choice(total, n_next, replace=False)
            if len(used):
                cand = cand[~np.isin(cand, used)]
            idx = np.sort(cand)
            used = np.concatenate([used, idx])
            xs_draw, ys_draw, cls_draw = gather(idx)
            pts = shapely.points(xs_draw, ys_draw)
            keep = ~shapely.contains(excl, pts)
            if country_geom is not None:
                keep &= shapely.contains(country_geom, pts)
            n_drawn += len(idx)
            n_kept += int(keep.sum())
            xs_parts.append(xs_draw[keep])
            ys_parts.append(ys_draw[keep])
            cls_parts.append(cls_draw[keep])
            if n_kept >= target_n:
                break
            rate = max(n_kept / n_drawn, 0.02)
            n_next = int(np.ceil((target_n - n_kept) / rate * 1.1))

    xs_kept, ys_kept = np.concatenate(xs_parts), np.concatenate(ys_parts)
    cls_kept = np.concatenate(cls_parts)
    # Every round is in scan order: always shuffle, also when nothing is trimmed here, so
    # a caller's own [:n] trim (the embedding-coverage filter) takes a random subset too.
    perm = rng.permutation(n_kept)[:target_n]
    xs_kept, ys_kept, cls_kept = xs_kept[perm], ys_kept[perm], cls_kept[perm]
    if meta_out is not None:
        meta_out["classes"] = cls_kept

    n_final = len(xs_kept)
    _log(
        f"  {log_label}: drew {n_drawn:,}, kept {n_kept:,} after exclusion, "
        f"returning {n_final:,} (target {target_n:,})"
    )
    # post-exclusion population, estimated from the draw's keep-rate
    population_est = total * (n_kept / n_drawn) if n_drawn else 0.0
    weights = np.full(n_final, (population_est / n_final) if n_final else 0.0, dtype=np.float64)
    return xs_kept, ys_kept, weights


def sample_forest_background_coords(
    n_target: int, excl, country_geom=None, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample candidate lon/lat coords from GEM-Forest forest-class pixels outside
    the exclusion buffer (oversampled by NEG_OVERSAMPLE; caller AEF-filters).

    Also returns a per-point Horvitz-Thompson weight (population / sample size) - see
    --class-weight stratified in main(). See _stream_sample_forest_pixels for how."""
    return _stream_sample_forest_pixels(
        GEM_PATH,
        lambda d: d == FOREST_CLASS,
        n_target,
        excl,
        country_geom=country_geom,
        log_label="GEM-Forest",
        seed=seed,
    )


FOREST_SOURCES = ("gem", "gfc", "forty2020")


def sample_forest_background_coords_gfc(
    n_target: int, excl, country_geom=None, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """--forest-source gfc variant of sample_forest_background_coords: samples from
    JRC GFC2020 forest-class pixels instead of GEM-Forest. GFC2020 explicitly
    excludes agroforestry from its forest class, so it's a stricter (and much
    smaller - ~14% vs. GEM-Forest's ~48% of the tile) forest definition.

    Also returns a per-point Horvitz-Thompson weight, see sample_forest_background_coords."""
    return _stream_sample_forest_pixels(
        GFC_PATH,
        lambda d: d == GFC_FOREST_CLASS,
        n_target,
        excl,
        country_geom=country_geom,
        log_label="GFC2020",
        seed=seed,
    )


def sample_forest_background_coords_forty2020(
    n_target: int,
    excl,
    country_geom=None,
    seed: int | None = None,
    meta_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """--forest-source forty2020 variant of sample_forest_background_coords: samples
    pixels whose ForTy 2020 argmax class (cc.forty2020_argmax over the five probability
    bands plus other land) is in FORTY2020_FOREST_CLASSES, Primary or Naturally
    Regenerating, in proportion to their area (no stratification by class).

    country_geom: optional (Multi)Polygon, see cc.load_country_geom -- restricts
    sampling to inside it (the RQ1 sweep passes the CIV + Ghana union at least).

    meta_out: optional dict, filled with 'classes' (argmax class per returned point,
    0 primary / 1 naturally regenerating).

    Also returns a per-point Horvitz-Thompson weight, see sample_forest_background_coords."""
    forest_classes = list(FORTY2020_FOREST_CLASSES)
    return _stream_sample_forest_pixels(
        FORTY2020_PATH,
        lambda c: np.isin(c, forest_classes),
        n_target,
        excl,
        country_geom=country_geom,
        log_label="ForTy2020",
        seed=seed,
        bands=list(range(1, cc.FORTY2020_N_BANDS + 1)),
        class_fn=cc.forty2020_argmax,
        meta_out=meta_out,
    )


def extract_forest_background_singleyear(n_target: int, excl) -> tuple[np.ndarray, np.ndarray]:
    """Sample forest-class AEF 2025 pixels as negatives, with 2 km block group keys."""
    _log("Sampling GEM-Forest negatives …")
    xs, ys, _weights = sample_forest_background_coords(n_target, excl)

    _log("  Extracting AEF embeddings (tile-grouped) …")
    vals = aef_lookup_coords(xs, ys)

    valid = ~np.all(vals == 0, axis=1)
    vals = vals[valid][:n_target]
    xs_k, ys_k = xs[valid][:n_target], ys[valid][:n_target]
    groups = cc.neg_block_groups(xs_k, ys_k, prefix="blk")
    _log(f"  Negatives: {vals.shape[0]:,} pixels in {len(np.unique(groups)):,} blocks")
    return vals, groups


# WorldCover background sampling lives in cc.sample_worldcover_background_coords
# (shared with tessera_classifier.py).


# ---------------------------------------------------------------------------
# OSM urban negatives - kept as post-processing mask only (training on urban
# negatives was tested and dropped AUROC from 0.869 to 0.814); not called from
# main(), but used ad hoc and by aef_predict_tile.py's OSM_CACHE mask.
# ---------------------------------------------------------------------------


def load_osm_urban() -> gpd.GeoDataFrame | None:
    """Download (or load cached) OSM buildings + urban landuse for the tile."""
    if OSM_CACHE.exists():
        _log(f"  Loading OSM urban from cache: {OSM_CACHE.name}")
        return gpd.read_file(OSM_CACHE)

    _log("  Downloading OSM urban features (buildings + landuse + aeroway) ...")
    bbox_geom = shapely_box(TILE_XMIN, TILE_YMIN, TILE_XMAX, TILE_YMAX)
    try:
        gdf = ox.features_from_polygon(bbox_geom, tags=OSM_TAGS)
    except Exception as e:
        _log(f"  WARNING: OSM download failed: {e}")
        return None

    # keep only polygons - points and lines don't rasterize usefully
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    gdf = gdf[["geometry"]].to_crs("EPSG:4326")
    _log(f"  {len(gdf):,} urban polygons downloaded")
    OSM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OSM_CACHE, driver="GPKG")
    _log(f"  Cached to {OSM_CACHE.name}")
    return gdf


def extract_urban_pixels(urban_gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Rasterize OSM urban polygons onto AEF grid, extract embeddings."""
    from rasterio.features import rasterize as rio_rasterize

    with rasterio.open(AEF_PATH) as aef_src:
        geom_vals = [(geom, 1) for geom in urban_gdf.geometry if geom is not None and geom.is_valid]
        urban_raster = rio_rasterize(
            geom_vals,
            out_shape=(aef_src.height, aef_src.width),
            transform=aef_src.transform,
            fill=0,
            dtype=np.uint8,
        )
        rows, cols = np.where(urban_raster == 1)
        _log(f"  Urban pixels in tile: {len(rows):,}")
        if len(rows) == 0:
            return np.zeros((0, aef_src.count), dtype=np.float32)

        tile_h, tile_w = aef_src.block_shapes[0]
        tile_key = (rows // tile_h) * 100_000 + (cols // tile_w)
        vals = np.zeros((len(rows), aef_src.count), dtype=np.float32)

        for key in np.unique(tile_key):
            mask = tile_key == key
            tr, tc = int(key // 100_000), int(key % 100_000)
            row_off, col_off = tr * tile_h, tc * tile_w
            h = min(tile_h, aef_src.height - row_off)
            w = min(tile_w, aef_src.width - col_off)
            tile_data = aef_src.read(window=rasterio.windows.Window(col_off, row_off, w, h))
            local_r = np.clip(rows[mask] - row_off, 0, h - 1)
            local_c = np.clip(cols[mask] - col_off, 0, w - 1)
            vals[mask] = tile_data[:, local_r, local_c].T

    valid = ~np.all(vals == 0, axis=1)
    return vals[valid]


# ---------------------------------------------------------------------------
# Multi-year aggregation support
# ---------------------------------------------------------------------------


def missing_mode_years(modes: list[str], years: list[int]) -> list[int]:
    """AEF years `modes` need that `years` lacks - single_year needs 2025,
    concat_recent the last 3 years, mean/concat use whatever `years` holds."""
    needed: set[int] = set()
    if "single_year" in modes:
        needed.add(AEF_YEARS[-1])
    if "concat_recent" in modes:
        needed.update(AEF_YEARS[-3:])
    return sorted(needed - set(years))


def lookup_all_years(xs: np.ndarray, ys: np.ndarray, aef_paths: dict[int, str]) -> np.ndarray:
    """(N,) lon/lat coords -> (N, T, 64) AEF embeddings, one slice per sorted
    aef_paths year, in ascending order. Only the years (dict keys) matter --
    lookups are tile-routed per point, not tied to the single-tile paths
    aef_paths' values used to hold.

    One job per tile-year file, each block read exactly once; cc.READ_THREADS jobs run
    at once, each opening its own file handle, in tile order. Every job writes its own
    (rows, year) slice, so the result does not depend on the thread count."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    years = sorted(aef_paths)
    result = np.zeros((len(xs), len(years), 64), dtype=np.float32)
    point_tiles = _tile_for_points(xs, ys)
    jobs = []
    for tile_id in AEF_TILES:
        idx = np.flatnonzero(point_tiles == tile_id)
        if len(idx) == 0:
            continue
        for i, yr in enumerate(years):
            tile_path = cc.aef_tile_year_path(tile_id, yr)
            if tile_path is not None:
                jobs.append((idx, i, tile_path, f"{tile_id}/{yr}"))
    if cc.READ_THREADS <= 1:
        for idx, i, tile_path, label in jobs:
            result[idx, i, :] = _lookup_aef_tile_blocks(xs[idx], ys[idx], tile_path, label)
        return result
    ex = ThreadPoolExecutor(cc.READ_THREADS)
    try:
        futs = {
            ex.submit(_lookup_aef_tile_blocks, xs[idx], ys[idx], tile_path, label): (idx, i)
            for idx, i, tile_path, label in jobs
        }
        for fut in as_completed(futs):
            idx, i = futs[fut]
            result[idx, i, :] = fut.result()
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)  # a failed read: skip the queued jobs
        raise
    ex.shutdown(wait=True)
    return result


def aggregate(annual_stack: np.ndarray, years: list[int], mode: str) -> np.ndarray:
    """Aggregate an (N, T, 64) annual stack (T slices ordered per `years`, ascending)
    into an (N, D) feature matrix - cc.aggregate bound to the AEF year range
    (AEF_YEARS anchors "latest"/"recent"; see cc.aggregate for the modes)."""
    return cc.aggregate(annual_stack, years, mode, AEF_YEARS)


def mode_years(mode: str, years: list[int]) -> list[int]:
    """The actual AEF year(s) a given mode's feature vector is built from -
    mirrors aggregate()'s branching exactly, so a saved model's metadata
    always matches what aggregate() really did (see save_model())."""
    if mode == "single_year":
        return [AEF_YEARS[-1]]
    if mode == "concat_recent":
        return list(AEF_YEARS[-3:])
    return list(years)  # mean, concat: full range actually extracted


def extract_cssvd_multiyear(
    cssvd,
    reader: ce.EmbeddingReader | dict[int, rasterio.DatasetReader],
    holdout: bool = False,
    holdout_frac: float = 0.10,
    holdout_tile_ids: set | None = None,
    ring_buffer: int | None = None,
    group_by: str = "plot",
    meta_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each plot's circular buffer read through reader.polygon(buffer, at=plot point),
    which routes the plot to the AEF tile holding it (73 of the 607 plots lie south of
    the 30NVN file edge; until 2026-10-11 at=None read that single file and skipped
    them), pixels kept only when embedded in every reader year. reader: an
    EmbeddingReader, or the old year -> open dataset dict (wrapped in an AefReader,
    which has no tile files and then reads the dict's file whatever the routing point).

    Also returns each retained pixel's centre (lon, lat), needed to look up the TCD
    feature at the same locations afterward.

    holdout=False (default, training): all plots except the ~holdout_frac
    held-out split (see cc.spatial_holdout_mask, its own CSSVD_HOLDOUT_*
    constants -- a distinct region/source from Ghana's farms). holdout=True:
    only the held-out plots. Plots within CSSVD_HOLDOUT_BUFFER_M of a
    held-out plot are dropped entirely (neither side).

    group_by: 'plot' (default) keeps one CV group per plot -- plot_level_metrics()
    reuses this array as its evaluation unit, so changing it here would redefine
    that metric. 'tile' groups by H3 cell like Ghana's extractors, keeping spatial
    neighbours in one fold (per-plot left 78.4% of plots' nearest neighbour in a
    different fold, vs 12.2% by tile). Only the multiclass classifier passes it.

    meta_out: optional dict, filled in place with per-pixel 'units' ('cssvd:<row index>',
    the same index the 'plot_<idx>' group uses) and 'sources' ('cssvd'), both aligned
    with the returned rows (I1, I7). The return value is unchanged."""
    reader = ce.as_reader(reader, "srcs")
    _log(
        f"Extracting CSSVD cocoa {'held-out' if holdout else 'positive'} {reader.name} pixels "
        "across all years …"
    )
    is_holdout, is_dropped, holdout_diag = cc.spatial_holdout_mask(
        cssvd.geometry.y.values,
        cssvd.geometry.x.values,
        holdout_frac=holdout_frac,
        h3_resolution=CSSVD_HOLDOUT_H3_RESOLUTION,
        buffer_dist=None if ring_buffer is not None else CSSVD_HOLDOUT_BUFFER_M,
        holdout_tile_ids=holdout_tile_ids,
        ring_buffer=ring_buffer,
    )
    cc.log_spatial_holdout(holdout_diag, "plots")
    chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    unit_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    skipped = 0
    t0 = time.time()
    plot_units = cc.make_unit_ids("cssvd", cssvd.index.to_numpy())
    side = ~np.asarray(is_dropped) & (np.asarray(is_holdout) == holdout)
    bufs = [row.geometry.buffer(row.r_deg) for _, row in cssvd.iterrows()]
    pts = list(zip(cssvd.geometry.x.tolist(), cssvd.geometry.y.tolist(), strict=True))
    reader.prefetch([b for b, s in zip(bufs, side, strict=True) if s])
    with reader.scope("cssvd", "holdout" if holdout else "train"):
        for i, idx in enumerate(cssvd.index):
            if not side[i]:
                continue
            hit = reader.polygon(bufs[i], at=pts[i])
            if hit is None:
                skipped += 1
            else:
                px, px_xs, px_ys = hit
                group = (
                    f"cssvd_tile_{holdout_diag['tile_id'][i]}"
                    if group_by == "tile"
                    else f"plot_{idx}"
                )
                chunks.append(px)
                group_chunks.append(np.full(len(px), group, dtype=object))
                unit_chunks.append(np.full(len(px), plot_units[i], dtype=object))
                x_chunks.append(px_xs)
                y_chunks.append(px_ys)

            if (i + 1) % 50 == 0:
                n = sum(len(c) for c in chunks)
                _log(f"  {i + 1}/{len(cssvd)} plots, {n:,} px ({time.time() - t0:.0f}s)")

    if not chunks:
        empty = np.array([], dtype=np.float64)
        if meta_out is not None:
            meta_out["units"] = np.array([], dtype=object)
            meta_out["sources"] = np.array([], dtype=object)
        return (
            np.zeros((0, len(reader.years), reader.n_dims), dtype=np.float32),
            np.array([], dtype=object),
            empty,
            empty,
        )
    X = np.concatenate(chunks, axis=0)
    groups = np.concatenate(group_chunks)
    xs = np.concatenate(x_chunks)
    ys = np.concatenate(y_chunks)
    if meta_out is not None:
        meta_out["units"] = np.concatenate(unit_chunks)
        meta_out["sources"] = cc.source_tags("cssvd", len(X))
    _log(
        f"  Positives: {X.shape[0]:,} px, {skipped} plots skipped (shape mismatch or no full coverage)"
    )
    return X, groups, xs, ys


def extract_forest_background_multiyear(
    n_target: int,
    excl,
    reader: ce.EmbeddingReader | dict[int, str],
    forest_source: str = "gem",
    group_by: str = "block",
    country_geom=None,
    meta_out: dict | None = None,
    seed: int | None = None,
    split: str = "train",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """reader: an EmbeddingReader (reader.points at the sampled coordinates), or the old
    year -> AEF path dict (only its years are used). split: tag of the reader's coverage
    counters ('holdout' for the sweep's held-out map-derived block).

    group_by: 'block' (default) keeps the 2 km grid -- plot_level_metrics()
    reuses this array as its evaluation unit ('negative blocks'), so changing it
    here would redefine that metric. 'tile' groups by H3 cell like the reference
    extractors. The multiclass classifier and the RQ1 sweep's --h3-cv-groups pass it.

    country_geom: optional (Multi)Polygon, see cc.load_country_geom -- restricts
    sampling to inside it (region-specific models, or the held-out cell polygons for
    the sweep's held-out map-derived block). Honoured by all three forest sources.

    seed: sampler seed; None (default) keeps RANDOM_STATE.

    meta_out: optional dict, filled in place with per-pixel 'units' (one synthetic unit
    per 2 km sampling block, 'forest:blk_<i>_<j>', whatever group_by is), 'sources'
    ('forest') and 'forty_class' (int8: the ForTy argmax class, 0 primary / 1 naturally
    regenerating, for forest_source 'forty2020'; -1 for the other sources), aligned with
    the returned rows. The samplers return their points in random order, so the
    [:n_target] trim below keeps a random subset."""
    _log(f"Sampling forest negatives (source={forest_source}, multi-year) …")
    kw: dict = {} if seed is None else {"seed": seed}
    if country_geom is not None:
        kw["country_geom"] = country_geom
    sampler_meta: dict = {}
    if forest_source == "gem":
        xs, ys, weights = sample_forest_background_coords(n_target, excl, **kw)
    elif forest_source == "gfc":
        xs, ys, weights = sample_forest_background_coords_gfc(n_target, excl, **kw)
    elif forest_source == "forty2020":
        if "country_geom" not in kw:
            kw["country_geom"] = None  # the call always passed it
        xs, ys, weights = sample_forest_background_coords_forty2020(
            n_target, excl, meta_out=sampler_meta, **kw
        )
    else:
        raise ValueError(f"Unknown forest_source: {forest_source!r} - choose from {FOREST_SOURCES}")
    classes = sampler_meta.get("classes")
    if classes is None:
        classes = np.full(len(xs), -1, dtype=np.int64)
    reader = ce.as_reader(reader, "paths")
    n_drawn = len(xs)
    with reader.scope("forest", split):
        annual_stack = reader.points(xs, ys)
    full_coverage = ~np.all(annual_stack == 0, axis=2).any(axis=1)
    keep = np.flatnonzero(full_coverage)[:n_target]
    annual_stack = annual_stack[keep]  # one copy, not a filtered copy and then a slice
    xs_k, ys_k, weights_k = xs[keep], ys[keep], weights[keep]
    forty_class = np.asarray(classes)[keep].astype(np.int8)
    if 0 < len(weights_k) < n_drawn:
        # rescale for coverage-filter + `[:n_target]` losses, keeps sum(weights_k) accurate
        weights_k = weights_k * (n_drawn / len(weights_k))
    groups = (
        # Same resolution as GHANA_HOLDOUT_H3_RESOLUTION -- one shared grid
        # for cc.unify_h3_groups to collapse all classes' CV groups onto.
        cc.h3_groups(xs_k, ys_k, prefix="forest_tile", h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION)
        if group_by == "tile"
        else cc.neg_block_groups(xs_k, ys_k, prefix="blk")
    )
    if meta_out is not None:
        meta_out["units"] = cc.block_unit_ids("forest", cc.neg_block_groups(xs_k, ys_k))
        meta_out["sources"] = cc.source_tags("forest", len(annual_stack))
        meta_out["forty_class"] = forty_class
    by_class = (
        ", ".join(
            f"{cc.FORTY2020_CLASSES[c]} {int((forty_class == c).sum()):,}"
            for c in FORTY2020_FOREST_CLASSES
        )
        if forest_source == "forty2020"
        else ""
    )
    _log(
        f"  Forest background: {annual_stack.shape[0]:,} px full coverage, "
        f"{len(np.unique(groups)):,} groups" + (f" ({by_class})" if by_class else "")
    )
    return annual_stack, groups, xs_k, ys_k, weights_k


def extract_worldcover_background_multiyear(
    n_target: int,
    excl,
    reader: ce.EmbeddingReader | dict[int, str],
    country_geom=None,
    meta_out: dict | None = None,
    group_by: str = "block",
    seed: int | None = None,
    split: str = "train",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """reader / split: as in extract_forest_background_multiyear.

    country_geom: optional (Multi)Polygon, see cc.load_country_geom --
    restricts sampling to inside it (region-specific models, or the held-out cell
    polygons for the sweep's held-out map-derived block).

    group_by: 'block' (default) keeps the 2 km 'cblk_<i>_<j>' CV groups; 'tile' groups by
    H3 cell ('worldcover_tile_<cell>'), the grid cc.unify_h3_groups collapses onto (the
    sweep's --h3-cv-groups). The unit id stays the 2 km block either way.

    seed: sampler seed; None (default) keeps RANDOM_STATE.

    meta_out: optional dict, filled in place with per-pixel 'units' (one synthetic unit
    per 2 km block, 'worldcover:cblk_<i>_<j>') and 'sources' ('worldcover')."""
    _log(
        "Sampling WorldCover negatives ("
        + "+".join(cc.WORLDCOVER_NEG_CLASSES.values())
        + ", multi-year) …"
    )
    kw: dict = {"country_geom": country_geom}
    if seed is not None:
        kw["seed"] = seed
    reader = ce.as_reader(reader, "paths")
    xs, ys, weights = cc.sample_worldcover_background_coords(n_target, excl, **kw)
    if len(xs) == 0:
        empty = np.array([], dtype=np.float64)
        if meta_out is not None:
            meta_out["units"] = np.array([], dtype=object)
            meta_out["sources"] = np.array([], dtype=object)
        return (
            np.zeros((0, len(reader.years), reader.n_dims), dtype=np.float32),
            np.array([], dtype=object),
            empty,
            empty,
            empty,
        )
    n_drawn = len(xs)
    with reader.scope("worldcover", split):
        annual_stack = reader.points(xs, ys)
    full_coverage = ~np.all(annual_stack == 0, axis=2).any(axis=1)
    # The sampler shuffles across classes, so this trim keeps a random subset.
    keep = np.flatnonzero(full_coverage)[:n_target]
    annual_stack = annual_stack[keep]
    xs_k, ys_k, weights_k = xs[keep], ys[keep], weights[keep]
    if 0 < len(weights_k) < n_drawn:
        weights_k = weights_k * (n_drawn / len(weights_k))
    blocks = cc.neg_block_groups(xs_k, ys_k, prefix="cblk")
    groups = (
        cc.h3_groups(
            xs_k, ys_k, prefix="worldcover_tile", h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION
        )
        if group_by == "tile"
        else blocks
    )
    if meta_out is not None:
        meta_out["units"] = cc.block_unit_ids("worldcover", blocks)
        meta_out["sources"] = cc.source_tags("worldcover", len(annual_stack))
    _log(
        f"  WorldCover background: {annual_stack.shape[0]:,} px full coverage, {len(np.unique(groups)):,} blocks"
    )
    return annual_stack, groups, xs_k, ys_k, weights_k


def extract_ghana_cocoa_multiyear(
    reader: ce.EmbeddingReader | dict[int, dict[str, rasterio.DatasetReader]],
    holdout: bool = False,
    holdout_frac: float = 0.10,
    holdout_tile_ids: set | None = None,
    ring_buffer: int | None = None,
    shade_filter: str | None = None,
    meta_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Real digitized farm-boundary polygons from the Ghana reference dataset
    (see GHANA_COCOA_GPKG comment above). Farms can fall in any AEF_TILES
    tile, so each farm is read with
    reader.polygon(geom, at=its planar centroid), which routes it to the containing
    AEF tile (TESSERA ignores the routing point). reader: an EmbeddingReader, or the
    old year -> {tile: open dataset} dict (wrapped in an AefReader).

    holdout=False (default, training): all farms except the ~holdout_frac
    held-out split (see cc.spatial_holdout_mask). holdout=True: only the
    held-out farms. Farms within GHANA_HOLDOUT_BUFFER_M of a held-out farm
    are dropped entirely (neither side). Returned groups are the spatial
    tile id, not per-farm, so CV keeps a neighborhood in one fold.

    shade_filter: None (default) keeps every farm. 'shaded'/'full_sun'
    keeps only farms matching the surveyed Shd_Trees field. Filtering
    happens before the holdout split, so holdout_tile_ids (a shared, class-
    agnostic H3 assignment) is unaffected -- only which farms are counted.

    meta_out: optional dict, filled in place with per-pixel 'units'
    ('ghana_farm:<OBJECT_ID>', or the layer row when OBJECT_ID is absent), 'sources'
    ('ghana_farm') and 'attrs', one record per farm that contributed pixels with
    cc.GHANA_FARM_ATTRS plus 'area_ha' (local-UTM area, cc.area_ha_local_utm) (I1, I6,
    I7). The return value is unchanged."""
    _log(
        f"Extracting Ghana reference-dataset cocoa {'held-out' if holdout else 'positives'} (multi-year) …"
    )
    cc.guard_mirror_read("the Ghana cocoa farms")
    farms = gpd.read_file(GHANA_COCOA_GPKG, layer="cocoa_farms")
    # Unit ids before any row filter, so a fallback row id means the same farm every call.
    farm_ids = farms["OBJECT_ID"].to_numpy() if "OBJECT_ID" in farms.columns else farms.index
    farms["_unit"] = cc.make_unit_ids("ghana_farm", farm_ids)
    if shade_filter is not None:
        want_shaded = shade_filter == "shaded"
        farms = farms[(farms["Shd_Trees"] == "Yes") == want_shaded].reset_index(drop=True)
    cent_utm = farms.geometry.to_crs(cc.UTM_CRS).centroid
    cent_wgs = gpd.GeoSeries(cent_utm, crs=cc.UTM_CRS).to_crs("EPSG:4326")
    is_holdout, is_dropped, holdout_diag = cc.spatial_holdout_mask(
        cent_wgs.y.values,
        cent_wgs.x.values,
        holdout_frac=holdout_frac,
        h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION,
        buffer_dist=None if ring_buffer is not None else GHANA_HOLDOUT_BUFFER_M,
        holdout_tile_ids=holdout_tile_ids,
        ring_buffer=ring_buffer,
    )
    cc.log_spatial_holdout(holdout_diag, "farms")
    reader = ce.as_reader(reader, "tile_srcs")
    chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    unit_chunks: list[np.ndarray] = []
    used_rows: list[int] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    skipped = 0
    side = ~np.asarray(is_dropped) & (np.asarray(is_holdout) == holdout)
    reader.prefetch(farms.geometry[side])
    with reader.scope("ghana_farm", "holdout" if holdout else "train"):
        for idx, row in farms.iterrows():
            if not side[idx]:
                continue
            c = row.geometry.centroid
            hit = reader.polygon(row.geometry, at=(c.x, c.y))
            if hit is None:
                skipped += 1
                continue
            px, px_xs, px_ys = hit
            chunks.append(px)
            group_chunks.append(
                np.full(len(px), f"ghana_tile_{holdout_diag['tile_id'][idx]}", dtype=object)
            )
            unit_chunks.append(np.full(len(px), row["_unit"], dtype=object))
            used_rows.append(idx)
            x_chunks.append(px_xs)
            y_chunks.append(px_ys)

    if not chunks:
        empty = np.array([], dtype=np.float64)
        if meta_out is not None:
            meta_out["units"] = np.array([], dtype=object)
            meta_out["sources"] = np.array([], dtype=object)
            meta_out["attrs"] = []
        return (
            np.zeros((0, len(reader.years), reader.n_dims), dtype=np.float32),
            np.array([], dtype=object),
            empty,
            empty,
        )

    X = np.concatenate(chunks, axis=0)
    groups = np.concatenate(group_chunks)
    xs = np.concatenate(x_chunks)
    ys = np.concatenate(y_chunks)
    if meta_out is not None:
        used = farms.iloc[used_rows]
        meta_out["units"] = np.concatenate(unit_chunks)
        meta_out["sources"] = cc.source_tags("ghana_farm", len(X))
        used = used.assign(area_ha=cc.area_ha_local_utm(used))
        meta_out["attrs"] = cc.unit_attr_records(
            used, used["_unit"].to_numpy(), (*cc.GHANA_FARM_ATTRS, "area_ha")
        )
    n_considered = int(((is_holdout == holdout) & ~is_dropped).sum())
    label = "held-out" if holdout else "positives"
    _log(f"  Ghana {label}: {X.shape[0]:,} px from {n_considered - skipped}/{n_considered} farms")
    return X, groups, xs, ys


def extract_ghana_background_multiyear(
    reader: ce.EmbeddingReader | dict[int, dict[str, rasterio.DatasetReader]],
    holdout: bool = False,
    classes: list[str] | None = None,
    group_prefix: str = "ghana_neg",
    log_label: str = "Ghana",
    training_label: str = "negatives",
    holdout_frac: float = 0.10,
    holdout_tile_ids: set | None = None,
    ring_buffer: int | None = None,
    meta_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Oil Palm / Rubber / Open-Degraded-Forest / Galamsey points from the same
    Ghana reference dataset. Points carry no plot-area data, so each
    is buffered GHANA_POINT_BUFFER_M in UTM_CRS before extraction. Points can
    fall in any AEF_TILES tile (see extract_ghana_cocoa_multiyear; the buffer's
    centroid routes it). reader: as in extract_ghana_cocoa_multiyear.

    holdout=False (default, training): all points except the ~holdout_frac
    held-out split (see cc.spatial_holdout_mask). holdout=True: only the
    held-out points. Points within GHANA_HOLDOUT_BUFFER_M of a held-out
    point are dropped entirely (neither side). Returned groups are
    group_prefix + the spatial tile id, not per-point, so CV keeps a
    neighborhood in one fold.

    classes/group_prefix/log_label/training_label default to the binary
    pipeline's negatives; pass a different class list (e.g. ["Oil Palm"],
    see aef_multiclass_classifier.extract_ghana_treecrop_multiyear) plus a
    distinct group_prefix to reuse this for other Ghana point subsets
    instead of duplicating the extraction body.

    meta_out: optional dict, filled in place with per-pixel 'units'
    ('ghana_point:<OBJECT_ID>', or the row in the unfiltered layer when OBJECT_ID is
    absent), 'sources' ('ghana_point') and 'attrs', one record per point that
    contributed pixels with its CLASS and 'area_ha' null (I1, I7)."""
    if classes is None:
        classes = GHANA_NEG_CLASSES

    _log(
        f"Extracting {log_label} reference-dataset land-use "
        f"{'held-out' if holdout else training_label} (multi-year) …"
    )
    cc.guard_mirror_read("the Ghana other land uses")
    pts = gpd.read_file(GHANA_COCOA_GPKG, layer="other_land_uses")
    # Holdout mask on the FULL unfiltered layer so the same physical point
    # always gets the same holdout assignment regardless of which class
    # subset is requested (binary uses 4 classes, multiclass uses 2).
    # Points are already WGS84, no reprojection needed for H3 indexing.
    is_holdout_full, is_dropped_full, holdout_diag = cc.spatial_holdout_mask(
        pts.geometry.y.values,
        pts.geometry.x.values,
        holdout_frac=holdout_frac,
        h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION,
        buffer_dist=None if ring_buffer is not None else GHANA_HOLDOUT_BUFFER_M,
        holdout_tile_ids=holdout_tile_ids,
        ring_buffer=ring_buffer,
    )
    cc.log_spatial_holdout(holdout_diag, "points")
    pts["_holdout"] = is_holdout_full
    pts["_dropped"] = is_dropped_full
    pts["_spatial_tile"] = holdout_diag["tile_id"]
    # Ids on the full layer too, so a point keeps its id whichever class subset is asked for.
    pt_ids = pts["OBJECT_ID"].to_numpy() if "OBJECT_ID" in pts.columns else pts.index
    pts["_unit"] = cc.make_unit_ids("ghana_point", pt_ids)
    pts = pts[pts["CLASS"].isin(classes)].reset_index(drop=True)
    is_holdout = pts["_holdout"].values
    is_dropped = pts["_dropped"].values
    spatial_tile = pts["_spatial_tile"].values
    buf_utm = pts.to_crs(cc.UTM_CRS).buffer(GHANA_POINT_BUFFER_M)
    buf_wgs = gpd.GeoSeries(buf_utm, crs=cc.UTM_CRS).to_crs("EPSG:4326")

    reader = ce.as_reader(reader, "tile_srcs")
    chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    cls_chunks: list[np.ndarray] = []
    unit_chunks: list[np.ndarray] = []
    used_rows: list[int] = []
    skipped = 0
    side = ~np.asarray(is_dropped) & (np.asarray(is_holdout) == holdout)
    reader.prefetch([g for g, s in zip(buf_wgs, side, strict=True) if s])
    with reader.scope("ghana_point", "holdout" if holdout else "train"):
        for idx, geom in enumerate(buf_wgs):
            if not side[idx]:
                continue
            c = geom.centroid
            hit = reader.polygon(geom, at=(c.x, c.y))
            if hit is None:
                skipped += 1
                continue
            px, px_xs, px_ys = hit
            n_px = len(px)
            chunks.append(px)
            group_chunks.append(
                np.full(n_px, f"{group_prefix}_tile_{spatial_tile[idx]}", dtype=object)
            )
            x_chunks.append(px_xs)
            y_chunks.append(px_ys)
            cls_chunks.append(np.full(n_px, pts["CLASS"].iloc[idx], dtype=object))
            unit_chunks.append(np.full(n_px, pts["_unit"].iloc[idx], dtype=object))
            used_rows.append(idx)

    if not chunks:
        empty = np.array([], dtype=np.float64)
        if meta_out is not None:
            meta_out["units"] = np.array([], dtype=object)
            meta_out["sources"] = np.array([], dtype=object)
            meta_out["attrs"] = []
        return (
            np.zeros((0, len(reader.years), reader.n_dims), dtype=np.float32),
            np.array([], dtype=object),
            empty,
            empty,
        )

    X = np.concatenate(chunks, axis=0)
    groups = np.concatenate(group_chunks)
    xs = np.concatenate(x_chunks)
    ys = np.concatenate(y_chunks)
    cls_all = np.concatenate(cls_chunks)
    if meta_out is not None:
        used = pts.iloc[used_rows]
        meta_out["units"] = np.concatenate(unit_chunks)
        meta_out["sources"] = cc.source_tags("ghana_point", len(X))
        used = used.assign(area_ha=np.nan)  # points have no area; stored as null
        meta_out["attrs"] = cc.unit_attr_records(
            used, used["_unit"].to_numpy(), ("CLASS", "area_ha")
        )
    n_considered = int(((is_holdout == holdout) & ~is_dropped).sum())
    label = "held-out" if holdout else training_label
    _log(
        f"  {log_label} {label}: {X.shape[0]:,} px from {n_considered - skipped}/{n_considered} points"
    )
    for cls_name in classes:
        _log(f"    {cls_name}: {int((cls_all == cls_name).sum()):,}")
    return X, groups, xs, ys


# Default of extract_coldci_multiyear's cap arguments: the module constants, read at
# call time (tests monkeypatch them). None there means no cap.
_CAP_DEFAULT = object()


def extract_coldci_multiyear(
    coldci_all: gpd.GeoDataFrame,
    reader: ce.EmbeddingReader | dict[int, dict[str, rasterio.DatasetReader]],
    class_filter: str,
    holdout: bool = False,
    holdout_frac: float = 0.10,
    holdout_tile_ids: set | None = None,
    ring_buffer: int | None = None,
    min_background_ha: float | None = None,
    meta_out: dict | None = None,
    seed: int | None = None,
    max_polygons: int | None | object = _CAP_DEFAULT,
    max_px_per_polygon: int | None | object = _CAP_DEFAULT,
    sink: cc.RowSink | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Real digitized polygons from COLD-CI (coldci_all, the unfiltered
    cc.COLDCI_FULL_GPKG read -- passed in rather than read here, since it's
    large and this runs 4x per main()) -- class_filter='cocoa' for
    positives, 'background' for negatives, both the FULL set (no
    sampling_region restriction -- treated the same as every other source
    here, not given a harder/easier subset). Read with reader.polygon(geom,
    at=its UTM centroid), which routes AEF reads to the containing tile, same as
    Ghana (reader: as in extract_ghana_cocoa_multiyear). Weight=1.0, like Ghana's
    real reference points.

    holdout=False (default, training): all polygons except the ~holdout_frac
    held-out split (see cc.spatial_holdout_mask). holdout=True: only the
    held-out polygons. Groups are class_filter + the spatial tile id, not
    per-polygon, so CV keeps a neighborhood in one fold -- class_filter is
    in the key so a cocoa cell and a background cell sharing physical space
    stay separate eval units (plot_level_metrics() needs class-pure groups).

    Buffer distance uses a UTM zone estimated from this class's own polygon
    centroids, not a fixed CRS -- COLD-CI spans multiple UTM zones (29N-31N).

    min_background_ha: None (default) keeps every polygon. A number applies the
    small-patch rule (experiments.yaml I10): with class_filter='background', polygons
    whose area in their own UTM zone is below it are not extracted, on either side of
    the split. Applied after the holdout mask, so the split of every other polygon
    (and the buffer drops) is exactly what it is without the rule; only the polygon cap
    below then draws from fewer eligible polygons. Ignored for 'cocoa'.

    meta_out: optional dict, filled in place with per-pixel 'units' ('coldci:<fid>',
    the GPKG feature id from cc.load_coldci, or the row in coldci_all when that column
    is absent), 'sources' ('coldci') and 'n_small_dropped' (polygons on this side of the
    split removed by min_background_ha), and 'attrs', one record per polygon that
    contributed pixels: {'unit_id', 'cls' (class_filter), 'area_ha' (local-UTM area,
    cc.area_ha_local_utm, the helper of the small-patch rule)}.

    seed: seed of the polygon cap and the per-polygon pixel cap; None (default) keeps
    RANDOM_STATE.

    max_polygons / max_px_per_polygon: the polygon cap (random subsample of the
    eligible polygons on this side) and the per-polygon pixel cap (random pixels);
    default COLDCI_MAX_POLYGONS / COLDCI_MAX_PX_PER_POLYGON, None = no cap. The RQ1
    sweep passes its flags (default: every polygon, 3,000 px).

    sink: optional cc.RowSink; each polygon's pixels are appended to it instead of being
    collected in RAM, and the returned X is its memmap (the sweep's spill to disk)."""
    seed = RANDOM_STATE if seed is None else seed
    if max_polygons is _CAP_DEFAULT:
        max_polygons = COLDCI_MAX_POLYGONS
    if max_px_per_polygon is _CAP_DEFAULT:
        max_px_per_polygon = COLDCI_MAX_PX_PER_POLYGON
    label_noun = "positives" if class_filter == "cocoa" else "negatives"
    _log(
        f"Extracting COLD-CI {class_filter} {'held-out' if holdout else label_noun} (multi-year) …"
    )
    cls_mask = (coldci_all["class"] == class_filter).to_numpy()
    gdf = coldci_all[cls_mask].reset_index(drop=True)
    gdf["geometry"] = gdf.geometry.force_2d()
    fids = gdf["coldci_fid"].to_numpy() if "coldci_fid" in gdf.columns else np.flatnonzero(cls_mask)
    poly_units = cc.make_unit_ids("coldci", fids)

    utm_crs = gdf.estimate_utm_crs()
    cent = cc.utm_centroid(gdf)
    is_holdout, is_dropped, holdout_diag = cc.spatial_holdout_mask(
        cent.y.values,
        cent.x.values,
        holdout_frac=holdout_frac,
        h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION,
        buffer_dist=None if ring_buffer is not None else GHANA_HOLDOUT_BUFFER_M,
        holdout_tile_ids=holdout_tile_ids,
        ring_buffer=ring_buffer,
        utm_crs=str(utm_crs),
    )
    cc.log_spatial_holdout(holdout_diag, "polygons")

    # Cap eligible polygons by random subsample (see COLDCI_MAX_POLYGONS) --
    # done here, before extraction, so excluded polygons skip the rio_mask
    # work entirely rather than being extracted and discarded.
    side = ~is_dropped & (is_holdout == holdout)
    n_small_dropped = 0
    if min_background_ha is not None and class_filter == "background":
        small = cc.small_polygon_mask(gdf, min_background_ha)
        n_small_dropped = int((small & side).sum())
        _log(
            f"  Small-patch rule: {int(small.sum()):,}/{len(gdf):,} background polygons "
            f"< {min_background_ha} ha; {n_small_dropped:,} of them dropped on this side "
            f"of the split ({int(side.sum()) - n_small_dropped:,} remain eligible)"
        )
        side &= ~small
    eligible = np.flatnonzero(side)
    if max_polygons is not None and len(eligible) > max_polygons:
        rng = np.random.default_rng(seed)
        keep_idx = rng.choice(eligible, max_polygons, replace=False)
        keep = np.zeros(len(gdf), dtype=bool)
        keep[keep_idx] = True
        _log(f"  Capped to {max_polygons:,}/{len(eligible):,} eligible polygons (max_polygons)")
    else:
        keep = np.zeros(len(gdf), dtype=bool)
        keep[eligible] = True

    reader = ce.as_reader(reader, "tile_srcs")
    chunks: list[np.ndarray] = []
    group_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    skipped = 0
    cent_x, cent_y = cent.x.values, cent.y.values
    px_rng = np.random.default_rng(seed)
    unit_chunks: list[np.ndarray] = []
    used_rows: list[int] = []
    todo = ~np.asarray(is_dropped) & (np.asarray(is_holdout) == holdout) & keep
    reader.prefetch(gdf.geometry[todo], ats=np.column_stack([cent_x, cent_y])[todo])
    with reader.scope(f"coldci_{class_filter}", "holdout" if holdout else "train"):
        for idx, geom in enumerate(gdf.geometry):
            if not todo[idx]:
                continue
            hit = reader.polygon(geom, at=(cent_x[idx], cent_y[idx]))
            if hit is None:
                skipped += 1
                continue
            px, px_xs, px_ys = hit
            n_full = len(px)
            if max_px_per_polygon is not None and n_full > max_px_per_polygon:
                # One outlier polygon can otherwise dominate its group regardless
                # of the polygon cap -- see COLDCI_MAX_PX_PER_POLYGON's comment. Drawing
                # positions in the full-coverage rows is the same draw as drawing their
                # crop indices.
                drop_idx = px_rng.choice(n_full, n_full - max_px_per_polygon, replace=False)
                kept = np.ones(n_full, dtype=bool)
                kept[drop_idx] = False
                px, px_xs, px_ys = px[kept], px_xs[kept], px_ys[kept]
            n_px = len(px)
            if sink is not None:
                sink.append(px)
                px = px[:0]  # only the row count is kept in RAM
            chunks.append(px)
            group_chunks.append(
                np.full(
                    n_px,
                    f"coldci_{class_filter}_tile_{holdout_diag['tile_id'][idx]}",
                    dtype=object,
                )
            )
            unit_chunks.append(np.full(n_px, poly_units[idx], dtype=object))
            used_rows.append(idx)
            x_chunks.append(px_xs)
            y_chunks.append(px_ys)

    if meta_out is not None:
        meta_out["n_small_dropped"] = n_small_dropped
        # Areas of the contributing polygons only (at most max_polygons per call).
        used = gdf.iloc[used_rows]
        areas = cc.area_ha_local_utm(used)
        meta_out["attrs"] = [
            {"unit_id": u, "cls": class_filter, "area_ha": float(a)}
            for u, a in zip(poly_units[used_rows].tolist(), areas.tolist(), strict=True)
        ]
    if not chunks:
        empty = np.array([], dtype=np.float64)
        if sink is not None:
            sink.finish()
        if meta_out is not None:
            meta_out["units"] = np.array([], dtype=object)
            meta_out["sources"] = np.array([], dtype=object)
        return (
            np.zeros((0, len(reader.years), reader.n_dims), dtype=np.float32),
            np.array([], dtype=object),
            empty,
            empty,
        )

    X = sink.finish() if sink is not None else np.concatenate(chunks, axis=0)
    groups = np.concatenate(group_chunks)
    xs = np.concatenate(x_chunks)
    ys = np.concatenate(y_chunks)
    if meta_out is not None:
        meta_out["units"] = np.concatenate(unit_chunks)
        meta_out["sources"] = cc.source_tags("coldci", len(X))
    n_considered = int(keep.sum())
    label = "held-out" if holdout else label_noun
    _log(
        f"  COLD-CI {class_filter} {label}: {X.shape[0]:,} px from "
        f"{n_considered - skipped}/{n_considered} polygons"
    )
    return X, groups, xs, ys


def extract_drone_multiyear(
    reader: ce.EmbeddingReader | dict[int, rasterio.DatasetReader],
    use_tcd: bool = False,
    use_chm: bool = False,
) -> list[tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None]]:
    """reader.polygon per drone field (at=None: for AEF the per-year default file; all
    nine fields lie inside 30NVN); reader may also be the old year -> open dataset dict."""
    reader = ce.as_reader(reader, "srcs")
    _log(f"Extracting multi-year drone field {reader.name} embeddings (once) …")
    drone = gpd.read_file(DRONE_PATH)
    out: list[tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []
    reader.prefetch(drone.geometry)
    with reader.scope("drone", "eval"):
        for _, row in drone.iterrows():
            hit = reader.polygon(row.geometry)
            if hit is None:
                _log(f"  WARNING: no full-coverage {reader.name} pixels for {row['Name']}")
                out.append((str(row["Name"]), None, None, None))
                continue
            px, px_xs, px_ys = hit
            tcd = chm = None
            if use_tcd:
                tcd = tcd_lookup(px_xs, px_ys)
            if use_chm:
                chm = chm_lookup(px_xs, px_ys)
            out.append((str(row["Name"]), px, tcd, chm))
    return out


def eval_drone_fields_multiyear(
    pipe: Pipeline,
    drone_stacks: list[tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None]],
    years: list[int],
    mode: str,
    threshold: float,
    use_tcd: bool = False,
    use_chm: bool = False,
) -> list[dict]:
    _log(f"  Evaluating drone fields (mode={mode}, t={threshold:.3f}) …")
    results = []
    for name, annual_stack, tcd, chm in drone_stacks:
        if annual_stack is None:
            results.append({"name": name, "n_pixels": 0, "mean_prob": None, "frac_pos": None})
            continue
        X_feat = aggregate(annual_stack, years, mode)
        if use_tcd:
            X_feat = np.hstack([X_feat, tcd[:, None]])
        if use_chm:
            X_feat = np.hstack([X_feat, chm[:, None]])
        proba = pipe.predict_proba(X_feat)[:, 1]
        mean_p = float(proba.mean())
        frac_pos = float((proba >= threshold).mean())
        _log(f"    {name[:50]:<50}  mean_p={mean_p:.3f}  frac>=t={frac_pos:.2%}  n={len(X_feat)}")
        results.append(
            {"name": name, "n_pixels": len(X_feat), "mean_prob": mean_p, "frac_pos": frac_pos}
        )
    return results


def eval_ghana_holdout_multiyear(
    pipe: Pipeline,
    cocoa_stack: np.ndarray,
    background_stack: np.ndarray,
    years: list[int],
    mode: str,
    threshold: float,
    label: str = "Ghana",
) -> dict | None:
    """Genuine held-out evaluation on the ~10% of a source's farms/points/
    polygons never used in training/CV/model-selection (see
    cc.spatial_holdout_mask) -- one geographically out-of-domain slice of
    this pipeline's training data, so this is a real generalization check,
    not another CV fold. `label` (default "Ghana") is only the log-line/
    return-dict-key prefix -- pass e.g. "COLD-CI" to reuse this for another
    source's holdout without duplicating the eval body."""
    if len(cocoa_stack) == 0 or len(background_stack) == 0:
        _log(f"  WARNING: {label} held-out set has no positives or no negatives -- skipping eval")
        return None
    X_cocoa = aggregate(cocoa_stack, years, mode)
    X_background = aggregate(background_stack, years, mode)
    X = np.concatenate([X_cocoa, X_background], axis=0)
    y = np.concatenate([np.ones(len(X_cocoa)), np.zeros(len(X_background))]).astype(int)
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    auroc = roc_auc_score(y, proba)
    f1 = f1_score(y, pred)
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    _log(
        f"  {label} held-out (mode={mode}, t={threshold:.3f}): AUROC={auroc:.4f} F1={f1:.4f} "
        f"P={precision:.4f} R={recall:.4f}  n_pos={len(X_cocoa):,} n_neg={len(X_background):,}"
    )
    return {
        "auroc": float(auroc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "n_pos": len(X_cocoa),
        "n_neg": len(X_background),
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def save_model(
    pipe: Pipeline,
    run_dir: Path,
    config_key: str,
    *,
    mode: str,
    years: list[int],
    n_pca: int | None,
    use_tcd: bool,
    use_chm: bool,
    n_features: int,
    model: str = "lr",
) -> None:
    """Save the fitted pipeline plus a metadata sidecar (mode/years/use_tcd/
    use_chm/n_features) - aef_predict_tile.py checks this before running
    inference, so a model trained on e.g. mode='mean' can't silently be
    applied to raw single-year AEF pixels (dimensionality alone can't catch
    that: mean is also D=64)."""
    import joblib

    path = run_dir / f"model_{config_key}.joblib"
    joblib.dump(pipe, path)
    meta = {
        "config_key": config_key,
        "mode": mode,
        "model": model,
        "years": years,
        "n_pca": n_pca,
        "use_tcd": use_tcd,
        "use_chm": use_chm,
        "n_features_in": n_features,
    }
    meta_path = run_dir / f"model_{config_key}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    _log(f"  Model saved to {path} (+ {meta_path.name})")


def save_drone_bars(drone_results: list[dict], run_dir: Path, config_key: str) -> None:
    valid = [r for r in drone_results if r["mean_prob"] is not None]
    valid.sort(key=lambda r: r["mean_prob"])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(valid) + 1.5))
    ax.barh([r["name"][:40] for r in valid], [r["mean_prob"] for r in valid], color="steelblue")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean cocoa probability")
    ax.set_title(f"Drone ROI eval - AEF [{config_key}]")
    fig.tight_layout()
    fig.savefig(run_dir / f"drone_fields_{config_key}.png", dpi=150)
    plt.close(fig)


def save_pca_scatter(X: np.ndarray, y: np.ndarray, run_dir: Path) -> None:
    scaler = StandardScaler()
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2 = pca.fit_transform(scaler.fit_transform(X))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X2), min(2000, len(X2)), replace=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, color, name in [
        (0, "forestgreen", "Forest (neg)"),
        (1, "saddlebrown", "Cocoa (pos)"),
    ]:
        sel = idx[y[idx] == label]
        ax.scatter(X2[sel, 0], X2[sel, 1], c=color, s=4, alpha=0.4, label=name)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("AEF 2025 - PCA-2 scatter (subsample 2000 pts)")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(run_dir / "pca_scatter.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoMPASS AEF classifier")
    p.add_argument(
        "--cv",
        choices=["grouped", "random"],
        default="grouped",
        help="fold strategy: 'grouped' (spatial blocking) or 'random' (leaky, back-compat "
        "only). With --matched-sample the fold source switches from freshly computed to "
        "the export's group->fold map (strategy stays grouped).",
    )
    p.add_argument(
        "--matched-sample",
        default=None,
        help="matched-sample .npz exported by tessera_classifier.py --export-matched: loads "
        "the exact same background coordinates + group->fold map Tessera used, instead of "
        "independently sampling forest/WorldCover background. Target-crop pixels are "
        "still extracted independently (same CSSVD plots, different embedding grid).",
    )
    p.add_argument("--threshold-method", choices=["f1", "youden"], default="f1")
    p.add_argument(
        "--threshold-source",
        choices=["oof", "train_median"],
        default="oof",
        help="How t* is picked (see compass_common.run_cv). 'oof' (default): on the "
        "pooled out-of-fold probabilities, CV metrics cross-fitted per fold. "
        "'train_median': the pre-2026-10 rule, to reproduce older runs.",
    )
    p.add_argument(
        "--class-weight",
        choices=["balanced", "stratified", "none"],
        default="balanced",
        help="Default 'balanced' (standard for binary): sklearn "
        "LogisticRegression(class_weight='balanced'), negatives sampled up to "
        "NEG_SAMPLE_CAP_UNRATIOED per source and the 1:1 trim skipped. "
        "'stratified': negatives sampled small (NEG_STRATIFIED_SAMPLE_SIZE) with a "
        "per-row Horvitz-Thompson sample_weight (population/sample size per stratum) "
        "instead of a flat class weight. 'none': trims to exactly 1:1 positive:negative "
        "before training (this script's old default). Usable with --matched-sample if "
        "the shared .npz was itself exported with --class-weight stratified (its "
        "Horvitz-Thompson weights are reused as-is); older matched exports without "
        "weights raise an error instead of silently training unweighted.",
    )
    p.add_argument(
        "--years",
        default=None,
        help="comma list of AEF years to extract/train on (default: 2020-2025, the range "
        "all 44 tiles have). The extractors DROP any point whose tile is missing a requested "
        "year, so 2017-2025 keeps only the original 5 tiles.",
    )
    p.add_argument(
        "--modes",
        default=None,
        help="comma list of aggregation modes to run, from {"
        + ",".join(m for m, _ in MODES)
        + "} (default: all four). Only the AEF years needed for the selected modes are "
        "extracted, so e.g. --modes single_year is a fast, single-year-only run.",
    )
    p.add_argument(
        "--pca",
        default=None,
        help="comma list of PCA dims to use for every selected mode, overriding each "
        "mode's default sweep in MODES (e.g. 'none' to skip the dimensionality sweep "
        "and only fit the full-dimensionality variant -- 'none' means no PCA, "
        "not a null value). Values are ints or 'none'.",
    )
    p.add_argument(
        "--models",
        default=None,
        help="comma list of classifier heads from {"
        + ",".join(cm.MODEL_KEYS)
        + "} or 'all' (default: lr only - the historical behaviour). Non-LR heads run at "
        "full dimensionality only (trees/MLP don't benefit from PCA), so the --pca sweep "
        "applies to lr alone; their metric keys get a _<model> suffix while lr keeps the "
        "historical un-suffixed keys.",
    )
    p.add_argument(
        "--use-tcd",
        action="store_true",
        help="append Copernicus LCFM Tree Cover Density 2020 (TCD_PATH) as an extra feature "
        "alongside the AEF embedding, for every mode config. Experimental "
        "(tcd-feature-experiment branch) - off by default since TCD_PATH isn't populated yet "
        "on a fresh checkout; requires downloading it first (see download_tcd2020.py).",
    )
    p.add_argument(
        "--use-chm",
        action="store_true",
        help="append Meta/WRI CHMv2 canopy height (CHM_PATH) as an extra feature alongside the "
        "AEF embedding, for every mode config. Combinable with --use-tcd. Off by default "
        "since CHM_PATH isn't populated yet on a fresh checkout; requires downloading and "
        "mosaicking it first (see mosaic_chm.py).",
    )
    p.add_argument(
        "--forest-source",
        choices=FOREST_SOURCES,
        default="forty2020",
        help="which product defines the forest half of the negative pool: 'forty2020' "
        "(default) = ForTy2020 forest-typology classes {1,2} (natural forest only); 'gem' = "
        "GEM-Forest forest-class pixels; 'gfc' = JRC GFC2020 V3 forest-class pixels (stricter, "
        "excludes agroforestry, ~14%% vs. GEM-Forest's ~48%% of the tile). Ignored with "
        "--matched-sample (shared background coordinates are used as-is).",
    )
    p.add_argument(
        "--holdout-frac",
        type=float,
        default=0.20,
        help="target fraction held out by cc.spatial_holdout_mask for CSSVD/Ghana cocoa/Ghana "
        "background -- default 0.20 (80/20 split), matching aef_multiclass_classifier.py's "
        "2026-09-09 change for a larger, more reliable held-out sample; pass 0.10 to reproduce "
        "the earlier 90/10 check. Actual achieved fraction may differ slightly (whole H3 cells "
        "are the assignment unit).",
    )
    p.add_argument(
        "--ring-buffer",
        type=int,
        default=None,
        help="use a topological k-ring H3 buffer instead of the default 100m metric buffer for "
        "CSSVD/Ghana (mutually exclusive) -- e.g. 1 for a 1-ring buffer. Known to drop most "
        "training data at resolution 6 (tried and rejected as the default); kept as an "
        "explicit opt-in for side-by-side experiments, not recommended for production runs.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.class_weight == "none":
        args.class_weight = None
    if args.matched_sample:
        if args.cv == "random":
            raise SystemExit(
                "--matched-sample imports group-level folds from the export - "
                "it only combines with --cv grouped"
            )
        _log(
            "  NOTE: --forest-source has no effect with --matched-sample (shared "
            "background coordinates are used as-is)"
        )
    all_modes = [m for m, _ in MODES]
    modes = [m.strip() for m in args.modes.split(",")] if args.modes else all_modes
    unknown = set(modes) - set(all_modes)
    if unknown:
        raise SystemExit(
            f"Unknown aggregation mode(s): {sorted(unknown)} - choose from {all_modes}"
        )
    mode_sweeps = [(m, k_list) for m, k_list in MODES if m in modes]
    if args.pca:
        pca_vals = [None if v.strip().lower() == "none" else int(v) for v in args.pca.split(",")]
        mode_sweeps = [(m, pca_vals) for m, _ in mode_sweeps]
    models = cm.parse_models_arg(args.models)
    cm.validate_model_options(
        models,
        class_weight="balanced" if args.class_weight == "balanced" else None,
        use_sample_weight=args.class_weight == "stratified",
    )
    if args.years:
        years = sorted(int(v) for v in args.years.split(","))
        if set(years) - set(AEF_YEARS):
            raise SystemExit(f"--years outside AEF range: {sorted(set(years) - set(AEF_YEARS))}")
    else:
        years = DEFAULT_YEARS
    if missing := missing_mode_years(modes, years):
        raise SystemExit(f"--modes {modes} need AEF years {missing} not in --years {years}")

    t_start = time.time()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    _log(f"Output directory: {RUN_DIR}")
    _log(f"Config: cv={args.cv}  threshold={args.threshold_method}  modes={modes}  years={years}")

    aef_paths = {yr: cc.aef_path(yr) for yr in years}
    fold_map: dict[str, int] | None = None
    matched_meta: dict | None = None

    srcs = {yr: rasterio.open(p) for yr, p in aef_paths.items()}
    # Multi-tile sources for Ghana positives/negatives, which can fall in any
    # AEF_TILES tile (unlike CSSVD/drone fields, which stay 30NVN-only via `srcs`).
    tile_srcs = {
        yr: {
            t: rasterio.open(p)
            for t in AEF_TILES
            if (p := cc.aef_tile_year_path(t, yr)) is not None
        }
        for yr in years
    }
    try:
        for yr, src in srcs.items():
            _log(f"  AEF {yr}: {src.width}x{src.height}, bands={src.count}")
        ref_transform = srcs[years[0]].transform
        for yr, src in srcs.items():
            assert src.transform == ref_transform, f"AEF {yr} has a different transform"

        # Legacy main(), not on the scheme-v4 path (the RQ1 sweep loads CSSVD itself):
        # the old rows, no CSSVD dedupe
        cssvd = cc.load_cssvd(log_note=" after filter", dedupe=False)
        # Ghana farms + COLD-CI cocoa must be folded into the exclusion buffer
        # BEFORE negative sampling if they're going to be used as positives -
        # otherwise forest/WorldCover negatives could be sampled from inside
        # (or right next to) a polygon that gets added as a positive further
        # down.
        ghana_farms_for_excl = gpd.read_file(GHANA_COCOA_GPKG, layer="cocoa_farms")
        coldci_all = cc.load_coldci()
        coldci_cocoa_seed = coldci_all[coldci_all["class"] == "cocoa"].reset_index(drop=True)
        # No sampling_region restriction on background -- treated the same as
        # every other source, not given a harder/easier subset.
        coldci_bg_seed = coldci_all[coldci_all["class"] == "background"].reset_index(drop=True)
        excl_positives = pd.concat(
            [ghana_farms_for_excl.geometry, coldci_cocoa_seed.geometry], ignore_index=True
        )
        excl = cc.build_exclusion(cssvd, extra_geoms=gpd.GeoSeries(excl_positives, crs="EPSG:4326"))

        # One shared H3 tile->holdout assignment across every input source
        # with real reference points (CSSVD + Ghana cocoa farms + Ghana
        # other_land_uses + COLD-CI cocoa + COLD-CI background), so a given
        # area is held out consistently for all of them instead of each
        # picking independently -- mirrors
        # aef_multiclass_classifier.build_multiclass_dataset.
        ghana_cent_utm = ghana_farms_for_excl.geometry.to_crs(cc.UTM_CRS).centroid
        ghana_cent_wgs = gpd.GeoSeries(ghana_cent_utm, crs=cc.UTM_CRS).to_crs("EPSG:4326")
        ghana_other_seed = gpd.read_file(GHANA_COCOA_GPKG, layer="other_land_uses")

        coldci_cocoa_cent = cc.utm_centroid(coldci_cocoa_seed)
        coldci_bg_cent = cc.utm_centroid(coldci_bg_seed)
        holdout_tile_ids, shared_diag = cc.compute_shared_holdout_tiles(
            {
                "cssvd": (cssvd.geometry.y.values, cssvd.geometry.x.values),
                "ghana_cocoa": (ghana_cent_wgs.y.values, ghana_cent_wgs.x.values),
                "ghana_other_land_uses": (
                    ghana_other_seed.geometry.y.values,
                    ghana_other_seed.geometry.x.values,
                ),
                "coldci_cocoa": (coldci_cocoa_cent.y.values, coldci_cocoa_cent.x.values),
                "coldci_background": (coldci_bg_cent.y.values, coldci_bg_cent.x.values),
            },
            holdout_frac=args.holdout_frac,
            h3_resolution=GHANA_HOLDOUT_H3_RESOLUTION,
        )
        _log(
            f"  Shared holdout tiles: {shared_diag['n_holdout_tiles']}/{shared_diag['n_tiles_combined']} "
            f"({shared_diag['achieved_holdout_frac_combined'] * 100:.1f}% combined) -- "
            + ", ".join(
                f"{k}={v['achieved_holdout_frac'] * 100:.1f}%"
                for k, v in shared_diag["per_dataset"].items()
            )
        )
        # Fold the held-out tiles into the same exclusion mask forest/
        # WorldCover negative sampling already uses, so those bulk raster
        # negatives aren't drawn from inside the held-out area either --
        # keeps the held-out region genuinely unseen by ALL training data,
        # not just the real reference-point sources.
        excl = excl.union(cc.holdout_tiles_geometry(holdout_tile_ids))

        # extract_cssvd_multiyear's holdout split has no corresponding eval
        # here in the binary pipeline -- combine both sides so training
        # keeps using every CSSVD plot, same as before that split existed.
        cssvd_train_X, cssvd_train_groups, cssvd_train_xs, cssvd_train_ys = extract_cssvd_multiyear(
            cssvd,
            srcs,
            holdout=False,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        cssvd_hold_X, cssvd_hold_groups, cssvd_hold_xs, cssvd_hold_ys = extract_cssvd_multiyear(
            cssvd,
            srcs,
            holdout=True,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        cocoa_annual_stack = np.concatenate([cssvd_train_X, cssvd_hold_X], axis=0)
        cocoa_groups = np.concatenate([cssvd_train_groups, cssvd_hold_groups])
        cocoa_xs = np.concatenate([cssvd_train_xs, cssvd_hold_xs])
        cocoa_ys = np.concatenate([cssvd_train_ys, cssvd_hold_ys])

        if args.matched_sample:
            # --- Matched-sample config: identical background coordinates + shared folds with Tessera ---
            npz_path = Path(args.matched_sample)
            _log(f"Matched-sample mode: loading shared background sample from {npz_path}")
            shared = np.load(npz_path, allow_pickle=True)
            background_xs, background_ys = shared["neg_xs"], shared["neg_ys"]
            background_groups = shared["neg_groups"].astype(object)
            fold_map = json.loads(npz_path.with_suffix(".foldmap.json").read_text())

            if args.class_weight == "stratified":
                if "neg_weights" not in shared.files:
                    raise SystemExit(
                        f"--class-weight stratified needs Horvitz-Thompson weights in "
                        f"{npz_path}, but this export predates them (re-run tessera_classifier.py "
                        f"--export-matched --class-weight stratified to regenerate it)."
                    )
                background_weights_full = shared["neg_weights"]
            else:
                background_weights_full = np.ones(len(background_xs))

            _log(
                f"  Extracting AEF (years={years}) at {len(background_xs):,} shared Tessera-negative coordinates …"
            )
            background_annual_stack = lookup_all_years(background_xs, background_ys, aef_paths)
            full_coverage = ~np.all(background_annual_stack == 0, axis=2).any(axis=1)
            n_dropped = int((~full_coverage).sum())
            background_annual_stack, background_groups = (
                background_annual_stack[full_coverage],
                background_groups[full_coverage],
            )
            background_xs, background_ys = (
                background_xs[full_coverage],
                background_ys[full_coverage],
            )
            # Reuse Tessera's Horvitz-Thompson weights as-is: they encode the sampling
            # design (stratum population / draw size) at these coordinates, which holds
            # regardless of which embedding product (AEF here, Tessera there) trains on
            # them. AEF-nodata drops are re-applied to keep alignment with background_xs/ys.
            background_weights = background_weights_full[full_coverage]
            _log(
                f"  Shared negatives: {len(background_annual_stack):,} ({n_dropped:,} dropped to AEF nodata in some year)"
            )
            n_neg_forest, n_neg_cropland = len(background_annual_stack), 0
            matched_meta = {
                "matched_npz": str(npz_path),
                "n_shared_neg": len(background_xs),
                "n_dropped_aef_nodata": n_dropped,
            }
        else:
            # Negatives: 50% forest (source=args.forest_source), 50% WorldCover
            # cropland+built-up+bare/sparse-veg+water.
            if args.class_weight is None:
                # Ghana/COLD-CI cocoa isn't extracted yet, so len(cocoa) is CSSVD
                # only (0 for Ghana-only runs) -- size the pool by the cap and let
                # the 1:1 trim below cut it down to the real positive count.
                n_target = NEG_SAMPLE_CAP_UNRATIOED // 2
                n_target_fallback = NEG_SAMPLE_CAP_UNRATIOED
            elif args.class_weight == "stratified":
                # sample_weight carries the representativeness, not the row count
                n_target = NEG_STRATIFIED_SAMPLE_SIZE // 2
                n_target_fallback = NEG_STRATIFIED_SAMPLE_SIZE
            else:
                # Decoupled from the positive count on purpose - see
                # NEG_SAMPLE_CAP_UNRATIOED above.
                n_target = NEG_SAMPLE_CAP_UNRATIOED // 2
                n_target_fallback = NEG_SAMPLE_CAP_UNRATIOED
            forest_annual_stack, forest_groups, forest_xs, forest_ys, forest_weights = (
                extract_forest_background_multiyear(
                    n_target, excl, aef_paths, forest_source=args.forest_source
                )
            )
            (
                worldcover_annual_stack,
                worldcover_groups,
                worldcover_xs,
                worldcover_ys,
                worldcover_weights,
            ) = extract_worldcover_background_multiyear(n_target, excl, aef_paths)

            if len(worldcover_annual_stack) > 0:
                background_annual_stack = np.concatenate(
                    [forest_annual_stack, worldcover_annual_stack], axis=0
                )
                background_groups = np.concatenate([forest_groups, worldcover_groups])
                background_xs = np.concatenate([forest_xs, worldcover_xs])
                background_ys = np.concatenate([forest_ys, worldcover_ys])
                background_weights = np.concatenate([forest_weights, worldcover_weights])
            else:
                _log("  No WorldCover negatives available - using forest-only negatives")
                forest_annual_stack, forest_groups, forest_xs, forest_ys, forest_weights = (
                    extract_forest_background_multiyear(
                        n_target_fallback, excl, aef_paths, forest_source=args.forest_source
                    )
                )
                background_annual_stack, background_groups = forest_annual_stack, forest_groups
                background_xs, background_ys = forest_xs, forest_ys
                background_weights = forest_weights
                worldcover_annual_stack = np.zeros((0, len(years), 64), dtype=np.float32)
            n_neg_forest = min(len(forest_annual_stack), len(background_annual_stack))
            n_neg_cropland = len(worldcover_annual_stack)
            _log(
                f"  Negatives: {n_neg_forest:,} forest + {n_neg_cropland:,} WorldCover = {len(background_annual_stack):,}"
            )

        gh_cocoa, gh_cocoa_groups, gh_cocoa_xs, gh_cocoa_ys = extract_ghana_cocoa_multiyear(
            tile_srcs,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )

        if len(gh_cocoa) > 0:
            cocoa_annual_stack = np.concatenate([cocoa_annual_stack, gh_cocoa], axis=0)
            cocoa_groups = np.concatenate([cocoa_groups, gh_cocoa_groups])
            cocoa_xs = np.concatenate([cocoa_xs, gh_cocoa_xs])
            cocoa_ys = np.concatenate([cocoa_ys, gh_cocoa_ys])

        coldci_cocoa_stack, coldci_cocoa_groups, coldci_cocoa_xs, coldci_cocoa_ys = (
            extract_coldci_multiyear(
                coldci_all,
                tile_srcs,
                class_filter="cocoa",
                holdout_frac=args.holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=args.ring_buffer,
            )
        )
        if len(coldci_cocoa_stack) > 0:
            cocoa_annual_stack = np.concatenate([cocoa_annual_stack, coldci_cocoa_stack], axis=0)
            cocoa_groups = np.concatenate([cocoa_groups, coldci_cocoa_groups])
            cocoa_xs = np.concatenate([cocoa_xs, coldci_cocoa_xs])
            cocoa_ys = np.concatenate([cocoa_ys, coldci_cocoa_ys])

        if args.matched_sample:
            # In matched-sample mode the background coordinates come from Tessera's export
            # and must stay identical - appending Ghana background would break the match.
            # Ghana cocoa above is fine (both pipelines see it).
            _log("  Matched-sample mode: skipping Ghana background to preserve the match")
        else:
            gh_bg, gh_bg_groups, gh_bg_xs, gh_bg_ys = extract_ghana_background_multiyear(
                tile_srcs,
                holdout_frac=args.holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=args.ring_buffer,
            )
            if len(gh_bg) > 0:
                background_annual_stack = np.concatenate([background_annual_stack, gh_bg], axis=0)
                background_groups = np.concatenate([background_groups, gh_bg_groups])
                background_xs = np.concatenate([background_xs, gh_bg_xs])
                background_ys = np.concatenate([background_ys, gh_bg_ys])
                # finite reference points, not a raster sample -- weight 1, like positives
                background_weights = np.concatenate([background_weights, np.ones(len(gh_bg))])

        coldci_bg_stack, coldci_bg_groups, coldci_bg_xs, coldci_bg_ys = extract_coldci_multiyear(
            coldci_all,
            tile_srcs,
            class_filter="background",
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        if len(coldci_bg_stack) > 0:
            background_annual_stack = np.concatenate(
                [background_annual_stack, coldci_bg_stack], axis=0
            )
            background_groups = np.concatenate([background_groups, coldci_bg_groups])
            background_xs = np.concatenate([background_xs, coldci_bg_xs])
            background_ys = np.concatenate([background_ys, coldci_bg_ys])
            # finite reference polygons, not a raster sample -- weight 1, like Ghana
            background_weights = np.concatenate([background_weights, np.ones(len(coldci_bg_stack))])

        if args.class_weight is None:
            # Balance: trim to equal class sizes - mirrors tessera_classifier.py's
            # equivalent step.
            n_bal = min(len(cocoa_annual_stack), len(background_annual_stack))
            bal_rng = np.random.default_rng(RANDOM_STATE)
            idx_cocoa = bal_rng.choice(len(cocoa_annual_stack), n_bal, replace=False)
            idx_background = bal_rng.choice(len(background_annual_stack), n_bal, replace=False)
            cocoa_annual_stack, cocoa_groups = (
                cocoa_annual_stack[idx_cocoa],
                cocoa_groups[idx_cocoa],
            )
            cocoa_xs, cocoa_ys = cocoa_xs[idx_cocoa], cocoa_ys[idx_cocoa]
            background_annual_stack, background_groups = (
                background_annual_stack[idx_background],
                background_groups[idx_background],
            )
            background_xs, background_ys = (
                background_xs[idx_background],
                background_ys[idx_background],
            )
            _log(f"Balanced dataset: {n_bal:,} positives + {n_bal:,} negatives")
        else:
            # --class-weight: skip the 1:1 trim, keep the full extracted pool
            _log(
                f"--class-weight={args.class_weight}: skipping 1:1 trim, training on "
                f"{len(cocoa_annual_stack):,} positives + {len(background_annual_stack):,} negatives as extracted"
            )

        sample_weight = None
        if args.class_weight == "stratified":
            # positives weight 1, negatives carry the Horvitz-Thompson weights above
            sample_weight = np.concatenate(
                [np.ones(len(cocoa_annual_stack)), background_weights]
            ).astype(np.float64)
            _log(
                f"  sample_weight: pos=1.0 constant, neg mean={background_weights.mean():.2f} "
                f"(min={background_weights.min():.2f}, max={background_weights.max():.2f})"
            )
        # sample_weight carries the correction instead, don't also apply class_weight
        lr_class_weight = None if args.class_weight == "stratified" else args.class_weight

        tcd_cocoa = tcd_background = None
        if args.use_tcd:
            _log("Looking up TCD (Tree Cover Density) at positive + negative pixel locations …")
            tcd_cocoa = tcd_lookup(cocoa_xs, cocoa_ys)
            tcd_background = tcd_lookup(background_xs, background_ys)
            _log(
                f"  TCD: pos mean={tcd_cocoa.mean():.1f}% (n={len(tcd_cocoa):,}), "
                f"neg mean={tcd_background.mean():.1f}% (n={len(tcd_background):,})"
            )

        chm_cocoa = chm_background = None
        if args.use_chm:
            _log("Looking up CHM (Canopy Height) at positive + negative pixel locations …")
            chm_cocoa = chm_lookup(cocoa_xs, cocoa_ys)
            chm_background = chm_lookup(background_xs, background_ys)
            _log(
                f"  CHM: pos mean={chm_cocoa.mean():.1f}m (n={len(chm_cocoa):,}), "
                f"neg mean={chm_background.mean():.1f}m (n={len(chm_background):,})"
            )

        _log(
            f"Dataset: {len(cocoa_annual_stack):,} positives + {len(background_annual_stack):,} negatives "
            f"= {len(cocoa_annual_stack) + len(background_annual_stack):,} total"
        )
        _log(
            f"Groups: {len(np.unique(cocoa_groups)):,} plots + {len(np.unique(background_groups)):,} blocks"
        )

        y = np.concatenate(
            [np.ones(len(cocoa_annual_stack)), np.zeros(len(background_annual_stack))]
        ).astype(int)
        groups = np.concatenate([cocoa_groups, background_groups])
        tcd_all = np.concatenate([tcd_cocoa, tcd_background]) if args.use_tcd else None
        chm_all = np.concatenate([chm_cocoa, chm_background]) if args.use_chm else None

        # --- Fold construction: one split set shared by ALL mode configs ---
        splits = cc.make_cv_splits(y, groups, args.cv, fold_map=fold_map)

        if DRONE_PATH is not None and Path(DRONE_PATH).exists():
            drone_stacks = extract_drone_multiyear(srcs, use_tcd=args.use_tcd, use_chm=args.use_chm)
        else:
            _log(
                "  Drone fields not available (data_paths key drone_rois_gpkg); no drone evaluation"
            )
            drone_stacks = []

        ghana_cocoa_holdout, _, _, _ = extract_ghana_cocoa_multiyear(
            tile_srcs,
            holdout=True,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        ghana_bg_holdout, _, _, _ = extract_ghana_background_multiyear(
            tile_srcs,
            holdout=True,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        coldci_cocoa_holdout, _, _, _ = extract_coldci_multiyear(
            coldci_all,
            tile_srcs,
            class_filter="cocoa",
            holdout=True,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
        coldci_bg_holdout, _, _, _ = extract_coldci_multiyear(
            coldci_all,
            tile_srcs,
            class_filter="background",
            holdout=True,
            holdout_frac=args.holdout_frac,
            holdout_tile_ids=holdout_tile_ids,
            ring_buffer=args.ring_buffer,
        )
    finally:
        for src in srcs.values():
            src.close()
        for tile_map in tile_srcs.values():
            for src in tile_map.values():
                src.close()

    all_results: dict[str, dict] = {}
    calibration = None
    evr = None

    for mode, k_list in mode_sweeps:
        X_cocoa = aggregate(cocoa_annual_stack, years, mode)
        X_background = aggregate(background_annual_stack, years, mode)
        X = np.vstack([X_cocoa, X_background])
        del X_cocoa, X_background
        if args.use_tcd:
            X = np.hstack([X, tcd_all[:, None]])
        if args.use_chm:
            X = np.hstack([X, chm_all[:, None]])
        extra_tag = ("+TCD" if args.use_tcd else "") + ("+CHM" if args.use_chm else "")
        _log(f"\n{'=' * 60}")
        _log(
            f"Mode: {mode}  ({X.shape[1]} dims, PCA list {k_list}{', ' + extra_tag if extra_tag else ''})"
        )
        _log("=" * 60)

        # lr sweeps the mode's PCA list; non-LR heads run full-dim only
        combos = [(k, m) for m in models for k in (k_list if m == "lr" else [None])]
        for n_pca, model in combos:
            config_key = cm.config_key(mode, n_pca, model)
            _log(f"--- {config_key} ---")

            res = cc.run_cv(
                X,
                y,
                n_pca,
                splits,
                args.threshold_method,
                label=config_key,
                class_weight=lr_class_weight,
                sample_weight=sample_weight,
                model=model,
                threshold_source=args.threshold_source,
            )
            plot_lvl = cc.plot_level_metrics(res["oof_proba"], y, groups, res["oof_eval_threshold"])
            plot_lvl["per_fold_auroc"] = cc.plot_level_per_fold(
                res["oof_proba"], res["fold_id"], y, groups
            )
            _log(
                f"    plot-level: AUROC={plot_lvl['roc_auc']:.4f} "
                f"(per-fold {plot_lvl['per_fold_auroc']['mean']:.4f}"
                f"+/-{plot_lvl['per_fold_auroc']['std']:.4f}) F1={plot_lvl['f1']:.4f} "
                f"({plot_lvl['n_pos_groups']} pos / {plot_lvl['n_neg_groups']} neg groups)"
            )

            # --- Back-compat leaky CV (random pixel folds) for the headline config only.
            # Skipped on matched-sample runs, matching the old --cv paired behaviour:
            # a protocol-matching run should not carry a leaky random-CV section. ---
            cv_random = None
            if config_key == HEADLINE_CONFIG and args.cv == "grouped" and not args.matched_sample:
                _log(f"--- {config_key} (random pixel CV - leaky back-compat) ---")
                random_splits = cc.make_cv_splits(y, groups, "random")
                res_rand = cc.run_cv(
                    X,
                    y,
                    n_pca,
                    random_splits,
                    args.threshold_method,
                    label="random",
                    class_weight=lr_class_weight,
                    sample_weight=sample_weight,
                    threshold_source=args.threshold_source,
                )
                cv_random = {"per_fold": res_rand["per_fold"], "pixel": res_rand["pixel"]}

            pipe = cc.build_pipeline(n_pca, class_weight=lr_class_weight, model=model)
            if sample_weight is not None:
                pipe.fit(X, y, clf__sample_weight=sample_weight)
            else:
                pipe.fit(X, y)
            drone_results = eval_drone_fields_multiyear(
                pipe,
                drone_stacks,
                years,
                mode,
                res["selected_threshold"],
                use_tcd=args.use_tcd,
                use_chm=args.use_chm,
            )
            ghana_holdout_results = eval_ghana_holdout_multiyear(
                pipe,
                ghana_cocoa_holdout,
                ghana_bg_holdout,
                years,
                mode,
                res["selected_threshold"],
            )
            coldci_holdout_results = eval_ghana_holdout_multiyear(
                pipe,
                coldci_cocoa_holdout,
                coldci_bg_holdout,
                years,
                mode,
                res["selected_threshold"],
                label="COLD-CI",
            )

            save_model(
                pipe,
                RUN_DIR,
                config_key,
                mode=mode,
                years=mode_years(mode, years),
                n_pca=n_pca,
                use_tcd=args.use_tcd,
                use_chm=args.use_chm,
                n_features=X.shape[1],
                model=model,
            )
            oof_rel = cc.save_oof(RUN_DIR, config_key, res, y, groups)
            cc.roc_figure(
                res["roc_curves"], RUN_DIR / f"roc_{config_key}.png", f"AEF [{config_key}]"
            )
            save_drone_bars(drone_results, RUN_DIR, config_key)

            # --- Paper artifacts tied to the single-year headline config ---
            if config_key == HEADLINE_CONFIG:
                save_pca_scatter(X, y, RUN_DIR)
                calibration = cc.calibration_figure(
                    res["oof_proba"],
                    y,
                    RUN_DIR / "calibration_cv_oof.png",
                    title=f"AEF calibration - {args.cv} CV out-of-fold",
                )
                if args.matched_sample:
                    tess_sub_path = Path(args.matched_sample).with_name("tessera_concat_sub50k.npy")
                    blocks = [("AEF 2025", X)]
                    if tess_sub_path.exists():
                        blocks.append(("Tessera concat 2017-25", np.load(tess_sub_path)))
                    else:
                        _log(f"  WARNING: {tess_sub_path.name} not found - EVR figure is AEF-only")
                    evr = cc.explained_variance_figure(blocks, RUN_DIR / "explained_variance.png")

            all_results[config_key] = {
                "mode": mode,
                "model": model,
                "pca": ("none" if n_pca is None else n_pca),
                "n_dims": int(X.shape[1]),
                "grouped_cv": {"per_fold": res["per_fold"], "pixel": res["pixel"]},
                "cv_random": cv_random,
                "plot_level": plot_lvl,
                "oof": oof_rel,
                "threshold": {
                    "method": args.threshold_method,
                    "source": res["threshold_source"],
                    "value": res["selected_threshold"],
                    "oof": res["oof_threshold"],
                    "train_median": res["train_median_threshold"],
                    "per_fold": [f["t_train"] for f in res["per_fold"]],
                    "per_fold_crossfit": [f["t_crossfit"] for f in res["per_fold"]],
                },
                "drone_rois": drone_results,
                "ghana_holdout": ghana_holdout_results,
                "coldci_holdout": coldci_holdout_results,
            }
        del X

    ranked = sorted(
        all_results.items(),
        key=lambda kv: kv[1]["grouped_cv"]["pixel"]["roc_auc"]["mean"],
        reverse=True,
    )

    # --- Comparison table ---
    _log("\n" + "=" * 70)
    _log(f"COMPARISON TABLE ({args.cv} CV)")
    _log("=" * 70)
    _log(f"{'Model':<26}  {'AUROC':>6}  {'F1':>6}  {'Precision':>9}  {'Recall':>7}")
    _log("-" * 70)
    for config_key, r in ranked:
        cv = r["grouped_cv"]["pixel"]
        _log(
            f"{'AEF ' + config_key:<26}  "
            f"{cv['roc_auc']['mean']:>6.4f}  "
            f"{cv['f1']['mean']:>6.4f}  "
            f"{cv['precision']['mean']:>9.4f}  "
            f"{cv['recall']['mean']:>7.4f}"
        )
    _log("=" * 70)

    all_results["_meta"] = {
        "run": RUN_DIR.name,
        "aef_years_used": years,
        "cv_mode": args.cv,
        "threshold_method": args.threshold_method,
        "modes": [
            (mode, [("none" if k is None else k) for k in k_list]) for mode, k_list in mode_sweeps
        ],
        "models": models,
        "block_deg": cc.BLOCK_DEG,
        "n_splits": cc.N_SPLITS,
        "n_pos": len(cocoa_annual_stack),
        "n_neg": len(background_annual_stack),
        "n_neg_forest": n_neg_forest,
        "n_neg_cropland": n_neg_cropland,
        "forest_source": args.forest_source,
        "use_ghana_positives": True,
        "use_ghana_negatives": True,
        "class_weight": args.class_weight,
        "use_tcd": args.use_tcd,
        "use_chm": args.use_chm,
        "groups": {
            "n_plot_groups": len(np.unique(cocoa_groups)),
            "n_neg_blocks": len(np.unique(background_groups)),
        },
        "matched_sample": matched_meta,
        "calibration": calibration,
        "explained_variance": evr,
        "ranking": [key for key, _ in ranked],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (RUN_DIR / "metrics.json").write_text(json.dumps(all_results, indent=2, sort_keys=True))
    _log(f"\nDone in {all_results['_meta']['elapsed_s']}s - results in {RUN_DIR}")


if __name__ == "__main__":
    main()
