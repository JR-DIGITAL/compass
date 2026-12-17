"""
Year-window sweep for the BINARY AEF cocoa classifier -- tests whether
training on a narrower AEF year window generalizes to a later,
non-overlapping window using the SAME fitted model (no retraining).

Default window is 2020-2022, matching COLD-CI's own labels (VHR imagery
Jan 2020-Jun 2021) -- COLD-CI is now a major share of both classes (see
aef_classifier.py's extract_coldci_multiyear), and almost all of it is
temporally anchored there. Default --years is 2020-2025 (6 years), NOT
the full 2017-2025 cc.AEF_YEARS range: only the original 5 AEF_TILES
entries have 2017-2019 downloaded -- the 27 tiles added for COLD-CI/Ghana
coverage only have 2020-2025. Training a concat_full-style model on the
full 9-year range silently drops any point whose tile lacks a requested
year (lookup_all_years' full-coverage check) -- confirmed 2026-09-17: a
real 2017-2025 run kept only 64/5000 and 79/5000 sampled COLD-CI cocoa/
background polygons (~1.3-1.6% survival). 2020-2025 is the widest range
every AEF_TILES tile actually has, so COLD-CI's real footprint is usable,
and it exactly covers this sweep's train window (2020-2022) plus a
same-length, non-overlapping shifted-eval window (2023-2025).

Unlike aef_multiclass_yearwindow_sweep.py, this script does its own wide
extraction + caching -- aef_classifier.py's main() has no dataset cache to
reuse (it re-extracts every run). Building the wide dataset the first time
takes as long as a normal aef_classifier.py run; every later invocation
(same --years/--holdout-frac/--forest-source/--class-weight) loads the
cache instead. Only CSSVD/Ghana/COLD-CI are used for the held-out eval
(matching aef_classifier.py's own scope -- CSSVD's holdout split has no
dedicated eval there either, see extract_cssvd_multiyear's docstring).

Each window model is scored on the H3 spatial-holdout sets (Ghana + COLD-CI
held-out cells across all tiles) for the train window and the shifted window,
per source and pooled (metrics.json windows[...]["{ghana,coldci,all}_{same,shifted}_window"],
AUROC+AUPRC+F1/P/R).
metrics.json's top-level "holdout_coverage" documents how many samples, H3
cells and AEF tiles each holdout set spans (None for caches built before the
holdout group keys were cached).

The I12 options (experiments.yaml infrastructure.I12) are each off by default, so a run
without them reproduces earlier runs and their dataset caches:
    --seed N                 seed of every random draw (default 42, cc.RANDOM_STATE)
    --h3-cv-groups           CV groups unified on H3 res-6 cells across every source (A4)
    --holdout-cells FILE     read the held-out cells from a holdout_cells.json (A5); a run
                             that draws its cells writes holdout_cells.json into its folder
    --cross-source-buffer-m M  drop training units within M metres of any held-out unit (B1)
    --exclude-drone-pluto    drone fields and PLUTo cocoa points in the 1 km exclusion (A9)
    --map-holdout            forest/WorldCover blocks inside the held-out cells, scored as
                             the third, map-derived block of metrics.json (A10)
    --dedupe-tiles           open the 29PQJ/29NQJ box once (cc.AEF_TILE_DUPLICATES)
    --spec-b1                all of the above with seed 0 and buffer 100 m, plus
                             --coldci-min-background-ha 0.25 --score-cssvd-holdout --pooled;
                             fails before training unless COLD-CI small patches were
                             dropped, the CSSVD held-out set is non-empty and every CV
                             group is an H3 cell; warns instead of failing on CSSVD when the
                             CSSVD plots are not available (they are not public)
run_config.json records every option, the seed, the dataset cache path, the held-out cells
file with its sha256 and the build info (group counts, buffer drops, rule counts).

--embedding {aef,tessera,olmo,olmo64} (I11, default aef) picks the product the pixels are
read from through compass_embeddings (AefReader: the AEF GeoTIFF tiles, bit-identical to
the code before I11; TesseraReader: the local TESSERA v1.1 dClimate mirror, 128 dims per
year; OlmoReader: the local OlmoEarth v1.3 mirror, 128 dims or the 64-dim prefix).
TESSERA runs and their dataset cache live under data/tessera, OlmoEarth runs (both
widths) under data/olmo; the AEF cache key and
directory are unchanged. Pass the AEF B1 holdout_cells.json with --holdout-cells so both
products hold out the same cells (the split, the buffers and the CV groups are built from
coordinates only). run_config.json and metrics.json carry 'embedding', 'n_dims' and a
'coverage' block: AOI-wide dClimate gaps per year (TESSERA) and, per source and split,
units, requested pixels and pixels embedded in all years (both products).

Usage:
    uv run python scripts/aef_yearwindow_sweep.py
    uv run python scripts/aef_yearwindow_sweep.py --windows 2020-2022,2021-2023
    uv run python scripts/aef_yearwindow_sweep.py --pooled   # + pooled single-year models, per-year eval
    # B1 (experiments.yaml base_run.B1; --spec-b1 sets years 2019-2025, window 2019-2021):
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --models lr,rf,xgb --holdout-cells <cells>
    # the same, split across hosts (C2.5): build on the reading host, fit on the other
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --holdout-cells <cells> --build-only
    COMPASS_PATH_MAP="<old repo root>=<new repo root>" uv run python scripts/aef_yearwindow_sweep.py \
        --spec-b1 --fit-only --cache <cache.npz> --models lr,rf,xgb
    # a host with a small disk: cache and spill on a share (or data_paths dataset_cache_dir / spill_dir)
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --holdout-cells <cells> --build-only \
        --cache-dir <share>/aef --spill-dir <share>/spill
    # A5b: the 64-dim OlmoEarth cache from the 128-dim one, under the olmo64 key
    uv run python scripts/aef_yearwindow_sweep.py --embedding olmo64 --derive-olmo64-from <olmo cache.npz>
    # any later run on the same held-out cells:
    uv run python scripts/aef_yearwindow_sweep.py --region ghana --holdout-cells <B1 run>/holdout_cells.json
    # sensitivity: no galamsey training rows (run folder ends in _drop-galamsey; score it
    # with rq1_eval.py --drop-classes galamsey so the held-out sets lose them too)
    uv run python scripts/aef_yearwindow_sweep.py --spec-b1 --fit-only --cache <cache.npz> \
        --models xgb --drop-train-classes galamsey
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path

# Cap GDAL's internal block cache -- see aef_classifier.py's identical comment.
os.environ.setdefault("GDAL_CACHEMAX", "512")

import aef_classifier as aef
import compass_embeddings as ce
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

cc = aef.cc
cm = aef.cm
_log = aef._log

DEFAULT_WINDOWS = ["2020-2022"]
DEFAULT_YEARS = aef.DEFAULT_YEARS
# COLD-CI pixel cap per polygon (both sides of the split): stops single huge polygons (up to
# 1.35M px) from dominating their CV group; --coldci-max-px-per-polygon.
COLDCI_MAX_PX_DEFAULT = aef.COLDCI_MAX_PX_PER_POLYGON

# experiments.yaml base_run.B1 (--spec-b1). Years and window explicit since 2026-10-28: the
# runbook command lacked them and the defaults would train 2020-2022 (AU finding 2).
SPEC_B1_SEED = 0
SPEC_B1_COLDCI_MIN_BG_HA = 0.25
SPEC_B1_BUFFER_M = 100.0
SPEC_B1_YEARS = list(range(2019, 2026))
SPEC_B1_WINDOWS = ["2019-2021"]
# Forest and WorldCover training negatives, each (C2.2; decided 2026-10-29: 1M
# each): generous, since subsampling at fit time is free and adding rows is not.
SPEC_B1_N_MAP_NEG = 1_000_000

# Bump when build_wide_dataset's logic changes (it isn't captured by the constants
# hashed in dataset_cache_key). v2: --class-weight none negatives sized by the cap.
# v3 (2026-10-11): CSSVD plots routed by their point to their AEF tile (extract_cssvd_multiyear).
# v4 (2026-10-28, C2 of the OlmoEarth v1.3 plan): ForTy argmax forest rule with the
# class per pixel, map-derived negatives inside CIV + Ghana only, WorldCover shrubland and
# grassland, CSSVD dedupe and species filter, shuffle before every trim, COLD-CI caps and
# map-derived negative counts as flags, extraction spilled to disk.
DATASET_SCHEME_VERSION = "v4"
LEGACY_SCHEME_VERSION = "v3"

# The four held-out sets every cache carries (the CSSVD one exists only with
# --score-cssvd-holdout).
HOLDOUT_SET_KEYS = (
    "ghana_cocoa_holdout",
    "ghana_bg_holdout",
    "coldci_cocoa_holdout",
    "coldci_bg_holdout",
)
# The held-out map-derived background sets (--map-holdout, review A10): negatives only,
# reported as the third block of metrics.json. They never enter training.
MAP_HOLDOUT_SET_KEYS = ("forest_bg_holdout", "worldcover_bg_holdout")
# Read the map-derived draws in one pass (ce.PointBatcher); the cache does not depend on it.
BATCH_MAP_POINTS = True


def parse_window(spec: str) -> list[int]:
    a, b = spec.split("-")
    return list(range(int(a), int(b) + 1))


def later_window_same_length(window: list[int], years: list[int]) -> list[int]:
    """Same-length window as `window`, shifted to end at the most recent
    available year -- keeps input dimensionality matching what the model
    was trained on."""
    end = years[-1]
    start = end - len(window) + 1
    return list(range(start, end + 1))


def slice_window(X_raw: np.ndarray, years: list[int], window: list[int]) -> np.ndarray:
    """Concat-style slice: pulls `window`'s years out of (N, len(years), D)
    X_raw and flattens to (N, len(window)*D), matching aef.aggregate()'s
    'concat' mode but for an arbitrary sub-window. D = X_raw.shape[2], the reader's
    n_dims (64 AEF, 128 TESSERA)."""
    if len(X_raw) == 0:
        # np.reshape(0, -1) on an already-zero-size array is ambiguous (0/0
        # when inferring -1) and raises -- happens for --region ghana/civ,
        # whose empty_holdout placeholder for the OTHER region's source hits
        # this path. eval_holdout() already handles an empty array gracefully
        # (skips with a warning), so just build the right shape directly.
        return np.zeros((0, len(window) * X_raw.shape[2]), dtype=X_raw.dtype)
    idxs = [years.index(yr) for yr in window]
    return np.ascontiguousarray(X_raw[:, idxs, :]).reshape(len(X_raw), -1)


def pool_window(X_raw: np.ndarray, years: list[int], window: list[int]) -> np.ndarray:
    """Pooled-style slice: stacks `window`'s years as separate samples,
    (N, len(years), D) -> (len(window)*N, D), year-major (all pixels of
    window[0] first). Pair with np.tile(..., len(window)) for y/groups/weights."""
    idxs = [years.index(yr) for yr in window]
    if isinstance(X_raw, StackedRows):  # one year at a time: no window-sized temporary
        n = len(X_raw)
        out = np.empty((len(idxs) * n, X_raw.shape[2]), dtype=X_raw.dtype)
        for i, j in enumerate(idxs):
            out[i * n : (i + 1) * n] = X_raw[:, j, :]
        return out
    return np.ascontiguousarray(X_raw[:, idxs, :].transpose(1, 0, 2)).reshape(-1, X_raw.shape[2])


def year_slice(X_raw: np.ndarray, years: list[int], year: int) -> np.ndarray:
    """One year of (N, len(years), D) X_raw as (N, D) -- a pooled model's input."""
    return X_raw[:, years.index(year), :]


def _cells_tag(cells) -> str:
    """Short stable fingerprint of a held-out cell set, for the cache key."""
    return hashlib.sha1("\n".join(sorted(str(c) for c in cells)).encode()).hexdigest()[:8]


def dataset_cache_key(
    years: list[int],
    holdout_frac: float,
    forest_source: str,
    class_weight: str | None,
    ring_buffer: int | None = None,
    region: str = "all",
    coldci_min_background_ha: float | None = None,
    score_cssvd_holdout: bool = False,
    seed: int | None = None,
    h3_cv_groups: bool = False,
    cross_source_buffer_m: float | None = None,
    exclude_drone_pluto: bool = False,
    map_holdout: bool = False,
    holdout_cells: set | None = None,
    dedupe_tiles: bool = False,
    embedding: str = "aef",
    store_fingerprint: str | None = None,
    *,
    scheme: str = LEGACY_SCHEME_VERSION,
    coldci_max_polygons: int | None = None,
    coldci_max_px_per_polygon: int | None = None,
    n_forest_neg: int | None = None,
    n_worldcover_neg: int | None = None,
    build_tiles: list[str] | None = None,
) -> str:
    """Cache file stem. The two label-rule options (I10) and the I12 options only add a
    tag when set (seed only when it differs from aef.RANDOM_STATE). embedding (I11) adds
    '_emb<name>' for any product but AEF; the cache directory differs per product too
    (dataset_cache_dir). store_fingerprint (OlmoEarth: the mirror's shard keys and sizes,
    olmo_store.mirror_fingerprint) adds '_m<fp>', so a cache built on another mirror state
    is never reused; None adds nothing.

    scheme: the build scheme the key is for. The default, LEGACY_SCHEME_VERSION ('v3'),
    gives the key a run built before 2026-10-28 had (aef_window_eval and
    dataset_cache_key_from_config locate old caches with it; the four arguments after it
    must stay None). DATASET_SCHEME_VERSION ('v4', what build_wide_dataset passes) also
    hashes the label rules that are no longer optional (ForTy argmax forest, the CIV +
    Ghana mask of the map-derived negatives, the WorldCover classes, the CSSVD filters)
    and tags the COLD-CI caps and the map-derived negative counts, so no v3 cache can
    load under a v4 key. build_tiles (--build-tiles, a timing-only build of a few AEF tiles,
    never a training set) adds '_t<first 6 hex of sha256("T1-T2-...", sorted)>'; None adds nothing."""
    if embedding not in ce.EMBEDDINGS:
        raise ValueError(f"embedding must be one of {ce.EMBEDDINGS}, got {embedding!r}")
    v4_args = (coldci_max_polygons, coldci_max_px_per_polygon, n_forest_neg, n_worldcover_neg)
    if scheme == LEGACY_SCHEME_VERSION:
        if any(v is not None for v in v4_args):
            raise ValueError(f"scheme {scheme} keys take no COLD-CI cap or negative-count values")
        # The constants a v3 key hashed (aef.* at the time; frozen here so the old keys
        # stay reproducible whatever those constants become).
        hashed = (aef.GHANA_HOLDOUT_H3_RESOLUTION, aef.GHANA_HOLDOUT_BUFFER_M, 5000, 3000,
                  1.5, 500_000, 500_000, LEGACY_SCHEME_VERSION)  # fmt: skip
        v4_tag = ""
    elif scheme == DATASET_SCHEME_VERSION:
        if n_forest_neg is None or n_worldcover_neg is None:
            raise ValueError("a v4 key needs n_forest_neg and n_worldcover_neg")
        hashed = (
            DATASET_SCHEME_VERSION,
            aef.GHANA_HOLDOUT_H3_RESOLUTION,
            aef.GHANA_HOLDOUT_BUFFER_M,
            aef.NEG_OVERSAMPLE,
            aef.NEG_STRATIFIED_SAMPLE_SIZE,
            cc.FORTY2020_FOREST_RULE,
            cc.COUNTRY_MASK_RULE,
            tuple(sorted(cc.WORLDCOVER_NEG_CLASSES)),
            cc.CSSVD_RULE,
        )
        cap = "all" if coldci_max_polygons is None else int(coldci_max_polygons)
        px = "all" if coldci_max_px_per_polygon is None else int(coldci_max_px_per_polygon)
        v4_tag = (
            f"_{DATASET_SCHEME_VERSION}_cpoly{cap}_cpx{px}"
            f"_nf{int(n_forest_neg)}_nw{int(n_worldcover_neg)}"
        )
    else:
        raise ValueError(f"unknown dataset scheme {scheme!r}")
    fingerprint = hashlib.sha1(repr(hashed).encode()).hexdigest()[:8]
    ring_tag = f"_ring{ring_buffer}" if ring_buffer is not None else ""
    rule_tag = ""
    if coldci_min_background_ha is not None:
        rule_tag += f"_cbgmin{coldci_min_background_ha}"
    if score_cssvd_holdout:
        rule_tag += "_cssvdho"
    if seed is not None and seed != aef.RANDOM_STATE:
        rule_tag += f"_seed{seed}"
    if h3_cv_groups:
        rule_tag += "_h3grp"
    if cross_source_buffer_m is not None:
        rule_tag += f"_xbuf{cross_source_buffer_m:g}"
    if exclude_drone_pluto:
        rule_tag += "_exdp"
    if map_holdout:
        rule_tag += "_mapho"
    if holdout_cells is not None:
        rule_tag += f"_cells{_cells_tag(holdout_cells)}"
    if dedupe_tiles:
        rule_tag += "_dedup"
    if embedding != "aef":
        rule_tag += f"_emb{embedding}"
    if store_fingerprint:
        rule_tag += f"_m{store_fingerprint}"
    if build_tiles:  # a short hash: the OlmoEarth B1 name is already 240 of the 255 bytes allowed
        rule_tag += "_t" + hashlib.sha256("-".join(sorted(build_tiles)).encode()).hexdigest()[:6]
    return (
        f"bin_yrwindow_years{'-'.join(str(y) for y in years)}_hf{holdout_frac}_"
        f"{forest_source}_cw{class_weight}{ring_tag}_region{region}{rule_tag}{v4_tag}"
        f"_scheme{fingerprint}"
    )


def dataset_cache_key_from_config(cfg: dict, holdout_cells: set | None = None) -> str:
    """dataset_cache_key from a run_config.json dict (or a cache's build_config). Keys
    absent from older run configs fall back to their defaults; a config without
    'dataset_scheme' was written by a v3 build and gets its v3 key. holdout_cells: the
    cell set of cfg['holdout_cells_path'] when that run read its cells from a file
    (cc.read_holdout_cells)."""
    scheme = cfg.get("dataset_scheme", LEGACY_SCHEME_VERSION)
    v4 = (
        {
            "coldci_max_polygons": cfg.get("coldci_max_polygons"),
            "coldci_max_px_per_polygon": cfg.get("coldci_max_px_per_polygon"),
            "n_forest_neg": cfg.get("n_forest_neg"),
            "n_worldcover_neg": cfg.get("n_worldcover_neg"),
        }
        if scheme != LEGACY_SCHEME_VERSION
        else {}
    )
    return dataset_cache_key(
        cfg["years"],
        cfg["holdout_frac"],
        cfg["forest_source"],
        cfg["class_weight"],
        cfg.get("ring_buffer"),
        cfg.get("region", "all"),
        coldci_min_background_ha=cfg.get("coldci_min_background_ha"),
        score_cssvd_holdout=cfg.get("score_cssvd_holdout", False),
        seed=cfg.get("seed"),
        h3_cv_groups=cfg.get("h3_cv_groups", False),
        cross_source_buffer_m=cfg.get("cross_source_buffer_m"),
        exclude_drone_pluto=cfg.get("exclude_drone_pluto", False),
        map_holdout=cfg.get("map_holdout", False),
        holdout_cells=holdout_cells,
        dedupe_tiles=cfg.get("dedupe_tiles", False),
        embedding=cfg.get("embedding", "aef"),
        store_fingerprint=cfg.get("store_fingerprint"),
        scheme=scheme,
        build_tiles=cfg.get("build_tiles"),
        **v4,
    )


def default_map_neg_counts(
    class_weight: str | None, n_forest_neg: int | None, n_worldcover_neg: int | None
) -> tuple[int, int]:
    """(forest, WorldCover) training draws: the explicit counts, else half of the cap of
    the class-weight mode for each (250,000 each for balanced and none, as before)."""
    cap = (
        aef.NEG_STRATIFIED_SAMPLE_SIZE
        if class_weight == "stratified"
        else aef.NEG_SAMPLE_CAP_UNRATIOED
    )
    half = cap // 2
    return (
        half if n_forest_neg is None else int(n_forest_neg),
        half if n_worldcover_neg is None else int(n_worldcover_neg),
    )


def store_fingerprint(embedding: str, years: list[int], reader=None) -> str | None:
    """Mirror fingerprint for the cache key: OlmoEarth only (the reader's, or computed
    from the mirror on disk without opening it); None for AEF and TESSERA, whose keys
    stay as they were."""
    if embedding not in ("olmo", "olmo64"):
        return None
    if reader is not None:
        return getattr(reader, "store_fingerprint", None)
    return ce.olmo_mirror_fingerprint(years)


def out_root(embedding: str = "aef") -> Path:
    """Root of the sweep's run folders and dataset cache: cc.AEF_OUT_ROOT (data/aef) for
    AEF, as always; cc.TESSERA_OUT_ROOT (data/tessera) for TESSERA; cc.OLMO_OUT_ROOT
    (data/olmo) for OlmoEarth, 128 and 64 dims (their cache keys differ: _embolmo,
    _embolmo64)."""
    if embedding == "aef":
        return cc.AEF_OUT_ROOT
    if embedding == "tessera":
        return cc.TESSERA_OUT_ROOT
    if embedding in ("olmo", "olmo64"):
        return cc.OLMO_OUT_ROOT
    raise ValueError(f"no output root for embedding {embedding!r}")


def dataset_cache_dir(embedding: str = "aef", root: str | Path | None = None) -> Path:
    """Dataset cache directory of one product (data/aef/_dataset_cache for AEF, unchanged;
    data/tessera/_dataset_cache for TESSERA). root, else the data_paths key
    'dataset_cache_dir' (cc.DATASET_CACHE_ROOT): a root holding one folder per product
    (<root>/aef, <root>/tessera, <root>/olmo), for a host whose local disk cannot hold
    the caches (e.g. a network share)."""
    base = root if root is not None else cc.DATASET_CACHE_ROOT
    if base is not None:
        return Path(base) / out_root(embedding).name
    return out_root(embedding) / "_dataset_cache"


# Disk preflight of a build (C2 review): rows are estimated from the label files before
# any extraction, at 10 m pixels; the per-row arrays (unit ids, groups, lon/lat ...) get
# a flat allowance per row.
PIXEL_AREA_M2 = 100.0
EST_ROW_OVERHEAD_BYTES = 64


def estimate_build_rows(
    *,
    coldci: gpd.GeoDataFrame | None,
    ghana_farms: gpd.GeoDataFrame | None,
    ghana_points: gpd.GeoDataFrame | None,
    cssvd: gpd.GeoDataFrame | None,
    n_forest: int,
    n_worldcover: int,
    holdout_frac: float,
    map_holdout: bool,
    coldci_max_polygons: int | None,
    coldci_max_px_per_polygon: int | None,
) -> int:
    """Upper-end estimate of the rows a build extracts (training plus held-out): COLD-CI
    polygons and Ghana farms by area (COLD-CI capped per polygon; with a polygon cap, the
    mean per polygon times at most twice the cap per class, one per side of the split),
    Ghana points by their buffer, CSSVD plots by their planted area, the map-derived
    negatives by their draws (plus the held-out blocks with map_holdout). Product
    coverage gaps and the small-patch rule only lower the real count."""
    n = 0.0
    if coldci is not None and len(coldci):
        px = coldci.geometry.to_crs(cc.UTM_CRS).area.to_numpy() / PIXEL_AREA_M2
        px = np.maximum(px, 1.0)
        if coldci_max_px_per_polygon is not None:
            px = np.minimum(px, coldci_max_px_per_polygon)
        for cls in np.unique(coldci["class"].to_numpy()):
            p_cls = px[coldci["class"].to_numpy() == cls]
            if coldci_max_polygons is not None and len(p_cls) > 2 * coldci_max_polygons:
                n += p_cls.mean() * 2 * coldci_max_polygons
            else:
                n += p_cls.sum()
    if ghana_farms is not None and len(ghana_farms):
        n += ghana_farms.geometry.to_crs(cc.UTM_CRS).area.sum() / PIXEL_AREA_M2
    if ghana_points is not None and len(ghana_points):
        n += len(ghana_points) * np.ceil(np.pi * aef.GHANA_POINT_BUFFER_M**2 / PIXEL_AREA_M2)
    if cssvd is not None and len(cssvd):
        n += float(cssvd["area_ha"].sum()) * 10_000 / PIXEL_AREA_M2
    ratio = holdout_frac / (1.0 - holdout_frac) if map_holdout else 0.0
    n += (n_forest + n_worldcover) * (1.0 + ratio)
    return int(np.ceil(n))


def _existing_dir(p: Path) -> Path:
    """p, or its nearest existing parent (disk_usage and st_dev need an existing path)."""
    p = Path(p).absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def check_build_disk(est_bytes: int, cache_dir: Path, spill_dir: Path) -> dict:
    """Refuse to start a build that cannot fit: the cache needs est_bytes on the cache
    filesystem and the spill about as much on the spill filesystem, so 2 x est_bytes
    when both are on one filesystem. Raises SystemExit with the numbers and the way out
    (--cache-dir / --spill-dir, or the data_paths keys); returns the check for
    build_info."""
    c_dir, s_dir = _existing_dir(cache_dir), _existing_dir(spill_dir)
    same = os.stat(c_dir).st_dev == os.stat(s_dir).st_dev
    need = {str(c_dir): est_bytes * (2 if same else 1)}
    if not same:
        need[str(s_dir)] = est_bytes
    free = {d: shutil.disk_usage(d).free for d in need}
    info = {"est_bytes": int(est_bytes), "same_filesystem": same, "need": need, "free": free}
    short = [d for d in need if free[d] < need[d]]
    gib = 2**30
    _log(
        f"  Disk check: cache ~{est_bytes / gib:.1f} GiB; "
        + ", ".join(f"{d}: need {need[d] / gib:.1f}, free {free[d] / gib:.1f} GiB" for d in need)
    )
    if short:
        raise SystemExit(
            "not enough disk for this build ("
            + "; ".join(
                f"{d}: needs {need[d] / gib:.1f} GiB, {free[d] / gib:.1f} GiB free" for d in short
            )
            + f"; the cache is estimated at {est_bytes / gib:.1f} GiB and the spill at as much"
            + (", on the same filesystem" if same else "")
            + "). Point --cache-dir / --spill-dir (or the data_paths keys dataset_cache_dir / "
            "spill_dir) to a filesystem with room, e.g. a network share."
        )
    return info


def _short_name(name: str, limit: int) -> str:
    """name, or its first characters plus a 10-hex hash when longer than limit, so names
    derived from a long cache key (spill folder, .bad copy) stay under the 255-byte file
    name limit (the OlmoEarth key with its mirror fingerprint is 238 characters)."""
    if len(name) <= limit:
        return name
    return f"{name[: limit - 11]}_{hashlib.sha256(name.encode()).hexdigest()[:10]}"


class _BuildLock:
    """Exclusive lock of one cache key ('<key>.lock' next to the cache, fcntl.flock), so a
    second build of the same key stops at once instead of racing the first. Where the
    filesystem has no flock support the build goes on without it (logged); its spill
    directory is host- and PID-suffixed, so no build ever removes another's spill."""

    def __init__(self, path: Path) -> None:
        import fcntl

        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a+")  # noqa: SIM115 -- closed in release()
        try:
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._fh.seek(0)
            holder = self._fh.read().strip() or "unknown"
            self._fh.close()
            raise SystemExit(
                f"another build of this dataset cache is running (lock {path}, held by "
                f"{holder}); wait for it or remove the lock file if that process is gone"
            ) from None
        except OSError as e:
            _log(f"  WARNING: no file lock on {path.parent} ({e}); building without it")
        self._fh.seek(0)
        self._fh.truncate()
        self._fh.write(f"{socket.gethostname()} pid {os.getpid()}\n")
        self._fh.flush()

    def release(self) -> None:
        self.path.unlink(missing_ok=True)
        self._fh.close()


def _git_hash() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(cc.REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return None


class _Rows:
    """The extracted training rows of one class (cocoa or background), source by source:
    each source's (N, years, D) stack stays in its spill file, the per-row arrays
    (groups, units, sources, lon/lat, weights, ForTy class) stay in RAM. stack() is the
    lazy concatenation in source order, the order every per-row array is concatenated in."""

    FIELDS = ("groups", "units", "sources", "xs", "ys", "weights", "forty_class")

    def __init__(self, row_shape: tuple[int, ...]) -> None:
        self.row_shape = row_shape
        self.X: list[np.ndarray] = []
        self.fields: dict[str, list[np.ndarray]] = {k: [] for k in self.FIELDS}

    def add(self, X, groups, units, sources, xs, ys, weights=None, forty_class=None) -> None:
        n = len(X)
        if n == 0:
            return
        if not len(groups) == len(units) == len(sources) == len(xs) == len(ys) == n:
            raise AssertionError("per-row arrays out of step with the stack")
        self.X.append(X)
        vals = {
            "groups": groups,
            "units": units,
            "sources": sources,
            "xs": xs,
            "ys": ys,
            "weights": np.ones(n) if weights is None else weights,
            "forty_class": np.full(n, -1, dtype=np.int8) if forty_class is None else forty_class,
        }
        for k, v in vals.items():
            self.fields[k].append(np.asarray(v))

    def __len__(self) -> int:
        return sum(len(x) for x in self.X)

    def cat(self, key: str) -> np.ndarray:
        parts = self.fields[key]
        if parts:
            return np.concatenate(parts)
        dtype = {"xs": np.float64, "ys": np.float64, "weights": np.float64,
                 "forty_class": np.int8}.get(key, object)  # fmt: skip
        return np.array([], dtype=dtype)

    def stack(self, rows: np.ndarray | None = None) -> cc.RowStack:
        parts = self.X or [np.zeros((0, *self.row_shape), dtype=np.float32)]
        return cc.RowStack(parts, rows)


def _stub_stack(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """A read-only zero array of `shape` that takes no memory (len() and .shape work):
    stands in for a cache stack when only the metadata is loaded (--build-only)."""
    return np.broadcast_to(np.zeros((), dtype=np.dtype(dtype)), shape)


def load_dataset_cache(path: str | Path, stacks: bool = True, mmap: bool = False) -> dict:
    """Every member of a dataset cache as a dict. stacks=False loads all but the numeric
    stacks (3-D arrays), which become _stub_stack placeholders of the right shape, so
    the counts and the metadata are available without the RAM of the embeddings.
    mmap=True opens the numeric stacks as read-only memory maps (members stored
    uncompressed; compressed ones are loaded), so only the rows and years a caller slices
    come into RAM. Raises on a missing or unreadable file; never deletes anything."""
    path = Path(path)
    shapes = cc.npz_member_shapes(path) if not stacks or mmap else {}
    with np.load(path, allow_pickle=True) as cached:
        out = {}
        for k in cached.files:
            is_stack = bool(shapes) and len(shapes[k][0]) == 3 and shapes[k][1] != "object"
            if not stacks and is_stack:
                out[k] = _stub_stack(shapes[k][0], shapes[k][1])
            elif mmap and is_stack and (mm := cc.npz_member_memmap(path, k)) is not None:
                out[k] = mm
            else:
                out[k] = cached[k]
    return out


class StackedRows:
    """The row-wise concatenation of (N_i, T, D) stacks (the cocoa then the background
    stack of a cache), never built in full: X[:, idx, :] fills one (N, len(idx), D)
    array part by part in row chunks, so memory-mapped stacks only bring the selected
    years into RAM. Supports what slice_window and pool_window use. rows, when given,
    holds per part the sorted row positions to keep (None = every row), so a row filter
    (--drop-train-classes) never copies a stack either."""

    def __init__(
        self,
        parts: list[np.ndarray],
        chunk: int = 500_000,
        rows: list[np.ndarray | None] | None = None,
    ) -> None:
        t_d = {tuple(p.shape[1:]) for p in parts}
        if len(t_d) != 1:
            raise ValueError(f"stacks differ in (T, D): {sorted(t_d)}")
        self.parts = parts
        self.rows = list(rows) if rows is not None else [None] * len(parts)
        if len(self.rows) != len(parts):
            raise ValueError("one rows entry per part")
        self.chunk = chunk
        self.dtype = np.result_type(*[p.dtype for p in parts])
        n = [len(p) if r is None else len(r) for p, r in zip(parts, self.rows, strict=True)]
        self.shape = (sum(n), *next(iter(t_d)))

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: tuple) -> np.ndarray:
        if not (isinstance(key, tuple) and len(key) == 3 and key[0] == slice(None)
                and key[2] == slice(None)):  # fmt: skip
            raise TypeError(f"StackedRows supports X[:, years, :] only, got {key!r}")
        idx = np.atleast_1d(np.arange(self.shape[1])[key[1]])
        out = np.empty((self.shape[0], len(idx), self.shape[2]), dtype=self.dtype)
        o = 0
        for p, r in zip(self.parts, self.rows, strict=True):
            n = len(p) if r is None else len(r)
            for a in range(0, n, self.chunk):
                b = min(a + self.chunk, n)
                if r is None:
                    out[o + a : o + b] = p[a:b][:, idx, :]
                else:  # rows x years in one index: a memmap reads only the selected years
                    out[o + a : o + b] = p[r[a:b][:, None], idx]
            o += n
        if not isinstance(key[1], slice) and np.ndim(key[1]) == 0:
            return out[:, 0, :]
        return out


def read_cache_build_info(path: str | Path) -> dict:
    """The build_info_json of a dataset cache (only that member is read)."""
    with np.load(path, allow_pickle=True) as cached:
        if "build_info_json" not in cached.files:
            return {}
        return json.loads(str(np.asarray(cached["build_info_json"]).item()))


def build_config(
    years: list[int],
    holdout_frac: float,
    forest_source: str,
    class_weight: str | None,
    ring_buffer: int | None,
    region: str,
    *,
    coldci_min_background_ha: float | None,
    score_cssvd_holdout: bool,
    seed: int,
    h3_cv_groups: bool,
    cross_source_buffer_m: float | None,
    exclude_drone_pluto: bool,
    map_holdout: bool,
    holdout_cells: set | None,
    dedupe_tiles: bool,
    embedding: str,
    store_fingerprint: str | None,
    coldci_max_polygons: int | None,
    coldci_max_px_per_polygon: int | None,
    n_forest_neg: int,
    n_worldcover_neg: int,
    build_tiles: list[str] | None = None,
) -> dict:
    """Every option the dataset depends on, as stored in the cache ('build_config' of
    build_info_json) and in run_config.json: dataset_cache_key_from_config(this, cells)
    is the cache key, and --fit-only takes the build options from it. 'build_tiles' is
    there only when set (--build-tiles), so every other config is as before."""
    cfg = {
        "dataset_scheme": DATASET_SCHEME_VERSION,
        "years": list(years),
        "holdout_frac": holdout_frac,
        "forest_source": forest_source,
        "class_weight": class_weight,
        "ring_buffer": ring_buffer,
        "region": region,
        "coldci_min_background_ha": coldci_min_background_ha,
        "score_cssvd_holdout": score_cssvd_holdout,
        "seed": seed,
        "h3_cv_groups": h3_cv_groups,
        "cross_source_buffer_m": cross_source_buffer_m,
        "exclude_drone_pluto": exclude_drone_pluto,
        "map_holdout": map_holdout,
        "holdout_cells_read": holdout_cells is not None,
        "dedupe_tiles": dedupe_tiles,
        "embedding": embedding,
        "store_fingerprint": store_fingerprint,
        "coldci_max_polygons": coldci_max_polygons,
        "coldci_max_px_per_polygon": coldci_max_px_per_polygon,
        "n_forest_neg": n_forest_neg,
        "n_worldcover_neg": n_worldcover_neg,
        "forest_rule": cc.FORTY2020_FOREST_RULE,
        "country_mask": cc.COUNTRY_MASK_RULE,
        "worldcover_classes": sorted(cc.WORLDCOVER_NEG_CLASSES),
        "cssvd_rule": cc.CSSVD_RULE,
    }
    if build_tiles:
        cfg["build_tiles"] = sorted(build_tiles)
    return cfg


def build_wide_dataset(
    years: list[int],
    holdout_frac: float,
    forest_source: str,
    class_weight: str | None,
    ring_buffer: int | None,
    region: str = "all",
    coldci_min_background_ha: float | None = None,
    score_cssvd_holdout: bool = False,
    *,
    seed: int | None = None,
    h3_cv_groups: bool = False,
    cross_source_buffer_m: float | None = None,
    exclude_drone_pluto: bool = False,
    map_holdout: bool = False,
    holdout_cells: set | None = None,
    dedupe_tiles: bool = False,
    embedding: str = "aef",
    reader: ce.EmbeddingReader | None = None,
    coldci_max_polygons: int | None = None,
    coldci_max_px_per_polygon: int | None = COLDCI_MAX_PX_DEFAULT,
    n_forest_neg: int | None = None,
    n_worldcover_neg: int | None = None,
    load_stacks: bool = True,
    provenance: dict | None = None,
    cache_dir: str | Path | None = None,
    spill_dir: str | Path | None = None,
    build_tiles: list[str] | None = None,
) -> dict:
    """Mirrors aef_classifier.py main()'s dataset-build sequence (exclusion
    mask -> shared H3 holdout -> CSSVD/Ghana/COLD-CI/forest/WorldCover
    extraction -> held-out sets), generalized to an arbitrary `years` list
    and cached to disk -- main() itself has no such cache (see module
    docstring). Returns cocoa/background raw (N, len(years), D) annual
    stacks + groups + weights, plus the four held-out stacks (D = the reader's n_dims).

    embedding / reader (I11): the product the pixels are read from, 'aef' (default) or
    'tessera' (compass_embeddings.open_reader, closed after the build); a reader passed
    in is used as is and not closed (tests, smoke runs). Every split, buffer and CV group
    is computed from coordinates, never from embeddings, so a run on either product with
    the same holdout_cells holds out the same cells. The reader's coverage counters
    (per source and split) are stored as 'coverage_stats_json'.

    region: 'all' (default, unchanged combined-model behavior), 'ghana'
    (Ghana farms/other-land-uses only, no CSSVD/COLD-CI), or 'civ' (CSSVD +
    COLD-CI only, no Ghana) -- for training two independent region-specific
    models instead of one shared one. Forest/WorldCover background sampling
    is restricted to the region's own country polygon (cc.load_country_geom)
    so a region model's negatives don't quietly come from the other
    country's landscape, and to the union of Côte d'Ivoire and Ghana for 'all'
    (scheme v4; the tile boxes reach into Liberia, Guinea and Togo). The holdout scheme
    also shrinks to just that region's own sources, so each model gets a real,
    independent holdout inside its own territory (unless holdout_cells fixes the cells).

    Unit ids and source tags (I1, I7): every per-pixel array set carries two aligned
    object arrays next to its groups, '<set>_units' and '<set>_sources' (for the
    training stacks, whose groups key is plain 'groups': 'units' and 'sources', in the
    cocoa-then-background row order of 'groups'). A unit id is '<source>:<id>' (see
    cc.make_unit_ids); bulk forest/WorldCover negatives get one synthetic unit per 2 km
    block. 'unit_attrs_json' (0-d str array) is the per-unit side table (I6): a JSON
    list of records, one per Ghana unit that contributed pixels to any set, with
    'unit_id' plus cc.GHANA_FARM_ATTRS for farms or CLASS for other-land-use points,
    and one per COLD-CI polygon with 'cls'; every record has 'area_ha' (local-UTM
    polygon area, null for points); read it with cc.unit_attrs_frame(data). These keys are additive: every array a
    cache had before is built exactly as before.

    'forty_class' (int8, aligned with 'groups') holds the ForTy argmax class of every
    forest training row (0 primary, 1 naturally regenerating) and -1 for every other
    row; 'forest_bg_holdout_forty_class' does the same for the held-out forest block,
    so the evaluation can report the false-positive rate per forest class.

    coldci_min_background_ha / score_cssvd_holdout: the two I10 label rules, off by
    default. The first drops COLD-CI background polygons under that many hectares from
    training and held-out extraction (the shared holdout cells are still computed from
    every polygon, so the split does not move). The second keeps held-out CSSVD plots
    out of training and stores them as the 'cssvd_cocoa_holdout' set (positives only,
    no CSSVD background exists).

    coldci_max_polygons / coldci_max_px_per_polygon: the COLD-CI polygon cap (default
    None: every eligible polygon) and pixel cap (default 3,000 per polygon), applied on
    both sides of the split. n_forest_neg / n_worldcover_neg: the training draws of the
    map-derived negatives (default: half the class-weight cap each, 250,000); the
    held-out map-derived blocks get holdout_frac / (1 - holdout_frac) of each.

    I12 options, all off by default (keyword only):
      seed: seed of every random draw in the build (holdout cells, forest and WorldCover
        samplers, COLD-CI polygon and pixel caps, the --class-weight none trim). None
        keeps aef.RANDOM_STATE (42).
      h3_cv_groups: CSSVD, forest and WorldCover training rows are grouped by H3 res-6
        cell instead of per plot / 2 km block, and the concatenated training groups go
        through cc.unify_h3_groups, so cocoa and background rows of one cell share a CV
        fold (review A4). The held-out sets keep their per-source, class-pure keys.
      cross_source_buffer_m: training units with any pixel within this many metres of
        any held-out pixel of any source are dropped from training
        (cc.cross_source_buffer_drop; split.unit_to_unit_buffer_m, 100 in the spec).
      exclude_drone_pluto: drone field polygons and PLUTo cocoa points join the 1 km
        exclusion mask (cc.load_drone_pluto_positives; review A9).
      map_holdout: forest and WorldCover blocks are also drawn inside the held-out cells
        (same samplers, same 1 km positive exclusion, about holdout_frac/(1-holdout_frac)
        of the training draw) and stored as 'forest_bg_holdout' and
        'worldcover_bg_holdout' (+ '_groups' as H3 keys, '_tiles', '_units', '_sources').
        They never enter training (review A10).
      holdout_cells: a fixed set of held-out H3 res-6 cell ids (from holdout_cells.json)
        used instead of drawing them (review A5).
      dedupe_tiles: open each AEF tile box once (cc.distinct_aef_tiles; 29PQJ is a
        duplicate of 29NQJ) and route points in a duplicate box to the canonical tile.

    build_tiles (--build-tiles; for the C1 cost measurement only, the cache is NOT a
    training set): read only these AEF tiles (aef_classifier.BUILD_TILES). Points and
    polygons are routed over all tiles as usual, and whatever lands in another tile is
    treated as outside every tile, so the build reads exactly the pixels a full build reads
    from these tiles (fewer for the bulk forest/WorldCover draws, which keep only the
    embedded points of their AOI-wide draw). Every label-side step (exclusion mask, sampler
    scans, held-out cells) runs in full. The key gets '_t<hash of the tiles>' and the disk check is
    skipped (its estimate is for the full build).

    Memory (C2.4): every extraction is written to a spill directory as soon as it returns
    (COLD-CI pixels polygon by polygon through a cc.RowSink), the training stacks are lazy
    cc.RowStacks over those files, and cc.save_npz_streaming writes the cache from them
    chunk by chunk. The peak is about one source's extraction plus the per-row arrays,
    not twice the cache. Each spill file is freed as soon as the cache no longer needs it
    (cc.release_spill_file). The cache is written as '<key>.npz.tmp', verified (CRCs,
    shapes) and only then renamed (the returned dict then holds '_verified').

    Disk (C2 review): cache_dir (default dataset_cache_dir(embedding), which follows the
    data_paths key 'dataset_cache_dir') and spill_dir (the directory the spill folder
    goes into; default the data_paths key 'spill_dir', else cache_dir). The spill folder
    is '<key>.spill-<host>-<pid>' (the key shortened with a hash past 200 characters,
    _short_name), and '<key>.lock' in cache_dir keeps a second build of the same key
    from starting. Before any extraction, check_build_disk compares the
    estimated cache size (estimate_build_rows x years x dims x 4 bytes) with the free
    space and refuses to start if it is short. On success the spill folder is removed;
    on any failure it is kept and its path logged (files already written into the cache
    may be gone), and a failed verification keeps the '.tmp'. A cache that exists but
    does not load (bad zip, bad header, truncated) is renamed '<name>.bad-<timestamp>' and
    the build stops; it is never deleted or silently rebuilt.

    load_stacks=False returns the cache with the stacks as zero-memory placeholders
    (--build-only). provenance: stored as build_info's 'provenance' (where the held-out
    cells file came from, git hash, host), not in the key.

    'holdout_cell_ids' (sorted object array) and 'build_info_json' (0-d str: seed, where
    the cells came from, the draw parameters, rule counts, exclusion counts, buffer
    drops, CV group counts, 'build_config' and 'cache_key') are stored in every new cache."""
    if region not in ("all", "ghana", "civ"):
        raise ValueError(f"region must be 'all', 'ghana', or 'civ', got {region!r}")
    seed_eff = aef.RANDOM_STATE if seed is None else int(seed)
    # Extractors get a seed only when it differs from their default, so a default run
    # makes exactly the calls it always made.
    sk = None if seed_eff == aef.RANDOM_STATE else seed_eff
    n_forest, n_worldcover = default_map_neg_counts(class_weight, n_forest_neg, n_worldcover_neg)

    if reader is not None:
        embedding = reader.name
    fp = store_fingerprint(embedding, years, reader)
    cache_dir = Path(cache_dir) if cache_dir is not None else dataset_cache_dir(embedding)
    config = build_config(
        years, holdout_frac, forest_source, class_weight, ring_buffer, region,
        coldci_min_background_ha=coldci_min_background_ha,
        score_cssvd_holdout=score_cssvd_holdout, seed=seed_eff, h3_cv_groups=h3_cv_groups,
        cross_source_buffer_m=cross_source_buffer_m, exclude_drone_pluto=exclude_drone_pluto,
        map_holdout=map_holdout, holdout_cells=holdout_cells, dedupe_tiles=dedupe_tiles,
        embedding=embedding, store_fingerprint=fp, coldci_max_polygons=coldci_max_polygons,
        coldci_max_px_per_polygon=coldci_max_px_per_polygon, n_forest_neg=n_forest,
        n_worldcover_neg=n_worldcover, build_tiles=build_tiles,
    )  # fmt: skip
    cache_key = dataset_cache_key_from_config(config, holdout_cells)
    cache_path = cache_dir / (cache_key + ".npz")
    if cache_path.exists():
        return _load_found_cache(cache_path, load_stacks)
    # One build per key at a time; a build that finished while this one waited is used.
    lock = _BuildLock(cache_dir / (cache_key + ".lock"))
    if cache_path.exists():
        lock.release()
        return _load_found_cache(cache_path, load_stacks)
    spill_root = Path(spill_dir) if spill_dir is not None else Path(cc.SPILL_ROOT or cache_dir)
    try:
        return _build_wide_dataset_locked(
            cache_path, spill_root, config, reader, years, holdout_frac, forest_source,
            class_weight, ring_buffer, region, coldci_min_background_ha, score_cssvd_holdout,
            seed_eff=seed_eff, sk=sk, n_forest=n_forest, n_worldcover=n_worldcover, fp=fp,
            h3_cv_groups=h3_cv_groups, cross_source_buffer_m=cross_source_buffer_m,
            exclude_drone_pluto=exclude_drone_pluto, map_holdout=map_holdout,
            holdout_cells=holdout_cells, dedupe_tiles=dedupe_tiles, embedding=embedding,
            coldci_max_polygons=coldci_max_polygons,
            coldci_max_px_per_polygon=coldci_max_px_per_polygon, load_stacks=load_stacks,
            provenance=provenance,
        )  # fmt: skip
    finally:
        lock.release()


def _load_found_cache(cache_path: Path, load_stacks: bool) -> dict:
    """An existing cache, loaded. Only a broken file (bad zip, bad .npy header,
    truncated; np.load reads a file that is no zip at all as a pickle) is caught: it is renamed '<name>.bad-<timestamp>' and the run stops, so
    nothing is deleted and nothing is rebuilt behind the user's back. MemoryError,
    OSError (a share that went away) and the rest propagate with the file untouched."""
    _log(f"Loading cached wide dataset from {cache_path} ...")
    try:
        result = load_dataset_cache(cache_path, stacks=load_stacks)
    except (zipfile.BadZipFile, pickle.UnpicklingError, ValueError, EOFError) as e:
        bad = cache_path.with_name(
            f"{_short_name(cache_path.name, 230)}.bad-{time.strftime('%Y%m%d_%H%M%S')}"
        )
        os.replace(cache_path, bad)
        raise SystemExit(
            f"the dataset cache {cache_path} failed to load ({type(e).__name__}: {e}); it "
            f"was moved to {bad} and nothing was rebuilt. Inspect it, then delete it and "
            "rerun to build a new cache."
        ) from e
    _log(f"  {len(result['cocoa_stack']):,} cocoa + {len(result['background_stack']):,} background")
    if "units" not in result:
        _log(
            "  WARNING: this cache predates unit ids/source tags (I1, I7) -- delete it "
            "and rebuild if polygon-level metrics are needed"
        )
    result["_cache_path"] = np.array(str(cache_path))
    return result


def _build_wide_dataset_locked(
    cache_path: Path,
    spill_root: Path,
    config: dict,
    reader: ce.EmbeddingReader | None,
    years: list[int],
    holdout_frac: float,
    forest_source: str,
    class_weight: str | None,
    ring_buffer: int | None,
    region: str,
    coldci_min_background_ha: float | None,
    score_cssvd_holdout: bool,
    *,
    seed_eff: int,
    sk: int | None,
    n_forest: int,
    n_worldcover: int,
    fp: str | None,
    h3_cv_groups: bool,
    cross_source_buffer_m: float | None,
    exclude_drone_pluto: bool,
    map_holdout: bool,
    holdout_cells: set | None,
    dedupe_tiles: bool,
    embedding: str,
    coldci_max_polygons: int | None,
    coldci_max_px_per_polygon: int | None,
    load_stacks: bool,
    provenance: dict | None,
) -> dict:
    """The build of build_wide_dataset, under the key's lock (see its docstring)."""
    cache_dir = cache_path.parent
    cache_key = cache_path.name.removesuffix(".npz")

    # country_boundary_civ_gha.gpkg's layers are 'civ'/'gha' -- 'ghana' (this
    # script's CLI value, matching the extraction-source name) maps to 'gha'.
    # Scheme v4: region 'all' samples inside the union of both countries.
    if region in ("ghana", "civ"):
        country_geom = cc.load_country_geom("gha" if region == "ghana" else "civ")
    else:
        country_geom = cc.load_study_countries_geom()

    _log(f"Building wide dataset for years={years} (no cache found) ...")
    rule_counts: dict[str, int] = {}
    build_info: dict = {
        "seed": seed_eff,
        "dedupe_tiles": dedupe_tiles,
        "build_config": config,
        "cache_key": cache_key,
        "n_forest_neg": n_forest,
        "n_worldcover_neg": n_worldcover,
        "provenance": provenance or {},
    }
    aef.DEDUPE_TILES = dedupe_tiles
    tiles = cc.distinct_aef_tiles(aef.AEF_TILES) if dedupe_tiles else list(aef.AEF_TILES)
    if config.get("build_tiles"):
        aef.BUILD_TILES = frozenset(config["build_tiles"])
        tiles = [t for t in tiles if t in aef.BUILD_TILES]
        build_info["build_tiles"] = sorted(aef.BUILD_TILES)
        _log(f"  --build-tiles (timing only, not a training set): reads {tiles} only")
    own_reader = reader is None
    if own_reader:
        reader = ce.open_reader(embedding, years, tiles=tiles)
    if list(reader.years) != sorted(years):
        raise ValueError(f"reader years {reader.years} differ from the build years {years}")
    build_info["embedding"] = reader.name
    build_info["n_dims"] = reader.n_dims
    if getattr(reader, "source", None):
        build_info["embedding_source"] = str(reader.source)
    if fp is not None:
        if getattr(reader, "store_fingerprint", fp) != fp:
            raise RuntimeError(
                f"OlmoEarth mirror changed while opening it ({fp} -> {reader.store_fingerprint})"
            )
        build_info["store_fingerprint"] = fp
    if reader.name == "tessera":
        # Kept in the cache so a fit from it (--fit-only) never reads the coverage file.
        build_info["aoi_coverage_per_year"] = ce.tessera_aoi_coverage(years)
    _log(f"  Embedding: {reader.name} ({reader.n_dims} dims per year)")
    row_shape = (len(years), reader.n_dims)
    stem = _short_name(cache_key, 200)
    leftovers = sorted(spill_root.glob(stem + ".spill*")) if spill_root.exists() else []
    if leftovers:
        _log(
            f"  Spill folders of earlier failed builds of this key (not touched; delete by "
            f"hand when no longer needed): {', '.join(str(d) for d in leftovers)}"
        )
    spill_dir = spill_root / f"{stem}.spill-{socket.gethostname()}-{os.getpid()}"
    spill_dir.mkdir(parents=True)
    build_ok = False

    def spill(X: np.ndarray, name: str) -> np.ndarray:
        return cc.spill_array(X, spill_dir / f"{name}.npy")

    def sink(name: str) -> cc.RowSink:
        return cc.RowSink(spill_dir / f"{name}.bin", row_shape)

    t_extract = time.time()
    try:
        use_civ = region in ("all", "civ")
        use_ghana = region in ("all", "ghana")

        # CSSVD is cheap to load (~600 rows), so it's always loaded for the
        # exclusion mask (harmless even for region='ghana' -- it's CIV-only,
        # so it excludes nothing from a Ghana-restricted background scan) --
        # only its use in the holdout scheme and cocoa-positive extraction is
        # region-gated below.
        cssvd = cc.load_cssvd(log_note=" after filter")
        coldci_all = cc.load_coldci() if use_civ else None
        if use_ghana:
            cc.guard_mirror_read("the Ghana farms and points")
        coldci_cocoa_seed = (
            coldci_all[coldci_all["class"] == "cocoa"].reset_index(drop=True) if use_civ else None
        )
        coldci_bg_seed = (
            coldci_all[coldci_all["class"] == "background"].reset_index(drop=True)
            if use_civ
            else None
        )
        ghana_farms_for_excl = (
            gpd.read_file(aef.GHANA_COCOA_GPKG, layer="cocoa_farms") if use_ghana else None
        )
        ghana_other_seed = (
            gpd.read_file(aef.GHANA_COCOA_GPKG, layer="other_land_uses") if use_ghana else None
        )
        est_rows = estimate_build_rows(
            coldci=coldci_all, ghana_farms=ghana_farms_for_excl, ghana_points=ghana_other_seed,
            cssvd=cssvd if use_civ else None, n_forest=n_forest, n_worldcover=n_worldcover,
            holdout_frac=holdout_frac, map_holdout=map_holdout,
            coldci_max_polygons=coldci_max_polygons,
            coldci_max_px_per_polygon=coldci_max_px_per_polygon,
        )  # fmt: skip
        est_bytes = est_rows * (len(years) * reader.n_dims * 4 + EST_ROW_OVERHEAD_BYTES)
        _log(f"  Estimated rows: {est_rows:,}")
        if config.get("build_tiles"):
            _log("  Disk check skipped (--build-tiles: the estimate is for the full build)")
        else:
            build_info["disk_check"] = check_build_disk(est_bytes, cache_dir, spill_dir)
            build_info["disk_check"]["est_rows"] = est_rows

        excl_geoms = []
        if use_ghana:
            excl_geoms.append(ghana_farms_for_excl.geometry)
        if use_civ:
            excl_geoms.append(coldci_cocoa_seed.geometry)
        if exclude_drone_pluto:
            extra_pos, extra_counts = cc.load_drone_pluto_positives()
            build_info["exclusion_extra_positives"] = extra_counts
            if len(extra_pos) > 0:
                excl_geoms.append(extra_pos)
        excl_positives = pd.concat(excl_geoms, ignore_index=True)
        excl_pos = cc.build_exclusion(
            cssvd, extra_geoms=gpd.GeoSeries(excl_positives, crs="EPSG:4326")
        )

        holdout_sources: dict[str, tuple] = {}
        if use_civ:
            holdout_sources["cssvd"] = (cssvd.geometry.y.values, cssvd.geometry.x.values)
        if use_ghana:
            ghana_cent_utm = ghana_farms_for_excl.geometry.to_crs(cc.UTM_CRS).centroid
            ghana_cent_wgs = gpd.GeoSeries(ghana_cent_utm, crs=cc.UTM_CRS).to_crs("EPSG:4326")
            holdout_sources["ghana_cocoa"] = (ghana_cent_wgs.y.values, ghana_cent_wgs.x.values)
            holdout_sources["ghana_other_land_uses"] = (
                ghana_other_seed.geometry.y.values,
                ghana_other_seed.geometry.x.values,
            )
        if use_civ:
            coldci_cocoa_cent = cc.utm_centroid(coldci_cocoa_seed)
            coldci_bg_cent = cc.utm_centroid(coldci_bg_seed)
            holdout_sources["coldci_cocoa"] = (
                coldci_cocoa_cent.y.values,
                coldci_cocoa_cent.x.values,
            )
            holdout_sources["coldci_background"] = (
                coldci_bg_cent.y.values,
                coldci_bg_cent.x.values,
            )
        h3_res = aef.GHANA_HOLDOUT_H3_RESOLUTION
        if holdout_cells is not None:
            holdout_tile_ids = set(holdout_cells)
            shared_diag = cc.holdout_cells_diagnostics(holdout_sources, holdout_tile_ids, h3_res)
            build_info["holdout_cells_source"] = "read"
            _log(
                f"  Held-out cells read from file: {len(holdout_tile_ids)} cells, "
                f"{shared_diag['n_holdout_tiles_with_points']} of them hold points of this run"
            )
        else:
            holdout_tile_ids, shared_diag = cc.compute_shared_holdout_tiles(
                holdout_sources,
                holdout_frac=holdout_frac,
                h3_resolution=h3_res,
                seed=seed_eff,
            )
            build_info["holdout_cells_source"] = "drawn"
        build_info["holdout_params"] = {
            "h3_resolution": h3_res,
            "holdout_frac": holdout_frac,
            "seed": seed_eff,
            "region": region,
            "sources": list(holdout_sources),
            "diagnostics": shared_diag,
        }
        _log(
            f"  Shared holdout tiles: {shared_diag['n_holdout_tiles']}/{shared_diag['n_tiles_combined']} "
            f"({shared_diag['achieved_holdout_frac_combined'] * 100:.1f}% combined) -- "
            + ", ".join(
                f"{k}={v['achieved_holdout_frac'] * 100:.1f}%"
                for k, v in shared_diag["per_dataset"].items()
            )
        )
        holdout_geom = cc.holdout_tiles_geometry(holdout_tile_ids)
        excl = excl_pos.union(holdout_geom)

        f64 = np.array([], dtype=np.float64)
        cocoa = _Rows(row_shape)
        background = _Rows(row_shape)
        unit_attrs: list[dict] = []
        cssvd_holdout_set = None
        # Per-pixel lon/lat of every held-out set, for the cross-source unit buffer.
        held_coords: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cssvd_group_by = "tile" if h3_cv_groups else "plot"
        coldci_caps = {
            "max_polygons": coldci_max_polygons,
            "max_px_per_polygon": coldci_max_px_per_polygon,
        }

        if use_civ:
            m_tr: dict = {}
            m_ho: dict = {}
            cssvd_train_X, cssvd_train_groups, cs_t_xs, cs_t_ys = aef.extract_cssvd_multiyear(
                cssvd,
                reader,
                holdout=False,
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                group_by=cssvd_group_by,
                meta_out=m_tr,
            )
            cssvd_hold_X, cssvd_hold_groups, cs_h_xs, cs_h_ys = aef.extract_cssvd_multiyear(
                cssvd,
                reader,
                holdout=True,
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                # Scored held-out plots are keyed by H3 cell (cssvd_tile_<cell>) so the
                # cluster bootstrap in rq1_eval.py can use them; plots that go back into
                # training are grouped like the training plots.
                group_by="tile" if score_cssvd_holdout else cssvd_group_by,
                meta_out=m_ho,
            )
            cssvd_train_X = spill(cssvd_train_X, "cssvd_train")
            cssvd_hold_X = spill(cssvd_hold_X, "cssvd_holdout")
            cocoa.add(cssvd_train_X, cssvd_train_groups, m_tr["units"], m_tr["sources"],
                      cs_t_xs, cs_t_ys)  # fmt: skip
            if score_cssvd_holdout:
                cssvd_holdout_set = {
                    "cssvd_cocoa_holdout": cssvd_hold_X,
                    "cssvd_cocoa_holdout_groups": cssvd_hold_groups,
                    "cssvd_cocoa_holdout_tiles": aef._tile_for_points(cs_h_xs, cs_h_ys),
                    "cssvd_cocoa_holdout_units": m_ho["units"],
                    "cssvd_cocoa_holdout_sources": m_ho["sources"],
                }
                held_coords["cssvd_cocoa_holdout"] = (cs_h_xs, cs_h_ys)
                _log(
                    f"  --score-cssvd-holdout: {len(set(m_ho['units'].tolist())):,} held-out "
                    f"CSSVD plots ({len(cssvd_hold_X):,} px) moved from training to the "
                    f"held-out set; {len(set(m_tr['units'].tolist())):,} plots "
                    f"({len(cssvd_train_X):,} px) stay in training"
                )
            else:
                cocoa.add(cssvd_hold_X, cssvd_hold_groups, m_ho["units"], m_ho["sources"],
                          cs_h_xs, cs_h_ys)  # fmt: skip

        bulk_group_by = "tile" if h3_cv_groups else "block"
        m_forest: dict = {}
        m_wc: dict = {}

        def outside_heldout(name: str, X, groups, xs, ys, weights, meta: dict) -> tuple:
            """Rule (scheme v4): a bulk forest or WorldCover TRAINING row whose own H3
            res-6 cell is one of the held-out cells is dropped. The samplers' exclusion test
            is planar on the cell polygons, so a pixel on a cell edge can pass it while its
            H3 cell (the unit of the split) is held out; the held-out map-derived block
            applies the same per-pixel check the other way round. The count goes to
            rule_counts['<name>_train_in_heldout_cell_dropped'].

            The Horvitz-Thompson weights (population / sample size of the row's stratum;
            only --class-weight stratified uses them) are rescaled within each stratum by
            n_before / n_after, so each stratum still sums to its population. A stratum is
            the set of rows with the same weight value (one value per WorldCover class, one
            for the forest draw); two strata that happen to share a value are rescaled
            together."""
            if len(X) == 0:
                return X, groups, xs, ys, weights
            cells = cc.h3_groups(xs, ys, prefix="c", h3_resolution=h3_res)
            keep = np.array([g[2:] not in holdout_tile_ids for g in cells.tolist()], dtype=bool)
            rule_counts[f"{name}_train_in_heldout_cell_dropped"] = int((~keep).sum())
            if keep.all():
                return X, groups, xs, ys, weights
            _log(f"  {name}: {int((~keep).sum()):,} px inside a held-out H3 cell dropped")
            for k in ("units", "sources", "forty_class"):
                if k in meta:
                    meta[k] = np.asarray(meta[k])[keep]
            weights = np.asarray(weights, dtype=np.float64)
            w_kept = weights[keep].copy()
            for v in np.unique(weights):
                n_before = int((weights == v).sum())
                in_kept = w_kept == v
                if in_kept.any():
                    w_kept[in_kept] = v * n_before / int(in_kept.sum())
            return X[keep], groups[keep], xs[keep], ys[keep], w_kept

        def draw_forest(rdr, n: int, meta: dict) -> tuple:
            return aef.extract_forest_background_multiyear(
                n,
                excl,
                rdr,
                forest_source=forest_source,
                group_by=bulk_group_by,
                country_geom=country_geom,
                meta_out=meta,
                seed=sk,
            )

        def draw_worldcover(rdr, meta: dict) -> tuple:
            return aef.extract_worldcover_background_multiyear(
                n_worldcover,
                excl,
                rdr,
                country_geom=country_geom,
                meta_out=meta,
                group_by=bulk_group_by,
                seed=sk,
            )

        def draw_map_holdout(rdr) -> tuple:
            ratio = holdout_frac / (1.0 - holdout_frac)
            return extract_map_holdout(
                n_target=max(1, round(n_forest * ratio)),
                n_target_worldcover=max(1, round(n_worldcover * ratio)),
                excl_pos=excl_pos,
                holdout_tile_ids=holdout_tile_ids,
                holdout_geom=holdout_geom,
                reader=rdr,
                forest_source=forest_source,
                country_geom=country_geom,
                seed=sk,
            )

        # The map-derived draws (training forest and WorldCover, held-out blocks) read in
        # one pass: recorded first with the same seeds, read together, then replayed.
        # AEF only for now: the TESSERA / OlmoEarth point reads are not yet checked to give
        # the same values for one big call as for several.
        points_reader = ce.PointBatcher(reader)
        if BATCH_MAP_POINTS and isinstance(reader, ce.AefReader) and points_reader.mode == "record":
            _log("Point batch: recording the map-derived draws (values discarded) ...")
            draw_forest(points_reader, n_forest, {})
            draw_worldcover(points_reader, {})
            if map_holdout:
                draw_map_holdout(points_reader)
            points_reader.read(spill_dir / "map_points.npy")
            _log("Point batch: the draws again, with the values")
        else:
            points_reader.drop()

        forest_stack, forest_groups, f_xs, f_ys, forest_weights = draw_forest(
            points_reader, n_forest, m_forest
        )
        forest_stack, forest_groups, f_xs, f_ys, forest_weights = outside_heldout(
            "forest", forest_stack, forest_groups, f_xs, f_ys, forest_weights, m_forest
        )
        forest_stack = spill(forest_stack, "forest_train")
        worldcover_stack, worldcover_groups, w_xs, w_ys, worldcover_weights = draw_worldcover(
            points_reader, m_wc
        )

        if len(worldcover_stack) > 0:
            worldcover_stack, worldcover_groups, w_xs, w_ys, worldcover_weights = outside_heldout(
                "worldcover",
                worldcover_stack,
                worldcover_groups,
                w_xs,
                w_ys,
                worldcover_weights,
                m_wc,
            )  # fmt: skip
            worldcover_stack = spill(worldcover_stack, "worldcover_train")
        else:
            m_forest = {}
            reader.coverage_stats.drop("forest/train")  # the first draw is discarded
            forest_stack, forest_groups, f_xs, f_ys, forest_weights = draw_forest(
                points_reader, n_forest + n_worldcover, m_forest
            )
            forest_stack, forest_groups, f_xs, f_ys, forest_weights = outside_heldout(
                "forest", forest_stack, forest_groups, f_xs, f_ys, forest_weights, m_forest
            )
            forest_stack = spill(forest_stack, "forest_train_fallback")
        background.add(forest_stack, forest_groups, m_forest["units"], m_forest["sources"],
                       f_xs, f_ys, forest_weights, m_forest.get("forty_class"))  # fmt: skip
        background.add(worldcover_stack, worldcover_groups, m_wc.get("units", ()),
                       m_wc.get("sources", ()), w_xs, w_ys, worldcover_weights)  # fmt: skip
        del forest_stack, worldcover_stack

        if use_ghana:
            m: dict = {}
            gh_cocoa, gh_cocoa_groups, g_xs, g_ys = aef.extract_ghana_cocoa_multiyear(
                reader,
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                meta_out=m,
            )
            unit_attrs += m["attrs"]
            cocoa.add(spill(gh_cocoa, "ghana_cocoa_train"), gh_cocoa_groups, m["units"],
                      m["sources"], g_xs, g_ys)  # fmt: skip
            del gh_cocoa

        if use_civ:
            m = {}
            coldci_cocoa, coldci_cocoa_groups, c_xs, c_ys = aef.extract_coldci_multiyear(
                coldci_all,
                reader,
                class_filter="cocoa",
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                meta_out=m,
                seed=sk,
                sink=sink("coldci_cocoa_train"),
                **coldci_caps,
            )
            unit_attrs += m["attrs"]
            cocoa.add(coldci_cocoa, coldci_cocoa_groups, m["units"], m["sources"], c_xs, c_ys)

        if use_ghana:
            m = {}
            gh_bg, gh_bg_groups, g_xs, g_ys = aef.extract_ghana_background_multiyear(
                reader,
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                meta_out=m,
            )
            unit_attrs += m["attrs"]
            background.add(spill(gh_bg, "ghana_bg_train"), gh_bg_groups, m["units"],
                           m["sources"], g_xs, g_ys)  # fmt: skip
            del gh_bg

        if use_civ:
            m = {}
            coldci_bg, coldci_bg_groups, c_xs, c_ys = aef.extract_coldci_multiyear(
                coldci_all,
                reader,
                class_filter="background",
                holdout_frac=holdout_frac,
                holdout_tile_ids=holdout_tile_ids,
                ring_buffer=ring_buffer,
                min_background_ha=coldci_min_background_ha,
                meta_out=m,
                seed=sk,
                sink=sink("coldci_bg_train"),
                **coldci_caps,
            )
            rule_counts["coldci_bg_train_small_dropped"] = m["n_small_dropped"]
            unit_attrs += m["attrs"]
            background.add(coldci_bg, coldci_bg_groups, m["units"], m["sources"], c_xs, c_ys)

        _log("Extracting Ghana/COLD-CI held-out sets (temporal-generalization eval) ...")
        empty_holdout = np.zeros((0, len(years), reader.n_dims), dtype=np.float32)
        empty_groups = np.array([], dtype=object)
        holdout_meta: dict[str, dict] = {}
        if use_ghana:
            holdout_meta["ghana_cocoa_holdout"] = m_gc = {}
            holdout_meta["ghana_bg_holdout"] = m_gb = {}
            ghana_cocoa_holdout, ghana_cocoa_holdout_groups, gh_c_xs, gh_c_ys = (
                aef.extract_ghana_cocoa_multiyear(
                    reader,
                    holdout=True,
                    holdout_frac=holdout_frac,
                    holdout_tile_ids=holdout_tile_ids,
                    ring_buffer=ring_buffer,
                    meta_out=m_gc,
                )
            )
            ghana_cocoa_holdout = spill(ghana_cocoa_holdout, "ghana_cocoa_holdout")
            ghana_bg_holdout, ghana_bg_holdout_groups, gh_b_xs, gh_b_ys = (
                aef.extract_ghana_background_multiyear(
                    reader,
                    holdout=True,
                    holdout_frac=holdout_frac,
                    holdout_tile_ids=holdout_tile_ids,
                    ring_buffer=ring_buffer,
                    meta_out=m_gb,
                )
            )
            ghana_bg_holdout = spill(ghana_bg_holdout, "ghana_bg_holdout")
            unit_attrs += m_gc["attrs"] + m_gb["attrs"]
            # The extractors' xs/ys are per-pixel lon/lat -- resolve them to AEF
            # tiles the same way the extractors route farms (_tile_for_points).
            ghana_cocoa_holdout_tiles = aef._tile_for_points(gh_c_xs, gh_c_ys)
            ghana_bg_holdout_tiles = aef._tile_for_points(gh_b_xs, gh_b_ys)
            held_coords["ghana_cocoa_holdout"] = (gh_c_xs, gh_c_ys)
            held_coords["ghana_bg_holdout"] = (gh_b_xs, gh_b_ys)
        else:
            ghana_cocoa_holdout, ghana_bg_holdout = empty_holdout, empty_holdout
            ghana_cocoa_holdout_groups = ghana_bg_holdout_groups = empty_groups
            ghana_cocoa_holdout_tiles = ghana_bg_holdout_tiles = empty_groups

        if use_civ:
            holdout_meta["coldci_cocoa_holdout"] = m_cc = {}
            holdout_meta["coldci_bg_holdout"] = m_cb = {}
            coldci_cocoa_holdout, coldci_cocoa_holdout_groups, cd_c_xs, cd_c_ys = (
                aef.extract_coldci_multiyear(
                    coldci_all,
                    reader,
                    class_filter="cocoa",
                    holdout=True,
                    holdout_frac=holdout_frac,
                    holdout_tile_ids=holdout_tile_ids,
                    ring_buffer=ring_buffer,
                    meta_out=m_cc,
                    seed=sk,
                    sink=sink("coldci_cocoa_holdout"),
                    **coldci_caps,
                )
            )
            coldci_bg_holdout, coldci_bg_holdout_groups, cd_b_xs, cd_b_ys = (
                aef.extract_coldci_multiyear(
                    coldci_all,
                    reader,
                    class_filter="background",
                    holdout=True,
                    holdout_frac=holdout_frac,
                    holdout_tile_ids=holdout_tile_ids,
                    ring_buffer=ring_buffer,
                    min_background_ha=coldci_min_background_ha,
                    meta_out=m_cb,
                    seed=sk,
                    sink=sink("coldci_bg_holdout"),
                    **coldci_caps,
                )
            )
            rule_counts["coldci_bg_holdout_small_dropped"] = m_cb["n_small_dropped"]
            unit_attrs += m_cc["attrs"] + m_cb["attrs"]
            coldci_cocoa_holdout_tiles = aef._tile_for_points(cd_c_xs, cd_c_ys)
            coldci_bg_holdout_tiles = aef._tile_for_points(cd_b_xs, cd_b_ys)
            held_coords["coldci_cocoa_holdout"] = (cd_c_xs, cd_c_ys)
            held_coords["coldci_bg_holdout"] = (cd_b_xs, cd_b_ys)
        else:
            coldci_cocoa_holdout, coldci_bg_holdout = empty_holdout, empty_holdout
            coldci_cocoa_holdout_groups = coldci_bg_holdout_groups = empty_groups
            coldci_cocoa_holdout_tiles = coldci_bg_holdout_tiles = empty_groups

        map_holdout_sets: dict[str, np.ndarray] = {}
        if map_holdout:
            map_holdout_sets, map_coords = draw_map_holdout(points_reader)
            for key in MAP_HOLDOUT_SET_KEYS:
                map_holdout_sets[key] = spill(map_holdout_sets[key], key)
            held_coords.update(map_coords)
        build_info["point_batch"] = {
            "draws_recorded": len(points_reader._calls),
            "draws_replayed": points_reader.n_replayed,
            "direct_reads": points_reader.n_direct,
        }
        points_reader.drop()
        build_info["extract_seconds"] = round(time.time() - t_extract, 1)
        _log(f"  Extraction ({reader.name}) took {build_info['extract_seconds']:.0f} s")

        # Training rows are selected (cross-source buffer, --class-weight none trim) as
        # row indices into the source-ordered concatenation; the stacks are never copied.
        n_cocoa_all, n_bg_all = len(cocoa), len(background)
        rows_c = np.arange(n_cocoa_all)
        rows_b = np.arange(n_bg_all)
        cocoa_units, cocoa_sources = cocoa.cat("units"), cocoa.cat("sources")
        background_units, background_sources = background.cat("units"), background.cat("sources")
        if cross_source_buffer_m is not None:
            train_xs = np.concatenate([cocoa.cat("xs"), background.cat("xs")])
            train_ys = np.concatenate([cocoa.cat("ys"), background.cat("ys")])
            train_units = np.concatenate([cocoa_units, background_units])
            train_sources = np.concatenate([cocoa_sources, background_sources])
            assert len(train_xs) == len(train_units), "training coordinates out of step with units"
            held_x = np.concatenate([c[0] for c in held_coords.values()] or [f64])
            held_y = np.concatenate([c[1] for c in held_coords.values()] or [f64])
            drop = cc.cross_source_buffer_drop(
                train_xs, train_ys, train_units, held_x, held_y, cross_source_buffer_m
            )
            buffer_counts = {}
            for src_tag in sorted(set(train_sources.tolist())):
                in_src = train_sources == src_tag
                buffer_counts[src_tag] = {
                    "units_dropped": len(set(train_units[in_src & drop].tolist())),
                    "units_before": len(set(train_units[in_src].tolist())),
                    "px_dropped": int((in_src & drop).sum()),
                    "px_before": int(in_src.sum()),
                }
            build_info["cross_source_buffer"] = {
                "buffer_m": cross_source_buffer_m,
                "n_heldout_px": len(held_x),
                "per_source": buffer_counts,
            }
            _log(
                f"  Cross-source unit buffer ({cross_source_buffer_m:g} m to {len(held_x):,} held-out "
                "px of every source), training units dropped per source: "
                + ", ".join(
                    f"{k}={v['units_dropped']:,}/{v['units_before']:,} ({v['px_dropped']:,} px)"
                    for k, v in buffer_counts.items()
                )
            )
            rows_c = rows_c[~drop[:n_cocoa_all]]
            rows_b = rows_b[~drop[n_cocoa_all:]]
            del train_xs, train_ys, train_units, train_sources, drop

        if class_weight is None:
            n_bal = min(len(rows_c), len(rows_b))
            rng = np.random.default_rng(seed_eff)
            rows_c = rows_c[rng.choice(len(rows_c), n_bal, replace=False)]
            rows_b = rows_b[rng.choice(len(rows_b), n_bal, replace=False)]
            _log(f"  Balanced dataset: {n_bal:,} positives + {n_bal:,} negatives")

        groups = np.concatenate([cocoa.cat("groups")[rows_c], background.cat("groups")[rows_b]])
        units = np.concatenate([cocoa_units[rows_c], background_units[rows_b]])
        sources = np.concatenate([cocoa_sources[rows_c], background_sources[rows_b]])
        forty_class = np.concatenate(
            [np.full(len(rows_c), -1, dtype=np.int8), background.cat("forty_class")[rows_b]]
        )
        background_weights = background.cat("weights")[rows_b]
        assert len(units) == len(sources) == len(groups) == len(forty_class), (
            "unit ids out of step with groups"
        )
        n_groups_before = len(set(groups.tolist()))
        cv_group_counts = {"unified": h3_cv_groups, "n_groups_before": n_groups_before}
        if h3_cv_groups:
            groups = cc.unify_h3_groups(groups)
            n_not_h3 = int(sum(not str(g).startswith("h3_") for g in set(groups.tolist())))
            cv_group_counts.update(
                {"n_groups_after": len(set(groups.tolist())), "n_groups_not_h3": n_not_h3}
            )
            _log(
                f"  CV groups unified on H3 res-{aef.GHANA_HOLDOUT_H3_RESOLUTION} cells: "
                f"{n_groups_before:,} per-source groups -> {cv_group_counts['n_groups_after']:,} "
                f"cell groups ({n_not_h3} groups not on an H3 cell)"
            )
        else:
            cv_group_counts["n_groups_after"] = n_groups_before
        build_info["cv_group_counts"] = cv_group_counts
        build_info["rule_counts"] = rule_counts

        result = {
            "cocoa_stack": cocoa.stack(rows_c),
            "background_stack": background.stack(rows_b),
            "groups": groups,
            "background_weights": background_weights,
            "ghana_cocoa_holdout": ghana_cocoa_holdout,
            "ghana_bg_holdout": ghana_bg_holdout,
            "coldci_cocoa_holdout": coldci_cocoa_holdout,
            "coldci_bg_holdout": coldci_bg_holdout,
            # Per-sample H3 group key / AEF tile id of each held-out set -- only used
            # for main()'s holdout_coverage. Absent from caches built before these were
            # added, so main() reads them defensively.
            "ghana_cocoa_holdout_groups": ghana_cocoa_holdout_groups,
            "ghana_bg_holdout_groups": ghana_bg_holdout_groups,
            "coldci_cocoa_holdout_groups": coldci_cocoa_holdout_groups,
            "coldci_bg_holdout_groups": coldci_bg_holdout_groups,
            "ghana_cocoa_holdout_tiles": ghana_cocoa_holdout_tiles,
            "ghana_bg_holdout_tiles": ghana_bg_holdout_tiles,
            "coldci_cocoa_holdout_tiles": coldci_cocoa_holdout_tiles,
            "coldci_bg_holdout_tiles": coldci_bg_holdout_tiles,
            # I1/I7: unit id and source tag per row, aligned with the groups arrays above.
            "units": units,
            "sources": sources,
            # C2.1: ForTy argmax class per training row (-1 = not a forest row).
            "forty_class": forty_class,
            # I7/I12: the held-out cells and how this cache was built.
            "holdout_cell_ids": np.array(sorted(holdout_tile_ids), dtype=object),
            "build_info_json": np.array(json.dumps(build_info, default=_json_default)),
            # I11: the reader's coverage counters per source and split.
            "coverage_stats_json": np.array(json.dumps(reader.coverage_stats.to_dict())),
        }
        for key in HOLDOUT_SET_KEYS:
            meta = holdout_meta.get(key)
            for field in ("units", "sources"):
                result[f"{key}_{field}"] = meta[field] if meta is not None else empty_groups
        if cssvd_holdout_set is not None:
            result.update(cssvd_holdout_set)
        result.update(map_holdout_sets)
        # I6: per-unit side table (Ghana and COLD-CI units), one record per unit id that has
        # pixels in the cache (the --class-weight none trim can remove a unit from training).
        cached_units = set(units.tolist())
        for k in result:
            if k.endswith("_units"):
                cached_units |= set(result[k].tolist())
        attrs_by_unit = {
            rec["unit_id"]: rec for rec in unit_attrs if rec["unit_id"] in cached_units
        }
        result["unit_attrs_json"] = np.array(json.dumps(list(attrs_by_unit.values())))
        if coldci_min_background_ha is not None:
            _log(
                f"  Small-patch rule ({coldci_min_background_ha} ha): COLD-CI background polygons "
                f"dropped from training {rule_counts.get('coldci_bg_train_small_dropped', 0):,}, "
                f"from the held-out set {rule_counts.get('coldci_bg_holdout_small_dropped', 0):,}"
            )
        extra_sets = (("cssvd_cocoa_holdout",) if cssvd_holdout_set else ()) + (
            MAP_HOLDOUT_SET_KEYS if map_holdout_sets else ()
        )
        _log(
            f"  Unit ids: {len(set(units.tolist())):,} training units, "
            + ", ".join(
                f"{k.removesuffix('_holdout')}={len(set(result[k + '_units'].tolist())):,}"
                for k in HOLDOUT_SET_KEYS + extra_sets
            )
            + f" held-out units; {len(attrs_by_unit):,} units in the attribute table"
        )
        expected = {k: tuple(v.shape) for k, v in result.items()}
        cc.save_npz_streaming(
            cache_path, result, expected=expected,
            release=lambda a: cc.release_spill_file(a, spill_dir),
        )  # fmt: skip
        del result
        build_ok = True
        _log(f"  Cached wide dataset to {cache_path} (verified)")
    finally:
        if own_reader:
            reader.close()
        if build_ok:
            shutil.rmtree(spill_dir, ignore_errors=True)
        elif spill_dir.exists() and not any(spill_dir.iterdir()):
            spill_dir.rmdir()  # nothing extracted yet (e.g. the disk preflight refused)
        elif spill_dir.exists():
            _log(
                f"  Build failed: spill folder kept at {spill_dir} (files already written "
                "into the cache are gone from it); delete it by hand when done"
            )
    result = load_dataset_cache(cache_path, stacks=load_stacks)
    result["_cache_path"] = np.array(str(cache_path))
    result["_verified"] = np.array(True)
    return result


def derive_olmo64_cache(src: str | Path, cache_dir: str | Path | None = None) -> Path:
    """The 64-dim OlmoEarth cache sliced from a 128-dim one (A5b, C2.3): every 3-D
    embedding member streams [..., :64] through cc.RowStack / cc.save_npz_streaming, every
    other member is copied, and build_info's build_config says embedding 'olmo64' (n_dims
    64, 'derived_from' records the source). The file goes under the exact v4 key that
    build_wide_dataset computes for --embedding olmo64 with the source's options (same
    years, rules, held-out cells and mirror fingerprint), in cache_dir (default
    dataset_cache_dir('olmo64')), so a later --embedding olmo64 run finds it instead of
    extracting. OlmoReader's olmo64 is that same prefix of the 128 dims. Verified before
    it gets its name; an existing target is refused. No mirror is read."""
    src = cc.remap_path(src)
    info = read_cache_build_info(src)
    cfg = dict(info.get("build_config") or {})
    if cfg.get("dataset_scheme") != DATASET_SCHEME_VERSION:
        raise SystemExit(
            f"--derive-olmo64-from: {src} is not a scheme {DATASET_SCHEME_VERSION} cache"
        )
    if cfg.get("embedding") != "olmo" or int(info.get("n_dims", 0)) != ce.N_DIMS["olmo"]:
        raise SystemExit(
            f"--derive-olmo64-from: {src} is not a {ce.N_DIMS['olmo']}-dim OlmoEarth cache "
            f"(embedding {cfg.get('embedding')!r}, n_dims {info.get('n_dims')!r})"
        )
    n64 = ce.N_DIMS["olmo64"]
    shapes = cc.npz_member_shapes(src)
    cells = None
    if cfg.get("holdout_cells_read"):
        with np.load(src, allow_pickle=True) as z:
            cells = set(z["holdout_cell_ids"].tolist())
    if dataset_cache_key_from_config(cfg, cells) != info.get("cache_key"):
        raise SystemExit(f"--derive-olmo64-from: {src}'s build_config does not give its key")
    cfg["embedding"] = "olmo64"
    key = dataset_cache_key_from_config(cfg, cells)
    out_dir = Path(cache_dir) if cache_dir is not None else dataset_cache_dir("olmo64")
    dest = out_dir / (key + ".npz")
    if dest.exists():
        raise SystemExit(f"--derive-olmo64-from: {dest} exists already")
    out_dir.mkdir(parents=True, exist_ok=True)
    new_info = dict(info)
    new_info.update(
        build_config=cfg,
        cache_key=key,
        embedding="olmo64",
        n_dims=n64,
        derived_from={"path": str(src), "cache_key": info.get("cache_key"), "dims": [0, n64]},
    )
    arrays: dict = {}
    expected: dict = {}
    with np.load(src, allow_pickle=True) as z:
        for k in z.files:
            shape, dtype = shapes[k]
            if k == "build_info_json":
                arrays[k] = np.array(json.dumps(new_info, default=_json_default))
            elif len(shape) == 3 and dtype != "object" and shape[2] == ce.N_DIMS["olmo"]:
                mm = cc.npz_member_memmap(src, k)
                part = (mm if mm is not None else z[k])[:, :, :n64]
                arrays[k] = cc.RowStack([part])
            else:
                arrays[k] = z[k]
            expected[k] = tuple(arrays[k].shape)
    _log(f"Deriving the {n64}-dim OlmoEarth cache {dest.name} from {src} ...")
    cc.save_npz_streaming(dest, arrays, expected=expected)
    _log(f"  written and verified: {dest}")
    return dest


def _json_default(o: object) -> object:
    """json.dumps fallback for numpy values in the build info."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def extract_map_holdout(
    n_target: int,
    excl_pos,
    holdout_tile_ids: set,
    holdout_geom,
    reader: ce.EmbeddingReader,
    forest_source: str,
    country_geom=None,
    seed: int | None = None,
    n_target_worldcover: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Held-out map-derived background (review A10, protocol.table_layout third block):
    forest and WorldCover pixels drawn inside the held-out cells with the training
    samplers, the 1 km exclusion around positives still applied. The samplers' inclusion
    test is planar on the cell polygons; every pixel is then checked against its own H3
    cell and dropped if that cell is not held out, so each row lies in a held-out cell by
    the same definition the split uses. n_target: the forest draw; n_target_worldcover:
    the WorldCover draw (default n_target).

    Returns ({'forest_bg_holdout': stack, '..._groups': H3 keys, '..._tiles', '..._units',
    '..._sources', 'forest_bg_holdout_forty_class' (ForTy argmax class per row), same
    without the class for 'worldcover_bg_holdout'}, {set key: (lon, lat)})."""
    incl = holdout_geom if country_geom is None else holdout_geom.intersection(country_geom)
    h3_res = aef.GHANA_HOLDOUT_H3_RESOLUTION
    out: dict[str, np.ndarray] = {}
    coords: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    _log(f"Sampling held-out map-derived background inside {len(holdout_tile_ids)} held-out cells")
    m_f: dict = {}
    f_X, _, f_xs, f_ys, _ = aef.extract_forest_background_multiyear(
        n_target,
        excl_pos,
        reader,
        forest_source=forest_source,
        group_by="tile",
        country_geom=incl,
        meta_out=m_f,
        seed=seed,
        split="holdout",
    )
    m_w: dict = {}
    w_X, _, w_xs, w_ys, _ = aef.extract_worldcover_background_multiyear(
        n_target if n_target_worldcover is None else n_target_worldcover,
        excl_pos,
        reader,
        country_geom=incl,
        meta_out=m_w,
        group_by="tile",
        seed=seed,
        split="holdout",
    )
    for key, prefix, X, xs, ys, meta in (
        ("forest_bg_holdout", "forest_tile", f_X, f_xs, f_ys, m_f),
        ("worldcover_bg_holdout", "worldcover_tile", w_X, w_xs, w_ys, m_w),
    ):
        groups = cc.h3_groups(xs, ys, prefix=prefix, h3_resolution=h3_res)
        inside = np.array(
            [g.rsplit("_", 1)[-1] in holdout_tile_ids for g in groups.tolist()], dtype=bool
        )
        if (~inside).any():
            _log(
                f"  {key}: {int((~inside).sum()):,} px on a cell edge outside the held-out cells dropped"
            )
        X, groups, xs, ys = X[inside], groups[inside], xs[inside], ys[inside]
        units = np.asarray(meta.get("units", np.array([], dtype=object)), dtype=object)[inside]
        srcs_ = np.asarray(meta.get("sources", np.array([], dtype=object)), dtype=object)[inside]
        out[key] = X
        out[f"{key}_groups"] = groups
        out[f"{key}_tiles"] = (
            aef._tile_for_points(xs, ys) if len(xs) else np.array([], dtype=object)
        )
        out[f"{key}_units"] = units
        out[f"{key}_sources"] = srcs_
        if key == "forest_bg_holdout":
            fc = meta.get("forty_class")
            fc = np.full(len(inside), -1, dtype=np.int8) if fc is None else np.asarray(fc)
            out[f"{key}_forty_class"] = fc[inside].astype(np.int8)
        coords[key] = (xs, ys)
        _log(
            f"  {key}: {len(X):,} px in {len(set(groups.tolist())):,} held-out cells, "
            f"{len(set(units.tolist())):,} block units"
        )
    return out, coords


def eval_holdout(
    pipe, X_cocoa: np.ndarray, X_background: np.ndarray, threshold: float, label: str
) -> dict | None:
    if len(X_cocoa) == 0 or len(X_background) == 0:
        _log(f"    WARNING: {label} has no positives or no negatives -- skipping eval")
        return None
    X = np.concatenate([X_cocoa, X_background], axis=0)
    y = np.concatenate([np.ones(len(X_cocoa)), np.zeros(len(X_background))]).astype(int)
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    auroc = roc_auc_score(y, proba)
    auprc = average_precision_score(y, proba)
    f1 = f1_score(y, pred)
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    _log(
        f"    {label}: AUROC={auroc:.4f} AUPRC={auprc:.4f} F1={f1:.4f} P={precision:.4f} "
        f"R={recall:.4f} n_pos={len(X_cocoa):,} n_neg={len(X_background):,}"
    )
    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "n_pos": len(X_cocoa),
        "n_neg": len(X_background),
    }


def eval_positives_only(pipe, X_cocoa: np.ndarray, threshold: float, label: str) -> dict | None:
    """Pixel detection rate on a positives-only held-out set (CSSVD plots have no
    background class): fraction of pixels at or above the threshold, plus the mean
    probability. Polygon-level scoring belongs to the evaluation module."""
    if len(X_cocoa) == 0:
        _log(f"    WARNING: {label} has no samples -- skipping eval")
        return None
    proba = pipe.predict_proba(X_cocoa)[:, 1]
    recall = float((proba >= threshold).mean())
    _log(
        f"    {label}: R={recall:.4f} mean_p={float(proba.mean()):.4f} n_pos={len(X_cocoa):,} "
        "(positives only)"
    )
    return {"recall": recall, "mean_proba": float(proba.mean()), "n_pos": len(X_cocoa)}


def eval_negatives_only(
    pipe, X_background: np.ndarray, threshold: float, label: str
) -> dict | None:
    """Commission on a negatives-only held-out set (the map-derived forest and WorldCover
    blocks, --map-holdout): fraction of pixels at or above the threshold (the pixel FPR),
    plus the mean probability. Polygon-level scoring belongs to the evaluation module."""
    if len(X_background) == 0:
        _log(f"    WARNING: {label} has no samples -- skipping eval")
        return None
    proba = pipe.predict_proba(X_background)[:, 1]
    fpr = float((proba >= threshold).mean())
    _log(
        f"    {label}: FPR={fpr:.4f} mean_p={float(proba.mean()):.4f} "
        f"n_neg={len(X_background):,} (negatives only, map-derived)"
    )
    return {"fpr": fpr, "mean_proba": float(proba.mean()), "n_neg": len(X_background)}


def holdout_coverage(data: dict) -> dict[str, dict | None]:
    """Per held-out set: sample count and how many distinct H3 cells (the group
    keys) and AEF tiles it spans. A set is None when the dataset cache predates
    the cached holdout group keys (n_samples alone isn't worth reporting then)."""
    cov: dict[str, dict | None] = {}
    sets = [
        ("ghana_cocoa", "ghana_cocoa_holdout"),
        ("ghana_bg", "ghana_bg_holdout"),
        ("coldci_cocoa", "coldci_cocoa_holdout"),
        ("coldci_bg", "coldci_bg_holdout"),
    ]
    if "cssvd_cocoa_holdout" in data:
        sets.append(("cssvd_cocoa", "cssvd_cocoa_holdout"))
    sets.extend((k.removesuffix("_holdout"), k) for k in MAP_HOLDOUT_SET_KEYS if k in data)
    for name, stack_key in sets:
        groups = data.get(f"{stack_key}_groups")
        if groups is None:
            cov[name] = None
            continue
        entry = {"n_samples": len(data[stack_key]), "n_h3_cells": len(set(groups.tolist()))}
        units = data.get(f"{stack_key}_units")
        if units is not None:
            entry["n_units"] = len(set(units.tolist()))
        tiles = data.get(f"{stack_key}_tiles")
        if tiles is not None:
            entry["n_tiles"] = len({t for t in tiles.tolist() if t})
        cov[name] = entry
    return cov


def coverage_from_cache(data: dict) -> dict:
    """Units and kept pixels per source and split, from the cache arrays alone: the
    'extraction_from_cache' fallback of the coverage block for a cache built before the
    reader counters existed (the B1 AEF cache). Requested pixels are unknown there."""
    out: dict[str, dict] = {}
    units, sources = data.get("units"), data.get("sources")
    if units is not None and sources is not None:
        for src in sorted(set(sources.tolist())):
            m = sources == src
            out[f"{src}/train"] = {"n_units": len(set(units[m].tolist())), "n_px": int(m.sum())}
    for key in (*HOLDOUT_SET_KEYS, "cssvd_cocoa_holdout", *MAP_HOLDOUT_SET_KEYS):
        u = data.get(f"{key}_units")
        if u is None or key not in data:
            continue
        out[f"{key.removesuffix('_holdout')}/holdout"] = {
            "n_units": len(set(u.tolist())),
            "n_px": len(data[key]),
        }
    return out


def point_classes(data: dict) -> dict[str, str]:
    """Ghana point unit id -> CLASS, from the cache's unit_attrs_json (empty without it)."""
    raw = data.get("unit_attrs_json")
    if raw is None:
        return {}
    recs = json.loads(str(np.asarray(raw).item()))
    return {r["unit_id"]: r["CLASS"] for r in recs if "CLASS" in r}


def train_class_drop(
    y: np.ndarray,
    units: np.ndarray,
    sources: np.ndarray,
    point_cls: dict[str, str],
    classes: list[str],
) -> tuple[np.ndarray, dict]:
    """--drop-train-classes: the keep mask of the training rows and the drop counts.

    Rows are named as rq1_eval.pixel_classes names held-out pixels: 'cocoa' for every
    positive, the Ghana point CLASS as cc.class_slug ('galamsey'), 'background' for
    COLD-CI background, else the source tag ('forest', 'worldcover'). `classes` is matched
    after cc.class_slug, so 'Galamsey' and 'galamsey' are the same. Refuses 'cocoa' (every
    positive), a name that matches no training row, and a drop that leaves one class."""
    want = sorted({cc.class_slug(c) for c in classes})
    if "cocoa" in want:
        raise SystemExit("--drop-train-classes: 'cocoa' would drop every positive")
    y = np.asarray(y)
    neg = np.flatnonzero(y == 0)
    src_codes, src_names = pd.factorize(np.asarray(sources, dtype=object)[neg])
    drop = np.zeros(len(y), dtype=bool)
    seen: set[str] = set()
    counts = {c: {"rows": 0, "units": 0} for c in want}
    for code, src in enumerate(src_names.tolist()):
        rows = neg[src_codes == code]
        if src == "ghana_point":
            u_codes, u_names = pd.factorize(np.asarray(units, dtype=object)[rows])
            u_cls = np.array(
                [cc.class_slug(point_cls.get(str(u)) or "ghana_point") for u in u_names],
                dtype=object,
            )
            row_cls = u_cls[u_codes]
        else:
            row_cls = np.full(len(rows), "background" if src == "coldci" else str(src), object)
        seen |= set(row_cls.tolist())
        for c in want:
            m = row_cls == c
            if m.any():
                drop[rows[m]] = True
                counts[c]["rows"] += int(m.sum())
                counts[c]["units"] += len(set(np.asarray(units, dtype=object)[rows[m]].tolist()))
    empty = [c for c in want if counts[c]["rows"] == 0]
    if empty:
        raise SystemExit(
            f"--drop-train-classes: {empty} match no training row (background classes: "
            f"{sorted(seen)})"
        )
    keep = ~drop
    if not (keep & (y == 0)).any():
        raise SystemExit("--drop-train-classes: no background row would be left")
    return keep, {
        "classes": want,
        "per_class": counts,
        "rows_before": len(y),
        "rows_after": int(keep.sum()),
    }


def adjust_reference_shares(
    ref_shares: dict[str, dict[str, float]], y: np.ndarray, sources: np.ndarray, keep: np.ndarray
) -> dict[str, dict[str, float]]:
    """--weighting b1-shares under --drop-train-classes: each source's reference share
    times the kept fraction of its rows in that class, i.e. the composition as if the
    dropped rows had never been there (cc.b1_share_weights renormalises within the class).
    Every kept row then keeps its no-drop weight up to the class-level mean-1 factor."""
    out: dict[str, dict[str, float]] = {}
    sources = np.asarray(sources, dtype=object)
    for c, cname in cc.BINARY_CLASS_NAMES.items():
        ref = ref_shares.get(cname, {})
        m = np.asarray(y) == c
        srcs, n_before = np.unique(sources[m].astype(str), return_counts=True)
        n_kept = {s: int((keep[m] & (sources[m].astype(str) == s)).sum()) for s in srcs}
        before = dict(zip(srcs.tolist(), n_before.tolist(), strict=True))
        out[cname] = {
            s: v * (n_kept[s] / before[s] if s in before else 1.0) for s, v in ref.items()
        }
    return out


def apply_train_drop(data: dict, keep: np.ndarray) -> list[np.ndarray | None]:
    """Filter the per-row training arrays of `data` (in place) by `keep` (cocoa rows then
    background rows). Returns the rows argument of StackedRows for the two stacks: the
    stacks themselves are never copied."""
    n_c = len(data["cocoa_stack"])
    if len(keep) != n_c + len(data["background_stack"]):
        raise ValueError("keep mask out of step with the training stacks")
    for k in ("groups", "units", "sources", "forty_class"):
        if k in data:
            data[k] = np.asarray(data[k])[keep]
    data["background_weights"] = np.asarray(data["background_weights"])[keep[n_c:]]
    return [None if keep[:n_c].all() else np.flatnonzero(keep[:n_c]),
            None if keep[n_c:].all() else np.flatnonzero(keep[n_c:])]  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Year-window sweep for the binary AEF cocoa classifier")
    p.add_argument(
        "--embedding",
        choices=ce.EMBEDDINGS,
        default="aef",
        help="I11: the embedding product the pixels are read from (compass_embeddings): 'aef' "
        "(default, the GeoTIFF tiles), 'tessera' (the local TESSERA v1.1 dClimate mirror, "
        "128 dims per year), 'olmo' / 'olmo64' (the local OlmoEarth v1.3 mirror, 128 dims or "
        "the 64-dim prefix). Runs and the dataset cache go under data/tessera for TESSERA, "
        "data/olmo for OlmoEarth; "
        "pass the AEF B1 holdout_cells.json with --holdout-cells so both products hold out "
        "the same cells.",
    )
    p.add_argument(
        "--windows",
        default=None,
        help="comma list of 'startyear-endyear' inclusive ranges (default: "
        f"{','.join(DEFAULT_WINDOWS)}; with --spec-b1 {','.join(SPEC_B1_WINDOWS)})",
    )
    p.add_argument(
        "--years",
        default=None,
        help="comma list of AEF years the wide dataset is built/cached with (default: "
        f"{'-'.join(str(y) for y in DEFAULT_YEARS)}; with --spec-b1 "
        f"{'-'.join(str(y) for y in SPEC_B1_YEARS)}). Every --windows range AND its shifted "
        "eval window must be a subset -- validated up front.",
    )
    p.add_argument("--forest-source", choices=aef.FOREST_SOURCES, default="forty2020")
    p.add_argument("--cv", choices=["grouped", "random"], default="grouped")
    p.add_argument(
        "--class-weight",
        choices=["balanced", "stratified", "none"],
        default="balanced",
        help="Default 'balanced' (standard for binary), matching aef_classifier.py. "
        "'none' restores this script's old default (1:1 trim, no class weighting).",
    )
    p.add_argument(
        "--holdout-frac",
        type=float,
        default=0.20,
        help="target fraction held out by cc.spatial_holdout_mask -- default 0.20 (80/20 "
        "split), matching aef_classifier.py's current default; pass 0.10 to reproduce the "
        "earlier 90/10 check.",
    )
    p.add_argument("--ring-buffer", type=int, default=None)
    p.add_argument(
        "--region",
        choices=["all", "ghana", "civ"],
        default="all",
        help="'all' (default): combined model, unchanged behavior. 'ghana': Ghana farms/"
        "other-land-uses only, no CSSVD/COLD-CI. 'civ': CSSVD+COLD-CI only, no Ghana. "
        "Background sampling is restricted to the region's own country polygon.",
    )
    p.add_argument(
        "--coldci-min-background-ha",
        type=float,
        default=None,
        help="small-patch rule (experiments.yaml I10): drop COLD-CI background polygons "
        "smaller than this many hectares (area in the polygon's own UTM zone) from training "
        "and held-out extraction. Default: keep all (current behaviour); the spec value is "
        "0.25.",
    )
    p.add_argument(
        "--score-cssvd-holdout",
        action="store_true",
        help="I10: held-out CSSVD plots leave training and are extracted as their own held-out "
        "set (positives only, scored as pixel detection rate). Default off: held-out CSSVD "
        "plots stay in training, as in every run so far.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed of every random draw in the sweep (holdout cells, bulk negative samplers, "
        "COLD-CI caps, the --class-weight none trim, CV folds, the heads' random_state). "
        f"Default {cc.RANDOM_STATE} (cc.RANDOM_STATE, so old runs reproduce); --spec-b1 sets 0.",
    )
    p.add_argument(
        "--h3-cv-groups",
        action="store_true",
        help="I12/A4: group CSSVD, forest and WorldCover training rows by H3 res-6 cell and "
        "unify every source's CV groups on the cell (cc.unify_h3_groups), so cocoa and "
        "background pixels of one cell share a fold. Default off (per-plot / 2 km groups).",
    )
    p.add_argument(
        "--holdout-cells",
        type=Path,
        default=None,
        help="I7/A5: read the held-out H3 cells from this holdout_cells.json (as written into "
        "a B1 run folder) and use them everywhere instead of drawing them. Its sha256 goes "
        "into run_config.json. Default: draw the cells (and write holdout_cells.json).",
    )
    p.add_argument(
        "--cross-source-buffer-m",
        type=float,
        default=None,
        help="I12/B1: drop training units of any source with a pixel within this many metres "
        "of a held-out pixel of any source (spec split.unit_to_unit_buffer_m: 100). Default "
        "off: the 100 m buffer applies within each source only.",
    )
    p.add_argument(
        "--exclude-drone-pluto",
        action="store_true",
        help="I12/A9: drone field polygons and PLUTo cocoa points join the 1 km exclusion "
        "mask (data_paths keys drone_rois_gpkg, pluto_gpkg; a missing file is skipped). Default off.",
    )
    p.add_argument(
        "--map-holdout",
        action="store_true",
        help="I12/A10: also draw forest and WorldCover blocks inside the held-out cells and "
        "score them as a third, map-derived block (FPR at t*). Never used in training. "
        "Default off.",
    )
    p.add_argument(
        "--dedupe-tiles",
        action="store_true",
        help="open each AEF tile box once (29PQJ duplicates 29NQJ, cc.AEF_TILE_DUPLICATES); "
        "points in a duplicate box resolve to the canonical tile. Default off.",
    )
    p.add_argument(
        "--spec-b1",
        action="store_true",
        help="experiments.yaml B1: turns on --h3-cv-groups, --cross-source-buffer-m 100, "
        "--exclude-drone-pluto, --map-holdout, --dedupe-tiles, --coldci-min-background-ha "
        "0.25, --score-cssvd-holdout, --pooled and seed 0, sets --years 2019..2025, "
        f"--windows {','.join(SPEC_B1_WINDOWS)} (unless given) and --n-forest-neg / "
        f"--n-worldcover-neg {SPEC_B1_N_MAP_NEG:,} (unless given), and fails early unless "
        "COLD-CI small patches were dropped, the CSSVD held-out set is non-empty and every "
        "CV group is an H3 cell (it warns instead of failing on CSSVD when the CSSVD plots are "
        "not available).",
    )
    p.add_argument(
        "--coldci-max-polygons",
        type=int,
        default=None,
        help="C2.1: random subsample of at most this many eligible COLD-CI polygons per class "
        "and side of the split. Default: no cap (every eligible polygon; the 5,000 cap of "
        "the runs before 2026-10-28 was set for memory).",
    )
    p.add_argument(
        "--coldci-max-px-per-polygon",
        type=int,
        default=COLDCI_MAX_PX_DEFAULT,
        help="C2.1: random subsample of at most this many pixels per COLD-CI polygon, on both "
        "sides of the split (default %(default)s, so single huge polygons cannot dominate "
        "their CV group; 0 = no cap).",
    )
    p.add_argument(
        "--n-forest-neg",
        type=int,
        default=None,
        help="C2.2: forest negatives drawn for training (the held-out forest block gets "
        "holdout_frac/(1-holdout_frac) of it). Default: half the class-weight cap (250,000); "
        f"--spec-b1: {SPEC_B1_N_MAP_NEG:,}.",
    )
    p.add_argument(
        "--n-worldcover-neg",
        type=int,
        default=None,
        help="C2.2: WorldCover negatives drawn for training, as --n-forest-neg.",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="directory of the dataset cache this run builds or finds (default: the data_paths "
        "key dataset_cache_dir/<product>, else data/<product>/_dataset_cache). On a host with "
        "a small disk, point it (and --spill-dir) to a share; a build refuses to start when "
        "the estimated cache (twice it when the spill shares the filesystem) does not fit.",
    )
    p.add_argument(
        "--spill-dir",
        type=Path,
        default=None,
        help="directory the build's spill folder goes into (default: the data_paths key "
        "spill_dir, else the cache directory).",
    )
    p.add_argument(
        "--derive-olmo64-from",
        type=Path,
        default=None,
        help="A5b: write the 64-dim OlmoEarth cache sliced from this 128-dim OlmoEarth cache "
        "under the key an --embedding olmo64 run with the same options looks for (in "
        "--cache-dir, default the olmo64 cache directory), verify it and stop. No mirror is read.",
    )
    p.add_argument(
        "--weighting",
        choices=["none", "b1-shares"],
        default="none",
        help="C2.6/C4: per-row source weights in every fit. 'none' (default) leaves the fits "
        "as they were. 'b1-shares' (needs --weighting-reference, --class-weight balanced): "
        "within each class every source gets the total weight share it has in the reference "
        "composition (cc.b1_share_weights, as l_ablation.py), multiplied with the balanced "
        "class weights; every threshold is then the F1-max of the weighted F1.",
    )
    p.add_argument(
        "--xgb-params",
        type=Path,
        default=None,
        help="JSON file of XGBoost settings for the xgb head only (e.g. the 'refit_params' of "
        "scripts/xgb_tune.py's best.json: n_estimators, max_depth, learning_rate, subsample, "
        "colsample_bytree, min_child_weight, reg_lambda, gamma, device). The run folder gets "
        "'_xgbtuned'. Default: the fixed settings of compass_models.",
    )
    p.add_argument(
        "--head-seed",
        type=int,
        default=None,
        help="R4 seed replicates (2026-10-30): random_state of the heads only (XGBoost "
        "subsample and column draws, RF bootstrap, MLP init and early-stopping split). The "
        "data draws, CV folds and dataset cache stay those of --seed, so --fit-only accepts "
        "it. The run folder gets '_hs<N>'. Default: --seed.",
    )
    p.add_argument(
        "--weighting-reference",
        type=Path,
        default=None,
        help="the reference composition JSON for --weighting b1-shares (l_ablation.py "
        "--write-reference on the B1 cache).",
    )
    p.add_argument(
        "--drop-train-classes",
        default=None,
        help="comma list of background classes whose training rows are removed before the "
        "CV folds, the weights and every fit, e.g. 'galamsey' (names as rq1_eval's classes, "
        "case-insensitive). The held-out sets stay whole; rq1_eval --drop-classes drops the "
        "class there. Recorded in run_config.json and the run folder name.",
    )
    p.add_argument(
        "--build-only",
        action="store_true",
        help="C2.5: build (or find) the dataset cache, verify it, write run_config.json and "
        "stop before any fit. The stacks are never loaded into RAM.",
    )
    p.add_argument(
        "--build-tiles",
        default=None,
        help="C1 cost measurement only: with --build-only, build from these AEF tiles alone "
        "(comma list, e.g. 29NPH,30NWN,30NYN), to time the build on a sample of the tiles. "
        "The cache gets its own key ('_tiles...') and is not a training set. Default: all.",
    )
    p.add_argument(
        "--fit-only",
        action="store_true",
        help="C2.5: fit from --cache only. Never builds and never deletes the cache; the build "
        "options (years, label rules, seed, store fingerprint ...) come from the cache's "
        "build_config, and an explicit option that contradicts it is refused. Any read of the "
        "embedding mirrors or the negative-sampling rasters fails.",
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="the dataset cache (.npz) for --fit-only; a path recorded on another host is "
        "rewritten by COMPASS_PATH_MAP / data_paths.local.yaml path_map (cc.remap_path).",
    )
    p.add_argument(
        "--models",
        default=None,
        help="comma list of classifier heads from {"
        + ",".join(cm.MODEL_KEYS)
        + "} or 'all' (default: lr only)",
    )
    p.add_argument(
        "--pooled",
        action="store_true",
        help="Also train, per window and head, a pooled single-year model: the window's years "
        "stacked as separate 64-dim samples (each pixel's years share its CV group, so "
        "--cv grouped keeps them in one fold). Evaluated on the held-out sets for every "
        "year in --years separately, and mappable one year at a time via "
        "aef_predict_tile_multiyear.py --apply-years <year>.",
    )
    return p.parse_args(argv)


def resolve_spec_b1(args: argparse.Namespace) -> argparse.Namespace:
    """Apply --spec-b1 and resolve --seed and --windows in place. Explicit values that
    contradict B1 are refused rather than silently overridden; --years, --windows and the
    map-derived negative counts are defaults only (T4 runs B1 with window 2023-2025, the
    tests on two synthetic years)."""
    if args.spec_b1:
        if args.years is None:
            args.years = ",".join(str(y) for y in SPEC_B1_YEARS)
        elif sorted(int(v) for v in args.years.split(",")) != SPEC_B1_YEARS:
            _log(f"  --spec-b1 with --years {args.years} (the B1 years are {SPEC_B1_YEARS})")
        if args.windows is None:
            args.windows = ",".join(SPEC_B1_WINDOWS)
        if args.n_forest_neg is None:
            args.n_forest_neg = SPEC_B1_N_MAP_NEG
        if args.n_worldcover_neg is None:
            args.n_worldcover_neg = SPEC_B1_N_MAP_NEG
        if args.seed not in (None, SPEC_B1_SEED):
            raise SystemExit(f"--spec-b1 fixes seed {SPEC_B1_SEED}; got --seed {args.seed}")
        if args.coldci_min_background_ha not in (None, SPEC_B1_COLDCI_MIN_BG_HA):
            raise SystemExit(
                f"--spec-b1 fixes --coldci-min-background-ha {SPEC_B1_COLDCI_MIN_BG_HA}"
            )
        if args.cross_source_buffer_m not in (None, SPEC_B1_BUFFER_M):
            raise SystemExit(f"--spec-b1 fixes --cross-source-buffer-m {SPEC_B1_BUFFER_M:g}")
        args.seed = SPEC_B1_SEED
        args.coldci_min_background_ha = SPEC_B1_COLDCI_MIN_BG_HA
        args.cross_source_buffer_m = SPEC_B1_BUFFER_M
        args.score_cssvd_holdout = True
        args.pooled = True
        args.h3_cv_groups = True
        args.exclude_drone_pluto = True
        args.map_holdout = True
        args.dedupe_tiles = True
    elif args.seed is None:
        args.seed = cc.RANDOM_STATE
    if args.windows is None:
        args.windows = ",".join(DEFAULT_WINDOWS)
    return args


# Build options of the cache that --fit-only takes from build_config: argparse dest ->
# build_config key. 'years' is compared as a list.
FIT_ONLY_BUILD_OPTIONS = (
    "years",
    "holdout_frac",
    "forest_source",
    "class_weight",
    "ring_buffer",
    "region",
    "coldci_min_background_ha",
    "score_cssvd_holdout",
    "seed",
    "h3_cv_groups",
    "cross_source_buffer_m",
    "exclude_drone_pluto",
    "map_holdout",
    "dedupe_tiles",
    "embedding",
    "coldci_max_polygons",
    "coldci_max_px_per_polygon",
    "n_forest_neg",
    "n_worldcover_neg",
)


def _normalise_build_args(args: argparse.Namespace) -> None:
    """The in-place conversions main applies before using the build options."""
    if args.class_weight == "none":
        args.class_weight = None
    if args.coldci_max_px_per_polygon == 0:
        args.coldci_max_px_per_polygon = None
    if isinstance(args.years, str):
        args.years = sorted(int(v) for v in args.years.split(","))


def resolve_fit_only(args: argparse.Namespace, build_info: dict) -> dict:
    """--fit-only: take every build option from the cache's build_config. An option that
    is not at its default and differs from the cache is refused (a fit must not silently
    run on a dataset built another way). Returns the build_config."""
    cfg = build_info.get("build_config")
    if not cfg:
        raise SystemExit(
            "--fit-only: this cache has no build_config (built before scheme v4); "
            "rebuild it or fit without --fit-only"
        )
    defaults = resolve_spec_b1(parse_args([]))
    _normalise_build_args(defaults)
    _normalise_build_args(args)
    clashes = []
    for name in FIT_ONLY_BUILD_OPTIONS:
        given, cached = getattr(args, name), cfg.get(name)
        if given != getattr(defaults, name) and given != cached:
            clashes.append(f"{name}: given {given!r}, cache {cached!r}")
        setattr(args, name, cached)
    if clashes:
        raise SystemExit(
            "--fit-only: options contradict the cache's build_config: " + "; ".join(clashes)
        )
    return cfg


def check_spec_b1(build_info: dict, data: dict) -> None:
    """B1 asserts (review A12, experiments.yaml base_run.B1.asserts): COLD-CI small
    patches were dropped, the CSSVD held-out set is non-empty, and every training CV
    group is an H3 cell. Raises SystemExit before any model is trained. Without the CSSVD
    plots (not public) an empty CSSVD held-out set only logs a warning."""
    rc = build_info.get("rule_counts", {})
    n_small = int(rc.get("coldci_bg_train_small_dropped", 0)) + int(
        rc.get("coldci_bg_holdout_small_dropped", 0)
    )
    n_cssvd = len(data.get("cssvd_cocoa_holdout", ()))
    gc = build_info.get("cv_group_counts", {})
    _log(
        f"  B1 checks: COLD-CI small patches dropped {n_small:,} (training "
        f"{rc.get('coldci_bg_train_small_dropped', 'n/a')}, held-out "
        f"{rc.get('coldci_bg_holdout_small_dropped', 'n/a')}); CSSVD held-out px {n_cssvd:,}; "
        f"CV groups {gc.get('n_groups_before', 'n/a')} before -> "
        f"{gc.get('n_groups_after', 'n/a')} after unification"
    )
    problems = []
    if n_small == 0:
        problems.append("n_small_dropped == 0 (small-patch rule did nothing)")
    if n_cssvd == 0:
        if cc.CSSVD_PATH is None or not Path(cc.CSSVD_PATH).exists():
            _log("  WARNING: no CSSVD held-out pixels, because the CSSVD plots are not available")
        else:
            problems.append("the CSSVD held-out set is empty")
    if not gc.get("unified") or gc.get("n_groups_not_h3", 1) != 0:
        problems.append(f"CV groups not unified on H3 cells ({gc})")
    if problems:
        raise SystemExit("--spec-b1 check failed: " + "; ".join(problems))


def main(argv: list[str] | None = None) -> None:
    args = resolve_spec_b1(parse_args(argv))
    if args.derive_olmo64_from is not None:
        cc.MIRROR_GUARD = "--derive-olmo64-from"
        derive_olmo64_cache(args.derive_olmo64_from, cache_dir=args.cache_dir)
        return
    weighting_ref = None
    if args.weighting == "b1-shares":
        if args.weighting_reference is None:
            raise SystemExit("--weighting b1-shares needs --weighting-reference <json>")
        if args.class_weight != "balanced":
            raise SystemExit("--weighting b1-shares multiplies with --class-weight balanced only")
        args.weighting_reference = cc.remap_path(args.weighting_reference)
        weighting_ref = json.loads(args.weighting_reference.read_text())
    elif args.weighting_reference is not None:
        raise SystemExit("--weighting-reference needs --weighting b1-shares")
    if args.fit_only and args.build_only:
        raise SystemExit("--build-only and --fit-only exclude each other")
    build_tiles = None
    if args.build_tiles is not None:
        build_tiles = sorted({t.strip() for t in args.build_tiles.split(",") if t.strip()})
        if not args.build_only:
            raise SystemExit("--build-tiles is for timing builds; it needs --build-only")
        if not build_tiles or set(build_tiles) - set(cc.AEF_TILES):
            raise SystemExit(f"--build-tiles: unknown AEF tiles {args.build_tiles!r}")
    drop_classes = None
    if args.drop_train_classes is not None:
        drop_classes = [c.strip() for c in args.drop_train_classes.split(",") if c.strip()]
        if not drop_classes:
            raise SystemExit("--drop-train-classes: give at least one class")
        if args.build_only:
            raise SystemExit("--drop-train-classes acts on the fit; not with --build-only")
        if args.weighting != "b1-shares":
            raise SystemExit(
                "--drop-train-classes needs --weighting b1-shares: only there are the source "
                "shares renormalised over the kept rows (the stratified and unweighted fits "
                "would shift the class composition silently)"
            )
    if args.fit_only != (args.cache is not None):
        raise SystemExit(
            "--fit-only needs --cache <dataset cache .npz>, and --cache needs --fit-only"
        )
    cache_build_info: dict = {}
    if args.fit_only:
        # From here on any read of the mirrors or the sampling rasters raises.
        cc.MIRROR_GUARD = "--fit-only"
        args.cache = cc.remap_path(args.cache)
        if not args.cache.is_file():
            raise SystemExit(f"--fit-only: no dataset cache at {args.cache}")
        cache_build_info = read_cache_build_info(args.cache)
        resolve_fit_only(args, cache_build_info)
        _log(f"--fit-only: build options taken from {args.cache.name}")
    _normalise_build_args(args)
    seed = args.seed
    # Heads get a random_state override only off the default, so default fits are unchanged.
    model_params = None if seed == cc.RANDOM_STATE else {"random_state": seed}
    if args.head_seed is not None:
        model_params = {"random_state": args.head_seed}
    xgb_params = json.loads(args.xgb_params.read_text()) if args.xgb_params else {}

    def params_for(model: str) -> dict | None:
        """The head's overrides: the seed for every head, the tuned settings for xgb."""
        return {**(model_params or {}), **(xgb_params if model == "xgb" else {})} or None

    holdout_cells = None
    holdout_cells_sha = None
    if args.holdout_cells is not None:
        holdout_cells, _, holdout_cells_sha = cc.read_holdout_cells(
            args.holdout_cells, h3_resolution=aef.GHANA_HOLDOUT_H3_RESOLUTION
        )
        _log(
            f"Held-out cells: {len(holdout_cells)} from {args.holdout_cells} "
            f"(sha256 {holdout_cells_sha[:12]}...)"
        )
    windows = [parse_window(w) for w in args.windows.split(",")]
    years = args.years or list(DEFAULT_YEARS)
    for window in windows:
        for w in (window, later_window_same_length(window, years)):
            missing = set(w) - set(years)
            if missing:
                raise SystemExit(
                    f"window {w[0]}-{w[-1]} needs years {sorted(missing)} which are not in "
                    f"--years {years} -- trim --windows or extend --years"
                )
    models_arg = cm.parse_models_arg(args.models)
    cm.validate_model_options(
        models_arg,
        class_weight="balanced" if args.class_weight == "balanced" else None,
        use_sample_weight=args.class_weight == "stratified" or weighting_ref is not None,
    )
    n_forest, n_worldcover = default_map_neg_counts(
        args.class_weight, args.n_forest_neg, args.n_worldcover_neg
    )
    if args.fit_only:
        fp_store = cache_build_info.get("build_config", {}).get("store_fingerprint")
    else:
        fp_store = store_fingerprint(args.embedding, years)
    region_tag = f"{args.region}_" if args.region != "all" else ""
    hs_tag = f"_hs{args.head_seed}" if args.head_seed is not None else ""
    hs_tag += "_xgbtuned" if args.xgb_params else ""
    drop_tag = (
        "_drop-" + "-".join(sorted({cc.class_slug(c) for c in drop_classes}))
        if drop_classes
        else ""
    )
    RUN_DIR = out_root(args.embedding) / (
        "yrwindow_" + region_tag + time.strftime("%Y%m%d_%H%M%S") + hs_tag + drop_tag
    )
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    _log(f"Output directory: {RUN_DIR}")
    # Everything aef_window_eval.py needs to re-locate this run's dataset cache
    # (dataset_cache_key_from_config reads it; 'dataset_cache' is filled in after the build).
    run_config = {
        "embedding": args.embedding,
        "n_dims": ce.N_DIMS[args.embedding],
        "dataset_scheme": DATASET_SCHEME_VERSION,
        "years": years,
        "holdout_frac": args.holdout_frac,
        "forest_source": args.forest_source,
        "class_weight": args.class_weight,
        "ring_buffer": args.ring_buffer,
        "region": args.region,
        "coldci_min_background_ha": args.coldci_min_background_ha,
        "score_cssvd_holdout": args.score_cssvd_holdout,
        "models": models_arg,
        "windows": [f"{w[0]}-{w[-1]}" for w in windows],
        "pooled": args.pooled,
        "threshold_method": "f1",
        "threshold_source": "per model, see metrics.json",
        "seed": seed,
        "head_seed": args.head_seed if args.head_seed is not None else seed,
        "xgb_params": xgb_params or None,
        "spec_b1": args.spec_b1,
        "h3_cv_groups": args.h3_cv_groups,
        "cross_source_buffer_m": args.cross_source_buffer_m,
        "exclude_drone_pluto": args.exclude_drone_pluto,
        "map_holdout": args.map_holdout,
        "dedupe_tiles": args.dedupe_tiles,
        # C2.1/C2.2 (scheme v4): COLD-CI caps (None = no cap) and the map-derived draws.
        "coldci_max_polygons": args.coldci_max_polygons,
        "coldci_max_px_per_polygon": args.coldci_max_px_per_polygon,
        "n_forest_neg": n_forest,
        "n_worldcover_neg": n_worldcover,
        "holdout_cells_path": str(args.holdout_cells) if args.holdout_cells else None,
        "holdout_cells_sha256": holdout_cells_sha,
        # OlmoEarth mirror state (shard keys + sizes); in the dataset cache key. --fit-only
        # takes it from the cache instead of walking the mirror.
        "store_fingerprint": fp_store,
        "build_only": args.build_only,
        "fit_only": args.fit_only,
        # C2.6/C4: per-row source weights of every fit ('none' = as before).
        "weighting": args.weighting,
        "weighting_reference": (
            str(args.weighting_reference) if args.weighting_reference is not None else None
        ),
        "weighting_reference_shares": weighting_ref["shares"] if weighting_ref else None,
        # Sensitivity runs: training rows of these classes removed before CV, weights and
        # fits (None = every row); the counts follow under train_class_drop. Not in the
        # dataset cache key: the cache is the same, only the fit differs.
        "drop_train_classes": (
            sorted({cc.class_slug(c) for c in drop_classes}) if drop_classes else None
        ),
        "host": socket.gethostname(),
    }
    if build_tiles:
        run_config["build_tiles"] = build_tiles  # timing build (C1); absent otherwise
    config_path = RUN_DIR / "run_config.json"
    config_path.write_text(json.dumps(run_config, indent=2))
    _log(
        f"Windows: {[f'{w[0]}-{w[-1]}' for w in windows]}  years={years}  models={models_arg}  "
        f"region={args.region}"
    )

    if args.fit_only:
        _log(f"Loading the dataset cache {args.cache} (never rebuilt or deleted here) ...")
        data = load_dataset_cache(args.cache, mmap=True)
        data["_cache_path"] = np.array(str(args.cache))
        if holdout_cells is None and cache_build_info["build_config"].get("holdout_cells_read"):
            # The cells came from a file at build time: keep its provenance, do not redraw.
            holdout_cells = set(data["holdout_cell_ids"].tolist())
            prov = cache_build_info.get("provenance", {})
            run_config["holdout_cells_path"] = prov.get("holdout_cells_path")
            run_config["holdout_cells_sha256"] = prov.get("holdout_cells_sha256")
        key = dataset_cache_key_from_config(cache_build_info["build_config"], holdout_cells)
        if key != cache_build_info.get("cache_key"):
            raise SystemExit(
                f"--fit-only: the cache's build_config gives key {key}, but it was built as "
                f"{cache_build_info.get('cache_key')} (rules or key logic changed since)"
            )
    else:
        data = build_wide_dataset(
            years,
            args.holdout_frac,
            args.forest_source,
            args.class_weight,
            args.ring_buffer,
            region=args.region,
            coldci_min_background_ha=args.coldci_min_background_ha,
            score_cssvd_holdout=args.score_cssvd_holdout,
            seed=seed,
            h3_cv_groups=args.h3_cv_groups,
            cross_source_buffer_m=args.cross_source_buffer_m,
            exclude_drone_pluto=args.exclude_drone_pluto,
            map_holdout=args.map_holdout,
            holdout_cells=holdout_cells,
            dedupe_tiles=args.dedupe_tiles,
            embedding=args.embedding,
            coldci_max_polygons=args.coldci_max_polygons,
            coldci_max_px_per_polygon=args.coldci_max_px_per_polygon,
            n_forest_neg=n_forest,
            n_worldcover_neg=n_worldcover,
            load_stacks=not args.build_only,
            cache_dir=args.cache_dir,
            spill_dir=args.spill_dir,
            build_tiles=build_tiles,
            provenance={
                "holdout_cells_path": run_config["holdout_cells_path"],
                "holdout_cells_sha256": holdout_cells_sha,
                "git_hash": _git_hash(),
                "host": run_config["host"],
            },
        )
    build_info = (
        json.loads(str(np.asarray(data.pop("build_info_json")).item()))
        if "build_info_json" in data
        else {}
    )
    run_config["dataset_cache"] = str(np.asarray(data.pop("_cache_path", "")).item())
    verified = bool(data.pop("_verified", False))
    if holdout_cells is None and "holdout_cell_ids" in data:
        # I7/A5: persist the drawn cells; later runs pass this file as --holdout-cells.
        params = dict(build_info.get("holdout_params", {}))
        params.update({"git_hash": _git_hash(), "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
        cells_path = RUN_DIR / "holdout_cells.json"
        run_config["holdout_cells_path"] = str(cells_path)
        run_config["holdout_cells_sha256"] = cc.write_holdout_cells(
            cells_path,
            data["holdout_cell_ids"].tolist(),
            h3_resolution=aef.GHANA_HOLDOUT_H3_RESOLUTION,
            params=params,
        )
        _log(f"  Held-out cells written to {cells_path} ({len(data['holdout_cell_ids'])} cells)")
    elif holdout_cells is not None and "holdout_cell_ids" in data:
        if set(data["holdout_cell_ids"].tolist()) != holdout_cells:
            raise SystemExit("the cache's held-out cells differ from --holdout-cells")
    run_config["build_info"] = build_info
    # I11 coverage block (TESSERA path assessment, section 4), both products.
    stats_json = data.pop("coverage_stats_json", None)
    n_dims_built = int(build_info.get("n_dims") or data["cocoa_stack"].shape[2])
    run_config["n_dims"] = n_dims_built
    emb_coverage = ce.coverage_block(
        args.embedding,
        n_dims_built,
        years,
        # every window of the trained lengths inside --years (the forward windows of T1)
        sorted(
            {
                tuple(range(a, a + len(w)))
                for w in windows
                for a in years
                if set(range(a, a + len(w))) <= set(years)
            }
        ),
        json.loads(str(np.asarray(stats_json).item())) if stats_json is not None else None,
        fallback=coverage_from_cache(data) if stats_json is None else None,
        per_year=build_info.get("aoi_coverage_per_year"),
    )
    run_config["coverage"] = emb_coverage
    for key, e in (emb_coverage["extraction"] or {}).items():
        share = e["share_px_embedded_all_years"]
        lost = e.get("share_units_lost_every_pixel")
        _log(
            f"  coverage {key}: {e['n_px_embedded_all_years']:,}/{e['n_px_requested']:,} px "
            f"embedded in all years ({'n/a' if share is None else f'{share:.1%}'})"
            + ("" if lost is None else f", {lost:.1%} of {e['n_units']:,} units lost every pixel")
        )
    config_path.write_text(json.dumps(run_config, indent=2, default=_json_default))
    gc = build_info.get("cv_group_counts")
    if gc:
        _log(
            f"CV groups: {gc['n_groups_before']:,} before, {gc['n_groups_after']:,} after "
            f"unification ({'on' if gc['unified'] else 'off'})"
        )
    if args.spec_b1 and build_tiles:
        _log("  B1 checks skipped (--build-tiles: a timing build of a few tiles)")
    elif args.spec_b1:
        check_spec_b1(build_info, data)
    coverage = holdout_coverage(data)
    _log("Holdout coverage (samples / H3 cells / AEF tiles):")
    for name, cov in coverage.items():
        if cov is None:
            _log(f"  {name}: n/a (dataset cache predates cached holdout group keys)")
        else:
            _log(
                f"  {name}: {cov['n_samples']:,} samples / {cov['n_h3_cells']:,} H3 cells / "
                f"{cov.get('n_tiles', 'n/a')} tiles / {cov.get('n_units', 'n/a')} units"
            )
    if args.build_only:
        cache_file = Path(run_config["dataset_cache"])
        if not verified:  # a cache found on disk; a fresh build was verified when written
            cc.verify_npz(cache_file)
        _log(
            f"--build-only: dataset cache {cache_file} ({cache_file.stat().st_size / 2**30:.1f} "
            f"GiB) verified; no fit. Fit it with --fit-only --cache <path> (same --models, "
            f"--windows); run_config in {RUN_DIR}"
        )
        return
    y_full = np.concatenate(
        [np.ones(len(data["cocoa_stack"])), np.zeros(len(data["background_stack"]))]
    ).astype(int)
    stack_rows = None
    # model_<key>.meta.json of a drop run names the classes; default runs keep their meta
    drop_meta = {"drop_train_classes": run_config["drop_train_classes"]} if drop_classes else {}
    if drop_classes:
        keep, drop_info = train_class_drop(
            y_full, data["units"], data["sources"], point_classes(data), drop_classes
        )
        if weighting_ref is not None:
            # the composition as if the dropped rows had never been there (kept rows keep
            # their no-drop weights up to the within-class renormalisation)
            weighting_ref = {
                **weighting_ref,
                "shares": adjust_reference_shares(
                    weighting_ref["shares"], y_full, data["sources"], keep
                ),
            }
            drop_info["reference_shares_adjusted"] = weighting_ref["shares"]
        stack_rows = apply_train_drop(data, keep)
        y_full = y_full[keep]
        run_config["train_class_drop"] = drop_info
        config_path.write_text(json.dumps(run_config, indent=2, default=_json_default))
        for c, n in drop_info["per_class"].items():
            _log(
                f"  --drop-train-classes: {c}: {n['rows']:,} training rows of {n['units']:,} "
                "units dropped"
            )
        _log(
            f"  Training rows {drop_info['rows_before']:,} -> {drop_info['rows_after']:,} "
            "(held-out sets unchanged)"
        )
    # A view of cocoa then background rows: each window slice is filled from the stacks
    # (memory maps under --fit-only), so the all-year (N, T, D) copy is never made.
    X_raw = StackedRows([data["cocoa_stack"], data["background_stack"]], rows=stack_rows)
    n_dims = int(X_raw.shape[2])  # per year: 64 AEF, 128 TESSERA
    groups = data["groups"]
    sample_weight_full = None
    if args.class_weight == "stratified":
        sample_weight_full = np.concatenate(
            [np.ones(int((y_full == 1).sum())), data["background_weights"]]
        ).astype(np.float64)
    lr_class_weight = None if args.class_weight == "stratified" else args.class_weight
    threshold_weighted = weighting_ref is not None
    if threshold_weighted:
        sample_weight_full = cc.b1_share_weights(
            y_full, np.asarray(data["sources"]), weighting_ref["shares"]
        )
        _log(
            "  --weighting b1-shares: per-row source weights (mean 1 per class, range "
            f"{sample_weight_full.min():.3g}-{sample_weight_full.max():.3g}); thresholds by "
            "weighted F1"
        )
    # X_raw holds the per-class stacks now; drop the dict's references to them.
    del data["cocoa_stack"], data["background_stack"]

    # y_full/groups don't vary per window, so the split assignment doesn't either --
    # compute once, matching aef_multiclass_yearwindow_sweep.py's pattern.
    splits = cc.make_cv_splits(y_full, groups, args.cv, seed=seed, fold_map=None)
    map_keys = [k for k in MAP_HOLDOUT_SET_KEYS if k in data]

    all_results: dict[str, dict] = {}
    pooled_results: dict[str, dict] = {}
    for window in windows:
        window_key = f"{window[0]}-{window[-1]}"
        eval_window = later_window_same_length(window, years)
        eval_window_key = f"{eval_window[0]}-{eval_window[-1]}"
        _log(f"\n{'=' * 60}")
        _log(
            f"Window: {window_key} ({len(window)} years, {len(window) * n_dims} dims) -> shifted eval {eval_window_key}"
        )
        _log("=" * 60)

        X_w = slice_window(X_raw, years, window)

        gh_cocoa_same = slice_window(data["ghana_cocoa_holdout"], years, window)
        gh_bg_same = slice_window(data["ghana_bg_holdout"], years, window)
        coldci_cocoa_same = slice_window(data["coldci_cocoa_holdout"], years, window)
        coldci_bg_same = slice_window(data["coldci_bg_holdout"], years, window)
        shifted = window != eval_window
        gh_cocoa_later = (
            slice_window(data["ghana_cocoa_holdout"], years, eval_window) if shifted else None
        )
        gh_bg_later = (
            slice_window(data["ghana_bg_holdout"], years, eval_window) if shifted else None
        )
        coldci_cocoa_later = (
            slice_window(data["coldci_cocoa_holdout"], years, eval_window) if shifted else None
        )
        coldci_bg_later = (
            slice_window(data["coldci_bg_holdout"], years, eval_window) if shifted else None
        )
        has_cssvd = "cssvd_cocoa_holdout" in data
        cssvd_same = slice_window(data["cssvd_cocoa_holdout"], years, window) if has_cssvd else None
        cssvd_later = (
            slice_window(data["cssvd_cocoa_holdout"], years, eval_window)
            if has_cssvd and shifted
            else None
        )
        map_same = {k: slice_window(data[k], years, window) for k in map_keys}
        map_later = (
            {k: slice_window(data[k], years, eval_window) for k in map_keys} if shifted else {}
        )
        if window is windows[-1] and not args.pooled:
            # Every later read uses the window slices above; dropping the all-year arrays
            # (~8 GB at 6 years) keeps a 32 GB machine below its commit limit.
            del X_raw
            for source in ("ghana_cocoa", "ghana_bg", "coldci_cocoa", "coldci_bg"):
                del data[f"{source}_holdout"]
            data.pop("cssvd_cocoa_holdout", None)
            for k in map_keys:
                data.pop(k, None)

        for model in models_arg:
            result_key = window_key if model == "lr" else f"{window_key}_{model}"
            res = cc.run_cv(
                X_w,
                y_full,
                None,
                splits,
                "f1",
                label=result_key,
                class_weight=lr_class_weight,
                sample_weight=sample_weight_full,
                model=model,
                model_params=params_for(model),
                threshold_weighted=threshold_weighted,
            )
            t = res["selected_threshold"]

            pipe = cc.build_pipeline(None, class_weight=lr_class_weight, model=model)
            if params_for(model):
                pipe.set_params(**{f"clf__{k}": v for k, v in params_for(model).items()})
            if sample_weight_full is not None:
                pipe.fit(X_w, y_full, clf__sample_weight=sample_weight_full)
            else:
                pipe.fit(X_w, y_full)

            model_path = RUN_DIR / f"model_{result_key}.joblib"
            joblib.dump(pipe, model_path)
            meta = {
                "config_key": result_key,
                "mode": "concat",
                "model": model,
                "years": window,
                "n_pca": None,
                "use_tcd": False,
                "use_chm": False,
                "n_features_in": X_w.shape[1],
                "region": args.region,
                "embedding": args.embedding,
                **drop_meta,
            }
            meta_path = RUN_DIR / f"model_{result_key}.meta.json"
            meta_path.write_text(json.dumps(meta, indent=2))
            _log(f"  Model saved to {model_path} (+ {meta_path.name})")

            _log(f"  --- {result_key}: same-window ({window_key}) held-out ---")
            gh_same = eval_holdout(pipe, gh_cocoa_same, gh_bg_same, t, "Ghana")
            coldci_same = eval_holdout(pipe, coldci_cocoa_same, coldci_bg_same, t, "COLD-CI")
            all_same = eval_holdout(
                pipe,
                np.concatenate([gh_cocoa_same, coldci_cocoa_same], axis=0),
                np.concatenate([gh_bg_same, coldci_bg_same], axis=0),
                t,
                "All (Ghana+COLD-CI)",
            )
            cssvd_same_res = (
                eval_positives_only(pipe, cssvd_same, t, "CSSVD") if has_cssvd else None
            )

            gh_later = coldci_later = all_later = cssvd_later_res = None
            if shifted:
                _log(
                    f"  --- {result_key}: shifted-window ({eval_window_key}) held-out, temporal generalization ---"
                )
                gh_later = eval_holdout(pipe, gh_cocoa_later, gh_bg_later, t, "Ghana")
                coldci_later = eval_holdout(pipe, coldci_cocoa_later, coldci_bg_later, t, "COLD-CI")
                all_later = eval_holdout(
                    pipe,
                    np.concatenate([gh_cocoa_later, coldci_cocoa_later], axis=0),
                    np.concatenate([gh_bg_later, coldci_bg_later], axis=0),
                    t,
                    "All (Ghana+COLD-CI)",
                )
                if has_cssvd:
                    cssvd_later_res = eval_positives_only(pipe, cssvd_later, t, "CSSVD")

            all_results[result_key] = {
                "window": window_key,
                "eval_window": eval_window_key if shifted else None,
                "model": model,
                "n_years": len(window),
                "n_dims": len(window) * n_dims,
                "threshold": float(t),
                "threshold_source": res["threshold_source"],
                "oof_threshold": res["oof_threshold"],
                "train_median_threshold": res["train_median_threshold"],
                "cv": {"per_fold": res["per_fold"], "pixel": res["pixel"]},
                "ghana_same_window": gh_same,
                "coldci_same_window": coldci_same,
                "all_same_window": all_same,
                "ghana_shifted_window": gh_later,
                "coldci_shifted_window": coldci_later,
                "all_shifted_window": all_later,
            }
            if has_cssvd:
                # Only with --score-cssvd-holdout, so default runs keep their metrics.json keys.
                all_results[result_key]["cssvd_same_window"] = cssvd_same_res
                all_results[result_key]["cssvd_shifted_window"] = cssvd_later_res
            if map_keys:
                # Third block (protocol.table_layout): map-derived background inside the
                # held-out cells, negatives only, only with --map-holdout.
                block: dict = {}
                for k in map_keys:
                    name = k.removesuffix("_bg_holdout")
                    label = f"{name} (map-derived)"
                    block[f"{name}_same_window"] = eval_negatives_only(pipe, map_same[k], t, label)
                    block[f"{name}_shifted_window"] = (
                        eval_negatives_only(pipe, map_later[k], t, label) if shifted else None
                    )
                all_results[result_key]["map_derived"] = block

        del X_w  # ~17 GB for 22M rows x 3 years; the pooled block builds its own matrix
        if not args.pooled:
            continue

        _log(
            f"\n  Pooled single-year models: {window_key} stacked as {len(window)} x {n_dims}-dim samples"
        )
        n_rep = len(window)
        X_p = pool_window(X_raw, years, window)
        y_p = np.tile(y_full, n_rep)
        groups_p = np.tile(groups, n_rep)
        sw_p = np.tile(sample_weight_full, n_rep) if sample_weight_full is not None else None
        splits_p = cc.make_cv_splits(y_p, groups_p, args.cv, seed=seed, fold_map=None)

        for model in models_arg:
            result_key = f"{window_key}_pooled" + ("" if model == "lr" else f"_{model}")
            res = cc.run_cv(
                X_p,
                y_p,
                None,
                splits_p,
                "f1",
                label=result_key,
                class_weight=lr_class_weight,
                sample_weight=sw_p,
                model=model,
                model_params=params_for(model),
                threshold_weighted=threshold_weighted,
            )
            t = res["selected_threshold"]

            pipe = cc.build_pipeline(None, class_weight=lr_class_weight, model=model)
            if params_for(model):
                pipe.set_params(**{f"clf__{k}": v for k, v in params_for(model).items()})
            if sw_p is not None:
                pipe.fit(X_p, y_p, clf__sample_weight=sw_p)
            else:
                pipe.fit(X_p, y_p)

            model_path = RUN_DIR / f"model_{result_key}.joblib"
            joblib.dump(pipe, model_path)
            meta = {
                "config_key": result_key,
                "mode": "pooled",
                "model": model,
                "years": window,
                "n_pca": None,
                "use_tcd": False,
                "use_chm": False,
                "n_features_in": X_p.shape[1],
                "region": args.region,
                "embedding": args.embedding,
                **drop_meta,
            }
            meta_path = RUN_DIR / f"model_{result_key}.meta.json"
            meta_path.write_text(json.dumps(meta, indent=2))
            _log(f"  Model saved to {model_path} (+ {meta_path.name})")

            _log(f"  --- {result_key}: held-out, per year (threshold fixed at {t:.4f}) ---")
            per_year: dict[str, dict] = {}
            for yr in years:
                _log(f"   {yr}{' (train year)' if yr in window else ''}")
                per_year[str(yr)] = {
                    "ghana": eval_holdout(
                        pipe,
                        year_slice(data["ghana_cocoa_holdout"], years, yr),
                        year_slice(data["ghana_bg_holdout"], years, yr),
                        t,
                        "Ghana",
                    ),
                    "coldci": eval_holdout(
                        pipe,
                        year_slice(data["coldci_cocoa_holdout"], years, yr),
                        year_slice(data["coldci_bg_holdout"], years, yr),
                        t,
                        "COLD-CI",
                    ),
                }
                if map_keys:
                    per_year[str(yr)]["map_derived"] = {
                        k.removesuffix("_bg_holdout"): eval_negatives_only(
                            pipe, year_slice(data[k], years, yr), t, k
                        )
                        for k in map_keys
                    }

            pooled_results[result_key] = {
                "window": window_key,
                "model": model,
                "threshold": float(t),
                "threshold_source": res["threshold_source"],
                "oof_threshold": res["oof_threshold"],
                "train_median_threshold": res["train_median_threshold"],
                "cv": {"per_fold": res["per_fold"], "pixel": res["pixel"]},
                "per_year": per_year,
            }
        del X_p  # before the next window's X_w is built

    _log(f"\n{'=' * 100}")
    _log("COMPARISON TABLE")
    _log("=" * 100)
    _log(
        f"{'window':<12}{'model':<6}{'dims':>6}{'CV AUROC':>10}{'CV F1':>8}"
        f"{'GhanaSame':>11}{'ColdCISame':>10}{'AllSame':>9}"
        f"{'GhanaShift':>12}{'ColdCIShift':>12}{'AllShift':>10}"
    )
    for r in all_results.values():
        cv_auroc = r["cv"]["pixel"]["roc_auc"]["mean"]
        cv_f1 = r["cv"]["pixel"]["f1"]["mean"]
        gh_s = r["ghana_same_window"]["auroc"] if r["ghana_same_window"] else float("nan")
        coldci_s = r["coldci_same_window"]["auroc"] if r["coldci_same_window"] else float("nan")
        gh_sh = r["ghana_shifted_window"]["auroc"] if r["ghana_shifted_window"] else float("nan")
        coldci_sh = (
            r["coldci_shifted_window"]["auroc"] if r["coldci_shifted_window"] else float("nan")
        )
        all_s = r["all_same_window"]["auroc"] if r["all_same_window"] else float("nan")
        all_sh = r["all_shifted_window"]["auroc"] if r["all_shifted_window"] else float("nan")
        _log(
            f"{r['window']:<12}{r['model']:<6}{r['n_dims']:>6}{cv_auroc:>10.4f}{cv_f1:>8.4f}"
            f"{gh_s:>11.4f}{coldci_s:>10.4f}{all_s:>9.4f}"
            f"{gh_sh:>12.4f}{coldci_sh:>12.4f}{all_sh:>10.4f}"
        )

    if pooled_results:
        _log(f"\n{'=' * 100}")
        _log("POOLED SINGLE-YEAR MODELS -- held-out AUROC per year (Ghana / COLD-CI)")
        _log("=" * 100)
        _log(f"{'config':<22}" + "".join(f"{yr:>15}" for yr in years))
        for key, r in pooled_results.items():
            cells = []
            for yr in years:
                py = r["per_year"][str(yr)]
                gh = py["ghana"]["auroc"] if py["ghana"] else float("nan")
                cd = py["coldci"]["auroc"] if py["coldci"] else float("nan")
                cells.append(f"{gh:.3f}/{cd:.3f}")
            _log(f"{key:<22}" + "".join(f"{c:>15}" for c in cells))

    (RUN_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "embedding": args.embedding,
                "n_dims": n_dims,
                "windows": all_results,
                "pooled": pooled_results,
                "holdout_coverage": coverage,
                "coverage": emb_coverage,
            },
            indent=2,
        )
    )
    _log(f"\nDone -- results in {RUN_DIR}")


if __name__ == "__main__":
    main()
