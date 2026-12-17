"""
CoMPASS - shared CV / grouping / threshold / figure utilities.

Used by aef_classifier.py and tessera_classifier.py to implement:
  - grouped cross-validation (plot groups for positives, 2 km blocks for negatives)
  - plot-level aggregated metrics
  - single operating-threshold selection on training folds
  - matched-sample AEF-vs-Tessera fold assignment via a shared group→fold map
  - explained-variance and calibration figures
  - auxiliary single-band raster lookups (raster_lookup_1band), for optional
    extra features like Tree Cover Density (TCD_PATH) or Canopy Height (CHM_PATH)
    alongside AEF embeddings
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import compass_models
import geopandas as gpd
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from rasterio.windows import Window
    from shapely.geometry.base import BaseGeometry

RANDOM_STATE = 42
N_SPLITS = 5
BLOCK_DEG = 0.018  # ~2 km in lon and lat at ~6.7°N


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Data paths (data_paths.yaml + optional gitignored data_paths.local.yaml)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent

# Path prefixes rewritten by remap_path: data_paths.local.yaml's 'path_map' ({old: new}),
# then env COMPASS_PATH_MAP ("old=new;old2=new2"), which wins on the same prefix.
PATH_MAP: dict[str, str] = {}


def load_paths() -> dict[str, Path]:
    """Load data_paths.yaml, merged with an optional gitignored data_paths.local.yaml
    (per-user overrides - see the comment in data_paths.yaml). Relative entries
    resolve against the repo root; an absolute entry (incl. a \\\\server\\share UNC
    path) is used as-is - the mechanism for pointing a dataset at a different
    machine/network location without touching code.
    """
    raw: dict[str, str] = yaml.safe_load(
        (REPO_ROOT / "data_paths.yaml").read_text(encoding="utf-8")
    )
    local_file = REPO_ROOT / "data_paths.local.yaml"
    if local_file.exists():
        raw.update(yaml.safe_load(local_file.read_text(encoding="utf-8")) or {})
    # 'path_map' is a {old prefix: new prefix} table, not a path (see remap_path).
    PATH_MAP.update({str(k): str(v) for k, v in (raw.pop("path_map", None) or {}).items()})

    def _resolve(v: str) -> Path:
        p = Path(v)
        return p if p.is_absolute() else REPO_ROOT / p

    # a key set to null is unset (optional_path / DATA_PATHS.get return None)
    return {
        k: [_resolve(x) for x in v] if isinstance(v, list) else _resolve(v)
        for k, v in raw.items()
        if v is not None
    }


DATA_PATHS = load_paths()


def path_map() -> dict[str, str]:
    """PATH_MAP merged with env COMPASS_PATH_MAP ('old=new' pairs separated by ';')."""
    out = dict(PATH_MAP)
    for pair in os.environ.get("COMPASS_PATH_MAP", "").split(";"):
        if "=" in pair:
            old, new = pair.split("=", 1)
            out[old.strip()] = new.strip()
    return out


def remap_path(p: str | Path | None) -> Path | None:
    """A path recorded on another host (run_config.json's dataset_cache,
    holdout_cells_path, ...) rewritten for this one: the longest matching prefix of
    path_map() is replaced (e.g. COMPASS_PATH_MAP="/old/host/compass=/new/host/compass").
    Paths that match no prefix come back unchanged."""
    if p is None:
        return None
    s = str(p)
    table = path_map()
    for old in sorted(table, key=len, reverse=True):
        prefix = old.rstrip("/")
        if prefix and (s == prefix or s.startswith(prefix + "/")):
            return Path(table[old].rstrip("/") + s[len(prefix) :])
    return Path(s)


# Set by the RQ1 sweep's --fit-only: every reader of the embedding mirrors and of the
# raster maps behind the bulk negatives calls guard_mirror_read first and fails there.
MIRROR_GUARD: str | None = None


def guard_mirror_read(what: str) -> None:
    """Raise when MIRROR_GUARD is set (a fit that must not touch the mirrors)."""
    if MIRROR_GUARD is not None:
        raise RuntimeError(
            f"{MIRROR_GUARD}: tried to read {what}; this process must work from the dataset "
            "cache alone"
        )


def optional_path(key: str) -> Path | None:
    """DATA_PATHS[key], or None when the key is unset (absent or null in data_paths.yaml
    and data_paths.local.yaml). Restricted or unshared inputs (COLD-CI cocoa polygons,
    CSSVD plots, CAPRESSA outlines, drone fields) are optional keys: a script that needs
    one fails at the point of use (require_path), not at import."""
    return DATA_PATHS.get(key)


def require_path(key: str, what: str) -> Path:
    """DATA_PATHS[key], or a clear error naming the key and the data source."""
    p = DATA_PATHS.get(key)
    if p is None or not Path(p).exists():
        raise FileNotFoundError(
            f"{what}: set '{key}' in data_paths.local.yaml (now: {p}); see README.md, "
            "section Data sources"
        )
    return Path(p)


def _opt_str(key: str) -> str | None:
    p = DATA_PATHS.get(key)
    return None if p is None else str(p)


GEM_PATH = _opt_str("gem_forest")  # GEM forest; not a source of the paper's v2 runs
GFC_PATH = _opt_str("gfc2020_path")  # JRC GFC2020 (V3 in the paper, V4 online), 10m
FORTY2020_PATH = _opt_str("forty2020_path")  # ForTy2020 forest typology, 10m, tile mosaic
OSM_CACHE = DATA_PATHS.get("osm_cache", REPO_ROOT / "data" / "osm_urban.gpkg")
WORLDCOVER_DIR = DATA_PATHS["worldcover_dir"]
TESSERA_ROOT = DATA_PATHS.get("tessera_root")  # TESSERA v1 (not used by the paper's runs)
AEF_OUT_ROOT = DATA_PATHS["aef_out_root"]
TESSERA_OUT_ROOT = DATA_PATHS["tessera_out_root"]
OLMO_OUT_ROOT = DATA_PATHS.get("olmo_out_root", REPO_ROOT / "data" / "olmo")
# Optional overrides for the RQ1 sweep's dataset caches and build spill: None keeps
# data/<product>/_dataset_cache and a spill next to the cache.
DATASET_CACHE_ROOT = DATA_PATHS.get("dataset_cache_dir")
SPILL_ROOT = DATA_PATHS.get("spill_dir")
# Roots of the result folders and of the c2_maps map jobs (the folders named in
# paper_srs/results_v2_sources.yaml live below these).
RESULTS_ROOT: Path = DATA_PATHS.get("results_root", REPO_ROOT / "data" / "results")
MAPS_ROOT: Path = DATA_PATHS.get("maps_root", REPO_ROOT / "data" / "maps")
# Threads for the AEF GeoTIFF reads (point lookups and polygon prefetch), each with its own
# file handles. One stream reads a network share at about 25 MB/s.
READ_THREADS = max(1, int(os.environ.get("COMPASS_READ_THREADS", "4")))
COLDCI_BG = DATA_PATHS.get("coldci_bg")  # COLD-CI non-cocoa polygons alone; not read by the v2 runs
# COLD-CI with the cocoa polygons: shared by WRI under a data sharing agreement, not public.
COLDCI_FULL_GPKG = DATA_PATHS.get("coldci_full")
COLDCI_OUT_ROOT = DATA_PATHS.get("coldci_out_root", REPO_ROOT / "data" / "coldci")
TCD_PATH = _opt_str("tcd_path")  # single-tile TCD clip (fallback of e2_shade_strata.py)
CHM_PATH = _opt_str("chm_path")  # canopy height (optional feature, not used by the paper)
GHANA_COCOA_GPKG = DATA_PATHS["ghana_cocoa_gpkg"]
COUNTRY_BOUNDARY_GPKG = DATA_PATHS["country_boundary_gpkg"]
AOI_GPKG: Path = DATA_PATHS.get("aoi_gpkg", REPO_ROOT / "data" / "auxiliary" / "aoi_cocoa.gpkg")
HOLDOUT_CELLS_JSON: Path = DATA_PATHS.get(
    "holdout_cells", REPO_ROOT / "data" / "holdout_cells.json"
)
B1_COMPOSITION_JSON: Path = DATA_PATHS.get(
    "b1_composition", REPO_ROOT / "data" / "b1_composition.json"
)
# CAPRESSA survey plots (CSSVD): personal data of farmers, not shared. When the key is unset
# or the file is missing, load_cssvd returns no plots and logs a warning (numbers then differ
# from the paper's).
CSSVD_PATH = _opt_str("cssvd_gpkg")
# Partner data used only in the 1 km exclusion mask (not shared): the walked CAPRESSA plot
# outlines and the drone survey fields. A missing file is logged and contributes nothing.
POLY273_PATH = _opt_str("capressa_outlines_gpkg")
DRONE_PATH = _opt_str("drone_rois_gpkg")
# PLUTo cocoa points (open, Zenodo), also only in the exclusion mask.
PLUTO_DEFAULT = _opt_str("pluto_gpkg")

# AEF (AlphaEarth Foundations) GeoTIFF directory. Per-machine override goes in
# data_paths.local.yaml's `aef_dir`; COMPASS_AEF_DIR (if set) takes priority over
# that for back-compat with the original env-var-only setup.
AEF_DIR: Path = (
    Path(os.environ["COMPASS_AEF_DIR"])
    if os.environ.get("COMPASS_AEF_DIR")
    else (DATA_PATHS.get("aef_dir") or REPO_ROOT.parent / "deltabit")
)

# Multiple AEF drives (data_paths.local.yaml's `aef_dirs`) -- the AEF
# expansion download outgrew a single drive. AEF_DIR stays first/primary for
# back-compat; extra drives from aef_dirs are searched after it.
AEF_DIRS: list[Path] = [AEF_DIR] + [d for d in (DATA_PATHS.get("aef_dirs") or []) if d != AEF_DIR]


def aef_path(year: int) -> str:
    """Resolve an AEF year's 64-band GeoTIFF across AEF_DIRS, tolerating both
    the clean naming (aef_30NVN_<year>.tif) and the legacy typo'd naming
    (diff_33NVN_aef_<year>.tif - '33NVN' is a known typo for '30NVN', not a
    different tile, see README)."""
    guard_mirror_read(f"the AEF {year} file")
    for base in AEF_DIRS:
        for name in (f"aef_30NVN_{year}.tif", f"diff_33NVN_aef_{year}.tif"):
            candidate = base / name
            if candidate.exists():
                return str(candidate)
    raise FileNotFoundError(f"No AEF file for {year} found in {AEF_DIRS}")


# AOI expansion (2026-08-18, widened again since): originally 5 tiles around
# 30NVN chosen by Ghana point density; widened to the 44 tiles in
# data/aef/aoi_civ_ghana_cocoa.gpkg's aoi_tiles layer (real geometry
# intersection against Ghana + COLD-CI reference data). aef_path()/AEF_YEARS
# above stay 30NVN-only for anything that's intentionally single-tile (CSSVD
# positives, drone fields); AEF_TILES below is for callers that need to
# resolve a point to whichever tile contains it (Ghana positives/negatives,
# COLD-CI positives, negative-coordinate sampling).
AEF_TILES = [
    "29NNH",
    "29NNJ",
    "29NPF",
    "29NPG",
    "29NPH",
    "29NPJ",
    "29NQF",
    "29NQG",
    "29NQH",
    "29NQJ",
    "29NRF",
    "29NRG",
    "29NRH",
    "29NRJ",
    "29PQJ",
    "29PQK",
    "30NSL",
    "30NSM",
    "30NSN",
    "30NTL",
    "30NTM",
    "30NTN",
    "30NUM",
    "30NUN",
    "30NVM",
    "30NVN",
    "30NVP",
    "30NWL",
    "30NWM",
    "30NWN",
    "30NWP",
    "30NXL",
    "30NXM",
    "30NXN",
    "30NXP",
    "30NYM",
    "30NYN",
    "30NYP",
    "30NZN",
    "30NZP",
    "31NAH",
    "31NAJ",
    "31NBH",
    "31NBJ",
]


# MGRS tiles whose AEF files cover the same box as another tile (key -> canonical tile).
# 29PQJ and 29NQJ get the identical box from the AOI gpkg (a Sentinel-2 grid quirk at the
# 8 N latitude band boundary), and their AEF files are byte-identical cuts of it (checked
# in the AEF manifest; the 2022 pair differs by one byte of zstd framing only).
AEF_TILE_DUPLICATES: dict[str, str] = {"29PQJ": "29NQJ"}
_DUPLICATE_LOGGED = False


def distinct_aef_tiles(tiles: list[str] | None = None) -> list[str]:
    """`tiles` (default AEF_TILES) without the duplicate keys of AEF_TILE_DUPLICATES, in
    the original order. Logs the duplicate once per process."""
    global _DUPLICATE_LOGGED
    tiles = list(AEF_TILES if tiles is None else tiles)
    out = [t for t in tiles if t not in AEF_TILE_DUPLICATES]
    if not _DUPLICATE_LOGGED and len(out) < len(tiles):
        _log(
            "  AEF tile duplicates skipped: "
            + ", ".join(f"{k} (same box as {v})" for k, v in AEF_TILE_DUPLICATES.items())
        )
        _DUPLICATE_LOGGED = True
    return out


def canonical_aef_tiles(tile_ids: np.ndarray) -> np.ndarray:
    """Map duplicate tile ids (AEF_TILE_DUPLICATES keys) to their canonical tile; every
    other id, '' included, passes through."""
    out = np.asarray(tile_ids, dtype=object).copy()
    for dup, canon in AEF_TILE_DUPLICATES.items():
        out[out == dup] = canon
    return out


def aef_tile_year_path(tile_id: str, year: int) -> Path | None:
    """Resolve one AEF_TILES entry's GeoTIFF for `year` across AEF_DIRS,
    tolerating 30NVN's legacy typo'd naming (see aef_path()). Returns None -
    rather than raising - callers skip tile/year combos that haven't been
    downloaded yet instead of failing the whole run."""
    guard_mirror_read(f"the AEF tile {tile_id} {year}")
    names = [f"aef_{tile_id}_{year}.tif"]
    if tile_id == "30NVN":
        names.append(f"diff_33NVN_aef_{year}.tif")
    for base in AEF_DIRS:
        for name in names:
            candidate = base / name
            if candidate.exists():
                return candidate
    return None


def aef_tile_bounds() -> dict[str, tuple[float, float, float, float]]:
    """(left, bottom, right, top) WGS84 bounds per AEF_TILES entry, read from
    whichever year is available first. Used to route a point/geometry to its
    containing tile - see aef_classifier.py's _tile_for_points()."""
    import rasterio as rio

    guard_mirror_read("the AEF tile bounds")
    bounds: dict[str, tuple[float, float, float, float]] = {}
    for tile_id in AEF_TILES:
        for year in range(2017, 2026):
            p = aef_tile_year_path(tile_id, year)
            if p is not None:
                with rio.open(p) as src:
                    bounds[tile_id] = tuple(src.bounds)
                break
    return bounds


# ---------------------------------------------------------------------------
# Shared study-area / sampling constants (aef + tessera)
# ---------------------------------------------------------------------------

# Widened 2026-08-18 to the union bbox of AEF_TILES (was 30NVN-only:
# -3.91/-2.91 lon, 6.24/7.24 lat), widened again to the 44-tile AOI so
# forest/WorldCover negative sampling windows cover the full AOI, not just
# the original tile.
TILE_XMIN, TILE_XMAX = -9.00, 1.19  # union of AEF_TILES extent (lon)
TILE_YMIN, TILE_YMAX = 4.51, 9.04  # union of AEF_TILES extent (lat)
FOREST_CLASS = 1  # GEM-Forest integer for forest (verified at runtime)
GFC_FOREST_CLASS = (
    1  # JRC GFC2020 (V3 and V4) integer for forest (binary map: 0=non-forest, 1=forest)
)
# ForTy 2020 v1.0 (Google DeepMind Forest Typology) is a 5-band uint8 stack of quantised
# class probabilities, 0-250 per band, 255 = nodata. Bands 1-5: Primary, Naturally
# Regenerating, Planted (rotation >40 yr), Plantation (rotation <=40 yr, intensively
# managed), Tree crops and agroforestry; "other land" = 250 minus their sum, clipped at 0.
# The categorical map is the argmax over these six classes (forty2020_argmax). Until
# 2026-10-28 the sampler read band 1 as if it were that map and kept the values {1, 2},
# i.e. pixels with a ~0.5 % primary-forest probability.
FORTY2020_CLASSES = (
    "primary",
    "naturally_regenerating",
    "planted",
    "plantation",
    "tree_crops",
    "other_land",
)
FORTY2020_N_BANDS = 5
FORTY2020_NODATA = 255
# Forest negatives (agreed 2026-10-28): the argmax class is Primary (0) or Naturally
# Regenerating (1); the class index is stored per sampled pixel ('forty_class').
FORTY2020_FOREST_CLASSES = (0, 1)
# Rule tag for the dataset cache key; change it when the rule above changes.
FORTY2020_FOREST_RULE = "argmax6_in_primary_natregen"
EXCL_BUFFER_M = 1000  # 1 km exclusion radius in metres (buffering done in UTM)
MIN_AREA_HA = 0.5  # plots below this give too few valid pixels
NEG_OVERSAMPLE = 1.5  # sample 1.5x negatives relative to positives, then trim

# --class-weight balanced: negative sample cap per source, decoupled from positive count
NEG_SAMPLE_CAP_UNRATIOED = 500_000

# --class-weight stratified: negatives drawn small, sample_weight carries the
# representativeness instead (see the aef/tessera classifiers's samplers).
NEG_STRATIFIED_SAMPLE_SIZE = 500_000
UTM_CRS = "EPSG:32630"  # UTM zone 30N - covers the CIV study area

# ESA WorldCover 2021 classes used as secondary background samples - quota-balanced
# in sample_worldcover_background_coords so the far more abundant built-up/water
# classes don't drown out cropland. Shrubland and grassland added 2026-10-28.
WORLDCOVER_NEG_CLASSES = {
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built-up",
    60: "bare/sparse veg",
    80: "water",
}


_COUNTRY_GEOM_CACHE: dict[str, object] = {}


def load_country_geom(country: str):
    """Ghana/Côte d'Ivoire admin-0 boundary (Natural Earth 10m, EPSG:4326), as a single
    (Multi)Polygon. `country`: 'civ' or 'gha' -- matches COUNTRY_BOUNDARY_GPKG's layer
    names. Cached per-process since prediction calls this once per tile."""
    if country not in _COUNTRY_GEOM_CACHE:
        guard_mirror_read(f"the country boundary {country}")
        gdf = gpd.read_file(COUNTRY_BOUNDARY_GPKG, layer=country)
        _COUNTRY_GEOM_CACHE[country] = gdf.geometry.union_all()
    return _COUNTRY_GEOM_CACHE[country]


# The two study countries: every map-derived negative (forest, WorldCover) is drawn inside
# their union, whatever --region is (agreed 2026-10-28; the tile boxes reach into Liberia,
# Guinea and Togo). Rule tag for the dataset cache key.
STUDY_COUNTRIES = ("civ", "gha")
COUNTRY_MASK_RULE = "civ+gha"


def load_study_countries_geom():
    """Union of the Côte d'Ivoire and Ghana boundaries (load_country_geom), prepared for
    the samplers' vectorised point-in-polygon tests."""
    import shapely

    if "study" not in _COUNTRY_GEOM_CACHE:
        geom = shapely.union_all([load_country_geom(c) for c in STUDY_COUNTRIES])
        shapely.prepare(geom)
        _COUNTRY_GEOM_CACHE["study"] = geom
    return _COUNTRY_GEOM_CACHE["study"]


def forty2020_argmax(block: np.ndarray) -> np.ndarray:
    """(5, h, w) ForTy 2020 uint8 probabilities -> (h, w) uint8 class index over the six
    classes of FORTY2020_CLASSES (0 primary ... 5 other land), 255 where any band is
    nodata. Ties go to the lower index, as np.argmax over the six would: primary (0)
    beats naturally regenerating (1) on a tie, and every forest band beats other land
    (5), which wins only when it is strictly larger than every band. So a pixel split
    evenly between primary and regenerating forest counts as primary, and one split
    evenly between forest and other land counts as forest (a forest negative)."""
    if block.ndim != 3 or block.shape[0] != FORTY2020_N_BANDS:
        raise ValueError(
            f"ForTy 2020 needs a ({FORTY2020_N_BANDS}, h, w) block, got shape {block.shape}"
        )
    nodata = (block == FORTY2020_NODATA).any(axis=0)
    am = block.argmax(axis=0).astype(np.uint8)
    top = block.max(axis=0).astype(np.int16)
    other = np.clip(250 - block.sum(axis=0, dtype=np.int16), 0, 250)
    am[other > top] = 5
    am[nodata] = 255
    return am


def restrict_scan_bounds(country_geom) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) to scan for a background sampler -- the full
    study bbox (TILE_XMIN/YMIN/XMAX/YMAX), narrowed to country_geom's own
    bbox when given (region-specific models). Shared by every sampler that
    accepts a country_geom restriction."""
    if country_geom is None:
        return TILE_XMIN, TILE_YMIN, TILE_XMAX, TILE_YMAX
    cxmin, cymin, cxmax, cymax = country_geom.bounds
    return (
        max(TILE_XMIN, cxmin),
        max(TILE_YMIN, cymin),
        min(TILE_XMAX, cxmax),
        min(TILE_YMAX, cymax),
    )


def country_inclusion_mask(country_geom, shape: tuple[int, int], transform) -> np.ndarray | None:
    """Boolean raster, True where inside `country_geom`, on `shape`/`transform`'s
    grid -- None if country_geom is None (caller then skips the extra AND).
    Shared by every background sampler that restricts sampling to one
    country_geom -- bbox restriction alone (see restrict_scan_bounds) would
    still admit corners outside the real border."""
    if country_geom is None:
        return None
    from rasterio.features import rasterize as rio_rasterize

    return (
        rio_rasterize(
            [(country_geom, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8
        )
        == 1
    )


# ---------------------------------------------------------------------------
# CSSVD positives + exclusion mask (identical loading logic in both classifiers)
# ---------------------------------------------------------------------------


# Rule tag for the dataset cache key; change it when load_cssvd's filters change.
CSSVD_RULE = "area0.5_species_not0_dedupe_coord"


def load_cssvd(log_note: str = "", dedupe: bool = True) -> gpd.GeoDataFrame:
    """Load CSSVD plots >= MIN_AREA_HA and compute each plot's circular-buffer
    radius in degrees. Uses cocoa plot coordinates, not farmer home location.

    dedupe (default, since 2026-10-28): rows with species_confirmed == 0 are dropped
    (missing values stay), then one row is kept per distinct plot coordinate, the one
    with the lowest row index (575 distinct coordinates in the 607 rows above the area
    cut). The index is the raw file's row index either way, so unit ids
    ('cssvd:<index>') of the kept plots are those of older caches. dedupe=False gives
    the old rows, for reading caches built before.

    `log_note` lets call sites match their original log wording, e.g. the AEF
    classifier passes " after filter" while the Tessera classifier passes nothing.
    """
    guard_mirror_read("the CSSVD plots")
    _log("Loading CSSVD plots …")
    if CSSVD_PATH is None or not Path(CSSVD_PATH).exists():
        _log(
            f"  WARNING: CSSVD plots not available (data_paths key 'cssvd_gpkg': {CSSVD_PATH}); "
            "continuing without them. The CAPRESSA survey is not shared, so the training "
            "and test sets, and every number built on them, differ from the paper's."
        )
        cols = ["plot_longitude", "plot_latitude", "planted_area_ha", "area_ha", "r_deg"]
        return gpd.GeoDataFrame(
            {c: pd.Series(dtype=float) for c in cols},
            geometry=gpd.GeoSeries([], crs="EPSG:4326"),
            crs="EPSG:4326",
        )
    raw = gpd.read_file(CSSVD_PATH)
    area = pd.to_numeric(raw["planted_area_ha"], errors="coerce")
    mask = area >= MIN_AREA_HA
    if dedupe:
        species = (
            pd.to_numeric(raw["species_confirmed"], errors="coerce")
            if "species_confirmed" in raw.columns
            else pd.Series(np.nan, index=raw.index)
        )
        n_unconfirmed = int((mask & (species == 0)).sum())
        mask &= species != 0
        coords = raw[["plot_longitude", "plot_latitude"]].astype(float)
        dup = coords[mask].sort_index().duplicated(keep="first")
        n_dup = int(dup.sum())
        mask &= ~raw.index.isin(dup[dup].index)
        _log(
            f"  dropped {n_unconfirmed} plots with species_confirmed == 0 and {n_dup} "
            "repeated plot coordinates"
        )
    df = raw[mask].copy()
    df["area_ha"] = area[mask].values
    df["geometry"] = gpd.points_from_xy(df["plot_longitude"], df["plot_latitude"])
    gdf = gpd.GeoDataFrame(df, crs="EPSG:4326")
    gdf["r_deg"] = np.sqrt(gdf["area_ha"] * 10_000 / np.pi) / 111_320
    _log(f"  {len(gdf)} plots{log_note} (area >= {MIN_AREA_HA} ha)")
    return gdf


def cssvd_dedupe_for_scheme(scheme: str | None) -> bool:
    """The load_cssvd(dedupe=...) that matches a dataset cache built under `scheme` (the
    'dataset_scheme' of its build_config or run_config.json): False for 'v3' and for
    caches or runs that record none (built before 2026-10-28, every CSSVD row above the
    area cut), True from 'v4' on. A consumer that joins CSSVD plots against a cache
    (centroids per unit, plot attributes) must load the rows that cache was built from."""
    return scheme not in (None, "v1", "v2", "v3")


def dataset_scheme_of(data: dict | None = None, run_config: dict | None = None) -> str | None:
    """The dataset scheme of a loaded cache (its build_info_json's build_config) or of a
    run_config.json dict; None when neither records one (a v3 or older build)."""
    if run_config and run_config.get("dataset_scheme"):
        return str(run_config["dataset_scheme"])
    if data is not None and "build_info_json" in data:
        info = json.loads(str(np.asarray(data["build_info_json"]).item()))
        return info.get("build_config", {}).get("dataset_scheme")
    return None


def load_coldci() -> gpd.GeoDataFrame:
    """Load the full COLD-CI polygon set (cocoa + background, unfiltered) --
    the identical raw load duplicated across several call sites. Callers
    filter by the `class` column (cocoa/background) themselves, since which
    classes they need and whether they need both differs per call site."""
    guard_mirror_read("the COLD-CI polygons")
    _log("Loading COLD-CI polygons …")
    path = require_path(
        "coldci_full",
        "COLD-CI with its cocoa polygons (shared by WRI under a data sharing agreement)",
    )
    gdf = gpd.read_file(path, fid_as_index=True)
    # The GeoPackage feature id is the COLD-CI unit id (I1). Kept as a column, not the
    # index, so every caller still sees the RangeIndex it always got. Named coldci_fid,
    # not fid, because a column called "fid" is special to the GPKG writer.
    gdf["coldci_fid"] = gdf.index.to_numpy()
    return gdf.reset_index(drop=True)


# ============================================================================================
# Unit ids, source tags and per-unit attributes (experiments.yaml I1, I6, I7, I10)
# ============================================================================================

# One tag per label source a sampled pixel can come from. The RQ1 sweep extracts the first
# six; p273, drone and pluto are listed so later field-set extraction uses the same names.
SOURCE_TAGS = (
    "cssvd",
    "ghana_farm",
    "ghana_point",
    "coldci",
    "forest",
    "worldcover",
    "p273",
    "drone",
    "pluto",
)

# CERSGIS farm attributes carried per Ghana farm unit (experiments.yaml
# data.labels.field_sets.ghana_cersgis.attributes_carried).
GHANA_FARM_ATTRS = (
    "OBJECT_ID",
    "Canopy_Sta",
    "Shd_Trees",
    "No_Shd_Tre",
    "Region",
    "District",
    "Date",
)


def make_unit_ids(source: str, ids) -> np.ndarray:
    """Unit id strings '<source>:<id>' (object array), one per reference unit.

    The source prefix makes ids unique across sources (a Ghana OBJECT_ID and a COLD-CI
    fid can share a number). Duplicated ids within one source get a '#<k>' suffix on
    their second and later occurrences, so one id always means one unit; the number
    of duplicates is logged."""
    if source not in SOURCE_TAGS:
        raise ValueError(f"unknown source tag {source!r}, expected one of {SOURCE_TAGS}")
    raw = [f"{source}:{v}" for v in np.asarray(ids, dtype=object).tolist()]
    seen: dict[str, int] = {}
    out = []
    n_dup = 0
    for u in raw:
        k = seen.get(u, 0)
        seen[u] = k + 1
        if k:
            n_dup += 1
            u = f"{u}#{k}"
        out.append(u)
    if n_dup:
        _log(f"  WARNING: {n_dup} duplicated {source} ids, suffixed with '#<k>'")
    return np.array(out, dtype=object)


def block_unit_ids(source: str, block_groups: np.ndarray) -> np.ndarray:
    """Synthetic unit ids for bulk negatives (forest, WorldCover): one unit per 2 km
    sampling block (neg_block_groups key), '<source>:<block key>'."""
    if source not in SOURCE_TAGS:
        raise ValueError(f"unknown source tag {source!r}, expected one of {SOURCE_TAGS}")
    return np.array([f"{source}:{b}" for b in np.asarray(block_groups).tolist()], dtype=object)


def source_tags(source: str, n: int) -> np.ndarray:
    """(n,) object array filled with one source tag."""
    if source not in SOURCE_TAGS:
        raise ValueError(f"unknown source tag {source!r}, expected one of {SOURCE_TAGS}")
    return np.full(n, source, dtype=object)


def local_utm_epsg(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """WGS84 UTM zone EPSG code (326xx north, 327xx south) of each lon/lat."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    zone = np.clip(np.floor((lon + 180.0) / 6.0).astype(np.int64) + 1, 1, 60)
    return np.where(lat >= 0, 32600, 32700) + zone


def area_ha_local_utm(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Area of every geometry in hectares, each measured in its own UTM zone (picked from
    the midpoint of its bounds), so polygons that straddle the AOI's three zones
    (29N-31N) are not measured in a distant zone's projection."""
    if len(gdf) == 0:
        return np.zeros(0, dtype=np.float64)
    geo = gdf.to_crs("EPSG:4326") if gdf.crs is not None and not gdf.crs.is_geographic else gdf
    b = geo.geometry.bounds
    epsg = local_utm_epsg(
        ((b["minx"] + b["maxx"]) / 2).to_numpy(), ((b["miny"] + b["maxy"]) / 2).to_numpy()
    )
    area = np.zeros(len(geo), dtype=np.float64)
    geoms = geo.geometry.reset_index(drop=True)
    for code in np.unique(epsg):
        idx = np.flatnonzero(epsg == code)
        area[idx] = geoms.iloc[idx].to_crs(f"EPSG:{int(code)}").area.to_numpy() / 10_000.0
    return area


def small_polygon_mask(gdf: gpd.GeoDataFrame, min_ha: float) -> np.ndarray:
    """True for every polygon with local-UTM area strictly below `min_ha` hectares
    (experiments.yaml rule_small_patches; I10)."""
    return area_ha_local_utm(gdf) < float(min_ha)


def _json_safe(v: object) -> object:
    """Plain-Python value for json.dumps: NaN/NaT -> None, numpy scalars -> Python,
    timestamps and dates -> ISO strings."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, np.generic):
        v = v.item()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def unit_attr_records(
    df: pd.DataFrame, unit_ids: np.ndarray, columns: tuple[str, ...] | list[str]
) -> list[dict]:
    """One JSON-safe record per row of `df`: {'unit_id': ..., <col>: ...}. Columns
    missing from `df` are filled with None (logged once)."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        _log(f"  WARNING: attribute columns {missing} not in the layer, stored as null")
    present = [c for c in columns if c in df.columns]
    recs = []
    for i, u in enumerate(np.asarray(unit_ids, dtype=object).tolist()):
        rec = {"unit_id": u}
        for c in columns:
            rec[c] = _json_safe(df[c].iloc[i]) if c in present else None
        recs.append(rec)
    return recs


def unit_attrs_frame(data: dict) -> pd.DataFrame:
    """Per-unit side table of a dataset cache (dict loaded from the .npz) as a DataFrame
    indexed by unit_id; empty when the cache has none (built before I6)."""
    raw = data.get("unit_attrs_json")
    if raw is None:
        _log("  WARNING: dataset cache has no unit_attrs_json (built before I6)")
        return pd.DataFrame(columns=["unit_id"]).set_index("unit_id")
    recs = json.loads(str(np.asarray(raw).item()))
    if not recs:
        return pd.DataFrame(columns=["unit_id"]).set_index("unit_id")
    return pd.DataFrame.from_records(recs).set_index("unit_id")


def class_slug(name: object) -> str:
    """Snake-case class name, as rq1_eval names held-out classes and the sweep's
    --drop-train-classes matches training rows: 'Open/Degraded Forest' -> 'open_degraded_forest'."""
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_") or "background"


def utm_centroid(gdf: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Centroid via a UTM zone estimated from `gdf`'s own extent, then
    reprojected back to WGS84 -- avoids the distortion a geographic-CRS
    centroid suffers over a multi-UTM-zone footprint (e.g. COLD-CI, which
    spans 29N-31N, unlike Ghana's narrower one-zone footprint)."""
    utm_crs = gdf.estimate_utm_crs()
    cent_utm = gdf.geometry.to_crs(utm_crs).centroid
    return gpd.GeoSeries(cent_utm, crs=utm_crs).to_crs("EPSG:4326")


def positives_geometry(
    gdf: gpd.GeoDataFrame, radius_scale: float = 1.0, legacy_hull: bool = False
) -> gpd.GeoSeries:
    """Return the area geometry of a positive-label layer, whatever it is stored as.

    Three label sources are used as positives in this project and each is stored
    differently. Before this helper existed, three scripts closed them three different
    ways and two were wrong, so every call site should route through here.

    Args:
        gdf: Labelled fields. Points must carry `r_deg` (see `load_cssvd`); LineStrings
            are treated as open field walks; Polygons are returned unchanged.
        radius_scale: Multiplier on the circular-buffer radius, for point layers only.
            1.0 reproduces the published positives. Values below 1.0 trade label
            coverage for label purity -- see `scripts/label_geometry_audit.py`.
        legacy_hull: Reproduce the superseded convex-hull closure for walks. Only for
            re-running historical results; it inflates field area by ~20% (median 1.204
            over the 273 producer walks) and should not be used for new work.

    Returns:
        A GeoSeries of polygons in the input CRS, aligned to `gdf.index`.

    Raises:
        TypeError: If the layer mixes geometry types this helper cannot interpret.

    Note:
        A walk is an open GPS track, so closing it means building a polygon from its
        vertices and repairing self-intersections with `buffer(0)`. Where the same field
        also has a photogrammetric drone boundary, the closed ring matches it at
        IoU 0.984, so the closure is faithful. Walks too short to close (<4 vertices)
        fall back to their convex hull.
    """
    from shapely.geometry import Polygon

    types = set(gdf.geom_type.unique())

    if types <= {"Polygon", "MultiPolygon"}:
        return gdf.geometry

    if types <= {"Point"}:
        if "r_deg" not in gdf.columns:
            raise TypeError("Point positives need an `r_deg` column - use load_cssvd().")
        return gdf.geometry.buffer(gdf["r_deg"] * radius_scale)

    if types <= {"LineString", "MultiLineString"}:
        if legacy_hull:
            return gdf.geometry.convex_hull

        def _close(geom: BaseGeometry) -> BaseGeometry:
            if geom.geom_type != "LineString":
                return geom.convex_hull
            coords = list(geom.coords)
            if len(coords) < 4:
                return geom.convex_hull
            poly = Polygon(coords).buffer(0)
            return poly if (not poly.is_empty and poly.area > 0) else geom.convex_hull

        return gpd.GeoSeries([_close(g) for g in gdf.geometry], index=gdf.index, crs=gdf.crs)

    raise TypeError(f"Cannot derive positive geometry from mixed geometry types: {sorted(types)}")


def build_exclusion_from(
    positives: gpd.GeoDataFrame,
    extra_gdfs: tuple[gpd.GeoDataFrame, ...] = (),
    buffer_m: float = EXCL_BUFFER_M,
    utm_crs: str | None = None,
):
    """Exclusion buffer (union) around `positives` + any `extra_gdfs`, buffered
    by `buffer_m` metres. utm_crs=None auto-detects a metric CRS per call
    (estimate_utm_crs()) instead of assuming one fixed zone - for AOIs that
    span more than one UTM zone (e.g. coffee's Uganda+Rwanda clusters, or a
    future multi-zone cocoa AOI). Generic sibling of build_exclusion() below,
    which stays as-is for cocoa's current single-zone CSSVD/POLY273 case."""
    crs = utm_crs or positives.estimate_utm_crs()
    bufs = [positives.to_crs(crs).buffer(buffer_m).to_crs("EPSG:4326")]
    bufs.extend(gdf.to_crs(crs).buffer(buffer_m).to_crs("EPSG:4326") for gdf in extra_gdfs)
    return gpd.GeoSeries(pd.concat(bufs, ignore_index=True)).union_all()


def build_exclusion(
    cssvd: gpd.GeoDataFrame, extra_geoms: gpd.GeoDataFrame | gpd.GeoSeries | None = None
):
    """1 km exclusion buffer (union) around CSSVD plots + POLY273 producer plots.

    extra_geoms: additional positive-label geometries to fold into the same
    buffer (e.g. Ghana reference-dataset farm polygons) - pass whenever those
    positives are also being used, so negative sampling elsewhere can't pick
    up pixels that fall inside or right next to them. Buffered the same
    EXCL_BUFFER_M as everything else here."""
    _log("Building 1 km exclusion mask …")
    # buffer in metric UTM, then reproject back to WGS84 for rasterization
    bufs = [cssvd.to_crs(UTM_CRS).buffer(EXCL_BUFFER_M).to_crs("EPSG:4326")]
    if POLY273_PATH is not None and Path(POLY273_PATH).exists():
        poly273 = gpd.read_file(POLY273_PATH)
        bufs.append(poly273.to_crs(UTM_CRS).buffer(EXCL_BUFFER_M).to_crs("EPSG:4326"))
    else:
        _log(
            "  WARNING: CAPRESSA plot outlines not available (data_paths key "
            f"'capressa_outlines_gpkg': {POLY273_PATH}); not in the exclusion mask"
        )
    if extra_geoms is not None and len(extra_geoms) > 0:
        bufs.append(extra_geoms.to_crs(UTM_CRS).buffer(EXCL_BUFFER_M).to_crs("EPSG:4326"))
    excl = gpd.GeoSeries(pd.concat(bufs, ignore_index=True)).union_all()
    _log("  Exclusion mask built")
    return excl


def load_drone_pluto_positives(
    drone_path: str | Path | None = None,
    pluto_path: str | Path | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[gpd.GeoSeries, dict[str, int | None]]:
    """Drone field polygons and PLUTo cocoa points as one WGS84 GeoSeries, for the 1 km
    exclusion mask (experiments.yaml civ_small_sets.independence_rule, review A9).

    drone_path / pluto_path default to DRONE_PATH / PLUTO_DEFAULT (data_paths keys
    drone_rois_gpkg and pluto_gpkg; either may be unset). PLUTo is a global
    point set; only rows with driver 'cocoa' inside `bounds` (default: the AOI bbox
    TILE_XMIN..TILE_YMAX) are kept. A missing file is logged and contributes nothing.

    Returns (geoms, counts) with counts {'drone': n or None, 'pluto': n or None}, None
    meaning the file was not found."""
    drone_path = Path(drone_path or DRONE_PATH or "/nonexistent/drone_rois.gpkg")
    pluto_path = Path(pluto_path or PLUTO_DEFAULT or "/nonexistent/pluto_labels.gpkg")
    xmin, ymin, xmax, ymax = bounds or (TILE_XMIN, TILE_YMIN, TILE_XMAX, TILE_YMAX)
    parts: list[gpd.GeoSeries] = []
    counts: dict[str, int | None] = {"drone": None, "pluto": None}
    if drone_path.exists():
        drone = gpd.read_file(drone_path)
        drone = drone.set_crs("EPSG:4326") if drone.crs is None else drone.to_crs("EPSG:4326")
        parts.append(drone.geometry.force_2d())
        counts["drone"] = len(drone)
    else:
        _log(f"  WARNING: drone fields not found at {drone_path}; not in the exclusion mask")
    if pluto_path.exists():
        pluto = gpd.read_file(pluto_path)
        pluto = pluto.set_crs("EPSG:4326") if pluto.crs is None else pluto.to_crs("EPSG:4326")
        cocoa = pluto[pluto["driver"].astype(str).str.lower() == "cocoa"]
        cocoa = cocoa.cx[xmin:xmax, ymin:ymax]
        parts.append(cocoa.geometry.force_2d())
        counts["pluto"] = len(cocoa)
    else:
        _log(f"  WARNING: PLUTo labels not found at {pluto_path}; not in the exclusion mask")
    _log(
        f"  Extra exclusion positives: drone fields {counts['drone']}, "
        f"PLUTo cocoa points in the AOI {counts['pluto']} (None = file missing)"
    )
    if not parts:
        return gpd.GeoSeries([], crs="EPSG:4326"), counts
    return gpd.GeoSeries(pd.concat(parts, ignore_index=True), crs="EPSG:4326"), counts


# ---------------------------------------------------------------------------
# Group assignment
# ---------------------------------------------------------------------------


def neg_block_groups(
    xs: np.ndarray, ys: np.ndarray, block_deg: float = BLOCK_DEG, prefix: str = "blk"
) -> np.ndarray:
    """Assign each (lon, lat) to a spatial block key like 'blk_-218_372'."""
    bi = np.floor(np.asarray(xs, dtype=np.float64) / block_deg).astype(np.int64)
    bj = np.floor(np.asarray(ys, dtype=np.float64) / block_deg).astype(np.int64)
    return np.array([f"{prefix}_{i}_{j}" for i, j in zip(bi, bj, strict=True)], dtype=object)


def h3_groups(
    xs: np.ndarray, ys: np.ndarray, prefix: str = "blk", h3_resolution: int = 6
) -> np.ndarray:
    """Assign each (lon, lat) to an H3 cell key, like 'blk_86...fffff'.

    Same grid spatial_holdout_mask splits on, so raster negatives grouped this
    way land in the same CV unit as nearby reference points instead of a
    2 km block that can straddle a fold boundary."""
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    return np.array(
        [f"{prefix}_{h3.latlng_to_cell(ya[i], xa[i], h3_resolution)}" for i in range(len(xa))],
        dtype=object,
    )


def unify_h3_groups(groups: np.ndarray) -> np.ndarray:
    """Collapse per-source keys ('cssvd_tile_86…', 'wcmc_tile_86…') onto one
    'h3_86…' per cell, so one cell can't sit in two CV folds at once -- forest
    and WorldCover shared 79.8% of their cells while keyed apart. Keys not
    ending in an H3 cell (the 2 km 'blk_i_j' grid) pass through unchanged."""
    uniq, inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    mapped = np.array(
        [f"h3_{cell}" if h3.is_valid_cell(cell := u.rsplit("_", 1)[-1]) else u for u in uniq],
        dtype=object,
    )
    return mapped[inv]


# ---------------------------------------------------------------------------
# WorldCover background sampling (shared by the aef/tessera classifiers)
# ---------------------------------------------------------------------------


def _resolve_worldcover_window(wc_path, scan_bounds) -> Window | None:
    import rasterio
    from rasterio.windows import from_bounds as window_from_bounds

    scan_xmin, scan_ymin, scan_xmax, scan_ymax = scan_bounds
    with rasterio.open(wc_path) as wc_src:
        study_win = (
            window_from_bounds(scan_xmin, scan_ymin, scan_xmax, scan_ymax, wc_src.transform)
            .round_lengths()
            .round_offsets()
        )
        full_win = rasterio.windows.Window(0, 0, wc_src.width, wc_src.height)
        try:
            win = rasterio.windows.intersection(study_win, full_win)
        except Exception:
            return None
    if win.width <= 0 or win.height <= 0:
        return None
    return win


def _read_worldcover_tile_base(
    wc_path, win, excl, country_geom
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, object]:
    """One tile's raw data, exclusion raster, inclusion mask and transform."""
    import rasterio
    from rasterio.features import rasterize as rio_rasterize

    with rasterio.open(wc_path) as wc_src:
        data = wc_src.read(1, window=win)
        wc_transform = wc_src.window_transform(win)
    excl_raster = rio_rasterize(
        [(excl, 1)], out_shape=data.shape, transform=wc_transform, fill=0, dtype=np.uint8
    )
    incl_mask = country_inclusion_mask(country_geom, data.shape, wc_transform)
    return data, excl_raster, incl_mask, wc_transform


def _worldcover_pool_mask(
    data: np.ndarray, excl_raster: np.ndarray, incl_mask: np.ndarray | None, sources: list[int]
) -> np.ndarray:
    """One pool's valid-pixel mask -- built one pool at a time, since holding
    all 4 (~1.3GB each) at once pushed a single tile's peak to ~8GB."""
    m = (data == sources[0]) if len(sources) == 1 else np.isin(data, sources)
    m &= excl_raster == 0
    if incl_mask is not None:
        m &= incl_mask
    return m


def sample_worldcover_pools(
    pools: dict, quota: int, excl, rng: np.random.Generator, country_geom=None
) -> dict:
    """{pool key: (xs, ys, population)} for each pool in `pools` ({key: WorldCover
    values}) with any valid pixels, each sampled down to min(quota, population).

    Two-pass like aef._stream_sample_forest_pixels: pass 1 only counts each
    pool's matches per tile, pass 2 re-reads the tiles holding a sampled
    index. The old version kept every match's lon/lat as Python floats --
    one coastal tile has ~148M water pixels, ~20GB."""
    import rasterio

    guard_mirror_read("the WorldCover tiles")
    wc_files = sorted(WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))
    if not wc_files:
        _log(f"  WARNING: no WorldCover tiles in {WORLDCOVER_DIR} - skipping WorldCover")
        _log("  Run: uv run python scripts/download_worldcover.py")
        return {}

    scan_bounds = restrict_scan_bounds(country_geom)

    # Pass 1: count matches per pool per tile
    tiles: list[tuple] = []  # (wc_path, win)
    tile_counts: list[dict] = []
    totals: dict = dict.fromkeys(pools, 0)
    for wc_path in wc_files:
        win = _resolve_worldcover_window(wc_path, scan_bounds)
        if win is None:
            _log(f"  {wc_path.name}: no overlap with study area, skipping")
            continue
        data, excl_raster, incl_mask, _ = _read_worldcover_tile_base(
            wc_path, win, excl, country_geom
        )
        unique, counts_u = np.unique(data, return_counts=True)
        _log(
            f"  {wc_path.name} classes: "
            f"{ {int(v): int(c) for v, c in zip(unique, counts_u, strict=False) if c > 500} }"
        )
        counts = {}
        for key, sources in pools.items():
            mask = _worldcover_pool_mask(data, excl_raster, incl_mask, sources)
            counts[key] = int(mask.sum())
            del mask
        tiles.append((wc_path, win))
        tile_counts.append(counts)
        for key in pools:
            totals[key] += counts[key]
        del data, excl_raster, incl_mask

    sample_idx = {
        key: np.sort(rng.choice(total, min(quota, total), replace=False))
        for key, total in totals.items()
        if total > 0
    }

    # Pass 2: one re-read per tile, gathering every pool sampled from it
    xs_chunks: dict = {key: [] for key in pools}
    ys_chunks: dict = {key: [] for key in pools}
    cum: dict = dict.fromkeys(pools, 0)
    for (wc_path, win), counts in zip(tiles, tile_counts, strict=False):
        ranges = {}
        for key in pools:
            cnt = counts[key]
            lo = cum[key]
            cum[key] = lo + cnt
            if cnt == 0 or key not in sample_idx:
                continue
            start = int(np.searchsorted(sample_idx[key], lo, side="left"))
            end = int(np.searchsorted(sample_idx[key], lo + cnt, side="left"))
            if start < end:
                ranges[key] = (lo, start, end)
        if not ranges:
            continue
        data, excl_raster, incl_mask, wc_transform = _read_worldcover_tile_base(
            wc_path, win, excl, country_geom
        )
        for key, (lo, start, end) in ranges.items():
            local_targets = sample_idx[key][start:end] - lo
            mask = _worldcover_pool_mask(data, excl_raster, incl_mask, pools[key])
            rows, cols = np.where(mask)
            sx, sy = rasterio.transform.xy(wc_transform, rows[local_targets], cols[local_targets])
            xs_chunks[key].append(np.asarray(sx, dtype=np.float64))
            ys_chunks[key].append(np.asarray(sy, dtype=np.float64))
            del mask, rows, cols
        del data, excl_raster, incl_mask

    return {
        key: (np.concatenate(xs_chunks[key]), np.concatenate(ys_chunks[key]), totals[key])
        for key in pools
        if xs_chunks[key]
    }


def sample_worldcover_background_coords(
    n_target: int, excl, country_geom=None, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample candidate lon/lat coords from WorldCover shrubland/grassland/cropland/
    built-up/bare-sparse-veg/water pixels (WORLDCOVER_NEG_CLASSES, six classes since
    2026-10-28) outside the exclusion buffer, each class capped to an equal quota
    (n_target*NEG_OVERSAMPLE / len(WORLDCOVER_NEG_CLASSES)) so the far more abundant
    built-up/water classes don't drown out cropland (the caller filters afterward to
    pixels its embedding product actually covers). A class with fewer valid pixels than
    the quota delivers all it has and the shortfall is not moved to the other classes,
    so the total can fall below n_target*NEG_OVERSAMPLE (the per-class log line shows
    available, quota and sampled). Candidates are shuffled across classes before
    returning, since they're appended class-by-class below; a caller-side `[:n]`
    truncation would otherwise silently starve whichever class sits past the cut
    instead of sampling every class evenly.

    Also returns a per-point Horvitz-Thompson weight (per-class population / sample
    size, so it varies by class here unlike the single-stratum forest samplers).

    Reads all WorldCover tiles found in WORLDCOVER_DIR, intersects with the study
    bbox. Returns three empty arrays if no WorldCover tiles / matching pixels exist.

    country_geom: optional (Multi)Polygon (see cc.load_country_geom) -- when given,
    restricts sampling to inside it instead of the whole multi-country study bbox
    (used for region-specific models, so a Ghana model's negatives don't quietly
    come from Côte d'Ivoire's landscape and vice versa). Narrows the scan window to
    the geometry's bbox intersected with the usual study bbox (real time savings),
    and additionally rasterizes the exact polygon alongside the exclusion mask
    (bbox alone would still admit corners outside the real border). The held-out
    map-derived block passes the held-out cell polygons here, so the same sampler draws
    only inside them.

    seed: None (default) uses RANDOM_STATE.
    """
    rng = np.random.default_rng(RANDOM_STATE if seed is None else seed)
    quota = int(n_target * NEG_OVERSAMPLE / len(WORLDCOVER_NEG_CLASSES))
    pools = {c: [c] for c in WORLDCOVER_NEG_CLASSES}
    sampled = sample_worldcover_pools(pools, quota, excl, rng, country_geom)

    xs_chunks, ys_chunks, w_chunks = [], [], []
    for class_val, name in WORLDCOVER_NEG_CLASSES.items():
        if class_val not in sampled:
            _log(f"  WARNING: no {name} (class {class_val}) pixels found after exclusion")
            continue
        xs_arr, ys_arr, total = sampled[class_val]
        xs_chunks.append(xs_arr)
        ys_chunks.append(ys_arr)
        w_chunks.append(np.full(len(xs_arr), total / len(xs_arr), dtype=np.float64))
        _log(
            f"  {name} (class {class_val}): {total:,} available, quota {quota:,}, "
            f"sampled {len(xs_arr):,}"
        )

    if not xs_chunks:
        _log("  WARNING: no WorldCover negative pixels found across all tiles")
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    xs_arr = np.concatenate(xs_chunks)
    ys_arr = np.concatenate(ys_chunks)
    weights_arr = np.concatenate(w_chunks)
    perm = rng.permutation(len(xs_arr))
    xs_arr, ys_arr, weights_arr = xs_arr[perm], ys_arr[perm], weights_arr[perm]
    _log(f"  Total WorldCover background candidates: {len(xs_arr):,}")
    return xs_arr, ys_arr, weights_arr


# ---------------------------------------------------------------------------
# Auxiliary single-band raster feature (e.g. Tree Cover Density)
# ---------------------------------------------------------------------------


def raster_lookup_1band(xs: np.ndarray, ys: np.ndarray, raster_path: str) -> np.ndarray:
    """(N,) lon/lat -> (N,) values from a single-band raster (e.g. TCD_PATH, CHM_PATH).

    Tile-grouped read, mirrors aef_classifier.py's aef_lookup_coords but for
    n_bands=1 - reads each raster block exactly once rather than repeated
    per-point decompression via rasterio.sample(). Out-of-bounds coordinates
    and the raster's own nodata pixels (if it defines one) both return 0.
    """
    import rasterio as rio
    from rasterio.transform import rowcol as rc

    with rio.open(raster_path) as src:
        tile_h, tile_w = src.block_shapes[0]
        rows_raw, cols_raw = rc(src.transform, xs, ys)
        rows_raw = np.asarray(rows_raw)
        cols_raw = np.asarray(cols_raw)
        in_bounds = (
            (rows_raw >= 0) & (rows_raw < src.height) & (cols_raw >= 0) & (cols_raw < src.width)
        )
        rows = np.clip(rows_raw, 0, src.height - 1)
        cols = np.clip(cols_raw, 0, src.width - 1)

        tile_key = (rows // tile_h) * 100_000 + (cols // tile_w)
        vals = np.zeros(len(xs), dtype=np.float32)

        for key in np.unique(tile_key[in_bounds]):
            mask = in_bounds & (tile_key == key)
            tr, tc = int(key // 100_000), int(key % 100_000)
            row_off, col_off = tr * tile_h, tc * tile_w
            h = min(tile_h, src.height - row_off)
            w = min(tile_w, src.width - col_off)
            tile_data = src.read(1, window=rio.windows.Window(col_off, row_off, w, h))
            local_r = rows[mask] - row_off
            local_c = cols[mask] - col_off
            vals[mask] = tile_data[local_r, local_c]

        if src.nodata is not None:
            vals[in_bounds & (vals == src.nodata)] = 0
    return vals


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_pipeline(
    n_pca: int | None, class_weight: str | None = None, model: str = "lr"
) -> Pipeline:
    """StandardScaler → [PCA(n_pca)] → classifier. n_pca=None skips PCA.

    model: registry key from compass_models (lr/rf/xgb/mlp); default 'lr'
    keeps the historical LogReg head. The final step is named 'clf' for every
    model, so fit params are passed as clf__sample_weight. The scaler is
    redundant for the tree heads but harmless (monotonic per-feature
    transform) and kept so every model sees identical inputs.

    class_weight: passed to the classifier (see --class-weight in the
    aef/tessera classifiers); raises for models without class_weight support."""
    steps: list[tuple] = [("scaler", StandardScaler())]
    if n_pca is not None:
        steps.append(("pca", PCA(n_components=n_pca, random_state=RANDOM_STATE)))
    steps.append(("clf", compass_models.build_estimator(model, class_weight, n_pca)))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Feature aggregation across years (shared by the aef/tessera classifiers)
# ---------------------------------------------------------------------------


def aggregate(
    annual_stack: np.ndarray, years: list[int], mode: str, all_years: list[int]
) -> np.ndarray:
    """Aggregate an (N, T, D) annual stack (T slices ordered per `years`,
    ascending) into an (N, D') feature matrix.

    Modes:
      single_year    all_years[-1] only, D'=D
      mean           mean across `years`, D'=D - `years` must cover all_years
      concat         concatenate `years` in order, D'=len(years)*D
      concat_recent  concatenate all_years[-3:], D'=3*D
      pooled         the one year in `years` (T must be 1), D'=D -- for a model
                     trained on several years stacked as separate samples
                     (aef_yearwindow_sweep.py --pooled), applied one year at a time

    all_years is the product's full year range (AEF_YEARS / TESSERA_YEARS) -
    it anchors which year counts as "latest" and which three as "recent".
    Both classifiers expose a thin per-product wrapper around this.
    """
    if mode == "single_year":
        return annual_stack[:, years.index(all_years[-1]), :]
    if mode == "mean":
        return annual_stack.mean(axis=1)
    if mode == "concat":
        return annual_stack.reshape(len(annual_stack), -1)
    if mode == "concat_recent":
        idxs = [years.index(yr) for yr in all_years[-3:]]
        return np.ascontiguousarray(annual_stack[:, idxs, :]).reshape(len(annual_stack), -1)
    if mode == "pooled":
        if annual_stack.shape[1] != 1:
            raise ValueError(f"pooled mode takes exactly one year, got {years}")
        return annual_stack[:, 0, :]
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Ghana held-out generalization split
# ---------------------------------------------------------------------------


def compute_shared_holdout_tiles(
    coord_sets: dict[str, tuple[np.ndarray, np.ndarray]],
    holdout_frac: float = 0.10,
    h3_resolution: int = 6,
    seed: int = RANDOM_STATE,
) -> tuple[set, dict]:
    """Decide ONE H3 tile-to-holdout assignment from the combined point pool
    across multiple datasets (e.g. Ghana cocoa farms + other_land_uses +
    CSSVD cocoa plots), so a given geographic area is held out consistently
    for all of them. Feed the returned set into each dataset's own
    spatial_holdout_mask(..., holdout_tile_ids=...) instead of letting each
    pick independently -- the latter disagreed on ~23% of shared cells.

    coord_sets: {name: (lat, lon)} per dataset, WGS84. Targets holdout_frac
    of the COMBINED point count, so per-dataset achieved_holdout_frac
    (in the returned diagnostics) will generally drift from the target."""
    all_lat = np.concatenate([lat for lat, _ in coord_sets.values()])
    all_lon = np.concatenate([lon for _, lon in coord_sets.values()])
    n = len(all_lat)
    tile_id = np.array(
        [h3.latlng_to_cell(all_lat[i], all_lon[i], h3_resolution) for i in range(n)], dtype=object
    )
    uniq_tiles, tile_counts = np.unique(tile_id, return_counts=True)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq_tiles))
    target = round(n * holdout_frac)
    holdout_tile_ids: set = set()
    running = 0
    for i in order:
        if running >= target:
            break
        holdout_tile_ids.add(uniq_tiles[i])
        running += int(tile_counts[i])

    diagnostics: dict = {
        "n_points_combined": n,
        "n_tiles_combined": len(uniq_tiles),
        "n_holdout_tiles": len(holdout_tile_ids),
        "achieved_holdout_frac_combined": running / n if n else 0.0,
        "per_dataset": {},
    }
    offset = 0
    for name, (lat, _lon) in coord_sets.items():
        m = len(lat)
        sub_tiles = tile_id[offset : offset + m]
        n_ho = int(np.isin(sub_tiles, list(holdout_tile_ids)).sum())
        diagnostics["per_dataset"][name] = {
            "n_points": m,
            "n_holdout": n_ho,
            "achieved_holdout_frac": n_ho / m if m else 0.0,
        }
        offset += m
    return holdout_tile_ids, diagnostics


def spatial_holdout_mask(
    lat: np.ndarray,
    lon: np.ndarray,
    holdout_frac: float = 0.10,
    h3_resolution: int = 6,
    buffer_dist: float | None = None,
    seed: int = RANDOM_STATE,
    holdout_tile_ids: set | None = None,
    ring_buffer: int | None = None,
    utm_crs: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministic spatial holdout split: partition points into H3
    hexagonal cells (WGS84 -- equidistant neighbors, unlike a square grid's
    sqrt(2)-further diagonal), then assign whole cells to holdout until
    ~holdout_frac of all points is reached (achieved_holdout_frac reports
    what was actually hit).

    holdout_tile_ids: pass a pre-computed set (from
    compute_shared_holdout_tiles) to reuse that tile membership directly
    instead of this call's own random selection, so multiple datasets agree
    on which area is held out. holdout_frac/seed are then ignored.

    Class-stratified cell selection was tried and dropped -- cell sizes vary
    too much here, so balancing cell count per class overshoots badly and
    mixed-class cells sweep in classes they weren't targeting.

    buffer_dist: metres -- training points within that distance of the
    nearest holdout point are excluded (`dropped_mask`, not holdout). None
    skips exclusion but still computes diagnostics. Distance is computed in
    utm_crs (default None = module-level UTM_CRS, Cote d'Ivoire zone 30N --
    pass an explicit zone, e.g. from estimate_utm_crs(), for any AOI
    outside that zone). `ring_buffer`: an int k for a topological k-ring
    buffer (h3.grid_disk) instead, dropping any training point within k
    hex-steps of a holdout tile -- mutually exclusive with buffer_dist.
    Tried and rejected as Ghana's default (dense clusters mean most
    populated cells neighbor another, so it drops most training farms);
    kept as an explicit opt-in for side-by-side experiments.

    Returns (holdout_mask, dropped_mask, diagnostics). dropped_mask is
    disjoint from holdout_mask - callers should skip dropped rows regardless
    of which side of `holdout` they're filtering for."""
    if buffer_dist is not None and ring_buffer is not None:
        raise ValueError("buffer_dist and ring_buffer are mutually exclusive -- pass only one")

    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    n = len(lat)
    tile_id = np.array(
        [h3.latlng_to_cell(lat[i], lon[i], h3_resolution) for i in range(n)], dtype=object
    )
    uniq_tiles, tile_counts = np.unique(tile_id, return_counts=True)

    if holdout_tile_ids is not None:
        # Tile membership decided elsewhere (compute_shared_holdout_tiles),
        # so multiple datasets agree on which geographic area is held out --
        # skip this dataset's own random selection entirely.
        holdout_mask = np.isin(tile_id, list(holdout_tile_ids))
        n_holdout_tiles = int(np.isin(uniq_tiles, list(holdout_tile_ids)).sum())
    else:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(uniq_tiles))
        target = round(n * holdout_frac)
        holdout_mask = np.zeros(n, dtype=bool)
        running = 0
        n_holdout_tiles = 0
        for i in order:
            if running >= target:
                break
            holdout_mask |= tile_id == uniq_tiles[i]
            running += int(tile_counts[i])
            n_holdout_tiles += 1

    diagnostics: dict = {
        "n_points": n,
        "h3_resolution": h3_resolution,
        "n_tiles_actual": len(uniq_tiles),
        "n_holdout_tiles": n_holdout_tiles,
        "target_holdout_frac": holdout_frac,
        "achieved_holdout_frac": float(holdout_mask.sum() / n) if n else 0.0,
        "buffer_dist": buffer_dist,
        "tile_id": tile_id,
        # Defaults so callers can always subscript these even in a degenerate
        # split (all points on one side, or holdout_frac rounds to 0 points) --
        # only overwritten below when there's actually a train/holdout pair to
        # buffer between.
        "n_dropped": 0,
        "frac_dropped_of_train": 0.0,
    }

    dropped_mask = np.zeros(n, dtype=bool)
    train_idx = np.where(~holdout_mask)[0]
    hold_idx = np.where(holdout_mask)[0]

    if ring_buffer is not None and len(train_idx) and len(hold_idx):
        holdout_tiles_here = set(tile_id[hold_idx])
        ring_cells: set = set()
        for t in holdout_tiles_here:
            ring_cells |= set(h3.grid_disk(t, ring_buffer))
        ring_cells -= holdout_tiles_here
        drop = np.isin(tile_id[train_idx], list(ring_cells))
        dropped_mask[train_idx[drop]] = True
        diagnostics["n_dropped"] = int(drop.sum())
        diagnostics["frac_dropped_of_train"] = float(drop.sum() / len(train_idx))
        diagnostics["ring_buffer"] = ring_buffer

    if buffer_dist is not None and len(train_idx) and len(hold_idx):
        from rasterio.warp import transform as warp_transform
        from scipy.spatial import cKDTree

        crs = utm_crs or UTM_CRS
        hold_x, hold_y = warp_transform("EPSG:4326", crs, lon[hold_idx], lat[hold_idx])
        train_x, train_y = warp_transform("EPSG:4326", crs, lon[train_idx], lat[train_idx])
        tree = cKDTree(np.column_stack([hold_x, hold_y]))
        nn_dist, _ = tree.query(np.column_stack([train_x, train_y]), k=1)
        diagnostics["train_to_holdout_nn_dist"] = {
            "min": float(nn_dist.min()),
            "p05": float(np.percentile(nn_dist, 5)),
            "p50": float(np.percentile(nn_dist, 50)),
            "p95": float(np.percentile(nn_dist, 95)),
        }
        if buffer_dist is not None:
            drop = nn_dist < buffer_dist
            dropped_mask[train_idx[drop]] = True
            diagnostics["n_dropped"] = int(drop.sum())
            diagnostics["frac_dropped_of_train"] = float(drop.sum() / len(train_idx))
            if drop.any() and not drop.all():
                diagnostics["train_to_holdout_nn_dist_after_buffer"] = {
                    "min": float(nn_dist[~drop].min()),
                    "p05": float(np.percentile(nn_dist[~drop], 5)),
                }

    return holdout_mask, dropped_mask, diagnostics


def log_spatial_holdout(diagnostics: dict, item_noun: str) -> None:
    """Shared one-line summary of a spatial_holdout_mask() call's diagnostics
    -- every caller logged an identical line differing only in the trailing
    noun ('farms'/'plots'/'points'/'candidates')."""
    _log(
        f"  spatial holdout: {diagnostics['n_holdout_tiles']}/{diagnostics['n_tiles_actual']} "
        f"tiles, {diagnostics['achieved_holdout_frac']:.1%} held out, "
        f"{diagnostics['n_dropped']:,} {item_noun} dropped as buffer "
        f"({diagnostics['frac_dropped_of_train']:.1%} of train)"
    )


def holdout_tiles_geometry(holdout_tile_ids: set):
    """Union of the H3 cells in holdout_tile_ids as one WGS84 (Multi)Polygon
    -- fold into a raster negative sampler's exclusion mask (e.g.
    cc.build_exclusion's output) so bulk raster negatives (forest,
    WorldCover) aren't drawn from inside the held-out geographic area
    either, same as the real reference points already are."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(t)]) for t in holdout_tile_ids]
    return unary_union(polys)


# ---------------------------------------------------------------------------
# Persisted held-out cells and the cross-source unit buffer (experiments.yaml I7, I12)
# ---------------------------------------------------------------------------

HOLDOUT_CELLS_FORMAT = 1


def file_sha256(path: str | Path) -> str:
    """Hex sha256 of a file's bytes."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_holdout_cells(
    path: str | Path, cell_ids, h3_resolution: int, params: dict | None = None
) -> str:
    """Write the held-out H3 cells as JSON (review A5, provenance.holdout_cells): the
    sorted cell ids plus the parameters that produced them. Returns the file's sha256,
    which every run that reads the file records in its run_config.json."""
    cells = sorted(str(c) for c in cell_ids)
    bad = [c for c in cells if not h3.is_valid_cell(c) or h3.get_resolution(c) != h3_resolution]
    if bad:
        raise ValueError(
            f"{len(bad)} cell ids are not valid H3 res-{h3_resolution} cells: {bad[:3]}"
        )
    doc = {
        "format": HOLDOUT_CELLS_FORMAT,
        "h3_resolution": int(h3_resolution),
        "n_cells": len(cells),
        "params": params or {},
        "cells": cells,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return file_sha256(path)


def read_holdout_cells(path: str | Path, h3_resolution: int | None = None) -> tuple[set, dict, str]:
    """Read a write_holdout_cells file. Returns (cell id set, the full document, sha256
    of the file). Raises when the file is inconsistent or, if h3_resolution is given,
    was written for another resolution. The path goes through remap_path, so a path
    recorded on another host resolves here."""
    path = remap_path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    cells = doc.get("cells")
    if not isinstance(cells, list) or doc.get("n_cells") != len(cells):
        raise ValueError(f"{path}: 'cells' missing or n_cells does not match")
    if len(set(cells)) != len(cells):
        raise ValueError(f"{path}: duplicated cell ids")
    res = doc.get("h3_resolution")
    if h3_resolution is not None and res != h3_resolution:
        raise ValueError(f"{path}: written for H3 resolution {res}, expected {h3_resolution}")
    bad = [c for c in cells if not h3.is_valid_cell(c) or h3.get_resolution(c) != res]
    if bad:
        raise ValueError(f"{path}: {len(bad)} invalid H3 res-{res} cell ids, e.g. {bad[:3]}")
    return set(cells), doc, file_sha256(path)


def holdout_cells_diagnostics(
    coord_sets: dict[str, tuple[np.ndarray, np.ndarray]],
    holdout_tile_ids: set,
    h3_resolution: int = 6,
) -> dict:
    """compute_shared_holdout_tiles' diagnostics for a cell set that was not drawn here
    (read from a holdout_cells.json): how many points of each source fall in it."""
    per_dataset: dict = {}
    n_all = n_ho_all = 0
    cells_seen: set = set()
    for name, (lat, lon) in coord_sets.items():
        tiles = [
            h3.latlng_to_cell(float(a), float(o), h3_resolution)
            for a, o in zip(lat, lon, strict=True)
        ]
        cells_seen |= set(tiles)
        n_ho = sum(t in holdout_tile_ids for t in tiles)
        per_dataset[name] = {
            "n_points": len(tiles),
            "n_holdout": n_ho,
            "achieved_holdout_frac": n_ho / len(tiles) if tiles else 0.0,
        }
        n_all += len(tiles)
        n_ho_all += n_ho
    return {
        "n_points_combined": n_all,
        "n_tiles_combined": len(cells_seen),
        "n_holdout_tiles": len(holdout_tile_ids),
        "n_holdout_tiles_with_points": len(cells_seen & set(holdout_tile_ids)),
        "achieved_holdout_frac_combined": n_ho_all / n_all if n_all else 0.0,
        "per_dataset": per_dataset,
    }


_EARTH_RADIUS_M = 6_371_008.8


def _unit_sphere_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """(N, 3) Cartesian coordinates in metres on a spherical Earth. The chord between
    two points differs from the great-circle distance by under 1 mm at 100 m, and this
    works across the AOI's three UTM zones without picking one."""
    lo = np.radians(np.asarray(lon, dtype=np.float64))
    la = np.radians(np.asarray(lat, dtype=np.float64))
    return _EARTH_RADIUS_M * np.column_stack(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    )


def cross_source_buffer_drop(
    train_xs: np.ndarray,
    train_ys: np.ndarray,
    train_units: np.ndarray,
    held_xs: np.ndarray,
    held_ys: np.ndarray,
    buffer_m: float,
) -> np.ndarray:
    """Training rows to drop under the unit-to-unit buffer across sources
    (experiments.yaml split.unit_to_unit_buffer_m, review B1/B11).

    A training unit is dropped, with all its rows, when any of its pixels lies within
    buffer_m metres of any held-out pixel of any source. The distance is pixel centre to
    pixel centre, so for polygons it is the edge-to-edge distance up to one pixel, not
    the centroid distance spatial_holdout_mask uses within a source.

    train_xs/train_ys: lon/lat per training row; train_units: unit id per row (rows of
    one unit share it); held_xs/held_ys: lon/lat of every held-out pixel. Returns a bool
    mask over the training rows, True = drop."""
    from scipy.spatial import cKDTree

    n = len(train_xs)
    if n == 0 or len(held_xs) == 0:
        return np.zeros(n, dtype=bool)
    tree = cKDTree(_unit_sphere_xyz(held_xs, held_ys))
    dist, _ = tree.query(_unit_sphere_xyz(train_xs, train_ys), k=1, distance_upper_bound=buffer_m)
    near = dist < buffer_m
    units = np.asarray(train_units, dtype=object)
    near_units = set(units[near].tolist())
    if not near_units:
        return np.zeros(n, dtype=bool)
    return pd.Series(units).isin(near_units).to_numpy()


# ---------------------------------------------------------------------------
# CV split construction
# ---------------------------------------------------------------------------


def make_group_fold_map(
    group_keys: np.ndarray,
    group_labels: np.ndarray,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_STATE,
) -> dict[str, int]:
    """Stratified fold assignment over UNIQUE groups (groups are class-pure).

    The returned map is the matched-sample fold source: built once from one
    embedding product's group universe and reused so every shared group lands
    in the same fold in both pipelines.
    """
    uniq, first_idx = np.unique(group_keys, return_index=True)
    labels = np.asarray(group_labels)[first_idx]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map: dict[str, int] = {}
    for fold, (_, test_idx) in enumerate(skf.split(np.zeros(len(uniq)), labels)):
        for gi in test_idx:
            fold_map[str(uniq[gi])] = fold
    return fold_map


def make_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    strategy: str,
    n_splits: int = N_SPLITS,
    seed: int = RANDOM_STATE,
    fold_map: dict[str, int] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(train_idx, test_idx), ...] for the requested fold strategy.

    strategy='random'  - StratifiedKFold over pixels (leaky; back-compat only)
    strategy='grouped' - all pixels of a group land in one fold. The fold source
                         is computed fresh (StratifiedGroupKFold) unless fold_map
                         is given - a precomputed group→fold map (e.g. from a
                         matched-sample export, see make_group_fold_map), so two
                         pipelines share identical folds.
    """
    dummy_X = np.zeros(len(y))
    if strategy == "random":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(skf.split(dummy_X, y))
    if strategy == "grouped":
        if fold_map is None:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            return list(sgkf.split(dummy_X, y, groups=groups))
        fold_of = np.array([fold_map.get(str(g), -1) for g in groups])
        n_unmapped = int((fold_of == -1).sum())
        if n_unmapped:
            _log(f"  WARNING: {n_unmapped:,} pixels in groups missing from fold_map - excluded")
        splits = []
        all_idx = np.arange(len(y))
        for fold in range(n_splits):
            test_idx = all_idx[fold_of == fold]
            train_idx = all_idx[(fold_of != fold) & (fold_of != -1)]
            splits.append((train_idx, test_idx))
        return splits
    raise ValueError(f"Unknown fold strategy: {strategy}")


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def select_threshold(
    proba: np.ndarray, y: np.ndarray, method: str = "f1", sample_weight: np.ndarray | None = None
) -> float:
    """Pick an operating threshold on (training-fold) probabilities. sample_weight (F1
    only): maximise the F1 weighted with these per-row weights (the source weighting of
    the RQ1 sweep's --weighting b1-shares, as x2_transfer.select_threshold_f1)."""
    if sample_weight is not None and method != "f1":
        raise ValueError("a weighted threshold is only defined for method 'f1'")
    if method == "f1":
        prec, rec, thr = precision_recall_curve(y, proba, sample_weight=sample_weight)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0.0)
        # precision_recall_curve returns len(thr) = len(prec) - 1
        best = int(np.argmax(f1[:-1]))
        return float(thr[best])
    if method == "youden":
        fpr, tpr, thr = roc_curve(y, proba)
        best = int(np.argmax(tpr - fpr))
        return float(np.clip(thr[best], 0.0, 1.0))
    raise ValueError(f"Unknown threshold method: {method}")


# ---------------------------------------------------------------------------
# CV runner
# ---------------------------------------------------------------------------


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_pca: int | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    threshold_method: str = "f1",
    label: str = "",
    class_weight: str | None = None,
    sample_weight: np.ndarray | None = None,
    model: str = "lr",
    model_params: dict | None = None,
    threshold_source: str = "oof",
    threshold_weighted: bool = False,
) -> dict:
    """Manual CV loop with per-fold metrics, OOF probabilities and an operating
    threshold t*.

    threshold_source picks how thresholds are selected:
      'oof' (default): t* = threshold_method maximised over the pooled out-of-fold
          probabilities - every pixel scored by a model that never saw it, i.e. a
          held-out validation set (as Kalischek et al. 2023 chose their F1-optimal
          0.65). t* is what downstream evaluations outside the CV (drone fields,
          spatial holdouts, PLUTo, maps) apply unchanged. Thresholded metrics INSIDE
          the CV are cross-fitted so they never see a threshold tuned on their own
          labels: fold k is scored at t_k, maximised on the OOF probabilities of all
          other folds (per_fold[k]['t_crossfit']; per row in 'oof_eval_threshold').
      'train_median': the pre-2026-10 rule, kept to reproduce old runs - t* is the
          median over folds of the threshold maximised on each TRAINING fold's own
          (in-sample) probabilities, and fold k is scored at that fold's t_train.
          High-capacity heads (rf/xgb/mlp) partially memorise their training fold,
          so this t* is overfit in a head-specific way (e.g. xgb t*~0.9 vs a
          test-optimal ~0.5).

    Both t* candidates are always computed, logged and returned. Score the OOF
    probabilities yourself (e.g. plot_level_metrics) at res['oof_eval_threshold'],
    not at t*, or t* is evaluated on the data it was tuned on.

    model: compass_models registry key (default 'lr' - the historical head).
    model_params: optional classifier-param overrides applied per fold via
    pipe.set_params(clf__<k>=v) - e.g. {'random_state': 43} for seed-spread
    checks on the MLP.

    sample_weight: optional per-row weight (see --class-weight stratified), passed to
    the classifier via 'clf__sample_weight' (rejected for models without support).
    Don't combine Horvitz-Thompson weights with class_weight='balanced' (double-corrects
    the same imbalance); per-source weights with mean 1 per class (b1_share_weights)
    are meant to multiply with the balanced class weights.

    threshold_weighted: every threshold (t_train, the OOF t*, the cross-fitted t_k) is
    the F1-max of the F1 weighted with sample_weight, as the fit is; False (default)
    keeps the unweighted thresholds of every earlier run."""
    if sample_weight is not None and not compass_models.get_spec(model).supports_sample_weight:
        raise ValueError(f"model '{model}' does not support sample_weight")
    if threshold_source not in ("oof", "train_median"):
        raise ValueError(f"Unknown threshold_source: {threshold_source}")
    if threshold_weighted and sample_weight is None:
        raise ValueError("threshold_weighted needs sample_weight")
    tw = sample_weight if threshold_weighted else None
    per_fold: list[dict] = []
    oof_proba = np.full(len(y), np.nan, dtype=np.float32)
    fold_id = np.full(len(y), -1, dtype=np.int8)
    roc_curves: list[tuple[np.ndarray, np.ndarray, float]] = []

    for fold, (tr, te) in enumerate(splits):
        pipe = build_pipeline(n_pca, class_weight=class_weight, model=model)
        if model_params:
            pipe.set_params(**{f"clf__{k}": v for k, v in model_params.items()})
        if sample_weight is not None:
            pipe.fit(X[tr], y[tr], clf__sample_weight=sample_weight[tr])
        else:
            pipe.fit(X[tr], y[tr])
        proba_te = pipe.predict_proba(X[te])[:, 1]
        proba_tr = pipe.predict_proba(X[tr])[:, 1]
        t_train = select_threshold(
            proba_tr, y[tr], threshold_method, None if tw is None else tw[tr]
        )
        oof_proba[te] = proba_te
        fold_id[te] = fold

        fpr, tpr, _ = roc_curve(y[te], proba_te)
        fold_auc = auc(fpr, tpr)
        roc_curves.append((fpr, tpr, fold_auc))

        per_fold.append(
            {
                "fold": fold,
                "roc_auc": float(fold_auc),
                "auprc": float(average_precision_score(y[te], proba_te)),
                "t_train": float(t_train),
                "n_test": len(te),
                "pos_frac_test": float(y[te].mean()),
            }
        )

    scored = ~np.isnan(oof_proba)  # rows outside every test fold stay NaN
    train_median_threshold = float(np.median([f["t_train"] for f in per_fold]))
    oof_threshold = select_threshold(
        oof_proba[scored], y[scored], threshold_method, None if tw is None else tw[scored]
    )
    selected_threshold = oof_threshold if threshold_source == "oof" else train_median_threshold

    # Thresholded per-fold metrics, at a threshold that never saw the fold's labels.
    oof_eval_threshold = np.full(len(y), np.nan, dtype=np.float32)
    for fold_metrics, (_, te) in zip(per_fold, splits, strict=True):
        fold = fold_metrics["fold"]
        others = scored & (fold_id != fold)
        if len(np.unique(y[others])) == 2:
            t_crossfit = select_threshold(
                oof_proba[others], y[others], threshold_method, None if tw is None else tw[others]
            )
        else:  # a single fold has no other OOF rows to tune on
            t_crossfit = fold_metrics["t_train"]
        t_fold = t_crossfit if threshold_source == "oof" else fold_metrics["t_train"]
        oof_eval_threshold[te] = t_crossfit if threshold_source == "oof" else selected_threshold
        pred_te = (oof_proba[te] >= t_fold).astype(int)
        fold_metrics.update(
            {
                "f1": float(f1_score(y[te], pred_te)),
                "precision": float(precision_score(y[te], pred_te, zero_division=0)),
                "recall": float(recall_score(y[te], pred_te, zero_division=0)),
                "t_crossfit": float(t_crossfit),
            }
        )
        _log(
            f"    [{label}] fold {fold}: AUROC={fold_metrics['roc_auc']:.4f} "
            f"F1={fold_metrics['f1']:.4f} t={t_fold:.3f} "
            f"n={fold_metrics['n_test']:,} pos%={fold_metrics['pos_frac_test']:.1%}"
        )

    pixel = summarize_folds(per_fold)
    _log(
        f"    [{label}] CV AUROC {pixel['roc_auc']['mean']:.4f} ± {pixel['roc_auc']['std']:.4f}, "
        f"F1 {pixel['f1']['mean']:.4f} ± {pixel['f1']['std']:.4f}, t*={selected_threshold:.3f} "
        f"({threshold_source}; oof={oof_threshold:.3f}, train_median={train_median_threshold:.3f})"
    )
    return {
        "per_fold": per_fold,
        "pixel": pixel,
        "oof_proba": oof_proba,
        "fold_id": fold_id,
        "selected_threshold": selected_threshold,
        "threshold_source": threshold_source,
        "oof_threshold": oof_threshold,
        "train_median_threshold": train_median_threshold,
        "oof_eval_threshold": oof_eval_threshold,
        "roc_curves": roc_curves,
    }


def summarize_folds(per_fold: list[dict]) -> dict:
    out = {}
    for metric in ("roc_auc", "auprc", "f1", "precision", "recall"):
        if metric not in per_fold[0]:
            continue
        vals = np.array([f[metric] for f in per_fold])
        out[metric] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


# ---------------------------------------------------------------------------
# Plot-level metrics
# ---------------------------------------------------------------------------


def plot_level_metrics(
    oof_proba: np.ndarray, y: np.ndarray, groups: np.ndarray, threshold: float | np.ndarray
) -> dict:
    """One mean OOF probability per group (groups are class-pure) → group-level
    AUROC and threshold metrics. The honest evaluation unit (~607 plots + blocks).

    threshold: a scalar, or a per-row array such as run_cv's 'oof_eval_threshold'
    (cross-fitted per fold); a group is then scored at the mean of its rows'
    thresholds (identical within a group under grouped CV). 'threshold' in the
    result is the mean group threshold."""
    valid = ~np.isnan(oof_proba)
    uniq, inv = np.unique(np.asarray(groups)[valid], return_inverse=True)
    sums = np.bincount(inv, weights=oof_proba[valid])
    counts = np.bincount(inv)
    g_proba = sums / counts
    # group label = label of its pixels (class-pure by construction)
    g_label = np.zeros(len(uniq))
    np.maximum.at(g_label, inv, y[valid])
    if np.ndim(threshold) == 0:
        g_threshold = np.full(len(uniq), float(threshold))
    else:
        g_threshold = np.bincount(inv, weights=np.asarray(threshold)[valid]) / counts
    g_pred = (g_proba >= g_threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(g_label, g_proba)),
        "f1": float(f1_score(g_label, g_pred)),
        "precision": float(precision_score(g_label, g_pred, zero_division=0)),
        "recall": float(recall_score(g_label, g_pred, zero_division=0)),
        "threshold": float(g_threshold.mean()),
        "n_pos_groups": int(g_label.sum()),
        "n_neg_groups": int((g_label == 0).sum()),
    }


def plot_level_per_fold(
    oof_proba: np.ndarray, fold_id: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> dict:
    """Plot-level AUROC computed within each fold separately, then summarized.

    Addresses the review point that the plot-level AUROC (the inferentially
    meaningful unit) is reported as a bare point estimate. Each fold's
    out-of-fold group-mean scores give one plot-level AUROC; we report the
    mean +/- SD across folds so the headline plot-level number carries a CI.
    """
    per_fold: list[float] = []
    for f in sorted({int(v) for v in np.unique(fold_id) if v >= 0}):
        sel = fold_id == f
        uniq, inv = np.unique(np.asarray(groups)[sel], return_inverse=True)
        sums = np.bincount(inv, weights=oof_proba[sel])
        counts = np.bincount(inv)
        g_proba = sums / counts
        g_label = np.zeros(len(uniq))
        np.maximum.at(g_label, inv, y[sel])
        if len(np.unique(g_label)) < 2:
            continue
        per_fold.append(float(roc_auc_score(g_label, g_proba)))
    arr = np.array(per_fold)
    return {
        "per_fold": per_fold,
        "mean": float(arr.mean()) if len(arr) else None,
        "std": float(arr.std()) if len(arr) else None,
        "n_folds": len(arr),
    }


# ---------------------------------------------------------------------------
# Out-of-fold probability persistence
# ---------------------------------------------------------------------------


def save_oof(
    run_dir: Path,
    config_key: str,
    res: dict,
    y: np.ndarray,
    groups: np.ndarray,
) -> str:
    """Persist one config's out-of-fold probabilities next to its metrics.

    run_cv() computes these but they used to be discarded once the summary
    metrics were derived, which left no way to re-read a model at a different
    operating point short of a full refit. That matters here: every fold is
    thresholded at its own threshold (`t_crossfit`, or `t_train` under the old
    rule), and the thresholds differ
    systematically between products, so a cross-model UA/PA/F1 comparison
    compares two different operating points as much as two models. Re-reading
    them at a matched operating point needs exactly these arrays.

    Written to <run_dir>/oof/<config_key>.npz, in the pixel order of `y`:
      oof_proba  float32  test-fold probability (NaN if never in a test fold)
      fold_id    int8     test-fold index, -1 if unassigned
      y          int8     label
      groups     str      plot / negative-block id, for group-level re-aggregation
    Returns the path relative to run_dir, for recording in metrics.json.
    """
    oof_dir = run_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    out = oof_dir / f"{config_key}.npz"
    np.savez_compressed(
        out,
        oof_proba=np.asarray(res["oof_proba"], dtype=np.float32),
        fold_id=np.asarray(res["fold_id"], dtype=np.int8),
        y=np.asarray(y).astype(np.int8),
        groups=np.asarray(groups).astype(str),
    )
    return out.relative_to(run_dir).as_posix()


# ---------------------------------------------------------------------------
# Paired fold comparison
# ---------------------------------------------------------------------------


def paired_fold_test(
    per_fold_a: list[dict], per_fold_b: list[dict], metric: str = "roc_auc"
) -> dict:
    """Fold-wise delta (a - b) with paired t-test; Wilcoxon if scipy available."""
    a = np.array([f[metric] for f in sorted(per_fold_a, key=lambda f: f["fold"])])
    b = np.array([f[metric] for f in sorted(per_fold_b, key=lambda f: f["fold"])])
    assert len(a) == len(b), "fold counts differ"
    delta = a - b
    n = len(delta)
    out = {
        "metric": metric,
        "delta_per_fold": [float(d) for d in delta],
        "mean": float(delta.mean()),
        "std": float(delta.std(ddof=1)),
    }
    try:
        from scipy import stats

        p_t = float(stats.ttest_rel(a, b).pvalue)
        out["p_ttest"] = None if np.isnan(p_t) else p_t
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p_w = float(stats.wilcoxon(a, b).pvalue)
            out["p_wilcoxon"] = None if np.isnan(p_w) else p_w
        except ValueError:
            out["p_wilcoxon"] = None  # all-zero deltas
    except ImportError:
        # manual paired t-test
        se = delta.std(ddof=1) / np.sqrt(n)
        t_stat = delta.mean() / se if se > 0 else np.inf
        out["t_stat"] = float(t_stat)
        out["p_ttest"] = None
        out["p_wilcoxon"] = None
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def roc_figure(roc_curves: list[tuple], out_png: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    aucs = [c[2] for c in roc_curves]
    for fold, (fpr, tpr, fold_auc) in enumerate(roc_curves):
        ax.plot(fpr, tpr, alpha=0.4, label=f"Fold {fold + 1} AUC={fold_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} - AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def calibration_figure(
    proba: np.ndarray, y: np.ndarray, out_png: Path, n_bins: int = 10, title: str = "Calibration"
) -> dict:
    valid = ~np.isnan(proba)
    frac_pos, mean_pred = calibration_curve(
        y[valid], proba[valid], n_bins=n_bins, strategy="uniform"
    )
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(mean_pred, frac_pos, "o-", color="steelblue", label="Model")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return {
        "mean_pred": [float(v) for v in mean_pred],
        "frac_pos": [float(v) for v in frac_pos],
        "n_bins": n_bins,
    }


def explained_variance_figure(
    blocks: list[tuple[str, np.ndarray]],
    out_png: Path,
    n_sub: int = 50_000,
    seed: int = RANDOM_STATE,
    mark_k: tuple[int, ...] = (8, 16, 32, 64, 128),
) -> dict:
    """Cumulative explained-variance curves (standardized PCA on a subsample).

    Mirrors Corley & Robinson (2026a) DeltaBit methodology.
    """
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    out: dict[str, list[float]] = {}
    for label, X in blocks:
        idx = rng.choice(len(X), min(n_sub, len(X)), replace=False)
        Xs = StandardScaler().fit_transform(np.asarray(X[idx], dtype=np.float64))
        pca = PCA(n_components=min(Xs.shape[1], len(idx)), random_state=seed)
        pca.fit(Xs)
        cum = np.cumsum(pca.explained_variance_ratio_)
        out[label] = [float(v) for v in cum]
        ax.plot(np.arange(1, len(cum) + 1), cum, label=f"{label} ({Xs.shape[1]}-d)")
    for k in mark_k:
        ax.axvline(k, color="grey", linewidth=0.5, linestyle=":")
        ax.text(k, 0.02, str(k), fontsize=7, color="grey", ha="center")
    ax.set_xscale("log")
    ax.set_xlabel("Number of principal components (log scale)")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    ax.set_title("Cumulative explained variance - standardized embeddings")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Disk-backed row arrays for the dataset build (C2.4: extraction memory)
# ---------------------------------------------------------------------------
# The RQ1 sweep used to hold every source's (N, years, dims) stack in RAM and concatenate
# them, so the old and the new array were alive together (about 2x the cache at the peak).
# Now each extraction is written to a spill file as it comes in, the training stacks are
# lazy RowStacks over those files, and save_npz_streaming writes the cache from them in
# chunks. The cache is an ordinary np.savez archive (np.load reads it as before).

NPZ_CHUNK_BYTES = 256 * 2**20  # bytes per chunk when a RowStack is streamed


class RowSink:
    """Append-only (N, *row_shape) array on disk: an extractor appends its per-unit
    chunks, finish() returns them as one read-only memmap (an empty in-RAM array when
    nothing was appended). Only one chunk is in RAM at a time."""

    def __init__(self, path: str | Path, row_shape: tuple[int, ...], dtype=np.float32) -> None:
        self.path = Path(path)
        self.row_shape = tuple(int(v) for v in row_shape)
        self.dtype = np.dtype(dtype)
        self.n = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "wb")  # noqa: SIM115 -- closed in finish()

    def append(self, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        if arr.shape[1:] != self.row_shape:
            raise ValueError(f"row shape {arr.shape[1:]} != {self.row_shape}")
        self._fh.write(arr.tobytes())
        self.n += len(arr)

    def finish(self) -> np.ndarray:
        self._fh.close()
        if self.n == 0:
            self.path.unlink(missing_ok=True)
            return np.zeros((0, *self.row_shape), dtype=self.dtype)
        return np.memmap(self.path, dtype=self.dtype, mode="r", shape=(self.n, *self.row_shape))


def spill_array(arr: np.ndarray, path: str | Path) -> np.ndarray:
    """`arr` written to `path` (.npy) and returned re-opened as a read-only memmap, so the
    caller can drop the in-RAM copy. Memmaps (already on disk) and empty arrays come back
    as they are."""
    if isinstance(arr, np.memmap) or len(arr) == 0:
        return arr
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return np.load(path, mmap_mode="r")


class RowStack:
    """Row-wise concatenation of arrays with equal trailing shape (in RAM or memmaps),
    never materialised: `rows` (None = all, in order) selects and orders global rows.
    take() composes selections; chunks() yields the selected rows in bounded pieces."""

    def __init__(self, parts: list[np.ndarray], rows: np.ndarray | None = None) -> None:
        parts = [p for p in parts if p is not None]
        if not parts:
            raise ValueError("RowStack needs at least one part")
        self.row_shape = tuple(parts[0].shape[1:])
        if any(tuple(p.shape[1:]) != self.row_shape for p in parts):
            raise ValueError("RowStack parts differ in their trailing shape")
        self.dtype = np.result_type(*[p.dtype for p in parts])
        self.parts = parts
        self.offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
        self.rows = None if rows is None else np.asarray(rows, dtype=np.int64)

    @property
    def n_total(self) -> int:
        return int(self.offsets[-1])

    def __len__(self) -> int:
        return self.n_total if self.rows is None else len(self.rows)

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self), *self.row_shape)

    def take(self, sel: np.ndarray) -> RowStack:
        """Rows of this stack picked by a boolean mask (len(self)) or integer positions."""
        sel = np.asarray(sel)
        if sel.dtype == bool:
            if len(sel) != len(self):
                raise ValueError(f"mask of length {len(sel)} for {len(self)} rows")
            sel = np.flatnonzero(sel)
        base = np.arange(self.n_total, dtype=np.int64) if self.rows is None else self.rows
        return RowStack(self.parts, base[sel.astype(np.int64)])

    def _gather(self, g: np.ndarray) -> np.ndarray:
        out = np.empty((len(g), *self.row_shape), dtype=self.dtype)
        pid = np.searchsorted(self.offsets, g, side="right") - 1
        for i in np.unique(pid):
            m = pid == i
            local = g[m] - self.offsets[i]
            order = np.argsort(local, kind="stable")  # memmap reads in file order
            vals = self.parts[i][local[order]]
            out[np.flatnonzero(m)[order]] = vals
        return out

    def chunks(self, chunk_rows: int | None = None, part_done=None):
        """The selected rows, in order, as in-RAM arrays of at most chunk_rows rows
        (default: about NPZ_CHUNK_BYTES each). part_done(i), when given, is called once per
        part as soon as every selected row of part i has been yielded (with rows in any
        order; a part no row selects counts as done after the first chunk), so a caller
        can free a spill file before the rest of the stack is written."""
        if chunk_rows is None:
            row_bytes = max(1, int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize)
            chunk_rows = max(1, NPZ_CHUNK_BYTES // row_bytes)
        notify = part_done if part_done is not None else (lambda i: None)
        if self.rows is None:
            for i, part in enumerate(self.parts):
                for a in range(0, len(part), chunk_rows):
                    yield np.asarray(part[a : a + chunk_rows], dtype=self.dtype)
                notify(i)
            return
        # Position in self.rows of the last row of each part (-1: no row of that part).
        pid = np.searchsorted(self.offsets, self.rows, side="right") - 1
        last = np.full(len(self.parts), -1, dtype=np.int64)
        np.maximum.at(last, pid, np.arange(len(self.rows), dtype=np.int64))
        pending = set(range(len(self.parts)))
        for a in range(0, len(self.rows), chunk_rows):
            yield self._gather(self.rows[a : a + chunk_rows])
            for i in sorted(i for i in pending if last[i] < a + chunk_rows):
                pending.discard(i)
                notify(i)
        for i in sorted(pending):
            notify(i)

    def to_array(self) -> np.ndarray:
        """All selected rows in RAM (tests and small sets)."""
        if len(self) == 0:
            return np.zeros(self.shape, dtype=self.dtype)
        return np.concatenate(list(self.chunks()), axis=0)


def save_npz_streaming(
    path: str | Path,
    arrays: dict,
    expected: dict[str, tuple[int, ...]] | None = None,
    release=None,
) -> Path:
    """np.savez(path, **arrays) with RowStack values streamed chunk by chunk, so the
    archive is written without assembling those stacks in RAM. The members are standard
    .npy files in an uncompressed zip, exactly what np.load expects. Written to
    '<path>.tmp', checked with verify_npz(tmp, expected) and only then renamed onto the
    real name, so neither a crash nor a corrupt write ever leaves a bad cache there (a
    failed check leaves the .tmp in place for inspection and raises).

    release(arr), when given, is called once for every array (a RowStack part or a plain
    member) as soon as the archive no longer needs it: after its last row was written,
    counting every member that refers to it. The RQ1 sweep frees the spill file behind
    it there, so the spill shrinks while the cache grows. The caller must not read a
    released array again."""
    import zipfile

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    # The member index after which each array (by identity) is no longer needed.
    last_use: dict[int, int] = {}
    for j, val in enumerate(arrays.values()):
        for a in val.parts if isinstance(val, RowStack) else [val]:
            last_use[id(a)] = j
    released: set[int] = set()

    def _release(a, j: int) -> None:
        if release is not None and last_use.get(id(a)) == j and id(a) not in released:
            released.add(id(a))
            release(a)

    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for j, (key, val) in enumerate(arrays.items()):
            with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                if isinstance(val, RowStack):
                    header = {
                        "descr": np.lib.format.dtype_to_descr(val.dtype),
                        "fortran_order": False,
                        "shape": val.shape,
                    }
                    np.lib.format.write_array_header_2_0(fh, header)
                    for chunk in val.chunks(
                        part_done=lambda i, v=val, j=j: _release(v.parts[i], j)
                    ):
                        fh.write(np.ascontiguousarray(chunk, dtype=val.dtype).tobytes())
                else:
                    np.lib.format.write_array(fh, np.asanyarray(val), allow_pickle=True)
            if not isinstance(val, RowStack):
                _release(val, j)
    verify_npz(tmp, expected)
    os.replace(tmp, path)
    return path


def release_spill_file(arr, spill_dir: str | Path) -> Path | None:
    """save_npz_streaming's release for the RQ1 sweep: when `arr` is a memmap over a file
    inside spill_dir, truncate that file to zero and unlink it, and return its path.
    Truncating frees the disk blocks at once even though the memmap still exists (an
    unlink alone frees nothing while any mapping is open), so the memmap must never be
    read again. Anything else (in-RAM arrays, files outside spill_dir) is left alone.

    The truncate goes through an open descriptor: an NFS mount can refuse a truncate
    by path with EINVAL (the 2026-10-29 smoke build died on it) but takes ftruncate. If
    that fails too, the file is left in place for the rmtree after a good build."""
    fname = getattr(arr, "filename", None)
    if fname is None:
        return None
    f = Path(fname).resolve()
    if Path(spill_dir).resolve() not in f.parents or not f.exists():
        return None
    try:
        fd = os.open(f, os.O_WRONLY)
        try:
            os.ftruncate(fd, 0)
        finally:
            os.close(fd)
    except OSError as e:
        _log(f"  spill release: could not truncate {f.name} ({e}); left for the cleanup")
        return None
    f.unlink()
    return f


def npz_member_shapes(path: str | Path) -> dict[str, tuple[tuple[int, ...], str]]:
    """{key: (shape, dtype str)} of every member of an .npz, from the .npy headers only."""
    import zipfile

    out: dict[str, tuple[tuple[int, ...], str]] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as fh:
                version = np.lib.format.read_magic(fh)
                read_header = {
                    (1, 0): np.lib.format.read_array_header_1_0,
                    (2, 0): np.lib.format.read_array_header_2_0,
                }.get(version)
                if read_header is None:  # version 3.0 (utf-8 header), not written by np.save here
                    shape, _, dtype = np.lib.format._read_array_header(fh, version)
                else:
                    shape, _, dtype = read_header(fh)
            out[name.removesuffix(".npy")] = (tuple(shape), str(dtype))
    return out


def npz_member_memmap(path: str | Path, key: str) -> np.ndarray | None:
    """A read-only memmap over one member of an .npz stored uncompressed (np.savez,
    save_npz_streaming), located from the zip and .npy headers; None when the member is
    compressed or holds Python objects (load it with np.load then)."""
    import zipfile

    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{key}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"{path}: bad local zip header for {key}")
        f.seek(info.header_offset + 30 + int.from_bytes(local[26:28], "little")
               + int.from_bytes(local[28:30], "little"))  # fmt: skip
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:  # 3.0 (utf-8 header), no public reader
            shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    if dtype.hasobject:
        return None
    if int(np.prod(shape)) == 0:
        return np.zeros(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=tuple(shape),
                     order="F" if fortran else "C")  # fmt: skip


def verify_npz(path: str | Path, expected: dict[str, tuple[int, ...]] | None = None) -> dict:
    """Check a written cache: every member's CRC (zipfile.testzip reads the whole file)
    and, for each key of `expected`, that the member exists with that shape. Returns
    npz_member_shapes(path); raises RuntimeError on any problem."""
    import zipfile

    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"{path}: member {bad} fails its CRC check")
    shapes = npz_member_shapes(path)
    for key, shape in (expected or {}).items():
        if key not in shapes:
            raise RuntimeError(f"{path}: member {key!r} missing")
        if tuple(shapes[key][0]) != tuple(shape):
            raise RuntimeError(f"{path}: {key!r} has shape {shapes[key][0]}, expected {shape}")
    return shapes


# ---------------------------------------------------------------------------
# Source weighting (C2.6: l_ablation.py --weighting, the RQ1 sweep's --weighting)
# ---------------------------------------------------------------------------

BINARY_CLASS_NAMES = {1: "cocoa", 0: "background"}


def b1_share_weights(
    y: np.ndarray, sources: np.ndarray, ref_shares: dict[str, dict[str, float]]
) -> np.ndarray:
    """Per-row weights: within each class, source s gets total weight share_s * n_class
    (its reference share renormalised over the sources present), so the weights have mean
    1 per class and the balanced class weights stay balanced."""
    w = np.zeros(len(y), np.float64)
    for c, cname in BINARY_CLASS_NAMES.items():
        m = y == c
        if not m.any():
            continue
        ref = ref_shares.get(cname, {})
        srcs, n = np.unique(sources[m], return_counts=True)
        unknown = [str(s) for s in srcs if str(s) not in ref]
        if unknown:
            raise SystemExit(
                f"--weighting b1-shares: {cname} sources {unknown} are not in the reference "
                f"composition ({sorted(ref)})"
            )
        tot_ref = sum(ref[str(s)] for s in srcs)
        if tot_ref <= 0:
            raise SystemExit(f"--weighting b1-shares: reference shares of {cname} sum to 0")
        n_c = int(m.sum())
        for s, k in zip(srcs, n, strict=True):
            w[m & (sources == s)] = ref[str(s)] / tot_ref * n_c / k
    return w


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


HANSEN_VERSION_LAST_YEAR = 2024  # Hansen GFC-2024 v1.12: lossyear codes 1..24 = 2001..2024


def hansen_loss_after(
    lon: np.ndarray,
    lat: np.ndarray,
    first_year: int,
    last_year: int = 2025,
    workers: int = 4,
    lossyear: np.ndarray | None = None,
) -> np.ndarray:
    """True where the Hansen GFC lossyear at (lon, lat) lies in first_year..last_year
    (codes year - 2000; 0 = no loss, < 0 = no data -> False). The lossyear values are read
    with kalischek_band_check.read_hansen (the Hansen GFC-2024 v1.12 tiles the repo uses
    for T3 and the Kalischek band check), unless given as `lossyear` (tests, reuse). That
    version ends in 2024, so a last_year of 2025 adds no codes."""
    if lossyear is None:
        import kalischek_band_check as kb

        lossyear = kb.read_hansen("lossyear", np.asarray(lon), np.asarray(lat), workers)
    ly = np.asarray(lossyear).astype(np.int64)
    return (ly >= first_year - 2000) & (ly <= last_year - 2000)


def block_index(unit_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(i, j) of map-derived block units '<source>:blk_<i>_<j>' / '<source>:cblk_<i>_<j>'
    (neg_block_groups keys; the block covers lon [i, i+1) * BLOCK_DEG, lat [j, j+1) *
    BLOCK_DEG). Raises ValueError on any other unit id."""
    ij = []
    for u in np.asarray(unit_ids).astype(str).tolist():
        parts = u.split(":", 1)[-1].rsplit("_", 2)
        if len(parts) != 3 or parts[0] not in ("blk", "cblk"):
            raise ValueError(f"not a 2 km block unit: {u!r}")
        _, i, j = parts
        ij.append((int(i), int(j)))
    a = np.array(ij, dtype=np.int64).reshape(-1, 2)
    return a[:, 0], a[:, 1]


def hansen_block_loss(
    bi: np.ndarray,
    bj: np.ndarray,
    first_year: int,
    last_year: int,
    block_deg: float = BLOCK_DEG,
    paths: dict[str, list[Path]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per block (bi[k], bj[k]): (n land pixels, n land pixels with Hansen loss in
    first_year..last_year, loss share). Land = Hansen datamask 1; a pixel belongs to the
    block holding its centre. The rasters are read one block row (latitude band) at a
    time per tile. paths: {'lossyear': [...], 'datamask': [...]} aligned tile lists
    (default: the Hansen GFC-2024 v1.12 tiles of kalischek_band_check)."""
    import rasterio
    from rasterio.windows import Window

    if paths is None:
        import kalischek_band_check as kb

        paths = {
            layer: [kb.HDIR / f"Hansen_GFC-2024-v1.12_{layer}_{t}.tif" for t in kb.HANSEN_TILES]
            for layer in ("lossyear", "datamask")
        }
    bi, bj = np.asarray(bi, np.int64), np.asarray(bj, np.int64)
    n_land = np.zeros(len(bi), np.int64)
    n_loss = np.zeros(len(bi), np.int64)
    lo, hi = first_year - 2000, last_year - 2000
    for p_ly, p_dm in zip(paths["lossyear"], paths["datamask"], strict=True):
        with rasterio.open(p_ly) as ly_src, rasterio.open(p_dm) as dm_src:
            tr = ly_src.transform
            res_x, res_y = tr.a, -tr.e
            for j in np.unique(bj):
                sel = np.flatnonzero(bj == j)
                lat0, lat1 = j * block_deg, (j + 1) * block_deg
                lon0 = bi[sel].min() * block_deg
                lon1 = (bi[sel].max() + 1) * block_deg
                r0 = max(int(np.floor((tr.f - lat1) / res_y)), 0)
                r1 = min(int(np.ceil((tr.f - lat0) / res_y)), ly_src.height)
                c0 = max(int(np.floor((lon0 - tr.c) / res_x)), 0)
                c1 = min(int(np.ceil((lon1 - tr.c) / res_x)), ly_src.width)
                if r1 <= r0 or c1 <= c0:
                    continue
                win = Window(c0, r0, c1 - c0, r1 - r0)
                ly = ly_src.read(1, window=win).astype(np.int64)
                dm = dm_src.read(1, window=win)
                lat_c = tr.f - (np.arange(r0, r1) + 0.5) * res_y
                lon_c = tr.c + (np.arange(c0, c1) + 0.5) * res_x
                in_row = np.floor(lat_c / block_deg).astype(np.int64) == j
                col_blk = np.floor(lon_c / block_deg).astype(np.int64)
                land = (dm == 1) & in_row[:, None]
                lost = land & (ly >= lo) & (ly <= hi)
                land_c = land.sum(axis=0)
                lost_c = lost.sum(axis=0)
                blocks, inv = np.unique(col_blk, return_inverse=True)
                land_b = np.bincount(inv, weights=land_c, minlength=len(blocks))
                lost_b = np.bincount(inv, weights=lost_c, minlength=len(blocks))
                pos = np.searchsorted(blocks, bi[sel])
                ok = (pos < len(blocks)) & (blocks[np.minimum(pos, len(blocks) - 1)] == bi[sel])
                n_land[sel[ok]] += land_b[pos[ok]].astype(np.int64)
                n_loss[sel[ok]] += lost_b[pos[ok]].astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(n_land > 0, n_loss / np.maximum(n_land, 1), np.nan)
    return n_land, n_loss, share


def load_threshold(metrics_json: Path) -> float:
    """Read the single operating threshold t* from an AEF run's metrics.json."""
    m = json.loads(Path(metrics_json).read_text())
    return float(m["threshold"]["value"])
