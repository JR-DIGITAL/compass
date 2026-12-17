"""
Apply the AEF logistic regression model to the full AEF tile(s).

Runs one tile at a time by default, across every entry in cc.AEF_TILES
(pass --tile for just one). Reads the AEF raster in large chunks, runs the
sklearn pipeline (StandardScaler -> PCA-8 -> LR), and writes a single-band
uint8 GeoTIFF per tile of cocoa probability (0-100 = 0%-100%, 255 = nodata).

Memory per chunk: chunk^2 * 64 bytes (int8 read) + chunk^2 * 256 bytes (float32)
  --chunk 1024 -> ~335 MB peak
  --chunk 2048 -> ~1.4 GB peak
  --chunk 4096 -> ~5.3 GB peak  (safe on 32 GB workstations)
  --use-tcd adds ~620 MB (one reprojected TCD raster held for the whole run).
  --use-chm adds another ~620 MB (one reprojected CHM raster), independent of --use-tcd.

Optional  : --use-tcd appends Tree Cover Density (TCD_PATH), reprojected onto
            the AEF grid, as an extra feature per chunk. --use-chm likewise
            appends canopy height (CHM_PATH); combinable with --use-tcd (AEF,
            then TCD, then CHM columns, matching aef_classifier.py's order).
            Required if --model was trained with the matching --use-tcd/
            --use-chm flag(s), must be omitted otherwise (feature count
            mismatch is checked and aborted on, see _check_model_meta).

Full-tile prediction only supports mode='single_year' models - this script
only ever reads a single AEF year (2025), it has no multi-year aggregation.

Usage:
    uv run python scripts/aef_predict_tile.py --model data/aef/<run>/model_single_year_pca8.joblib
    uv run python scripts/aef_predict_tile.py --model data/aef/<run>/model_single_year_pca8.joblib --chunk 4096
    uv run python scripts/aef_predict_tile.py --model data/aef/<run>/model_single_year_pca8.joblib --use-tcd
    uv run python scripts/aef_predict_tile.py --model data/aef/<run>/model_single_year_pca8.joblib --use-chm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import compass_common as cc
import geopandas as gpd
import numpy as np
import rasterio
from compass_models import load_model
from rasterio.features import rasterize as rio_rasterize
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

OSM_CACHE = cc.OSM_CACHE
TCD_PATH = cc.TCD_PATH
CHM_PATH = cc.CHM_PATH
NODATA_OUT = 255  # uint8 nodata sentinel


def _log(msg: str) -> None:
    tqdm.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def _reproject_tcd_to_aef_grid(aef_src: rasterio.DatasetReader) -> np.ndarray:
    """TCD_PATH resampled onto the AEF tile's exact grid, once, so per-chunk
    lookups are a plain array slice. Nearest-neighbour (not bilinear) to match
    the plain pixel-hit lookup training uses (compass_common.raster_lookup_1band).

    TCD_PATH has no nodata band, so uncovered pixels are only detectable via
    dst_nodata (set to -1, outside TCD's real 0-100 range) - a pre-filled
    sentinel gets silently overwritten by the warp kernel otherwise.
    """
    _log(f"Reprojecting TCD ({TCD_PATH}) onto the AEF grid ...")
    tcd_on_aef = np.full((aef_src.height, aef_src.width), -1.0, dtype=np.float32)
    with rasterio.open(TCD_PATH) as tcd_src:
        reproject(
            source=rasterio.band(tcd_src, 1),
            destination=tcd_on_aef,
            src_transform=tcd_src.transform,
            src_crs=tcd_src.crs,
            dst_transform=aef_src.transform,
            dst_crs=aef_src.crs,
            dst_nodata=-1,
            resampling=Resampling.nearest,
        )
    uncovered = tcd_on_aef == -1
    n_uncovered = int(uncovered.sum())
    if n_uncovered:
        _log(
            f"  WARNING: {n_uncovered:,} AEF pixels fall outside TCD's reprojected "
            "coverage - setting TCD=0 there (no real nodata value to fall back on)"
        )
    tcd_on_aef[uncovered] = 0.0
    _log(f"  TCD reprojected: {tcd_on_aef.shape}, mean={tcd_on_aef.mean():.1f}%")
    return tcd_on_aef


def _reproject_chm_to_aef_grid(aef_src: rasterio.DatasetReader) -> np.ndarray:
    """CHM_PATH resampled onto the AEF tile's exact grid, once, mirroring
    _reproject_tcd_to_aef_grid exactly (same nearest-neighbour /
    dst_nodata-sentinel reasoning: CHM_PATH is already at its target ~10m
    resolution - the 1m-to-10m aggregation happened once, offline, when the
    raw CHMv2 tiles were mosaicked - so this step is just grid alignment)."""
    _log(f"Reprojecting CHM ({CHM_PATH}) onto the AEF grid ...")
    chm_on_aef = np.full((aef_src.height, aef_src.width), -1.0, dtype=np.float32)
    with rasterio.open(CHM_PATH) as chm_src:
        reproject(
            source=rasterio.band(chm_src, 1),
            destination=chm_on_aef,
            src_transform=chm_src.transform,
            src_crs=chm_src.crs,
            dst_transform=aef_src.transform,
            dst_crs=aef_src.crs,
            dst_nodata=-1,
            resampling=Resampling.nearest,
        )
    uncovered = chm_on_aef == -1
    n_uncovered = int(uncovered.sum())
    if n_uncovered:
        _log(
            f"  WARNING: {n_uncovered:,} AEF pixels fall outside CHM's reprojected "
            "coverage - setting CHM=0 there (no real nodata value to fall back on)"
        )
    chm_on_aef[uncovered] = 0.0
    _log(f"  CHM reprojected: {chm_on_aef.shape}, mean={chm_on_aef.mean():.1f}m")
    return chm_on_aef


def _rasterize_country_mask_to_aef_grid(
    aef_src: rasterio.DatasetReader, country_geom
) -> np.ndarray:
    """Boolean mask, True where the AEF tile's pixel centre falls inside
    `country_geom` (see cc.load_country_geom), on the tile's exact grid --
    computed once per tile, mirroring _reproject_tcd_to_aef_grid/
    _reproject_chm_to_aef_grid. Used to route each pixel to the right one of
    two region-specific models at prediction time (see --model-ghana/
    --model-civ in aef_predict_tile_multiyear.py). Thin wrapper around
    cc.country_inclusion_mask so the rasterize-polygon-to-mask logic lives in
    one place."""
    mask = cc.country_inclusion_mask(
        country_geom, (aef_src.height, aef_src.width), aef_src.transform
    )
    frac = mask.mean()
    _log(f"  Country mask: {frac * 100:.1f}% of tile inside this region's boundary")
    return mask


def _check_model_meta(model_path: Path, use_tcd: bool, use_chm: bool) -> dict | None:
    """Load the model_<config>.meta.json sidecar aef_classifier.py's
    save_model() writes, and fail fast if this script can't actually produce
    what the model expects (mode, since single_year and mean are both D=64
    so feature count alone can't catch that mismatch). use_chm is read via
    .get() with a False default - meta.json files from before --use-chm
    existed simply don't have the key, and that's a legitimate "not used"."""
    meta_path = model_path.parent / f"{model_path.stem}.meta.json"
    if not meta_path.exists():
        _log(
            f"  WARNING: no {meta_path.name} sidecar found - cannot verify mode/years/"
            "use_tcd/use_chm for this model (pre-metadata legacy run?); proceeding on trust."
        )
        return None
    meta = json.loads(meta_path.read_text())
    meta_use_chm = meta.get("use_chm", False)
    _log(
        f"  Model metadata: mode={meta['mode']} years={meta['years']} "
        f"n_pca={meta['n_pca']} use_tcd={meta['use_tcd']} use_chm={meta_use_chm}"
    )
    if meta["mode"] != "single_year":
        raise SystemExit(
            f"This model was trained with mode={meta['mode']!r} (years={meta['years']}), "
            "but aef_predict_tile.py only ever reads a single AEF year - it has no "
            "multi-year aggregation, so it cannot reproduce mean/concat/concat_recent "
            "features. Full-tile prediction is only supported for mode='single_year' models."
        )
    if bool(meta["use_tcd"]) != use_tcd:
        raise SystemExit(
            f"Model metadata says use_tcd={meta['use_tcd']}, but --use-tcd={use_tcd} was "
            f"passed on the command line - {'pass --use-tcd' if meta['use_tcd'] else 'drop --use-tcd'} "
            "to match how this model was trained."
        )
    if bool(meta_use_chm) != use_chm:
        raise SystemExit(
            f"Model metadata says use_chm={meta_use_chm}, but --use-chm={use_chm} was "
            f"passed on the command line - {'pass --use-chm' if meta_use_chm else 'drop --use-chm'} "
            "to match how this model was trained."
        )
    return meta


def predict_tile(
    model_path: Path,
    out_path: Path,
    chunk: int,
    use_tcd: bool = False,
    use_chm: bool = False,
    tile_id: str = "30NVN",
) -> None:
    _log(f"Loading model from {model_path} ...")
    pipe = load_model(model_path)
    meta = _check_model_meta(model_path, use_tcd, use_chm)

    aef_path = cc.aef_tile_year_path(tile_id, 2025)
    if aef_path is None:
        raise SystemExit(f"No AEF 2025 tile for {tile_id} in {cc.AEF_DIR}")
    _log(f"Opening AEF: {aef_path}")
    with rasterio.open(aef_path) as src:
        profile = src.profile.copy()
        h_total, w_total, n_bands = src.height, src.width, src.count
        peak_mb = (chunk**2 * n_bands * 5) / 1_048_576  # int8 + float32 approx
        _log(
            f"  {h_total} x {w_total} px, {n_bands} bands"
            f"  |  chunk={chunk}  peak RAM/chunk ~{peak_mb:.0f} MB"
        )

        if meta is not None:
            expected_n = n_bands + (1 if use_tcd else 0) + (1 if use_chm else 0)
            if meta["n_features_in"] != expected_n:
                raise SystemExit(
                    f"Model was fit on {meta['n_features_in']} features, but this run would "
                    f"feed {expected_n} ({n_bands} AEF bands"
                    f"{' + 1 TCD' if use_tcd else ''}"
                    f"{' + 1 CHM' if use_chm else ''}) - aborting rather than silently "
                    "producing a wrong prediction."
                )

        tcd_full = _reproject_tcd_to_aef_grid(src) if use_tcd else None
        chm_full = _reproject_chm_to_aef_grid(src) if use_chm else None

        profile.update(
            count=1,
            dtype="uint8",
            compress="deflate",
            predictor=2,
            bigtiff="yes",
            nodata=NODATA_OUT,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        row_offsets = range(0, h_total, chunk)
        col_offsets = range(0, w_total, chunk)
        n_chunks = len(row_offsets) * len(col_offsets)
        total_mpx = (h_total * w_total) / 1e6

        t0 = time.time()
        mpx_done = 0.0

        with (
            rasterio.open(out_path, "w", **profile) as dst,
            tqdm(
                total=n_chunks,
                unit="chunk",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ) as pbar,
        ):
            for row_off in row_offsets:
                for col_off in col_offsets:
                    h = min(chunk, h_total - row_off)
                    w = min(chunk, w_total - col_off)
                    window = rasterio.windows.Window(col_off, row_off, w, h)

                    data = src.read(window=window)  # (64, h, w)
                    pixels = data.reshape(n_bands, -1).T.astype(np.float32)

                    nodata = np.all(pixels == 0, axis=1)
                    out = np.full(h * w, NODATA_OUT, dtype=np.uint8)
                    if (~nodata).any():
                        feats = pixels[~nodata]
                        if use_tcd:
                            tcd_chunk = tcd_full[row_off : row_off + h, col_off : col_off + w]
                            tcd_flat = tcd_chunk.reshape(-1)[~nodata]
                            feats = np.hstack([feats, tcd_flat[:, None]])
                        if use_chm:
                            chm_chunk = chm_full[row_off : row_off + h, col_off : col_off + w]
                            chm_flat = chm_chunk.reshape(-1)[~nodata]
                            feats = np.hstack([feats, chm_flat[:, None]])
                        prob = pipe.predict_proba(feats)[:, 1]
                        out[~nodata] = (prob * 100).clip(0, 254).astype(np.uint8)

                    dst.write(out.reshape(1, h, w), window=window)

                    mpx_done += (h * w) / 1e6
                    elapsed = time.time() - t0
                    pbar.set_postfix(
                        done=f"{mpx_done:.1f}/{total_mpx:.1f} Mpx",
                        mb_s=f"{mpx_done * n_bands / elapsed:.0f} MB/s" if elapsed > 0 else "-",
                        refresh=False,
                    )
                    pbar.update(1)

    elapsed = time.time() - t0
    size_mb = out_path.stat().st_size / 1_048_576
    _log(f"Done in {elapsed:.0f}s - {out_path} ({size_mb:.0f} MB)")


def write_gdal_stats(out_path: Path, nodata: int = NODATA_OUT) -> None:
    """Embed min/max/mean/stddev GDAL tags so QGIS renders with the correct
    stretch. Must run last, after apply_osm_mask, so the tags don't go stale
    under a mask.

    nodata: override for callers not using the uint8/255 convention (e.g.
    aef_predict_tile_multiyear.py's uint16 encoding)."""
    with rasterio.open(out_path, "r+") as dst:
        data = dst.read(1)
        is_int = np.issubdtype(data.dtype, np.integer)
        valid = data[data != nodata].astype("float64")
        fmt = (lambda v: str(int(v))) if is_int else (lambda v: f"{v:.6f}")
        dst.update_tags(
            1,
            STATISTICS_MINIMUM=fmt(valid.min()),
            STATISTICS_MAXIMUM=fmt(valid.max()),
            STATISTICS_MEAN=f"{valid.mean():.6f}",
            STATISTICS_STDDEV=f"{valid.std():.6f}",
        )


def apply_osm_mask(out_path: Path) -> None:
    """Zero out OSM urban pixels in the prediction GeoTIFF (in-place)."""
    if not OSM_CACHE.exists():
        _log("  WARNING: OSM cache not found, skipping urban mask")
        return
    _log(f"  Loading OSM urban mask from {OSM_CACHE.name} ...")
    urban_gdf = gpd.read_file(OSM_CACHE)
    with rasterio.open(out_path, "r+") as dst:
        geom_vals = [(geom, 1) for geom in urban_gdf.geometry if geom is not None and geom.is_valid]
        urban_raster = rio_rasterize(
            geom_vals,
            out_shape=(dst.height, dst.width),
            transform=dst.transform,
            fill=0,
            dtype=np.uint8,
        )
        n_masked = int(urban_raster.sum())
        band = dst.read(1)
        band[urban_raster == 1] = 0  # set urban to 0% cocoa probability
        dst.write(band, 1)
    _log(f"  Masked {n_masked:,} urban pixels -> 0")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to model_<config>.joblib (e.g. data/aef/<run>/model_single_year_pca8.joblib)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GeoTIFF path (default: next to model as cocoa_prob_<tile>_aef2025_uint8.tif). "
        "Only valid together with --tile (a single tile) -- ignored/invalid across all tiles.",
    )
    parser.add_argument(
        "--tile",
        default=None,
        choices=cc.AEF_TILES,
        help="Predict a single AEF_TILES entry instead of all of them (default: all tiles).",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=1024,
        help="Read chunk size in pixels (default: 1024; try 2048 or 4096 on large-RAM machines)",
    )
    parser.add_argument(
        "--osm-mask",
        action="store_true",
        help="Post-process: zero out OSM urban pixels after inference",
    )
    parser.add_argument(
        "--use-tcd",
        action="store_true",
        help="Use if --model was trained with aef_classifier.py --use-tcd (65-dim input)",
    )
    parser.add_argument(
        "--use-chm",
        action="store_true",
        help="Use if --model was trained with aef_classifier.py --use-chm (65-dim input, or "
        "66-dim combined with --use-tcd)",
    )
    args = parser.parse_args()

    if args.output and not args.tile:
        raise SystemExit("--output requires --tile (a single output path can't serve all tiles)")

    tiles = [args.tile] if args.tile else cc.AEF_TILES
    for tile_id in tiles:
        if cc.aef_tile_year_path(tile_id, 2025) is None:
            _log(f"  SKIPPING {tile_id}: no AEF 2025 tile downloaded yet")
            continue
        out = args.output or args.model.parent / f"cocoa_prob_{tile_id}_aef2025_uint8.tif"
        predict_tile(
            args.model,
            out,
            chunk=args.chunk,
            use_tcd=args.use_tcd,
            use_chm=args.use_chm,
            tile_id=tile_id,
        )
        if args.osm_mask:
            _log("Applying OSM urban mask ...")
            apply_osm_mask(out)
        write_gdal_stats(out)


if __name__ == "__main__":
    main()
