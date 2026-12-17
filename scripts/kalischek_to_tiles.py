"""Cut the Kalischek et al. 2023 cocoa probability map into uint8 tiles on the AEF tile grids.

The map on the share is a float32 export in EPSG:4326 at 0.0000905 degrees with NaN outside
Cote d'Ivoire and Ghana (`kalischek_prob_vrt` in data_paths.local.yaml). Our own probability
maps (aef_predict_tile*.py) are uint8 whole-percent, 255 = nodata, on the grid of the AEF
tile they were predicted from, and area_matched_eval.py / aef_validate.py read exactly that
convention. This script writes the Kalischek map in the same convention, one file per
AEF_TILES entry, resampled with nearest neighbour onto the grid of that tile's AEF GeoTIFF
(any available year; all years of a tile share one grid). Nearest neighbour keeps the
published probabilities unchanged; the two grids differ by about 0.8 percent in pixel size.

Tiles whose AEF GeoTIFF is not available yet are skipped; rerun once they are.

Usage:
    uv run python scripts/kalischek_to_tiles.py
    uv run python scripts/kalischek_to_tiles.py --tiles 30NVN 30NWN --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_common as cc

NODATA = 255  # uint8 convention shared with aef_predict_tile.py
BLOCK = 2048


def tile_grid(tile_id: str) -> tuple[Path, dict] | None:
    for year in range(2025, 2016, -1):
        p = cc.aef_tile_year_path(tile_id, year)
        if p is not None:
            with rasterio.open(p) as src:
                return p, {
                    "crs": src.crs,
                    "transform": src.transform,
                    "width": src.width,
                    "height": src.height,
                }
    return None


def convert(src_path: Path, grid: dict, out_path: Path) -> dict:
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "crs": grid["crs"],
        "transform": grid["transform"],
        "width": grid["width"],
        "height": grid["height"],
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "predictor": 2,
        "bigtiff": "if_safer",
    }
    n_valid = 0
    n_cocoa = 0
    with rasterio.open(src_path) as src:
        vrt = WarpedVRT(
            src,
            crs=grid["crs"],
            transform=grid["transform"],
            width=grid["width"],
            height=grid["height"],
            resampling=Resampling.nearest,
            src_nodata=np.nan,
            nodata=np.nan,
        )
        with vrt, rasterio.open(out_path, "w", **profile) as dst:
            for r0 in range(0, grid["height"], BLOCK):
                for c0 in range(0, grid["width"], BLOCK):
                    h = min(BLOCK, grid["height"] - r0)
                    w = min(BLOCK, grid["width"] - c0)
                    win = rasterio.windows.Window(c0, r0, w, h)
                    p = vrt.read(1, window=win)
                    valid = np.isfinite(p)
                    out = np.full(p.shape, NODATA, dtype=np.uint8)
                    out[valid] = np.clip(np.rint(p[valid] * 100.0), 0, 100).astype(np.uint8)
                    dst.write(out, 1, window=win)
                    n_valid += int(valid.sum())
                    n_cocoa += int((p[valid] >= 0.65).sum())
    return {"n_valid": n_valid, "n_cocoa_at_065": n_cocoa}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=cc.DATA_PATHS.get("kalischek_prob_vrt"))
    ap.add_argument("--out-dir", type=Path, default=cc.DATA_PATHS.get("kalischek_tiles_dir"))
    ap.add_argument("--tiles", nargs="+", default=cc.AEF_TILES)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not args.src or not Path(args.src).exists():
        sys.exit(f"Kalischek map not found: {args.src}")
    if not args.out_dir:
        sys.exit("set kalischek_tiles_dir in data_paths.local.yaml or pass --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    done = skipped = 0
    for tile_id in args.tiles:
        out_path = args.out_dir / f"kalischek_prob_{tile_id}_uint8.tif"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path.name} exists")
            skipped += 1
            continue
        g = tile_grid(tile_id)
        if g is None:
            print(f"[skip] {tile_id}: no AEF GeoTIFF available for the grid")
            skipped += 1
            continue
        ref, grid = g
        tmp = out_path.with_suffix(".tif.part")
        stats = convert(args.src, grid, tmp)
        tmp.rename(out_path)
        share = stats["n_cocoa_at_065"] / max(stats["n_valid"], 1)
        print(
            f"[ok]   {out_path.name}  grid from {ref.name}  valid px {stats['n_valid']:,}  cocoa at 0.65: {share:.1%}"
        )
        done += 1
    print(f"done={done} skipped={skipped}")


if __name__ == "__main__":
    main()
