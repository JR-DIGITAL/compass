"""Download ESA WorldCover 2021 v200 tiles for the cocoa multi-tile study area.

Union bbox (44 AEF_TILES, widened for cocoa-coldci): lon -9.00 to 1.19, lat 4.51 to 9.04
(cc.TILE_XMIN/XMAX/TILE_YMIN/TILE_YMAX in compass_common.py). Tiles needed (3x3 degrees,
named by SW corner) -- 4 lon columns (W009, W006, W003, E000) x 3 lat rows (N03, N06, N09):
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_common as cc

TILES = [
    "N03W009",
    "N03W006",
    "N03W003",
    "N03E000",
    "N06W009",
    "N06W006",
    "N06W003",
    "N06E000",
    "N09W009",
    "N09W006",
    "N09W003",
    "N09E000",
]
BASE_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
OUT_DIR = Path(cc.DATA_PATHS["worldcover_dir"])


def _progress(name: str) -> object:
    downloaded = [0]

    def _hook(count: int, block_size: int, total_size: int) -> None:
        downloaded[0] = count * block_size
        pct = min(100, downloaded[0] * 100 // total_size) if total_size > 0 else 0
        mb = downloaded[0] / 1_048_576
        total_mb = total_size / 1_048_576 if total_size > 0 else 0
        print(f"\r  {name}: {mb:.0f}/{total_mb:.0f} MB ({pct}%)", end="", flush=True)

    return _hook


def download_tile(tile: str) -> None:
    fname = f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    out = OUT_DIR / fname
    if out.exists():
        print(f"  {fname} already exists, skipping.")
        return
    url = f"{BASE_URL}/{fname}"
    print(f"\nDownloading {fname} ...")
    try:
        urllib.request.urlretrieve(url, out, reporthook=_progress(fname))
        print(f"\n  Saved {out} ({out.stat().st_size / 1_048_576:.0f} MB)")
    except Exception as e:
        out.unlink(missing_ok=True)
        print(f"\n  ERROR: {e}")
        print("  Download manually from https://worldcover2021.esa.int/downloader")
        sys.exit(1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {OUT_DIR.resolve()}")
    for tile in TILES:
        download_tile(tile)
    print("\nDone.")


if __name__ == "__main__":
    main()
