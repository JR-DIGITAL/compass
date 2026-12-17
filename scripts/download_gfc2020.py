"""Download JRC GFC2020 V3 tiles for CoMPASS ROIs.

JRC Global Forest Cover 2020 (Version 3):
  Bourgoin et al. (2026), Earth System Science Data 18, 1331-1365
  https://doi.org/10.5194/essd-18-1331-2026
  FTP: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/FOREST/GFC2020/LATEST/tiles/

Tile naming: NW-corner convention (e.g. N10_W10 = top-left at 10N/10W, covers 0-10N, 0-10W).

Tiles downloaded:
  JRC_GFC2020_V3_N10_W10.tif  - CIV region (30NVN + 30NVM), 0-10N, 0-10W

East Africa tiles (deferred, download when needed):
  JRC_GFC2020_V3_N10_E20.tif  - 0-10N, 20-30E  (tiles 35MRV/35NRA)
  JRC_GFC2020_V3_N10_E30.tif  - 0-10N, 30-40E  (tiles 36MTE/36NTF/36NUF)
"""

import urllib.request
from pathlib import Path

BASE_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/FOREST/GFC2020/LATEST/tiles/"

TILES = [
    "JRC_GFC2020_V3_N10_W10.tif",  # CIV (30NVN + 30NVM)
    # "JRC_GFC2020_V3_N10_E20.tif", # East Africa - deferred
    # "JRC_GFC2020_V3_N10_E30.tif", # East Africa - deferred
]

OUT_DIR = Path("data/gfc2020")


def progress_hook(filename):
    downloaded = [0]

    def _hook(count, block_size, total_size) -> None:
        downloaded[0] = count * block_size
        pct = min(100, downloaded[0] * 100 // total_size) if total_size > 0 else 0
        mb = downloaded[0] / 1_048_576
        total_mb = total_size / 1_048_576 if total_size > 0 else 0
        print(f"\r  {filename}: {mb:.0f}/{total_mb:.0f} MB ({pct}%)", end="", flush=True)

    return _hook


def download_tile(filename):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename

    if out_path.exists():
        print(
            f"  {filename} already exists ({out_path.stat().st_size / 1_048_576:.0f} MB), skipping."
        )
        return

    url = BASE_URL + filename
    print(f"\n[{filename}] Downloading from JRC FTP...")
    urllib.request.urlretrieve(url, out_path, reporthook=progress_hook(filename))
    print()
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1_048_576:.0f} MB)")


def main():
    print(f"Output directory: {OUT_DIR.resolve()}")
    for tile in TILES:
        download_tile(tile)
    print("\nAll GFC2020 tiles downloaded.")


if __name__ == "__main__":
    main()
