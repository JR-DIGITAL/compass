"""Download JRC GFC2020 tiles for the study area.

JRC Global Forest Cover 2020:
  Bourgoin et al. (2026), Earth System Science Data 18, 1331-1365
  https://doi.org/10.5194/essd-18-1331-2026
  https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/FOREST/GFC2020/LATEST/tiles/

The paper's figures used Version 3 (JRC_GFC2020_V3_N10_W10.tif). The JRC server now holds
only Version 4, so this script downloads V4; figures drawn with it can differ slightly from
the paper. The paper's classifiers use ForTy, not GFC2020.

Tile naming: NW-corner convention (N10_W10 = top-left at 10N/10W, covers 0-10N, 10W-0).
The study area (lon -9.00 to 1.19) needs N10_W10 and N10_E0. gfc2020_path in
data_paths.yaml points to N10_W10, the tile of the figure areas.
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_common as cc

BASE_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/FOREST/GFC2020/LATEST/tiles/"

TILES = ["JRC_GFC2020_V4_N10_W10.tif", "JRC_GFC2020_V4_N10_E0.tif"]

OUT_DIR = Path(cc.GFC_PATH).parent if cc.GFC_PATH else cc.REPO_ROOT / "data" / "auxiliary"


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
