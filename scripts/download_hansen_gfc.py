"""Download the Hansen / GLAD Global Forest Change tiles covering the cocoa study area.

Used for the young-farm filter: `lossyear` gives the year of tree-cover loss (1 = 2001 ...
24 = 2024, 0 = no loss) at 30 m, `treecover2000` the canopy cover in 2000, `datamask` the
land/water/nodata mask. The release is public on Google Cloud Storage, no account needed
(Hansen et al. 2013, doi 10.1126/science.1244693; version page
https://glad.earthengine.app/view/global-forest-change).

The 44 AEF_TILES span lon -9.00 to 1.19 and lat 4.51 to 9.04 (cc.TILE_* in
compass_common.py), which falls in two 10-degree GFC granules named by their top-left
corner: 10N_010W and 10N_000E.

Usage:
    uv run python scripts/download_hansen_gfc.py --out /path/to/Hansen_GFC-2024-v1.12
    uv run python scripts/download_hansen_gfc.py --layers lossyear
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_common as cc

VERSION = "GFC-2024-v1.12"
BASE_URL = "https://storage.googleapis.com/earthenginepartners-hansen"
LAYERS = ["lossyear", "treecover2000", "datamask"]


def granules(xmin: float, xmax: float, ymin: float, ymax: float) -> list[str]:
    """GFC granule names (top-left corner, 10-degree grid) intersecting a lon/lat box."""
    import math

    names = []
    for lat_top in range(math.ceil(ymin / 10.0) * 10, math.ceil(ymax / 10.0) * 10 + 1, 10):
        if lat_top <= ymin:
            continue
        for lon_left in range(math.floor(xmin / 10.0) * 10, math.floor(xmax / 10.0) * 10 + 1, 10):
            ns = f"{abs(lat_top):02d}{'N' if lat_top >= 0 else 'S'}"
            ew = f"{abs(lon_left):03d}{'E' if lon_left >= 0 else 'W'}"
            names.append(f"{ns}_{ew}")
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--out", type=Path, default=cc.DATA_PATHS.get("hansen_dir") or cc.REPO_ROOT / "data/hansen"
    )
    ap.add_argument("--layers", nargs="+", default=LAYERS, choices=LAYERS)
    ap.add_argument("--version", default=VERSION)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names = granules(cc.TILE_XMIN, cc.TILE_XMAX, cc.TILE_YMIN, cc.TILE_YMAX)
    print(f"granules for the study area: {names}")
    for layer in args.layers:
        for name in names:
            fname = f"Hansen_{args.version}_{layer}_{name}.tif"
            dest = args.out / fname
            if dest.exists() and dest.stat().st_size > 0:
                print(f"[skip] {fname}")
                continue
            url = f"{BASE_URL}/{args.version}/{fname}"
            print(f"[get ] {url}")
            tmp = dest.with_suffix(".tif.part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
            print(f"[ok  ] {fname} {dest.stat().st_size / 1e6:.0f} MB")
    print("done")


if __name__ == "__main__":
    main()
