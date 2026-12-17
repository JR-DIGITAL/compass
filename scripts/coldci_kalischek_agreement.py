"""Agreement between the COLD-CI label polygons and the Kalischek et al. 2023 cocoa map.

COLD-CI (Orlowski et al. 2026) was built by intersecting WAC plot polygons with the
Kalischek probability map at P >= 0.65 and by seeding background candidates at P <= 0.02,
so the two are not independent. This script measures how far that construction carries
through to the released polygons: it samples the Kalischek probability at one interior
point of every COLD-CI polygon and tabulates, per class, sampling region and polygon
area bin, the share of polygons (and of area) at P >= 0.65 and at P <= 0.02.

Inputs come from data_paths(.local).yaml: `coldci_full` (the controlled-access gpkg,
layer COLD-CI, attributes class / area_m2 / sampling_region) and `kalischek_prob_vrt`
(float32 probability in [0, 1], EPSG:4326, NaN outside CIV/Ghana). The output JSON holds
aggregates only, no plot locations, so it can be committed.

Usage:
    uv run python scripts/coldci_kalischek_agreement.py \
        --out data/coldci/kalischek_agreement.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_common as cc

COCOA_T = 0.65  # Kalischek et al. 2023 operating threshold
BG_T = 0.02  # COLD-CI background seeding threshold
AREA_BINS = [0, 1_000, 2_500, 10_000, 50_000, np.inf]
AREA_LABELS = ["<0.1 ha", "0.1-0.25 ha", "0.25-1 ha", "1-5 ha", ">5 ha"]
CHUNK = 15_000  # read the map in chunks of this many rows/cols


def sample_map(vrt: Path, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Nearest-pixel value of `vrt` at each (x, y); NaN where off-map or nodata."""
    out = np.full(len(xs), np.nan, dtype=np.float32)
    with rasterio.open(vrt) as src:
        r, c = rowcol(src.transform, xs, ys)
        r = np.asarray(r)
        c = np.asarray(c)
        inside = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
        keys = np.where(inside, (r // CHUNK) * 100_000 + (c // CHUNK), -1)
        for k in np.unique(keys[inside]):
            idx = np.where(keys == k)[0]
            r0 = int(k // 100_000) * CHUNK
            c0 = int(k % 100_000) * CHUNK
            h = min(CHUNK, src.height - r0)
            w = min(CHUNK, src.width - c0)
            block = src.read(1, window=((r0, r0 + h), (c0, c0 + w)))
            out[idx] = block[r[idx] - r0, c[idx] - c0]
    return out


def summarise(df: pd.DataFrame) -> dict:
    v = df["kal"].to_numpy()
    w = df["area_m2"].to_numpy()
    return {
        "n": len(df),
        "area_km2": float(w.sum() / 1e6),
        "frac_ge_065": float(np.mean(v >= COCOA_T)),
        "frac_le_002": float(np.mean(v <= BG_T)),
        "area_frac_ge_065": float(np.average(v >= COCOA_T, weights=w)),
        "area_frac_le_002": float(np.average(v <= BG_T, weights=w)),
        "median_p": float(np.median(v)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpkg", type=Path, default=cc.DATA_PATHS.get("coldci_full"))
    ap.add_argument("--vrt", type=Path, default=cc.DATA_PATHS.get("kalischek_prob_vrt"))
    ap.add_argument(
        "--out", type=Path, default=cc.REPO_ROOT / "data/coldci/kalischek_agreement.json"
    )
    args = ap.parse_args()
    if not args.gpkg or not Path(args.gpkg).exists():
        sys.exit(f"COLD-CI gpkg not found: {args.gpkg} (set coldci_full in data_paths.local.yaml)")
    if not args.vrt or not Path(args.vrt).exists():
        sys.exit(
            f"Kalischek map not found: {args.vrt} (set kalischek_prob_vrt in data_paths.local.yaml)"
        )

    g = gpd.read_file(args.gpkg, columns=["class", "area_m2", "sampling_region"])
    pts = g.geometry.representative_point()
    g["kal"] = sample_map(args.vrt, pts.x.to_numpy(), pts.y.to_numpy())
    n_total = len(g)
    g = g.dropna(subset=["kal"])
    g["area_bin"] = pd.cut(g["area_m2"], AREA_BINS, labels=AREA_LABELS)

    result = {
        "date": date.today().isoformat(),
        "gpkg": str(args.gpkg),
        "map": str(args.vrt),
        "thresholds": {"cocoa": COCOA_T, "background": BG_T},
        "sampling": "one representative (interior) point per polygon, nearest map pixel",
        "n_polygons": int(n_total),
        "n_off_map": int(n_total - len(g)),
        "by_class": {k: summarise(d) for k, d in g.groupby("class")},
        "by_class_region": {
            f"{k[0]}/{k[1]}": summarise(d) for k, d in g.groupby(["class", "sampling_region"])
        },
        "by_class_area_bin": {
            f"{k[0]}/{k[1]}": summarise(d)
            for k, d in g.groupby(["class", "area_bin"], observed=True)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True))

    for k, s in result["by_class"].items():
        print(
            f"{k:10s} n={s['n']:6d} area={s['area_km2']:7.0f} km2  P>={COCOA_T}: {s['frac_ge_065']:.3f}"
            f" (area {s['area_frac_ge_065']:.3f})  P<={BG_T}: {s['frac_le_002']:.3f} (area {s['area_frac_le_002']:.3f})"
        )
    for k, s in result["by_class_area_bin"].items():
        print(
            f"   {k:24s} n={s['n']:6d}  P>={COCOA_T}: {s['frac_ge_065']:.3f}  P<={BG_T}: {s['frac_le_002']:.3f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
