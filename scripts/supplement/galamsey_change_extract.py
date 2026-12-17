"""AEF embeddings 2019-2025 at the Ghana point labels (other_land_uses) and a sample of
cocoa farm points: centre pixel and 5x5 (50 m) mean per point and year.

Paper appendix on the mining sites (app:mining). Code as run on 2026-11-01 (only
ruff-formatted); the run wrote analyse_centre.txt and analyse_mean5.txt (sources key
galamsey_change).
Usage: uv run python scripts/supplement/galamsey_change_extract.py <out.npz>
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

OUT = Path(sys.argv[1])
YEARS = list(range(2019, 2026))
HALF = 2  # 5x5

pts = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="other_land_uses")[
    ["OBJECTID", "CLASS", "YEAR", "MONTH", "geometry"]
]
coc = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="cocoa_farms")[["OBJECT_ID", "Date", "geometry"]]
coc = coc.sample(4000, random_state=0)
coc = gpd.GeoDataFrame(
    {
        "OBJECTID": coc["OBJECT_ID"].to_numpy(),
        "CLASS": "Cocoa",
        "YEAR": coc["Date"].str[:4].astype(float).to_numpy(),
        "MONTH": coc["Date"].to_numpy(),
    },
    geometry=coc.to_crs(3857).geometry.representative_point().to_crs(pts.crs).to_numpy(),
    crs=pts.crs,
)
pts = pd.concat([pts, coc], ignore_index=True).to_crs(4326)
lon, lat = pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy()
n = len(pts)
lut = np.full(256, np.nan, np.float32)
q = np.arange(-128, 128)
lut[q + 128] = np.sign(q) * (np.abs(q) / 127.5) ** 2
lut[0] = np.nan  # q = -128 nodata
centre = np.full((n, len(YEARS), 64), np.nan, np.float32)
mean5 = np.full((n, len(YEARS), 64), np.nan, np.float32)
tile_of = np.full(n, "", object)


def job(tile: str, yi: int, year: int) -> int:
    p = cc.aef_tile_year_path(tile, year)
    if p is None:
        return 0
    done = 0
    with rasterio.open(p) as s:
        b = s.bounds
        idx = np.flatnonzero((lon > b.left) & (lon < b.right) & (lat > b.bottom) & (lat < b.top))
        for i in idx:
            if tile_of[i] not in ("", tile):
                continue  # overlap: first tile wins
            r, c = s.index(lon[i], lat[i])
            if r - HALF < 0 or c - HALF < 0 or r + HALF >= s.height or c + HALF >= s.width:
                continue
            w = s.read(window=Window(c - HALF, r - HALF, 2 * HALF + 1, 2 * HALF + 1))
            v = lut[w.astype(np.int16) + 128]  # (64, 5, 5)
            tile_of[i] = tile
            centre[i, yi] = v[:, HALF, HALF]
            m = np.nanmean(v.reshape(64, -1), axis=1)
            mean5[i, yi] = m / np.linalg.norm(m)
            done += 1
    return done


# Assign tiles first (2020 bounds), so overlapping tiles do not mix per year.
for tile in cc.AEF_TILES:
    p = cc.aef_tile_year_path(tile, 2020)
    if p is None:
        continue
    with rasterio.open(p) as s:
        b = s.bounds
    m = (
        (lon > b.left + 0.001)
        & (lon < b.right - 0.001)
        & (lat > b.bottom + 0.001)
        & (lat < b.top - 0.001)
    )
    tile_of[m & (tile_of == "")] = tile
tiles = sorted(set(tile_of) - {""})
print(f"{(tile_of != '').sum()} of {n} points in {len(tiles)} tiles", flush=True)
with ThreadPoolExecutor(8) as ex:
    futs = {ex.submit(job, t, yi, y): (t, y) for t in tiles for yi, y in enumerate(YEARS)}
    for f, (t, y) in futs.items():
        print(t, y, f.result(), flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    OUT,
    centre=centre,
    mean5=mean5,
    years=np.array(YEARS),
    cls=pts["CLASS"].to_numpy().astype(str),
    label_year=pts["YEAR"].to_numpy(),
    month=pts["MONTH"].astype(str).to_numpy(),
    objectid=pts["OBJECTID"].to_numpy(),
    lon=lon,
    lat=lat,
    tile=tile_of.astype(str),
)
print("wrote", OUT)
