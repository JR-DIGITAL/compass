"""Shard files of the TESSERA dClimate and OlmoEarth v1.3 mirrors that the build can read for
the C1 sample tiles, and the store metadata, for the local copy of the timing run.

A point is read from the UTM zone of its longitude (and, within SEAM_DEGREES of a seam, the
neighbour zone), so the shards are those that mirror_tessera_dclimate.lon_zone_shards gives
for the union of the sample tiles' AEF boxes (cc.aef_tile_bounds, the routing boxes; one
pixel of margin, seam strips included). Time index = position of the year in the zone's time
array. Arrays: TESSERA embeddings + scales (what DclimateReader's fast path reads), OlmoEarth
embeddings. Every non-shard file of the store (zarr.json, coordinate arrays, manifest) is
listed as metadata.

--cells-cache <product>=<cache.npz> (repeatable) restricts the geometry, per product, to the H3
res-6 cells (buffered by --cell-buffer-deg) that hold rows of that product's full B1 cache
and whose centre lies in a sample tile: the only places the sample build can embed a pixel.
Shards without any such cell are left out (they would be read as absent, never as data).
With it the seam strips are left out too (--seam-deg 0): all three sample tiles lie inside
their own UTM zone, so no point of them is read from a neighbour zone unless its home pixel
is unembedded.

Usage (repository root; reads only metadata of the stores):
  uv run python <this> --tiles 29NPH,30NWN,30NYN --years 2019 ... 2025 --out plan.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h3
import numpy as np
import zarr
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc  # noqa: E402
import compass_embeddings as cemb  # noqa: E402
from mirror_tessera_dclimate import lon_zone_shards  # noqa: E402

# the full stores the sample shards are copied from (data_paths keys tessera_dclimate_store,
# olmo13_store)
STORES = {
    "tessera": (cemb.tessera_store_path(), ("embeddings", "scales")),
    "olmo": (cemb.olmo_store_path(), ("embeddings",)),
}
DATA_ARRAYS = (
    "embeddings",
    "scales",
    "s2_obs_count",
    "s1_asc_obs_count",
    "s1_desc_obs_count",
)


def zarr_root(store: Path) -> Path:
    return store / "embeddings.zarr" if (store / "embeddings.zarr").is_dir() else store


def metadata_files(store: Path) -> list[str]:
    """Every file of the store outside the data arrays' chunk folders (relative paths)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(store):
        rel = Path(dirpath).relative_to(store)
        parts = rel.parts
        # prune <zone>/<data array>/c
        if len(parts) >= 2 and parts[-1] in DATA_ARRAYS and "c" in dirnames:
            dirnames.remove("c")
        out += [str(rel / f) for f in filenames]
    return out


def labelled_cells_geom(cache: str, tiles: list[str], buffer_deg: float):
    """Union of the H3 cells (WGS84 polygons, buffered) holding rows of the cache whose
    cell centre routes to one of `tiles` (aef_classifier routing over all tiles, dedupe on)."""
    import aef_classifier as aef

    aef.DEDUPE_TILES = True
    z = np.load(cache, allow_pickle=True)
    keys = set()
    for k in z.files:
        if k == "groups" or (k.endswith("_holdout_groups")):
            for g in np.unique(z[k]).tolist():
                keys.add(g.rsplit("_", 1)[-1])
    cells = sorted(c for c in keys if h3.is_valid_cell(c))
    lat, lon = np.array([h3.cell_to_latlng(c) for c in cells]).T
    t = aef._tile_for_points(lon, lat)
    sel = [c for c, ti in zip(cells, t, strict=True) if ti in tiles]
    polys = [Polygon([(b, a) for a, b in h3.cell_to_boundary(c)]) for c in sel]
    print(f"  {Path(cache).name[:40]}...: {len(sel)} labelled H3 cells in {tiles}")
    return unary_union(polys).buffer(buffer_deg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--products", default="tessera,olmo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells-cache", action="append", default=[])
    ap.add_argument("--cell-buffer-deg", type=float, default=0.01)
    ap.add_argument("--seam-deg", type=float, default=None)
    a = ap.parse_args()
    cells_cache = dict(c.split("=", 1) for c in a.cells_cache)
    if a.seam_deg is not None:
        import mirror_tessera_dclimate as mtd

        mtd.SEAM_DEGREES = a.seam_deg
    tiles = a.tiles.split(",")
    bounds = cc.aef_tile_bounds()
    geom = unary_union([box(*bounds[t]) for t in tiles])
    plan: dict = {"seam_deg": a.seam_deg, "cell_buffer_deg": a.cell_buffer_deg, "tiles": tiles, "years": a.years, "tile_bounds": {t: bounds[t] for t in tiles}}
    for prod in a.products.split(","):
        store, arrays = STORES[prod]
        zroot = zarr_root(store)
        root = zarr.open_group(str(zroot), mode="r")
        g_prod = geom
        if prod in cells_cache:
            g_prod = geom.intersection(labelled_cells_geom(cells_cache[prod], tiles, a.cell_buffer_deg))
        shards = lon_zone_shards(root, g_prod)
        files, missing, total = [], [], 0
        for zone, iy, ix in shards:
            g = root[f"utm{zone:02d}"]
            times = [int(v) for v in g["time"][:]]
            for y in a.years:
                t = times.index(y) if y in times else None
                if t is None:
                    times_y = [int(str(v)[:4]) for v in g["time"][:]]
                    t = times_y.index(y)
                for arr in arrays:
                    band = "0/" if arr == "embeddings" else ""
                    rel = f"utm{zone:02d}/{arr}/c/{t}/{band}{iy}/{ix}"
                    src = zroot / rel
                    if src.exists():
                        size = src.stat().st_size
                        total += size
                        files.append([str(src.relative_to(store)), size])
                    else:
                        missing.append(str(src.relative_to(store)))
        meta = metadata_files(store)
        meta_bytes = sum((store / m).stat().st_size for m in meta)
        plan[prod] = {
            "store": str(store),
            "cells_cache": cells_cache.get(prod),
            "shards": [list(s) for s in shards],
            "files": files,
            "missing_on_share": missing,
            "bytes": total,
            "metadata": meta,
            "metadata_bytes": meta_bytes,
        }
        print(
            f"{prod}: {len(shards)} shards (zone, row, col), {len(files)} files, "
            f"{total / 1e9:.1f} GB; {len(missing)} not on the share; metadata {len(meta)} files "
            f"{meta_bytes / 1e6:.1f} MB"
        )
    Path(a.out).write_text(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
