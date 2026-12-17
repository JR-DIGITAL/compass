"""Pick a disk-budgeted subset of the TESSERA / OlmoEarth sample shards (shard_plan_cells.json).

All shards of the three sample tiles (413 GB TESSERA, 327 GB OlmoEarth for 2019-2025) do not
fit next to the AEF copy (137 GB) under the 350 GB budget for local copies, and nothing may be
deleted. So per product the copy holds only some shards of each sample tile: the shards with
the most rows of that product's full B1 cache (rows placed by the centre of their H3 res-6
cell), the same number per tile, so the dense COLD-CI tile (29NPH) and the two Ghana tiles
(30NWN, 30NYN: Ghana farms and points) all stay in the sample. The build still runs with
--build-tiles on the three tiles; points and polygons of a tile in a shard that was not copied
read as unembedded (a missing shard file is noticed once and skipped) and are dropped, so the
sample counts in the build log cover only the copied shards, which is what the scaling uses.

Usage (repository root): uv run python <this> --plan shard_plan_cells.json \
   --cache tessera=<cache.npz> --budget-gb tessera=100 --out shard_plan_subset.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import h3
import numpy as np
import pyproj

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import aef_classifier as aef  # noqa: E402

SHARD_PX = {"tessera": 4096, "olmo": 2048}


def rows_per_cell(cache: str) -> collections.Counter:
    z = np.load(cache, allow_pickle=True)
    cnt: collections.Counter = collections.Counter()
    for k in z.files:
        if k == "groups" or k.endswith("_holdout_groups"):
            u, c = np.unique(z[k], return_counts=True)
            for g, n in zip(u.tolist(), c.tolist(), strict=True):
                cell = g.rsplit("_", 1)[-1]
                if h3.is_valid_cell(cell):
                    cnt[cell] += n
    return cnt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--cache", action="append", required=True)
    ap.add_argument("--budget-gb", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    caches = dict(c.split("=", 1) for c in a.cache)
    budgets = {k: float(v) for k, v in (b.split("=", 1) for b in a.budget_gb)}
    aef.DEDUPE_TILES = True
    tiles = plan["tiles"]
    out = {k: v for k, v in plan.items() if k not in ("tessera", "olmo")}
    for prod, cache in caches.items():
        p = plan[prod]
        import zarr

        store = Path(p["store"])
        zroot = store / "embeddings.zarr" if (store / "embeddings.zarr").is_dir() else store
        root = zarr.open_group(str(zroot), mode="r")
        cnt = rows_per_cell(cache)
        cells = list(cnt)
        lat, lon = np.array([h3.cell_to_latlng(c) for c in cells]).T
        ctile = aef._tile_for_points(lon, lat)
        # rows per (tile, zone, iy, ix)
        per: collections.Counter = collections.Counter()
        grids = {}
        for c, la, lo, t in zip(cells, lat, lon, ctile, strict=True):
            if t not in tiles:
                continue
            zone = int((lo + 180) // 6) + 1
            if zone not in grids:
                g = root[f"utm{zone:02d}"]
                px = float(g["x"][1] - g["x"][0])
                x0, y0 = float(g["x"][0]) - px / 2, float(g["y"][0]) + px / 2
                tr = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
                grids[zone] = (x0, y0, SHARD_PX[prod] * px, tr)
            x0, y0, span, tr = grids[zone]
            x, y = tr.transform(lo, la)
            per[(t, zone, int((y0 - y) // span), int((x - x0) // span))] += cnt[c]
        size_of: dict = collections.defaultdict(int)
        for rel, s in p["files"]:
            parts = rel.split("/")
            zi = [i for i, q in enumerate(parts) if q.startswith("utm")][0]
            size_of[(int(parts[zi][3:]), int(parts[-2]), int(parts[-1]))] += s
        budget = budgets[prod] * 1e9
        ranked = {t: sorted(((n, k[1:]) for k, n in per.items() if k[0] == t), reverse=True) for t in tiles}
        chosen, used, depth = [], 0, 0
        while True:
            added = False
            for t in tiles:
                if depth < len(ranked[t]):
                    n, sh = ranked[t][depth]
                    if sh in chosen or sh not in size_of:
                        continue
                    if used + size_of[sh] > budget:
                        continue
                    chosen.append(sh)
                    used += size_of[sh]
                    added = True
            depth += 1
            if not added and all(depth >= len(r) for r in ranked.values()):
                break
            if not added and used > 0.9 * budget:
                break
        keep = set(chosen)
        files = []
        for rel, s in p["files"]:
            parts = rel.split("/")
            zi = [i for i, q in enumerate(parts) if q.startswith("utm")][0]
            if (int(parts[zi][3:]), int(parts[-2]), int(parts[-1])) in keep:
                files.append([rel, s])
        rows_tile = {t: sum(n for k, n in per.items() if k[0] == t) for t in tiles}
        rows_kept = {t: sum(n for k, n in per.items() if k[0] == t and k[1:] in keep) for t in tiles}
        out[prod] = {**p, "files": files, "bytes": used, "shards": [list(s) for s in chosen],
                     "rows_per_tile_cells": rows_tile, "rows_in_chosen_shards": rows_kept,
                     "budget_gb": budgets[prod]}  # fmt: skip
        print(f"{prod}: {len(chosen)} shards, {len(files)} files, {used / 1e9:.1f} GB; rows by "
              f"tile {rows_tile}; in the chosen shards {rows_kept}")  # fmt: skip
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
