"""Mirror the TESSERA v1.1 dClimate Zarr store, restricted to an AOI, to a plain directory.

The dClimate run is published as a sharded Zarr v3 store (Source Cooperative), one group
per UTM zone, one shard object per 4096 x 4096 px x 1 year. This copies, byte for byte,
the shard objects that intersect the AOI polygons for the requested years, plus the store
metadata and coordinate arrays, so geotessera's GeoTesseraZarr can open the copy as a
local store (no object storage needed) and read it exactly like the remote one:

    GeoTesseraZarr("<out>")   # or tessera_dclimate.DclimateReader(years, store="<out>")

Nothing is re-encoded (int8 embeddings and float32 scales stay zstd-compressed as
published); no GeoTIFFs are written. Pixels outside the copied shards read as missing.

Shard selection. By default each AOI polygon goes to the UTM zone of its MGRS tile name.
The reader (tessera_dclimate.DclimateReader, geotessera's sample_points) sends a point to
the zone of its longitude instead, and only tries the neighbour zone within
SEAM_DEGREES of a seam, so the parts of a tile that cross a zone seam need shards of the
other zone. --study-area selects by longitude: the land of Cote d'Ivoire and Ghana inside
the AEF tile rasters (the study area of the maps, scripts/t1_kalischek_tiles.py), each
zone's longitude band plus the seam strips the reader may fall back to, projected to that
zone with one pixel of margin. Run on an existing mirror it copies only what is missing
(the 2026-10-15 fill: 29NRJ east of 6 W, the Volta delta strip of 31NBH and 30NZN, the
southern edge of 29NPF) and adds a "fills" record to the manifest.

Resume-safe: an object already on disk with the remote size is skipped; writes are
atomic (temp file + rename). Year by year; refuses to start a year that would leave
less than --min-free-gb on the target disk (exit 3). Failed objects are retried at the
end; a manifest (source, years, shards, sizes) is written to <out>/mirror_manifest.json.

Usage:
  uv run python scripts/mirror_tessera_dclimate.py --aoi <aoi.gpkg> --layer <layer> \
      --years 2020 2021 2022 2023 2024 2025 --out <dir> [--dry-run]
  uv run python scripts/mirror_tessera_dclimate.py --study-area \
      --years 2019 2020 2021 2022 2023 2024 2025 --out <dir> [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import zarr
from geotessera import __version__ as geotessera_version
from geotessera.store import DEFAULT_STORE, SEAM_DEGREES, zarr_store
from shapely.geometry import box
from zarr.core.buffer import default_buffer_prototype

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Per-pixel arrays copied for every intersecting shard (embeddings + scales are the data;
# the observation counts document Sentinel-1/2 coverage, e.g. the Sentinel-1B gap)
DATA_ARRAYS = ("embeddings", "scales", "s2_obs_count", "s1_asc_obs_count", "s1_desc_obs_count")
COORD_ARRAYS = ("x", "y", "time", "band", "month", "time_bnds")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def aoi_shards(root, aoi: gpd.GeoDataFrame) -> list[tuple[int, int, int]]:
    """(zone, shard_row, shard_col) of every shard intersecting the AOI polygons.

    Zones come from the MGRS tile names in the AOI's `tile` column (e.g. '30NVN')."""
    aoi = aoi.assign(zone=aoi["tile"].str[:2].astype(int))
    shards = []
    for zone, sub in aoi.groupby("zone"):
        g = root[f"utm{zone:02d}"]
        size = g["embeddings"].metadata.chunk_grid.chunk_shape[-1]
        px = float(g["x"][1] - g["x"][0])
        x0, y0 = float(g["x"][0]) - px / 2, float(g["y"][0]) + px / 2  # pixel-edge origin
        span = size * px
        poly = sub.to_crs(f"EPSG:{32600 + zone}").union_all()
        minx, miny, maxx, maxy = poly.bounds
        n = 0
        for iy in range(int((y0 - maxy) // span), int((y0 - miny) // span) + 1):
            for ix in range(int((minx - x0) // span), int((maxx - x0) // span) + 1):
                cell = box(
                    x0 + ix * span, y0 - (iy + 1) * span, x0 + (ix + 1) * span, y0 - iy * span
                )
                if cell.intersects(poly):
                    shards.append((int(zone), iy, ix))
                    n += 1
        _log(f"  zone {zone}: {len(sub)} AOI tiles -> {n} shards")
    return shards


def study_area_wgs84():
    """Land of Cote d'Ivoire and Ghana inside the union of the distinct AEF tile rasters
    (EPSG:4326): the pixels the maps and scripts/t1_kalischek_tiles.py's "aoi" set count."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compass_common as cc
    from shapely.ops import unary_union

    bounds = cc.aef_tile_bounds()
    tiles = unary_union([box(*bounds[t]) for t in cc.distinct_aef_tiles() if t in bounds])
    land = unary_union([cc.load_country_geom(c) for c in ("civ", "gha")])
    return tiles.intersection(land)


def lon_zone_shards(root, geom) -> list[tuple[int, int, int]]:
    """(zone, shard_row, shard_col) of every shard the reader can touch for a point of
    `geom` (WGS84): per UTM zone, the part of geom inside the zone's longitude band
    widened by SEAM_DEGREES on both sides (home zone plus seam retry), projected to the
    zone with one pixel of margin, clipped to the zone's shard grid."""
    import pyproj
    import shapely.ops

    minx, _, maxx, _ = geom.bounds
    z0 = int((minx - SEAM_DEGREES + 180) // 6) + 1
    z1 = int((maxx + SEAM_DEGREES + 180) // 6) + 1
    shards = []
    for zone in range(z0, z1 + 1):
        west = -180 + 6 * (zone - 1)
        band = box(west - SEAM_DEGREES, -90, west + 6 + SEAM_DEGREES, 90)
        part = geom.intersection(band)
        if part.is_empty:
            continue
        g = root[f"utm{zone:02d}"]
        shape = g["embeddings"].shape
        size = g["embeddings"].metadata.chunk_grid.chunk_shape[-1]
        px = float(g["x"][1] - g["x"][0])
        x0, y0 = float(g["x"][0]) - px / 2, float(g["y"][0]) + px / 2  # pixel-edge origin
        span = size * px
        n_rows, n_cols = -(-shape[-2] // size), -(-shape[-1] // size)
        fwd = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
        # densify first: straight lon/lat edges (band limits, tile boxes) curve in UTM
        poly = shapely.ops.transform(fwd.transform, part.segmentize(0.005)).buffer(px)
        bx0, by0, bx1, by1 = poly.bounds
        n = 0
        for iy in range(max(0, int((y0 - by1) // span)), min(n_rows, int((y0 - by0) // span) + 1)):
            for ix in range(
                max(0, int((bx0 - x0) // span)), min(n_cols, int((bx1 - x0) // span) + 1)
            ):
                cell = box(
                    x0 + ix * span, y0 - (iy + 1) * span, x0 + (ix + 1) * span, y0 - iy * span
                )
                if cell.intersects(poly):
                    shards.append((zone, iy, ix))
                    n += 1
        _log(f"  zone {zone}: study area by longitude -> {n} shards")
    return shards


def shard_key(zone: int, array: str, t: int, iy: int, ix: int) -> str:
    band = "0/" if array == "embeddings" else ""  # embeddings carry a band axis (one chunk)
    return f"utm{zone:02d}/{array}/c/{t}/{band}{iy}/{ix}"


async def _copy(src, key: str, out: Path, sem: asyncio.Semaphore, stats: dict) -> bool:
    dest = out / key
    async with sem:
        for attempt in range(4):
            try:
                try:
                    size = await src.getsize(key)
                except FileNotFoundError:  # never written in the store: nothing to copy
                    stats["absent"] += 1
                    return True
                if dest.exists() and dest.stat().st_size == size:
                    stats["skipped"] += 1
                    return True
                buf = await src.get(key, prototype=default_buffer_prototype())
                if buf is None:  # object not in the store (never written): nothing to copy
                    stats["absent"] += 1
                    return True
                data = buf.to_bytes()
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            except Exception as e:  # transient HTTP / NFS errors: back off and retry
                _log(f"    retry {attempt + 1} {key}: {type(e).__name__} {str(e)[:80]}")
                await asyncio.sleep(10 * (attempt + 1))
            else:
                stats["copied"] += 1
                stats["bytes"] += len(data)
                return True
    return False


async def _copy_all(src, keys: list[str], out: Path, workers: int, label: str) -> list[str]:
    sem = asyncio.Semaphore(workers)
    stats = {"skipped": 0, "copied": 0, "absent": 0, "bytes": 0}
    t0 = time.time()
    failed: list[str] = []

    async def one(k: str) -> None:
        if not await _copy(src, k, out, sem, stats):
            failed.append(k)
        done = stats["skipped"] + stats["copied"] + stats["absent"] + len(failed)
        if done % 25 == 0 or done == len(keys):
            mbps = stats["bytes"] / 1e6 / max(time.time() - t0, 1)
            _log(f"  {label}: {done}/{len(keys)} objects ({stats}, {mbps:.0f} MB/s)")

    await asyncio.gather(*(one(k) for k in keys))
    return failed


async def _sizes(src, keys: list[str], workers: int) -> int:
    sem = asyncio.Semaphore(workers)

    async def one(k: str) -> int:
        async with sem:
            for attempt in range(5):
                try:
                    return await src.getsize(k)
                except FileNotFoundError:
                    return 0
                except Exception:
                    await asyncio.sleep(2 * (attempt + 1))
        return 0

    return sum(await asyncio.gather(*(one(k) for k in keys)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--aoi", default=None, help="AOI GeoPackage with a `tile` (MGRS) column")
    p.add_argument(
        "--study-area",
        action="store_true",
        help="select shards by longitude over the study area (land of CIV and GHA in the "
        "AEF tile rasters) instead of by tile name; see the module docstring",
    )
    p.add_argument("--layer", default=None)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True, help="target directory (plain filesystem is fine)")
    p.add_argument("--workers", type=int, default=6, help="concurrent object downloads")
    p.add_argument("--min-free-gb", type=float, default=500.0)
    p.add_argument("--dry-run", action="store_true", help="list shards and sizes, copy nothing")
    p.add_argument("--limit-shards", type=int, default=0, help="copy only the first N (testing)")
    args = p.parse_args()
    if bool(args.aoi) == args.study_area:
        p.error("give exactly one of --aoi and --study-area")

    out = Path(args.out)
    src = zarr_store(DEFAULT_STORE)
    root = zarr.open_group(src, mode="r")
    _log(f"Source {DEFAULT_STORE} (geotessera {geotessera_version})")
    if args.study_area:
        shards = lon_zone_shards(root, study_area_wgs84())
    else:
        aoi = gpd.read_file(args.aoi, layer=args.layer).to_crs(4326)
        shards = aoi_shards(root, aoi)
    if args.limit_shards:
        shards = shards[: args.limit_shards]
    zones = sorted({z for z, _, _ in shards})

    # Store metadata + coordinates. Every zone's time axis is copied too (a few bytes):
    # GeoTesseraZarr reads the year list from the first zone group in the store.
    meta = ["zarr.json"]
    for name in sorted(k for k in root.group_keys() if k.startswith("utm")):
        meta += [f"{name}/zarr.json", f"{name}/time/zarr.json", f"{name}/time/c/0"]
    for z in zones:
        g = root[f"utm{z:02d}"]
        meta += [f"utm{z:02d}/{a}/zarr.json" for a in g.array_keys()]
        meta += [f"utm{z:02d}/{a}/c/" + "/".join("0" * len(g[a].shape)) for a in COORD_ARRAYS]

    tidx = {z: [int(v) for v in root[f"utm{z:02d}"]["time"][:]] for z in zones}
    missing = [y for y in args.years for z in zones if y not in tidx[z]]
    if missing:
        raise SystemExit(f"years not in the store: {sorted(set(missing))}")
    keys_by_year = {
        y: [shard_key(z, a, tidx[z].index(y), iy, ix) for z, iy, ix in shards for a in DATA_ARRAYS]
        for y in args.years
    }

    sizes = {y: asyncio.run(_sizes(src, k, args.workers * 2)) for y, k in keys_by_year.items()}
    total = sum(sizes.values())
    _log(
        f"{len(shards)} shards x {len(args.years)} years: {total / 1e12:.2f} TB "
        f"({', '.join(f'{y}: {s / 1e9:,.0f} GB' for y, s in sizes.items())})"
    )
    manifest_path = out / "mirror_manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if old is not None:
        have = {tuple(v) for v in old["shards"]}
        new = sorted(set(shards) - have)
        _log(f"{len(new)} shards not in the manifest of {out}: {new}")
    if args.dry_run:
        return

    out.mkdir(parents=True, exist_ok=True)
    failed = asyncio.run(_copy_all(src, meta, out, args.workers, "metadata"))
    for y, keys in keys_by_year.items():
        free = shutil.disk_usage(out).free
        if free - sizes[y] < args.min_free_gb * 1e9:
            _log(
                f"{y}: would leave < {args.min_free_gb:.0f} GB free ({free / 1e9:,.0f} GB) -- stop"
            )
            sys.exit(3)
        _log(f"=== {y}: {len(keys)} objects, {sizes[y] / 1e9:,.0f} GB ===")
        failed += asyncio.run(_copy_all(src, keys, out, args.workers, str(y)))
    if failed:
        _log(f"Retrying {len(failed)} failed objects …")
        failed = asyncio.run(_copy_all(src, failed, out, max(1, args.workers // 2), "retry"))

    if old is not None and args.study_area:
        # a fill of an existing mirror: keep its record, add this run as a fill
        manifest = dict(old)
        manifest["shards"] = sorted({tuple(v) for v in old["shards"]} | set(shards))
        manifest.setdefault("fills", []).append(
            {
                "created": datetime.now().isoformat(timespec="seconds"),
                "selection": "--study-area (by longitude, seam strips included)",
                "geotessera_version": geotessera_version,
                "years": args.years,
                "shards_selected": len(shards),
                "shards_new": [list(v) for v in new],
                "bytes_expected": total,
                "failed": failed,
            }
        )
        manifest["failed"] = sorted(set(old.get("failed", [])) | set(failed))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if failed:
            _log(f"FAILED ({len(failed)}): {failed[:10]}")
            sys.exit(1)
        _log("Fill complete.")
        return
    manifest = {
        "source": DEFAULT_STORE,
        "geotessera_version": geotessera_version,
        "dataset": "TESSERA v1.1 dClimate",
        "created": datetime.now().isoformat(timespec="seconds"),
        "aoi": str(args.aoi) if args.aoi else "study area (--study-area)",
        "years": args.years,
        "arrays": list(DATA_ARRAYS),
        "shards": shards,
        "bytes_expected": total,
        "failed": failed,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failed:
        _log(f"FAILED ({len(failed)}): {failed[:10]}")
        sys.exit(1)
    _log("Mirror complete.")


if __name__ == "__main__":
    main()
