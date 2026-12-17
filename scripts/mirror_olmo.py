"""Mirror the OlmoEarth v1.3 embedding Zarr store, restricted to the AOI, to a plain directory.

Ai2 publishes the v1.3 annual embeddings (2017-2025, 128 int8 bands, 10 m) on Source
Cooperative as one sharded Zarr v3 store with a group per UTM zone
(embeddings.zarr/utmNN/{embeddings,time,x,y}). One shard object holds one year, all 128
bands and a 2048 x 2048 px window of the fixed 20.48 km grid; its key is
utmNN/embeddings/c/<t>/0/<row>/<col>, where <row>/<col> are the window indices of the
provenance table provenance/windows/<year>.parquet. This copies, byte for byte, the shard
objects of the windows that intersect the AOI polygons or the AEF tile boxes (the readers
route every polygon through the AEF tile boxes, and the tile union reaches beyond the AOI
gpkg; --no-aef-boxes for the AOI alone), in any zone, so the strips across a zone seam
come with their own zone's windows, plus the metadata and coordinate arrays of those
zones, so zarr can open the copy as a local store:

    zarr.open_group("<out>/embeddings.zarr/utm30", mode="r")["embeddings"]

Nothing is re-encoded. Windows that Ai2 has not published for a year (2017-2022 cover
select countries only; inside our AOI the gap is Togo) are recorded as absent, not failed.

Resume-safe: an object already on disk with the remote size is skipped; writes are atomic
(temp file + rename). Year by year; refuses to start a year that would leave less than
--min-free-gb on the target disk (exit 3). The S3 client has a 30 min per-request timeout
(a 450 MB shard outlives the 30 s default; the first run lost objects to it) and retries
requests itself; objects that still fail are retried per year (RETRY_ATTEMPTS passes,
exponential backoff) and once more at the end of the run. A manifest (source, years,
windows, per-year expected shard keys with sizes, absent windows, etags, mirror date) is
written to <out>/mirror_manifest.json before each year is fetched (status 'planned') and
after it ('fetched'); olmo_store.OlmoStore refuses to open a mirror whose shards on disk
fall short of the expected keys. Ai2 was still updating coverage on the release day, so
the mirror date matters.

Usage:
  uv run python scripts/mirror_olmo.py --years 2019 2020 2021 2022 2023 2024 2025 \
      --out <dir> [--aoi <aoi.gpkg>] [--max-windows N] [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shutil
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import obstore
from obstore.store import S3Store

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SOURCE = "s3://olmoearth/olmoearth-v1-3-embeddings/"
ENDPOINT = "https://data.source.coop"
FIRST_YEAR = 2017  # time index 0 of the store
ZONES = (29, 30, 31)
TOP_FILES = ["README.md", "LICENSE.txt", "AGENTS.md", "embeddings.zarr/zarr.json"]
RETRY_ATTEMPTS = 4  # per-year passes over the failed objects
RETRY_BACKOFF_S = 30.0  # wait before pass i: RETRY_BACKOFF_S * 2**i
CLIENT_OPTIONS = {
    "timeout": timedelta(minutes=30),  # whole request incl. body; ~450 MB per shard
    "connect_timeout": timedelta(seconds=30),
}
RETRY_CONFIG = {
    "max_retries": 8,
    "retry_timeout": timedelta(minutes=10),
    "backoff": {
        "init_backoff": timedelta(seconds=1),
        "max_backoff": timedelta(seconds=60),
        "base": 2,
    },
}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def open_store() -> S3Store:
    return S3Store.from_url(
        SOURCE,
        endpoint=ENDPOINT,
        skip_signature=True,
        client_options=CLIENT_OPTIONS,
        retry_config=RETRY_CONFIG,
    )


def aef_tile_boxes() -> list[tuple[float, float, float, float]]:
    """WGS84 (left, bottom, right, top) of every AEF tile (compass_common.aef_tile_bounds,
    the boxes aef_classifier._tile_for_points routes by)."""
    import compass_common as cc

    return list(cc.aef_tile_bounds().values())


def aoi_windows(
    store: S3Store,
    aoi_path: str,
    year: int,
    boxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    """(zone, row, col) of the provenance windows of `year` that intersect the union of
    the AOI polygons and the `boxes` (WGS84), and the subset that intersects the AOI."""
    from shapely.geometry import box as shp_box

    raw = bytes(obstore.get(store, f"provenance/windows/{year}.parquet").bytes())
    win = gpd.read_parquet(io.BytesIO(raw))
    win = win[win["zone"].isin(ZONES)]
    crs = win.crs or 4326
    aoi = gpd.read_file(aoi_path).to_crs(crs).union_all()
    area = aoi
    if boxes:
        bx = gpd.GeoSeries([shp_box(*b) for b in boxes], crs=4326).to_crs(crs).union_all()
        area = aoi.union(bx)

    def keys(df) -> set[tuple[int, int, int]]:
        return {
            (int(z), int(r), int(c))
            for z, r, c in zip(df["zone"], df["row"], df["col"], strict=True)
        }

    return keys(win[win.intersects(area)]), keys(win[win.intersects(aoi)])


def list_shards(store: S3Store, zone: int, t: int) -> dict[tuple[int, int], dict]:
    """Published shard objects of one zone and time index, keyed by (row, col)."""
    out = {}
    for batch in obstore.list(store, f"embeddings.zarr/utm{zone}/embeddings/c/{t}/0/"):
        for o in batch:
            parts = o["path"].split("/")
            out[(int(parts[-2]), int(parts[-1]))] = {
                "path": o["path"],
                "size": o["size"],
                "etag": o.get("e_tag"),
            }
    return out


def head_size(store: S3Store, key: str) -> tuple[str, int]:
    """Size of a single object (prefix listing does not match a full file key)."""
    return key, obstore.head(store, key)["size"]


def list_prefix(store: S3Store, prefix: str) -> list[dict]:
    return [o for batch in obstore.list(store, prefix) for o in batch]


async def fetch(
    store: S3Store, key: str, size: int, out: Path, sem: asyncio.Semaphore
) -> tuple[str, str | None]:
    dest = out / key
    if dest.exists() and dest.stat().st_size == size:
        return key, None
    async with sem:
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            resp = await obstore.get_async(store, key)
            with open(tmp, "wb") as fh:
                async for chunk in resp.stream():
                    fh.write(chunk)
        except Exception as exc:  # retried at the end, reported in the manifest
            return key, repr(exc)
        got = tmp.stat().st_size
        if got != size:
            return key, f"size {got} != {size}"
        os.replace(tmp, dest)
        return key, None


async def fetch_all(
    store: S3Store, objs: list[tuple[str, int]], out: Path, workers: int, label: str
) -> list[str]:
    sem = asyncio.Semaphore(workers)
    tasks = [asyncio.create_task(fetch(store, k, s, out, sem)) for k, s in objs]
    failed, nbytes, t0 = [], 0, time.time()
    sizes = dict(objs)
    for done, coro in enumerate(asyncio.as_completed(tasks), start=1):
        key, err = await coro
        if err:
            failed.append(key)
            log(f"{label}: FAILED {key}: {err}")
        else:
            nbytes += sizes[key]
        if done % 25 == 0 or done == len(tasks):
            dt = max(time.time() - t0, 1e-6)
            log(
                f"{label}: {done}/{len(tasks)} objects, {nbytes / 1e9:.1f} GB, {nbytes / 1e6 / dt:.0f} MB/s"
            )
    return failed


async def fetch_with_retries(
    store: S3Store, objs: list[tuple[str, int]], out: Path, workers: int, label: str
) -> list[str]:
    """fetch_all, then up to RETRY_ATTEMPTS passes over the failed objects (fewer workers,
    exponential backoff before each pass); returns the keys that still failed."""
    failed = await fetch_all(store, objs, out, workers, label)
    sizes = dict(objs)
    for i in range(RETRY_ATTEMPTS):
        if not failed:
            break
        wait = RETRY_BACKOFF_S * 2**i
        log(f"{label}: {len(failed)} failed, retry {i + 1}/{RETRY_ATTEMPTS} in {wait:.0f} s")
        await asyncio.sleep(wait)
        failed = await fetch_all(
            store, [(k, sizes[k]) for k in failed], out, max(1, workers // 4), f"{label} retry"
        )
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aoi", default=None, help="study-area gpkg (default: data_paths aoi_gpkg)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=500)
    ap.add_argument(
        "--max-windows", type=int, default=None, help="test: first N windows per year only"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--no-aef-boxes",
        action="store_true",
        help="select windows by the AOI gpkg alone (default: AOI union AEF tile boxes)",
    )
    args = ap.parse_args()
    if args.aoi is None:
        import compass_common as cc

        args.aoi = str(cc.AOI_GPKG)

    store = open_store()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "mirror_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"runs": []}
    run = {
        "started": datetime.now(UTC).isoformat(),
        "source": SOURCE,
        "endpoint": ENDPOINT,
        "aoi": args.aoi,
        "zones": list(ZONES),
        "aef_boxes": not args.no_aef_boxes,
        "dry_run": bool(args.dry_run),
        "years": {},
        "failed": [],
    }
    manifest["runs"].append(run)  # same dict, rewritten after every year

    # Metadata and coordinate arrays (small): top files, zone groups, time/x/y arrays.
    meta = [head_size(store, k) for k in TOP_FILES]
    for z in ZONES:
        g = f"embeddings.zarr/utm{z}/"
        meta += [head_size(store, g + k) for k in ("zarr.json", "embeddings/zarr.json")]
        meta += [
            (o["path"], o["size"]) for p in ("time/", "x/", "y/") for o in list_prefix(store, g + p)
        ]
    sizes = dict(meta)  # every object of this run, for the retry pass
    log(f"metadata: {len(meta)} objects, {sum(s for _, s in meta) / 1e6:.0f} MB")
    if not args.dry_run:
        failed = asyncio.run(fetch_with_retries(store, meta, out, args.workers, "metadata"))
        run["failed"] += failed

    # Window set from the latest provenance table (2025 is global, so it lists every AOI window).
    boxes = None if args.no_aef_boxes else aef_tile_boxes()
    win_set, aoi_only = aoi_windows(store, args.aoi, 2025, boxes)
    windows = sorted(win_set)
    log(
        f"windows: {len(windows)} ({', '.join(f'utm{z}: {sum(w[0] == z for w in windows)}' for z in ZONES)}); "
        f"{len(aoi_only)} from the AOI gpkg, {len(win_set - aoi_only)} added by the "
        f"{len(boxes or [])} AEF tile boxes"
    )
    run["n_windows_aoi_only"] = len(aoi_only)
    if args.max_windows:
        windows = windows[: args.max_windows]
    run["n_windows"] = len(windows)

    for year in args.years:
        t = year - FIRST_YEAR
        shards = {z: list_shards(store, z, t) for z in ZONES}
        objs, absent, etags = [], [], {}
        aoi_bytes = 0
        for z, r, c in windows:
            s = shards[z].get((r, c))
            if s is None:
                absent.append(f"utm{z}/{r}/{c}")
                continue
            objs.append((s["path"], s["size"]))
            sizes[s["path"]] = s["size"]
            etags[s["path"]] = s["etag"]
            aoi_bytes += s["size"] if (z, r, c) in aoi_only else 0
        total = sum(s for _, s in objs)
        need = sum(s for k, s in objs if not ((out / k).exists() and (out / k).stat().st_size == s))
        log(
            f"{year}: {len(objs)} shards ({total / 1e9:.1f} GB, {need / 1e9:.1f} GB to fetch; "
            f"{(total - aoi_bytes) / 1e9:.1f} GB in windows added by the AEF tile boxes), "
            f"{len(absent)} windows not published"
        )
        entry = run["years"][str(year)] = {
            "status": "planned",
            "shards": len(objs),
            "bytes": total,
            "bytes_aef_box_windows": total - aoi_bytes,
            "expected": dict(objs),  # every shard key of the year with its size
            "absent": absent,
            "etags": etags,
        }
        manifest_path.write_text(json.dumps(manifest, indent=1))
        if args.dry_run:
            continue
        free = shutil.disk_usage(out).free
        if free - need < args.min_free_gb * 1e9:
            log(
                f"{year}: would leave {(free - need) / 1e9:.0f} GB free (< {args.min_free_gb}), stopping"
            )
            manifest_path.write_text(json.dumps(manifest, indent=1))
            return 3
        failed = asyncio.run(fetch_with_retries(store, objs, out, args.workers, str(year)))
        entry["status"] = "fetched"
        entry["failed"] = failed
        run["failed"] += failed
        manifest_path.write_text(json.dumps(manifest, indent=1))

    if run["failed"] and not args.dry_run:  # final pass, after the per-year retries
        log(f"retrying {len(run['failed'])} failed objects")
        run["failed"] = asyncio.run(
            fetch_all(store, [(k, sizes[k]) for k in run["failed"]], out, 2, "retry")
        )
        still = set(run["failed"])
        for entry in run["years"].values():
            if "failed" in entry:
                entry["failed"] = [k for k in entry["failed"] if k in still]

    run["finished"] = datetime.now(UTC).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=1))
    log(f"done; failed: {len(run['failed'])}; manifest {manifest_path}")
    return 1 if run["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
