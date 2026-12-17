"""AEF provenance manifest (spec review A3).

One record per AEF tile-year resolved through compass_common.aef_tile_year_path:
path, size, mtime, rasterio metadata, GeoTIFF tags, a fast fingerprint (blake2b of
the first 4 MiB + last 4 MiB + file size) and optionally the full sha256. A
`source` label is derived from the metadata alone; every tile must agree across
its years on crs, size, transform, dtype, band count and source, otherwise the
script lists the mismatches and exits non-zero.

Usage:
    uv run python scripts/aef_manifest.py [--sha256] [--out data/results/aef_manifest.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import compass_common as cc
import rasterio

YEARS = list(range(2019, 2026))
CHUNK = 4 * 1024 * 1024
TRANSFORM_TOL = 1e-9
# deltabit / aef-mosaic convention: WGS84 degrees, north-up, ~10 m (8.98e-5 deg) pixels
DELTABIT_PIXEL = 8.98e-5
DELTABIT_PIXEL_TOL = 1e-7
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "results" / "aef_manifest.json"


def fast_fingerprint(path: Path) -> str:
    """blake2b over the first 4 MiB, the last 4 MiB and the file size."""
    size = path.stat().st_size
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as f:
        h.update(f.read(CHUNK))
        if size > CHUNK:
            f.seek(max(CHUNK, size - CHUNK))
            h.update(f.read(CHUNK))
    h.update(str(size).encode())
    return h.hexdigest()


def full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * CHUNK):
            h.update(block)
    return h.hexdigest()


def derive_source(meta: dict) -> str:
    """'aef-mosaic-deltabit' when the metadata matches the deltabit cut (EPSG:4326,
    north-up, pixel size ~8.98e-5 deg, int8, 64 bands); otherwise 'unknown'."""
    a, b, _c, d, e, _f = meta["transform"]
    crs = meta["crs"] or ""
    ok = (
        "4326" in crs
        and abs(b) < 1e-12
        and abs(d) < 1e-12
        and abs(a - DELTABIT_PIXEL) < DELTABIT_PIXEL_TOL
        and abs(-e - DELTABIT_PIXEL) < DELTABIT_PIXEL_TOL
        and meta["dtype"] == "int8"
        and meta["count"] == 64
    )
    return "aef-mosaic-deltabit" if ok else "unknown"


def file_record(tile: str, year: int, path: Path, with_sha256: bool = False) -> dict:
    st = path.stat()
    with rasterio.open(path) as ds:
        t = ds.transform
        crs = ds.crs.to_string() if ds.crs else None
        if crs and ds.crs.to_epsg():
            crs = f"EPSG:{ds.crs.to_epsg()}"
        bx, by = ds.block_shapes[0][1], ds.block_shapes[0][0]
        meta = {
            "driver": ds.driver,
            "dtype": ds.dtypes[0],
            "count": ds.count,
            "width": ds.width,
            "height": ds.height,
            "crs": crs,
            "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
            "pixel_size": [t.a, -t.e],
            "origin": [t.c, t.f],
            "compression": ds.compression.value if ds.compression else None,
            "blockxsize": bx,
            "blockysize": by,
            "nodata": ds.nodata,
        }
        tags = dict(ds.tags())
        structure = dict(ds.tags(ns="IMAGE_STRUCTURE"))
    return {
        "tile": tile,
        "year": year,
        "path": str(path),
        "size": st.st_size,
        "mtime": st.st_mtime,
        **meta,
        "tags": tags,
        "image_structure": structure,
        "tiff_software": tags.get("TIFFTAG_SOFTWARE"),
        "tiff_datetime": tags.get("TIFFTAG_DATETIME"),
        "tiff_imagedescription": tags.get("TIFFTAG_IMAGEDESCRIPTION"),
        "fingerprint_blake2b": fast_fingerprint(path),
        "sha256": full_sha256(path) if with_sha256 else None,
        "source": derive_source(meta),
    }


def check_tile(records: list[dict], years: list[int] = YEARS) -> list[str]:
    """Mismatch messages for one tile's records (empty list = consistent)."""
    problems: list[str] = []
    if not records:
        return ["no files"]
    tile = records[0]["tile"]
    have = {r["year"] for r in records}
    problems.extend(f"{tile} {y}: missing file" for y in years if y not in have)
    ref = min(records, key=lambda r: r["year"])
    for r in sorted(records, key=lambda r: r["year"]):
        if r is ref:
            continue
        problems.extend(
            f"{tile} {r['year']}: {key} {r[key]!r} != {ref[key]!r} ({ref['year']})"
            for key in ("crs", "width", "height", "dtype", "count", "source")
            if r[key] != ref[key]
        )
        diffs = [abs(x - y) for x, y in zip(r["transform"], ref["transform"], strict=True)]
        if max(diffs) > TRANSFORM_TOL:
            problems.append(
                f"{tile} {r['year']}: transform differs from {ref['year']} by {max(diffs):.3g}"
                f" ({r['transform']} vs {ref['transform']})"
            )
    return problems


def manifest_hash(records: list[dict]) -> str:
    ordered = sorted(records, key=lambda r: (r["tile"], r["year"]))
    blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def build_manifest(
    tiles: list[str], years: list[int], resolve, with_sha256: bool = False, workers: int = 8
) -> dict:
    jobs, missing = [], []
    for tile in tiles:
        for year in years:
            p = resolve(tile, year)
            if p is None:
                missing.append((tile, year))
            else:
                jobs.append((tile, year, Path(p)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(lambda j: file_record(*j, with_sha256=with_sha256), jobs))
    records.sort(key=lambda r: (r["tile"], r["year"]))
    by_tile: dict[str, list[dict]] = {t: [] for t in tiles}
    for r in records:
        by_tile[r["tile"]].append(r)
    mismatches = [f"{t} {y}: missing file" for t, y in missing]
    for t in tiles:
        mismatches += [m for m in check_tile(by_tile[t], years) if "missing file" not in m]
    summary = {
        "n_files": len(records),
        "n_tiles": len(tiles),
        "years": years,
        "years_per_tile": {t: sorted(r["year"] for r in by_tile[t]) for t in tiles},
        "sources": sorted({r["source"] for r in records}),
        "total_bytes": sum(r["size"] for r in records),
        "sha256_computed": with_sha256,
        "mismatches": mismatches,
    }
    return {"manifest_hash": manifest_hash(records), "summary": summary, "files": records}


def print_table(manifest: dict) -> None:
    by_tile: dict[str, list[dict]] = {}
    for r in manifest["files"]:
        by_tile.setdefault(r["tile"], []).append(r)
    print(
        f"{'tile':6} {'years':>5} {'size':>11} {'crs':10} {'dtype':5} {'bands':>5} {'pixel':>10} source   consistent"
    )
    for tile, recs in sorted(by_tile.items()):
        r0 = recs[0]
        ok = not check_tile(recs, manifest["summary"]["years"])
        sizes = f"{r0['width']}x{r0['height']}"
        print(
            f"{tile:6} {len(recs):>5} {sizes:>11} {r0['crs']!s:10} {r0['dtype']:5} {r0['count']:>5} "
            f"{r0['pixel_size'][0]:10.4e} {r0['source']} {'yes' if ok else 'NO'}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sha256", action="store_true", help="also hash whole files (about 2 TB)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    manifest = build_manifest(cc.AEF_TILES, YEARS, cc.aef_tile_year_path, args.sha256, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, args.out)

    print_table(manifest)
    s = manifest["summary"]
    print(f"\n{s['n_files']} files, {s['n_tiles']} tiles, sources {s['sources']}")
    print(f"manifest_hash {manifest['manifest_hash']}")
    print(f"wrote {args.out}")
    if s["mismatches"]:
        print(f"\n{len(s['mismatches'])} MISMATCHES:", file=sys.stderr)
        for m in s["mismatches"]:
            print(f"  {m}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
