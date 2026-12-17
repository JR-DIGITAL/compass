"""One systematic pixel sample over the AOI (spec `protocol.matched_area.sample`).

Every matched-area evaluation (rq1_eval.py --aoi-sample) and the C2 map shares use this
one sample: the same pixels for every year, head and product.

Design
    * the 43 distinct AEF tiles (the 29PQJ duplicate of 29NQJ is skipped), one streaming
      pass per tile that reads all years block by block (256 x 256), so every year sees
      the same pixel positions
    * systematic grid: rows and columns `offset, offset + stride, ...` of each tile, same
      stride and offset for every tile and year (offset defaults to stride // 2, as
      compass_eval.systematic_sample)
    * kept: pixels whose centre lies in Cote d'Ivoire or Ghana land (Natural Earth admin-0)
      and that are not nodata (all 64 bands zero) in any year; nodata is counted per year
    * the country test is made once per tile on the sampled grid (rasterised at the pixel
      centres), not on the full raster
    * overlapping tiles are partitioned: a grid node is kept only if its tile is the first
      AEF_TILES entry whose bounds contain the node centre (the rule of
      aef_classifier._tile_for_points, duplicates mapped to the canonical tile), so an
      overlap strip is sampled once. Applied before any block is read; dropped nodes are
      counted per tile as `dropped_overlap`. `--no-partition` restores the old behaviour,
      `--partition-existing <npz>` post-filters a sample written without it

Output (`--out`, default data/results/aoi_sample_aef_2019-2025.npz), no pickles:
    embeddings (M, n_years, 64) int8   years (n_years,) int
    lon, lat (M,) float64 pixel centres   tile (M,) <U5   row, col (M,) int32 (tile-local
    pixel indices, the C2 maps are sampled at exactly (tile, row, col))
    and `<out stem>.json` with stride, offset, counts per tile, nodata counts per year,
    country counts, git hash and the AEF manifest hash.

Usage
    uv run python scripts/aoi_sample.py --dry-run [--limit-tiles 1]
    uv run python scripts/aoi_sample.py [--target-n 1000000 | --stride S] [--years 2019 ...]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import compass_common as cc
import compass_eval as ce
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YEARS = list(range(2019, 2026))
DEFAULT_OUT = ROOT / "data" / "results" / "aoi_sample_aef_2019-2025.npz"
MANIFEST = ROOT / "data" / "results" / "aef_manifest.json"
BLOCK = 256
COUNTRIES = ("civ", "gha")  # layer names of cc.COUNTRY_BOUNDARY_GPKG

PathFn = Callable[[str, int], Path | None]


def _log(msg: str) -> None:
    print(msg, flush=True)


def distinct_tiles() -> list[str]:
    """The distinct AEF tiles; the duplicate map {"29PQJ": "29NQJ"} is the spec's
    data.tile_duplicates (compass_common owns it)."""
    return cc.distinct_aef_tiles()


def tile_shape(tile: str, year: int, path_fn: PathFn) -> tuple[int, int]:
    p = path_fn(tile, year)
    if p is None:
        raise SystemExit(f"no AEF file for {tile} {year}")
    with rasterio.open(p) as src:
        return src.height, src.width


def grid_indices(n: int, stride: int, offset: int) -> np.ndarray:
    return np.arange(offset, n, stride, dtype=np.int64)


def subgrid_transform(transform, stride: int, offset_r: int, offset_c: int):
    """Affine of the sampled grid whose cell k has its centre at the centre of pixel
    offset + k * stride of the full raster, so a centre-in-polygon rasterisation on it
    equals the test on the sampled pixels themselves."""
    from affine import Affine

    a, e = transform.a * stride, transform.e * stride
    c = transform.c + (offset_c + 0.5) * transform.a - 0.5 * a
    f = transform.f + (offset_r + 0.5) * transform.e - 0.5 * e
    return Affine(a, 0.0, c, 0.0, e, f)


def owner_tiles(
    lon: np.ndarray, lat: np.ndarray, bounds: dict[str, tuple[float, float, float, float]]
) -> np.ndarray:
    """First-match tile per point: the first entry of `bounds` (cc.AEF_TILES order) whose
    box contains the point, '' if none; duplicate ids map to their canonical tile. Same rule
    as aef_classifier._tile_for_points (replicated so importing this module reads no share)."""
    ids = np.full(len(lon), "", dtype=object)
    for tile_id, (left, bottom, right, top) in bounds.items():
        inside = (ids == "") & (lon >= left) & (lon <= right) & (lat >= bottom) & (lat <= top)
        ids[inside] = tile_id
    return cc.canonical_aef_tiles(ids)


def sample_tile(
    tile: str,
    years: list[int],
    path_fn: PathFn,
    geoms: dict[str, Any],
    stride: int,
    offset: int,
    workers: int | None = None,
    bounds: dict[str, tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Sample one tile at (offset + i * stride, offset + j * stride) in every year.

    With `bounds` ({tile: (left, bottom, right, top)} in AEF_TILES order), nodes whose
    first-match tile is another tile are dropped before any block is read.

    Returns the kept pixels (country and valid in all years) plus the counts."""
    paths = []
    for y in years:
        p = path_fn(tile, y)
        if p is None:
            raise SystemExit(f"no AEF file for {tile} {y}")
        paths.append(p)
    srcs = [rasterio.open(p) for p in paths]
    try:
        h, w = srcs[0].height, srcs[0].width
        tr = srcs[0].transform
        for s in srcs[1:]:
            if (s.height, s.width) != (h, w) or s.transform != tr:
                raise SystemExit(f"{tile}: years differ in grid, positions would not match")
        rows, cols = grid_indices(h, stride, offset), grid_indices(w, stride, offset)
        gshape = (len(rows), len(cols))
        gtr = subgrid_transform(tr, stride, offset, offset)
        in_c = {
            k: (cc.country_inclusion_mask(g, gshape, gtr) if g is not None else None)
            for k, g in geoms.items()
        }
        in_any = np.zeros(gshape, dtype=bool)
        for m in in_c.values():
            if m is not None:
                in_any |= m
        n_in_country = int(in_any.sum())
        if bounds is not None:
            gr, gc = np.nonzero(in_any)
            nlon = tr.c + (cols[gc] + 0.5) * tr.a
            nlat = tr.f + (rows[gr] + 0.5) * tr.e
            foreign = owner_tiles(nlon, nlat, bounds) != cc.canonical_aef_tiles(
                np.array([tile], dtype=object)
            )
            in_any[gr[foreign], gc[foreign]] = False
        dropped_overlap = n_in_country - int(in_any.sum())
        n_year = len(years)
        out_emb = np.zeros((int(in_any.sum()), n_year, 64), dtype=np.int8)
        # position of each in-country grid cell in the output (row-major)
        slot = np.full(gshape, -1, dtype=np.int64)
        slot[in_any] = np.arange(out_emb.shape[0])
        nodata_year = np.zeros(n_year, dtype=np.int64)
        bad = np.zeros(out_emb.shape[0], dtype=bool)

        def read(k: int, win: Window, ri: np.ndarray, ci: np.ndarray) -> np.ndarray:
            a = srcs[k].read(window=win)  # (64, bh, bw)
            return a[:, ri][:, :, ci]

        with ThreadPoolExecutor(max_workers=workers or n_year) as pool:
            for r0 in range(0, h, BLOCK):
                r1 = min(r0 + BLOCK, h)
                i0, i1 = np.searchsorted(rows, [r0, r1])
                if i0 == i1:
                    continue
                for c0 in range(0, w, BLOCK):
                    c1 = min(c0 + BLOCK, w)
                    j0, j1 = np.searchsorted(cols, [c0, c1])
                    if j0 == j1:
                        continue
                    sel = in_any[i0:i1, j0:j1]
                    if not sel.any():
                        continue
                    win = Window(c0, r0, c1 - c0, r1 - r0)
                    ri, ci = rows[i0:i1] - r0, cols[j0:j1] - c0
                    arrs = list(
                        pool.map(lambda k, w_=win, r_=ri, c_=ci: read(k, w_, r_, c_), range(n_year))
                    )
                    idx = slot[i0:i1, j0:j1][sel]
                    for k, a in enumerate(arrs):  # a: (64, nr, nc)
                        v = np.moveaxis(a, 0, -1)[sel]  # (n_sel, 64)
                        out_emb[idx, k] = v
                        z = ~v.any(axis=1)
                        nodata_year[k] += int(z.sum())
                        bad[idx[z]] = True
        gi, gj = np.nonzero(in_any)  # row-major, same order as slot
        keep = ~bad
        rr, cc_ = rows[gi][keep], cols[gj][keep]
        lon = tr.c + (cc_ + 0.5) * tr.a
        lat = tr.f + (rr + 0.5) * tr.e
        country_counts = {}
        for k, m in in_c.items():
            country_counts[k] = int(m[gi[keep], gj[keep]].sum()) if m is not None else 0
        return {
            "embeddings": out_emb[keep],
            "row": rr.astype(np.int32),
            "col": cc_.astype(np.int32),
            "lon": lon.astype(np.float64),
            "lat": lat.astype(np.float64),
            "counts": {
                "shape": [h, w],
                "grid": [int(gshape[0]), int(gshape[1])],
                "in_country": n_in_country,
                "dropped_overlap": dropped_overlap,
                "kept": int(keep.sum()),
                "dropped_nodata_any_year": int(bad.sum()),
                "nodata_by_year": {str(y): int(n) for y, n in zip(years, nodata_year, strict=True)},
                "country": country_counts,
            },
        }
    finally:
        for s in srcs:
            s.close()


def _git_hash() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def _manifest_hash(path: Path = MANIFEST) -> str | None:
    try:
        return json.loads(path.read_text()).get("manifest_hash")
    except Exception:
        return None


def build_sample(
    tiles: list[str],
    years: list[int],
    path_fn: PathFn,
    geoms: dict[str, Any],
    stride: int | None,
    target_n: int,
    out: Path,
    dry_run: bool = False,
    offset: int | None = None,
    manifest: Path = MANIFEST,
    partition: bool = True,
    bounds: dict[str, tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    if partition and bounds is None:
        bounds = cc.aef_tile_bounds()
    if not partition:
        bounds = None
    shapes = {t: tile_shape(t, years[0], path_fn) for t in tiles}
    n_pix = sum(h * w for h, w in shapes.values())
    if stride is None:
        stride = ce.sample_stride(n_pix, target_n)
    offset = stride // 2 if offset is None else offset
    expected = sum(
        len(grid_indices(h, stride, offset)) * len(grid_indices(w, stride, offset))
        for h, w in shapes.values()
    )
    _log(
        f"{len(tiles)} tiles, {n_pix:,} pixels, stride {stride}, offset {offset}: "
        f"{expected:,} grid nodes before country and nodata masking"
    )
    meta: dict[str, Any] = {
        "stride": stride,
        "offset": offset,
        "years": years,
        "n_tiles": len(tiles),
        "tile_pixels": n_pix,
        "grid_nodes": expected,
        "target_n": target_n,
        "partition_overlap": bounds is not None,
        "git_hash": _git_hash(),
        "aef_manifest_hash": _manifest_hash(manifest),
        "tiles": {},
    }
    if dry_run:
        return meta
    parts: dict[str, list] = {k: [] for k in ("embeddings", "row", "col", "lon", "lat")}
    tile_ids: list[np.ndarray] = []
    t0 = time.time()
    for n, t in enumerate(tiles, 1):
        r = sample_tile(t, years, path_fn, geoms, stride, offset, bounds=bounds)
        for k in parts:
            parts[k].append(r[k])
        tile_ids.append(np.full(len(r["row"]), t, dtype="<U5"))
        meta["tiles"][t] = r["counts"]
        _log(
            f"[{n}/{len(tiles)}] {t}: kept {r['counts']['kept']:,} of "
            f"{r['counts']['in_country']:,} in-country nodes, "
            f"{r['counts']['dropped_overlap']:,} dropped as overlap ({time.time() - t0:.0f}s)"
        )
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    arrays["tile"] = np.concatenate(tile_ids)
    nd = {str(y): sum(c["nodata_by_year"][str(y)] for c in meta["tiles"].values()) for y in years}
    meta["nodata_by_year"] = nd
    meta["country_counts"] = {
        k: sum(c["country"].get(k, 0) for c in meta["tiles"].values()) for k in geoms
    }
    meta["in_country"] = sum(c["in_country"] for c in meta["tiles"].values())
    meta["dropped_overlap"] = sum(c["dropped_overlap"] for c in meta["tiles"].values())
    meta["dropped_nodata_any_year"] = sum(
        c["dropped_nodata_any_year"] for c in meta["tiles"].values()
    )
    meta["n_samples"] = len(arrays["row"])
    meta["elapsed_s"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, years=np.array(years, dtype=np.int32), **arrays)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    _log(f"wrote {out} ({meta['n_samples']:,} pixels) and {out.with_suffix('.json').name}")
    return meta


def partition_existing(
    npz_path: Path, bounds: dict[str, tuple[float, float, float, float]] | None = None
) -> dict[str, Any]:
    """Post-filter a sample written without the overlap partition, using only its lon, lat
    and tile columns (no raster reads), and rewrite the npz and its side file in place.

    Per tile, `dropped_overlap` counts the removed valid rows; nodata counts and the
    country counts of the side file cannot be updated from kept rows alone, so the
    per-tile and total country counts are removed and `partitioned_post_hoc` is set."""
    npz_path = Path(npz_path)
    if bounds is None:
        bounds = cc.aef_tile_bounds()
    z = np.load(npz_path, allow_pickle=False)
    arrays = {k: z[k] for k in z.files}
    n = len(arrays["lon"])
    keep = owner_tiles(arrays["lon"], arrays["lat"], bounds) == arrays["tile"].astype(object)
    out = {k: (v[keep] if k != "years" and len(v) == n else v) for k, v in arrays.items()}
    side_path = npz_path.with_suffix(".json")
    meta = json.loads(side_path.read_text())
    if meta.get("partition_overlap") or meta.get("partitioned_post_hoc"):
        raise SystemExit(f"{npz_path} is already partitioned")
    removed = arrays["tile"][~keep]
    total = 0
    for t, c in meta["tiles"].items():
        d = int((removed == t).sum())
        c["dropped_overlap"] = d
        c["kept"] -= d
        c["in_country"] -= d
        c.pop("country", None)
        total += d
    meta.pop("country_counts", None)
    meta["country_counts_stale"] = True
    meta["in_country"] -= total
    meta["dropped_overlap"] = total
    meta["partition_overlap"] = True
    meta["partitioned_post_hoc"] = True
    meta["n_samples"] = int(keep.sum())
    tmp = npz_path.with_name(npz_path.stem + ".partition_tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(npz_path)
    side_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    _log(f"{npz_path}: dropped {total:,} overlap rows, {meta['n_samples']:,} remain")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    ap.add_argument(
        "--stride", type=int, default=None, help="rows/cols step (overrides --target-n)"
    )
    ap.add_argument("--target-n", type=int, default=1_000_000, help="grid nodes before masking")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit-tiles", type=int, default=None, help="first N tiles (test run)")
    ap.add_argument("--dry-run", action="store_true", help="print stride and expected counts")
    ap.add_argument(
        "--no-partition",
        action="store_true",
        help="sample every tile on its own grid, overlap strips included (old behaviour)",
    )
    ap.add_argument(
        "--partition-existing",
        type=Path,
        default=None,
        metavar="NPZ",
        help="post-filter an existing sample to first-match tiles and exit (no raster reads)",
    )
    args = ap.parse_args(argv)
    if args.partition_existing is not None:
        partition_existing(args.partition_existing)
        return

    tiles = distinct_tiles()
    if args.limit_tiles:
        tiles = tiles[: args.limit_tiles]
    geoms = {c: cc.load_country_geom(c) for c in COUNTRIES}
    out = args.out
    if out.suffix != ".npz":
        out = out.with_suffix(".npz")
    meta = build_sample(
        tiles,
        args.years,
        cc.aef_tile_year_path,
        geoms,
        args.stride,
        args.target_n,
        out,
        dry_run=args.dry_run,
        partition=not args.no_partition,
    )
    if args.dry_run:
        _log(json.dumps({k: v for k, v in meta.items() if k != "tiles"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
