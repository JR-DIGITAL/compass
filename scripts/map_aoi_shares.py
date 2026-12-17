"""Mapped cocoa share of the C2 maps inside the study area (AOI land), per map job.

Counts, per distinct AEF tile (the duplicate 29PQJ = 29NQJ is skipped, spec
data.tile_duplicates), the pixels of bin_matched_<tile>.tif and bin_tstar_<tile>.tif
(uint8 0/1, 255 nodata) that lie in Cote d'Ivoire or Ghana (Natural Earth admin-0, the mask
of scripts/aoi_sample.py) and that the tile owns under the first-match partition of
scripts/aoi_sample.py (scripts/t1_kalischek_tiles.owner_mask), so every study-area pixel is
counted once and the shares compare with the study-area sample. The tile boxes are read
from the map rasters themselves (AEF tile grids), in compass_common.AEF_TILES order; every
job must share the same grid per tile. Each job's thresholds are its own (manifest t_star,
t_matched: the product's own matched-area share).

Writes one JSON: per job (label/window) the totals (n_aoi, n_valid_aoi, n_matched, n_tstar,
share_matched = n_matched / n_valid_aoi, share_tstar, valid_share_aoi), the manifest's
thresholds and sha256, and per tile counts.

    uv run python scripts/map_aoi_shares.py --job tessera=data/maps/tessera_gh \\
        --job olmo=data/maps/olmo_gh --out data/results/MapAoi_G/map_aoi_shares.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import compass_common as cc
import numpy as np
import rasterio
from t1_kalischek_tiles import owner_mask

NODATA = 255
WINDOWS = ("window_2019-2021", "window_2023-2025")
KINDS = (("matched", "bin_matched"), ("tstar", "bin_tstar"))


def tile_bounds(job_dir: Path, window: str) -> dict[str, tuple[float, float, float, float]]:
    """(left, bottom, right, top) per AEF_TILES entry from the map rasters (AEF grids)."""
    out = {}
    for t in cc.AEF_TILES:
        with rasterio.open(job_dir / window / f"bin_matched_{t}.tif") as src:
            out[t] = tuple(src.bounds)
    return out


def aoi_mask(tile: str, shape, transform, bounds) -> np.ndarray:
    country = np.zeros(shape, dtype=bool)
    for c in cc.STUDY_COUNTRIES:
        country |= cc.country_inclusion_mask(cc.load_country_geom(c), shape, transform)
    return country & owner_mask(tile, shape, transform, bounds)


def tile_counts(tile: str, jobs: dict[str, Path], bounds) -> dict:
    """Counts of one tile for every job (label/window); one AOI mask for all of them."""
    t0 = time.time()
    mask = grid = None
    out: dict[str, dict] = {}
    for key, d in jobs.items():
        res = {}
        for name, prefix in KINDS:
            with rasterio.open(d / f"{prefix}_{tile}.tif") as src:
                if grid is None:
                    grid = (src.shape, src.transform)
                    mask = aoi_mask(tile, src.shape, src.transform, bounds)
                elif (src.shape, src.transform) != grid:
                    raise SystemExit(f"{tile}: {d} has another grid than the first job")
                a = src.read(1)
            valid = (a != NODATA) & mask
            res["n_valid_aoi"] = int(valid.sum())
            res[f"n_{name}"] = int((valid & (a == 1)).sum())
        out[key] = res
    return {
        "tile": tile,
        "n_aoi": int(mask.sum()),
        "jobs": out,
        "elapsed_s": round(time.time() - t0, 1),
    }


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", action="append", required=True, help="label=map job folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tiles", default=None, help="comma list (test runs); default all distinct")
    a = ap.parse_args(argv)
    jobs: dict[str, Path] = {}
    meta: dict[str, dict] = {}
    for spec in a.job:
        label, d = spec.split("=", 1)
        for w in WINDOWS:
            mp = Path(d) / w / "manifest.json"
            man = json.loads(mp.read_text(encoding="utf-8"))
            if man.get("skipped"):
                raise SystemExit(f"{mp}: skipped tiles {man['skipped']}")
            jobs[f"{label}/{w}"] = Path(d) / w
            meta[f"{label}/{w}"] = {
                "dir": str(Path(d) / w),
                "manifest_sha256": sha256(mp),
                "t_star": man["t_star"],
                "t_star_on_map_grid": man["t_star_on_map_grid"],
                "t_matched": man["t_matched"],
                "model_path": man["model_path"],
                "thresholds_from": man["thresholds_from"],
                "config_key": man["config_key"],
                "head": man["head"],
            }
    first = next(iter(jobs.values()))
    bounds = tile_bounds(first.parent, first.name)
    tiles = a.tiles.split(",") if a.tiles else cc.distinct_aef_tiles()
    dup = sorted(set(tiles) & set(cc.AEF_TILE_DUPLICATES))
    if dup:
        raise SystemExit(f"duplicate tiles requested: {dup}")
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(tile_counts, t, jobs, bounds) for t in tiles]
        for f in futs:
            r = f.result()
            print(f"{r['tile']}: {r['n_aoi']:,} AOI px, {r['elapsed_s']} s", flush=True)
            rows.append(r)
    totals = {}
    for key in jobs:
        n_aoi = sum(r["n_aoi"] for r in rows)
        nv = sum(r["jobs"][key]["n_valid_aoi"] for r in rows)
        nm = sum(r["jobs"][key]["n_matched"] for r in rows)
        nt = sum(r["jobs"][key]["n_tstar"] for r in rows)
        totals[key] = {
            **meta[key],
            "n_aoi": n_aoi,
            "n_valid_aoi": nv,
            "n_matched": nm,
            "n_tstar": nt,
            "share_matched": nm / nv,
            "share_tstar": nt / nv,
            "valid_share_aoi": nv / n_aoi,
        }
        print(f"{key}: matched {nm / nv:.4f}, t* {nt / nv:.4f}, valid {nv / n_aoi:.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "note": "study-area pixels (CIV + Ghana land, first-match tile partition); shares over "
        "the valid map pixels there; each job at its own t* and own matched-area threshold",
        "tiles": tiles,
        "tile_duplicates_skipped": cc.AEF_TILE_DUPLICATES,
        "country_boundary": str(cc.COUNTRY_BOUNDARY_GPKG),
        "jobs": totals,
        "per_tile": rows,
    }
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
