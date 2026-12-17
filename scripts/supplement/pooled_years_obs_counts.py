"""Pooled-year check (2026-12-09): Sentinel-2 and Sentinel-1 observation counts per held-out site and year.

Code of the pooled-year check of 2026-12-09; only the output folder, the provenance file and
the argument handling were added afterwards. The per-site counts feed scripts/supplement/pooled_years_obs_flicker.py.

Source: the local TESSERA v1.1 dClimate mirror (--mirror, default data_paths key
tessera_dclimate_store), layers s2_obs_count, s1_asc_obs_count and s1_desc_obs_count, years
2019-2025, read at the held-out pixels of <results_root>/E4_G/heldout_pixel_coords.npz
(written by scripts/e4_kalischek_units.py; --heldout-coords): the field sets (Ghana
farms and points, CSSVD plots) with all their pixels, COLD-CI with 3,000 random units per
class (numpy default_rng(0)) and up to 20 pixels per unit.

Output (--out, default <results_root>/POOLED_years):
    obs_counts_units.parquet  one row per (component, unit_id, year): mean S2 count (s2) and
                              mean S1 ascending + descending count (s1) over the unit's
                              pixels, n = pixels read
    obs_counts_units.json     provenance: inputs with SHA256, seed, script SHA256, git commit

Run from the repository root (a few minutes, little memory):
    uv run python scripts/supplement/pooled_years_obs_counts.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import compass_embeddings as cemb
import numpy as np
import pandas as pd
import pyproj
import zarr

REPO = Path(__file__).resolve().parents[2]
OUT = cc.RESULTS_ROOT / "POOLED_years"
E4_DEFAULT = cc.RESULTS_ROOT / "E4_G" / "heldout_pixel_coords.npz"
YEARS = list(range(2019, 2026))
COMPONENTS = (
    "ghana_cocoa_holdout",
    "ghana_bg_holdout",
    "cssvd_cocoa_holdout",
    "coldci_cocoa_holdout",
    "coldci_bg_holdout",
)
SEED, COLDCI_UNITS, COLDCI_PX = 0, 3000, 20


def sha256(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_commit() -> str:
    def run(*a: str) -> str:
        return subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout.strip()

    dirty = run("git", "status", "--porcelain", "--untracked-files=no")
    return run("git", "rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--mirror", type=Path, default=None, help="TESSERA v1.1 dClimate mirror")
    ap.add_argument("--heldout-coords", type=Path, default=E4_DEFAULT)
    args = ap.parse_args()
    M = str(args.mirror or cemb.tessera_store_path())
    E4 = str(args.heldout_coords)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    d = np.load(E4)
    root = zarr.open_group(zarr.storage.LocalStore(M, read_only=True), mode="r")
    rows = []
    for comp in COMPONENTS:
        units, lon, lat = d[f"{comp}_units"], d[f"{comp}_lon"], d[f"{comp}_lat"]
        if comp.startswith("coldci"):
            keep_u = rng.choice(np.unique(units), COLDCI_UNITS, replace=False)
            m = np.isin(units, keep_u)
            idx = np.flatnonzero(m)
            df = pd.DataFrame({"u": units[idx], "i": idx}).groupby("u").head(COLDCI_PX)
            idx = df.i.values
            units, lon, lat = units[idx], lon[idx], lat[idx]
        zone = ((lon + 180) // 6).astype(int) + 1
        for z in np.unique(zone):
            mz = zone == z
            g = root[f"utm{z:02d}"]
            x0, y0 = float(g["x"][0]), float(g["y"][0])
            tidx = {int(v): i for i, v in enumerate(g["time"][:])}
            x, y = pyproj.Transformer.from_crs(4326, 32600 + int(z), always_xy=True).transform(
                lon[mz], lat[mz]
            )
            col = np.rint((np.asarray(x) - x0) / 10).astype(np.int64)
            row = np.rint((y0 - np.asarray(y)) / 10).astype(np.int64)
            for yr in YEARS:
                t = np.full(col.shape, tidx[yr])
                s2 = g["s2_obs_count"].vindex[t, row, col].astype(float)
                s1 = (
                    g["s1_asc_obs_count"].vindex[t, row, col].astype(float)
                    + g["s1_desc_obs_count"].vindex[t, row, col]
                )
                rows.append(
                    pd.DataFrame(
                        {"component": comp, "unit_id": units[mz], "year": yr, "s2": s2, "s1": s1}
                    )
                )
            print(comp, z, mz.sum(), flush=True)
    px = pd.concat(rows)
    out = (
        px.groupby(["component", "unit_id", "year"])
        .agg(s2=("s2", "mean"), s1=("s1", "mean"), n=("s2", "size"))
        .reset_index()
    )
    pq = args.out / "obs_counts_units.parquet"
    out.to_parquet(pq)
    summary = out.groupby(["component", "year"])[["s2", "s1"]].mean().round(1).unstack("year")
    print(summary)
    prov = {
        "script": "scripts/supplement/pooled_years_obs_counts.py",
        "script_sha256": sha256(__file__),
        "git_commit": git_commit(),
        "inputs": {"tessera_mirror": M, "heldout_pixel_coords": {"path": E4, "sha256": sha256(E4)}},
        "seed": SEED,
        "coldci_units_per_class": COLDCI_UNITS,
        "coldci_pixels_per_unit": COLDCI_PX,
        "years": YEARS,
        "output": {"path": str(pq), "sha256": sha256(pq), "rows": len(out)},
        "elapsed_s": round(time.time() - t0, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out / "obs_counts_units.json").write_text(json.dumps(prov, indent=1) + "\n")


if __name__ == "__main__":
    main()
