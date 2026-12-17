"""E2 and E3: detection of the held-out Ghana cocoa farms by shade stratum (experiments.yaml
rq2_errors.E2, E3; table tab:rq2-shade).

Reads the per-unit tables of rq1_eval (units_<config_key>_<input>.parquet: one row per
held-out unit with its primary call at own t* and at matched area and its mean cocoa
probability), joins the CERSGIS farm attributes stored in the dataset cache's unit side
table (Canopy_Sta, No_Shd_Tre, Shd_Trees, Region) and reports, per stratum and per
model input, the share of farms called cocoa with a cluster-bootstrap interval over H3
cells (the same draws as rq1_eval's ghana set: its unique cells, 2000 draws, seed 0) and
the mean probability. Every stratum prints its composition by region (review B11: shade
and region are confounded in the CERSGIS frame). Region itself is a stratification too.

E3 (TCD 2020 strata 0-30, 30-70, >70 percent) uses the mean tree cover density class
code of each farm's pixels, read at the held-out pixel coordinates of E4
(heldout_pixel_coords.npz) from the Copernicus LCFM pan-tropical TCD 10 m 2020 VRT of
scripts/download_tcd2020.py (--tcd; falls back to the 30NVN clip cc.TCD_PATH). Coverage
counts are in the result.

--run, --results and --coords are required (the old B1 paths are in the help texts);
--heads defaults to xgb,lr (the heads rq1_paper_tables reads; rf needs its unit tables in --results).
--drop-classes (e.g. galamsey) must equal the --results output's list (checked) and
leaves those units out of the Ghana set whose cells the draws are made on.

Writes <out>/e2_result.json and <out>/e2_summary.txt.

    uv run python scripts/e2_shade_strata.py --run RUN --results GH_aef --coords COORDS \\
        --drop-classes galamsey [--heads xgb,lr] [--inputs window_2019-2021,window_2023-2025]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402

# The old capped B1 inputs, named in the help texts only (--run/--results/--coords required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
RESULTS = REPO / "data/results/B1_aef"
COORDS = REPO / "data/results/E4_kalischek/heldout_pixel_coords.npz"
OUT = REPO / "data/results/E2_shade"
CANOPY = {
    "The canopy of the cocoa trees is completely closed, and sunlight does not reach the ground": "closed",
    "There are gaps in an otherwise closed canopy, and sunlight can reach the ground in some places": "gaps",
    "Sunlight penetrates the canopy of the cocoa trees because it is not closed": "open",
}
CANOPY_ORDER = ["closed", "gaps", "open", "not recorded"]
SHADE_BINS = [(-1, 0, "0"), (0, 4, "1-4"), (4, 9, "5-9"), (9, 10**9, "10+")]
TCD_BINS = [(-1, 30, "0-30"), (30, 70, "30-70"), (70, 10**9, ">70")]
OPS = ("own_t_star", "matched_area")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def binned(v: pd.Series, bins: list[tuple[float, float, str]]) -> pd.Series:
    out = pd.Series("not recorded", index=v.index, dtype=object)
    for lo, hi, name in bins:
        out[(v > lo) & (v <= hi)] = name
    return out


def strata_rates(
    farms: pd.DataFrame, by: str, order: list[str], draws: ce.Draws, cols: list[str]
) -> dict[str, Any]:
    """Per stratum: n, composition by region, and for every call column the rate with a
    cluster-bootstrap percentile interval; mean probability likewise."""
    cell_idx = pd.Index(draws.cells)
    ci = cell_idx.get_indexer(farms["cell"].astype(str))
    if (ci < 0).any():
        raise SystemExit("a farm's cell is not among the draws' cells")
    W = draws.weights  # (B, C)
    out: dict[str, Any] = {}
    for name in order:
        m = (farms[by] == name).to_numpy()
        if not m.any():
            continue
        n_c = np.bincount(ci[m], minlength=len(cell_idx))
        rec: dict[str, Any] = {
            "n_units": int(m.sum()),
            "n_cells": int((n_c > 0).sum()),
            "region_composition": farms.loc[m, "Region"].value_counts().to_dict(),
            "area_ha_median": float(farms.loc[m, "area_ha"].median()),
        }
        den = W @ n_c
        for col in cols:
            k_c = np.bincount(
                ci[m], weights=farms.loc[m, col].to_numpy(dtype=float), minlength=len(cell_idx)
            )
            reps = (W @ k_c) / np.where(den > 0, den, np.nan)
            rec[col] = {
                "point": float(k_c.sum() / n_c.sum()),
                "ci95": [float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))],
            }
        out[name] = rec
    return out


def tcd_per_unit(coords: Path, units: pd.Index, tcd_path: str) -> tuple[pd.Series, dict[str, Any]]:
    """Mean TCD class code per held-out farm from the E4 pixel coordinates (tile-grouped
    block reads via cc.raster_lookup_1band). The product codes are 10..100 (upper bounds
    of ten-percent bins), so 0 (outside the raster or nodata) is treated as missing; a
    farm counts as covered only when every pixel has a value."""
    z = np.load(coords, allow_pickle=True)
    u = z["ghana_cocoa_holdout_units"].astype(str)
    lon, lat = z["ghana_cocoa_holdout_lon"], z["ghana_cocoa_holdout_lat"]
    vals = cc.raster_lookup_1band(lon, lat, tcd_path).astype(np.float64)
    with rasterio.open(tcd_path) as src:
        b = src.bounds
        nodata = src.nodata
    if nodata is not None:
        vals[vals == nodata] = np.nan
    vals[vals == 0] = np.nan
    df = pd.DataFrame({"unit": u, "tcd": vals})
    per = df.groupby("unit")["tcd"].agg(["mean", "size", "count"])
    per.columns = ["mean", "n_px", "n_px_covered"]
    full = per[(per["n_px_covered"] == per["n_px"]) & (per["n_px"] > 0)]
    meta = {
        "raster": tcd_path,
        "bounds": [b.left, b.bottom, b.right, b.top],
        "legend": "class codes 10..100, upper bounds of ten-percent bins (TCD-10 PVR)",
        "n_units_total": len(units),
        "n_units_fully_covered": int(units.isin(full.index).sum()),
        "n_pixels_total": len(lon),
        "n_pixels_covered": int(np.isfinite(vals).sum()),
    }
    return full["mean"].reindex(units), meta


def check_coords(coords: Path, cache_farm_units: np.ndarray) -> None:
    """The E4 coordinates must be of this run's cache: the held-out farm unit ids per row
    (cache row order) equal the cache's ghana_cocoa_holdout_units."""
    with np.load(coords, allow_pickle=False) as z:
        u = z["ghana_cocoa_holdout_units"].astype(str)
    if not np.array_equal(u, np.asarray(cache_farm_units).astype(str)):
        raise SystemExit(
            f"{coords}: held-out farm rows differ from the run's cache (coordinates of another "
            "run's cache? rebuild them with e4_kalischek_units.py on this run)"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import rq1_eval as rq

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help=f"sweep run folder (old B1: {RUN})")
    ap.add_argument(
        "--results",
        type=Path,
        required=True,
        help=f"the run's own-unit rq1_eval output (old B1: {RESULTS})",
    )
    ap.add_argument(
        "--coords",
        type=Path,
        required=True,
        help=f"heldout_pixel_coords.npz of e4_kalischek_units.py (old B1: {COORDS})",
    )
    ap.add_argument("--out", type=Path, required=True, help=f"output folder (old B1: {OUT})")
    ap.add_argument(
        "--heads",
        default="xgb,lr",
        help="comma list of heads (default xgb,lr, as rq1_paper_tables reads)",
    )
    ap.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes dropped, as rq1_eval --drop-classes; must equal the "
        "--results output's list (e.g. galamsey)",
    )
    ap.add_argument("--inputs", default="window_2019-2021,window_2023-2025")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tcd",
        default=None,
        help="TCD 2020 raster; default the AOI VRT of scripts/download_tcd2020.py when present, "
        "else the 30NVN clip (cc.TCD_PATH)",
    )
    args = ap.parse_args(argv)
    args.heads = rq.parse_heads(args.heads)
    args.drop_classes = rq.parse_drop_classes(args.drop_classes)
    return args


def main(argv: list[str] | None = None) -> None:
    import rq1_eval as rq

    args = parse_args(argv)
    rq.check_results_drop(args.results, args.drop_classes, run=args.run)
    t0 = time.time()
    if args.tcd is None:
        vrt = REPO / str(
            cc.DATA_PATHS.get("tcd2020_vrt", "data/auxiliary/tcd2020/tcd_2020_aoi.vrt")
        )
        args.tcd = str(vrt) if vrt.exists() or cc.TCD_PATH is None else cc.TCD_PATH
    _log(f"TCD raster: {args.tcd}")
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    with np.load(cc.remap_path(run_cfg["dataset_cache"]), allow_pickle=True) as z:
        attrs = cc.unit_attrs_frame(z)
        cache_farm_units = z["ghana_cocoa_holdout_units"].astype(str)
    check_coords(args.coords, cache_farm_units)
    farms_attr = attrs[attrs.index.str.startswith("ghana_farm:")].copy()
    farms_attr["canopy"] = farms_attr["Canopy_Sta"].map(CANOPY).fillna("not recorded")
    farms_attr["shade_trees_bin"] = binned(farms_attr["No_Shd_Tre"].astype(float), SHADE_BINS)
    farms_attr["shade_trees"] = farms_attr["Shd_Trees"].fillna("not recorded")
    unknown = set(farms_attr["Canopy_Sta"].dropna()) - set(CANOPY)
    if unknown:
        raise SystemExit(f"unknown Canopy_Sta values {unknown}")

    heads = args.heads
    train = rq.training_years(rq.load_spec(rq.DEFAULT_SPEC))
    cfg_keys = {}
    for head in heads:  # config keys from the run's model metas (no joblib needed)
        found = [
            m
            for m in rq.awe.discover_models(args.run, {head})
            if m["mode"] == "concat" and [int(y) for y in m["years"]] == train
        ]
        if len(found) != 1:
            raise SystemExit(f"{args.run}: expected one concat {head} model on {train}")
        cfg_keys[head] = found[0]["config_key"]
    inputs = args.inputs.split(",")
    result: dict[str, Any] = {
        "git_hash": _git_hash(),
        "run": str(args.run),
        "results": str(args.results),
        "drop_classes": args.drop_classes or None,
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed, "cluster": "H3 cell"},
        "strata": {
            "canopy": CANOPY,
            "shade_trees_bin": [b[2] for b in SHADE_BINS],
            "tcd": [b[2] for b in TCD_BINS],
        },
        "heads": {},
    }
    lines: list[str] = []
    tcd_meta: dict[str, Any] | None = None
    for head in heads:
        cfg = cfg_keys[head]
        result["heads"][head] = {"config_key": cfg, "inputs": {}}
        for inp in inputs:
            ut = pd.read_parquet(args.results / f"units_{cfg}_{inp}.parquet")
            if args.drop_classes:  # a no-op on an output made with the same drop (checked)
                ut = ut[~ut["cls"].astype(str).isin(args.drop_classes)]
            ghana = ut[ut["component"].isin(["ghana_cocoa_holdout", "ghana_bg_holdout"])]
            draws = ce.make_draws(ghana["cell"].astype(str), args.bootstrap, args.seed)
            farms = ghana[ghana["component"] == "ghana_cocoa_holdout"].set_index("unit_id")
            farms = farms.join(
                farms_attr[["canopy", "shade_trees_bin", "shade_trees", "Region", "No_Shd_Tre"]],
                how="left",
            )
            if farms["Region"].isna().any():
                raise SystemExit("held-out farms without attributes")
            for op in OPS:
                farms[f"called_{op}"] = farms[f"primary_{op}"].astype(float)
            cols = [f"called_{op}" for op in OPS] + ["mean_prob"]
            if tcd_meta is None:
                tcd, tcd_meta = tcd_per_unit(args.coords, farms.index, args.tcd)
                result["tcd_coverage"] = tcd_meta
            farms["tcd_mean"] = tcd.reindex(farms.index)
            farms["tcd_bin"] = binned(farms["tcd_mean"], TCD_BINS)
            farms.loc[farms["tcd_mean"].isna(), "tcd_bin"] = "not covered"
            blocks = {
                "canopy": strata_rates(farms, "canopy", CANOPY_ORDER, draws, cols),
                "shade_trees_bin": strata_rates(
                    farms,
                    "shade_trees_bin",
                    [b[2] for b in SHADE_BINS] + ["not recorded"],
                    draws,
                    cols,
                ),
                "shade_trees": strata_rates(
                    farms, "shade_trees", ["Yes", "No", "not recorded"], draws, cols
                ),
                "region": strata_rates(
                    farms, "Region", sorted(farms["Region"].unique()), draws, cols
                ),
                "tcd": strata_rates(
                    farms, "tcd_bin", [b[2] for b in TCD_BINS] + ["not covered"], draws, cols
                ),
                "all": strata_rates(
                    farms.assign(all="all farms"), "all", ["all farms"], draws, cols
                ),
            }
            thresholds = {}
            doc = json.loads((args.results / cfg / f"{inp}.json").read_text())
            thresholds = {k: float(v) for k, v in doc["thresholds"].items()}
            result["heads"][head]["inputs"][inp] = {
                "n_farms": len(farms),
                "n_cells_ghana_set": int(draws.cells.size),
                "thresholds": thresholds,
                "blocks": blocks,
            }
            lines.append(
                f"{head} {inp} (t* {thresholds['own_t_star']:.3f}, matched {thresholds['matched_area']:.2f}); {len(farms):,} held-out farms"
            )
            for bname, blk in blocks.items():
                for sname, rec in blk.items():
                    c1, c2 = rec["called_own_t_star"], rec["called_matched_area"]
                    lines.append(
                        f"  {bname:16s} {sname:14s} n={rec['n_units']:5d} cells={rec['n_cells']:3d} "
                        f"det t* {c1['point']:.3f} [{c1['ci95'][0]:.3f}, {c1['ci95'][1]:.3f}]  "
                        f"matched {c2['point']:.3f} [{c2['ci95'][0]:.3f}, {c2['ci95'][1]:.3f}]  "
                        f"mean P {rec['mean_prob']['point']:.3f}  regions {rec['region_composition']}"
                    )
            _log(f"{head} {inp} done ({time.time() - t0:.0f}s)")
    result["elapsed_s"] = time.time() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e2_result.json").write_text(json.dumps(result, indent=1))
    text = "\n".join(lines) + "\n"
    (args.out / "e2_summary.txt").write_text(text)
    print(text)
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
