"""T3 (experiments.yaml rq1_temporal.T3, protocol.young_farm_filter): RQ1 rows with
young-farm-flagged reference units removed.

Flag rule (spec, review B2): a reference unit is "young farm" for a map window when at
least 10 percent of its area lies in Hansen GFC loss pixels dated after the window,
restricted to pixels with treecover2000 >= 30 percent. "After the window" is a loss year
greater than the last window year. Hansen v1.12 ends with 2024, so the 2022-2024 and
2023-2025 windows can flag nothing (no loss year after 2024 exists); their "after" rows
equal the "before" rows by construction and the outputs say so. The flag is per window.

Held-out units (pixel method): "area" is the pixel count. Every held-out 10 m pixel of the
dataset cache (lon/lat from --coords, the heldout_pixel_coords.npz of e4_kalischek_units.py,
cache row order, checked against the cache's unit ids) is looked up in the 30 m Hansen cell that
holds its centre; a unit's loss share is the fraction of its pixels whose cell has
treecover2000 >= 30 and a loss year after the window. Pixels outside the Hansen tiles
count as no loss (counted in n_no_hansen).

Training Ghana farms (polygon method): the training farm ids are the "ghana_farm" units
of the cache's training rows (units.npy / sources.npy, i.e. every farm outside the
held-out cells and their 100 m buffer that contributed pixels). Their polygons
(cc.GHANA_COCOA_GPKG, layer cocoa_farms, ids as cc.make_unit_ids) are rasterised on the
Hansen grid refined 3 x 3 (sub-cells of about 10 m, centre inside the polygon; a polygon
with no sub-cell centre inside falls back to all touched sub-cells), and the loss share
is the fraction of sub-cells in qualifying loss. The same is done for the held-out farms
as a cross-check against the pixel method (agreement printed).

Evaluation: for the concat window models of --heads (default xgb; config key e.g.
2019-2021_xgb) on every window input, the per-pixel probabilities are recomputed from the
cache and the model joblib exactly as rq1_eval does (rq1_eval.load_holdout, drop_classes,
build_sets, inputs_for, predict), with the thresholds of <results>/<config_key>/<input>.json
(own t* and matched area). --drop-classes drops held-out classes before the flags, sets and
draws, as rq1_eval --drop-classes, and must equal the --results output's list (checked).
"before" is compass_eval.evaluate on rq1_eval's sets and draws and is asserted to
reproduce the --results files exactly (pixel AUROC, the primary unit
row at both operating points, points and intervals). "after" removes every unit flagged
for that input's window (both classes: a flagged background point is removed too) and
re-evaluates with a fresh 2000-draw seed-0 cluster bootstrap over the remaining cells
(make_draws on the filtered set); before and after are therefore not paired.

Sets: field_sets, ghana, coldci (the COLD-CI set; diagnostic, its labels are two to four
years older than the late-window imagery).

Outputs (data/results/T3_young_farm/)
    young_farm_flags.parquet  unit_id, set, window, flag, loss_share, n_pixels, method
                              (set: held-out component, or ghana_farm_train /
                              ghana_farm_heldout_polygon for the polygon method)
    t3_result.json            compass_eval.write_result: flagged counts per set and
                              window, training-farm flag share, before/after per
                              config key, input and set
    t3_summary.txt            before/after table

Usage:
    uv run python scripts/t3_young_farm.py --run RUN --results GH_aef --coords COORDS \
        --drop-classes galamsey [--heads xgb] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

# The old capped B1 inputs, named in the help texts only (--run/--results/--coords required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
B1 = REPO / "data/results/B1_aef"
COORDS = REPO / "data/results/E4_kalischek/heldout_pixel_coords.npz"
HDIR = cc.DATA_PATHS.get(
    "hansen_dir", REPO / "data/auxiliary/hansen_gfc_v1.12"
)  # download_hansen_gfc.py
HANSEN_TILES = ("10N_010W", "10N_000E")
HANSEN_LAST_YEAR = 2024
TC_MIN = 30
SHARE_MIN = 0.10
SUPERSAMPLE = 3
EVAL_SETS = ("field_sets", "ghana", "coldci")
COMPONENT_SHORT = {
    "ghana_cocoa_holdout": "ghana_cocoa",
    "ghana_bg_holdout": "ghana_bg",
    "cssvd_cocoa_holdout": "cssvd_cocoa",
    "coldci_cocoa_holdout": "coldci_cocoa",
    "coldci_bg_holdout": "coldci_bg",
}
TOL = 1e-9  # rq1_eval results may come from another host; bootstrap CIs differ there by ~1e-10


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Flag rule (pure; tested on synthetic data)
# --------------------------------------------------------------------------------------
def loss_after_mask(
    treecover: np.ndarray, lossyear: np.ndarray, last_year: int, tc_min: int = TC_MIN
) -> np.ndarray:
    """True where the Hansen cell had treecover2000 >= tc_min and a loss year after
    `last_year` (lossyear codes 1..24 = 2001..2024; 0 no loss; < 0 no data)."""
    ly = np.asarray(lossyear).astype(np.int64)
    tc = np.asarray(treecover).astype(np.int64)
    return (tc >= tc_min) & (ly > 0) & (ly + 2000 > last_year)


def window_can_flag(last_year: int, hansen_last_year: int = HANSEN_LAST_YEAR) -> bool:
    """A window can flag a unit only if a Hansen loss year after it exists."""
    return last_year < hansen_last_year


def unit_loss_share(
    units: np.ndarray, treecover: np.ndarray, lossyear: np.ndarray, last_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(unique unit ids, n_pixels, loss share) with the share of a unit's pixels in
    qualifying loss after `last_year` (pixel count = area)."""
    uniq, inv = np.unique(np.asarray(units).astype(str), return_inverse=True)
    n = np.bincount(inv, minlength=uniq.size)
    hit = np.bincount(
        inv, weights=loss_after_mask(treecover, lossyear, last_year), minlength=uniq.size
    )
    return uniq, n.astype(np.int64), hit / n


def is_flagged(loss_share: np.ndarray, share_min: float = SHARE_MIN) -> np.ndarray:
    return np.asarray(loss_share) >= share_min


def window_last_year(input_key: str) -> int:
    """'window_2019-2021' -> 2021."""
    return int(input_key.rsplit("-", 1)[1])


# --------------------------------------------------------------------------------------
# Hansen at points and polygons
# --------------------------------------------------------------------------------------
def hansen_at_points(lon: np.ndarray, lat: np.ndarray, workers: int) -> dict[str, np.ndarray]:
    import kalischek_band_check as kb

    return {
        layer: kb.read_hansen(layer, lon, lat, workers) for layer in ("treecover2000", "lossyear")
    }


def polygon_loss_shares(geoms, last_years: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per polygon (EPSG:4326): n sub-cells and loss share per last year (n_poly x n_years),
    and a bool 'fallback' (all touched used)."""
    import rasterio
    from affine import Affine
    from rasterio.features import geometry_mask
    from rasterio.windows import Window

    srcs = {
        t: {
            layer: rasterio.open(HDIR / f"Hansen_GFC-2024-v1.12_{layer}_{t}.tif")
            for layer in ("treecover2000", "lossyear")
        }
        for t in HANSEN_TILES
    }
    bounds = {t: srcs[t]["lossyear"].bounds for t in HANSEN_TILES}
    n_out = np.zeros(len(geoms), dtype=np.int64)
    share = np.full((len(geoms), len(last_years)), np.nan)
    fallback = np.zeros(len(geoms), dtype=bool)
    for i, g in enumerate(geoms):
        if g is None or g.is_empty:
            continue
        c = g.centroid
        tile = next(
            (
                t
                for t in HANSEN_TILES
                if bounds[t].left <= c.x < bounds[t].right
                and bounds[t].bottom < c.y <= bounds[t].top
            ),
            None,
        )
        if tile is None:
            continue
        ds = srcs[tile]["lossyear"]
        inv = ~ds.transform
        x0, y0, x1, y1 = g.bounds
        c0, r0 = inv * (x0, y1)
        c1, r1 = inv * (x1, y0)
        c0, r0 = max(int(np.floor(c0)) - 1, 0), max(int(np.floor(r0)) - 1, 0)
        c1, r1 = min(int(np.ceil(c1)) + 1, ds.width), min(int(np.ceil(r1)) + 1, ds.height)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        ly = srcs[tile]["lossyear"].read(1, window=win)
        tc = srcs[tile]["treecover2000"].read(1, window=win)
        k = SUPERSAMPLE
        ly = np.repeat(np.repeat(ly, k, 0), k, 1)
        tc = np.repeat(np.repeat(tc, k, 0), k, 1)
        tr = ds.window_transform(win) * Affine.scale(1 / k)
        inside = geometry_mask([g], out_shape=ly.shape, transform=tr, invert=True)
        if not inside.any():
            inside = geometry_mask(
                [g], out_shape=ly.shape, transform=tr, invert=True, all_touched=True
            )
            fallback[i] = True
        n = int(inside.sum())
        if n == 0:
            continue
        n_out[i] = n
        for j, y in enumerate(last_years):
            share[i, j] = loss_after_mask(tc[inside], ly[inside], y).mean()
    for d in srcs.values():
        for s in d.values():
            s.close()
    return n_out, share, fallback


# --------------------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------------------
def trim(summary: dict) -> dict:
    """The blocks the T3 table needs: composition, bootstrap, pixel AUROC/AUPRC, and the
    pixel and primary unit rows per operating point."""
    prim = summary["primary_level"]
    return {
        "composition": summary["composition"],
        "bootstrap": summary["bootstrap"],
        "primary_level": prim,
        "primary_rule": summary["primary_rule"],
        "threshold_free": {"pixel": summary["threshold_free"]["pixel"]},
        "operating_points": {
            op: {"threshold": b["threshold"], prim: b[prim], "pixel": b["pixel"]}
            for op, b in summary["operating_points"].items()
        },
    }


def assert_reproduces(got: dict, ref: dict, where: str) -> None:
    """Pixel AUROC/AUPRC and the primary row (point and ci95) must equal the rq1_eval file."""
    prim = ref["primary_level"]
    if got["primary_level"] != prim:
        raise AssertionError(f"{where}: primary level {got['primary_level']} vs {prim}")
    pairs = [
        (got["threshold_free"]["pixel"], ref["threshold_free"]["pixel"], "pixel"),
    ] + [
        (got["operating_points"][op][prim], ref["operating_points"][op][prim], f"{op}/{prim}")
        for op in ref["operating_points"]
    ]
    for g, r, name in pairs:
        for part in ("point", "ci95"):
            for m, rv in r[part].items():
                gv = g[part][m]
                a = np.asarray(gv if gv is not None else np.nan, dtype=float)
                b = np.asarray(rv if rv is not None else np.nan, dtype=float)
                if not np.allclose(a, b, rtol=0, atol=TOL, equal_nan=True):
                    raise AssertionError(
                        f"{where} {name} {part} {m}: got {gv}, the --results file has {rv}"
                    )


def subset_eval_set(es, keep_pixel: np.ndarray, ce):
    """make_eval_set on the kept pixels of `es` (its unit ids, sources, cells, classes)."""
    cells = es.cells[es.pixel_cell]
    return ce.make_eval_set(
        es.y[keep_pixel],
        es.unit_id[es.pixel_unit][keep_pixel],
        es.unit_source[es.pixel_unit][keep_pixel],
        cells[keep_pixel],
        es.unit_cls[es.pixel_unit][keep_pixel],
    )


def row_numbers(s: dict) -> dict:
    prim = s["primary_level"]
    out = {
        "n_units": s["composition"]["n_units"],
        "n_cells": s["composition"]["n_cells"],
        "auroc": s["threshold_free"]["pixel"]["point"]["auroc"],
        "auroc_ci": s["threshold_free"]["pixel"]["ci95"]["auroc"],
    }
    for op, b in s["operating_points"].items():
        out[f"det_{op}"] = b[prim]["point"]["recall"]
        out[f"det_{op}_ci"] = b[prim]["ci95"]["recall"]
        out[f"com_{op}"] = b[prim]["point"]["fpr"]
        out[f"com_{op}_ci"] = b[prim]["ci95"]["fpr"]
    return out


def f3(v) -> str:
    return "  n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def ci(v) -> str:
    return "[n/a]" if not v or v[0] is None else f"[{v[0]:.2f},{v[1]:.2f}]"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import rq1_eval as rq

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--run",
        type=Path,
        required=True,
        help=f"sweep run folder (old B1: {RUN.relative_to(REPO)})",
    )
    p.add_argument(
        "--results",
        type=Path,
        required=True,
        help=f"the run's own-unit rq1_eval output (old B1: {B1.relative_to(REPO)})",
    )
    p.add_argument(
        "--coords",
        type=Path,
        required=True,
        help="heldout_pixel_coords.npz of e4_kalischek_units.py on the same cache (old B1: "
        f"{COORDS.relative_to(REPO)})",
    )
    p.add_argument(
        "--heads",
        default="xgb,lr",
        help="comma list of window heads (default xgb,lr, as rq1_paper_tables reads)",
    )
    p.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes dropped before the sets and draws, as rq1_eval "
        "--drop-classes; must equal the --results output's list (e.g. galamsey)",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="output folder (old B1: data/results/T3_young_farm)"
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk", type=int, default=262_144)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    a.heads = rq.parse_heads(a.heads)
    a.drop_classes = rq.parse_drop_classes(a.drop_classes)
    return a


def main(argv: list[str] | None = None) -> None:
    import compass_common as cc
    import compass_eval as ce
    import e4_kalischek_units as e4
    import geopandas as gpd
    import joblib
    import pandas as pd
    import rq1_eval as rq

    a = parse_args(argv)
    t0 = time.time()
    rq.check_results_drop(a.results, a.drop_classes, run=a.run)
    spec = rq.load_spec(rq.DEFAULT_SPEC)
    train = rq.training_years(spec)
    models = {h: rq.find_model(a.run, h, "concat", train) for h in a.heads}
    a.out.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads((a.run / "run_config.json").read_text())
    cache = cc.remap_path(run_cfg["dataset_cache"])
    years = rq.resolve_years(a.run, cache)
    windows = [list(range(s, s + 3)) for s in range(years[0], years[-1] - 1)]
    win_keys = [rq.window_input(w).key for w in windows]
    last_years = [w[-1] for w in windows]
    log(f"windows {win_keys}; can flag: {[window_can_flag(y) for y in last_years]}")

    # ---- held-out flags (pixel method)
    log("Loading held-out arrays (rq1_eval.load_holdout) ...")
    hold = rq.load_holdout(cache, years, a.chunk)
    # coordinates checked against the full cache, then the class drop on both
    coords, class_drop = e4.coords_with_drop(
        a.coords, hold, COMPONENT_SHORT, a.drop_classes, a.chunk
    )
    flag_rows: list[pd.DataFrame] = []
    flags: dict[str, dict[str, bool]] = {wk: {} for wk in win_keys}  # window -> unit -> flag
    counts: dict[str, dict[str, dict]] = {}
    for comp, short in COMPONENT_SHORT.items():
        units = coords[f"{comp}_units"].astype(str)
        if units.size == 0:
            continue
        log(f"Hansen at {len(units):,} pixels of {comp}")
        h = hansen_at_points(coords[f"{comp}_lon"], coords[f"{comp}_lat"], a.workers)
        n_no = int((h["lossyear"] < 0).sum())
        counts.setdefault(short, {})["n_pixels_no_hansen"] = n_no
        for wk, y in zip(win_keys, last_years, strict=True):
            uniq, n, sh = unit_loss_share(units, h["treecover2000"], h["lossyear"], y)
            fl = is_flagged(sh)
            flags[wk].update(dict(zip(uniq.tolist(), fl.tolist(), strict=True)))
            counts[short][wk] = {
                "n_units": int(uniq.size),
                "n_flagged": int(fl.sum()),
                "share_flagged": float(fl.mean()),
            }
            flag_rows.append(
                pd.DataFrame(
                    {
                        "unit_id": uniq,
                        "set": short,
                        "window": wk.removeprefix("window_"),
                        "flag": fl,
                        "loss_share": sh,
                        "n_pixels": n,
                        "method": "pixels",
                    }
                )
            )
            log(f"  {short} {wk}: {fl.sum():,} of {uniq.size:,} units flagged")

    # ---- Ghana farm polygons: training share, held-out cross-check
    log("Training Ghana farm ids from the cache ...")
    with np.load(cache, allow_pickle=True) as z:
        tr_units = z["units"].astype(str)
        tr_src = z["sources"].astype(str)
    train_ids = set(np.unique(tr_units[tr_src == "ghana_farm"]).tolist())
    held_ids = set(np.unique(coords["ghana_cocoa_holdout_units"].astype(str)).tolist())
    if train_ids & held_ids:
        raise SystemExit(f"{len(train_ids & held_ids)} farms both training and held out")
    farms = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="cocoa_farms").to_crs("EPSG:4326")
    farm_ids = farms["OBJECT_ID"].to_numpy() if "OBJECT_ID" in farms.columns else farms.index
    farms["_unit"] = cc.make_unit_ids("ghana_farm", farm_ids)
    sel = farms[farms["_unit"].isin(train_ids | held_ids)].reset_index(drop=True)
    missing = (train_ids | held_ids) - set(sel["_unit"])
    log(
        f"  {len(train_ids):,} training and {len(held_ids):,} held-out farms; "
        f"{len(missing)} ids not in the gpkg"
    )
    n_poly, sh_poly, fb = polygon_loss_shares(list(sel.geometry), last_years)
    is_train = sel["_unit"].isin(train_ids).to_numpy()
    train_share: dict[str, dict] = {}
    agree: dict[str, dict] = {}
    for j, (wk, _y) in enumerate(zip(win_keys, last_years, strict=True)):
        fl = is_flagged(np.nan_to_num(sh_poly[:, j], nan=0.0))
        valid = n_poly > 0
        for mask, name in (
            (is_train, "ghana_farm_train"),
            (~is_train, "ghana_farm_heldout_polygon"),
        ):
            m = mask & valid
            flag_rows.append(
                pd.DataFrame(
                    {
                        "unit_id": sel["_unit"].to_numpy()[m],
                        "set": name,
                        "window": wk.removeprefix("window_"),
                        "flag": fl[m],
                        "loss_share": sh_poly[m, j],
                        "n_pixels": n_poly[m],
                        "method": "polygon",
                    }
                )
            )
        m = is_train & valid
        train_share[wk] = {
            "n_farms": int(m.sum()),
            "n_flagged": int(fl[m].sum()),
            "share_flagged": float(fl[m].mean()),
        }
        hm = ~is_train & valid
        px = np.array([flags[wk].get(u, False) for u in sel["_unit"].to_numpy()[hm]])
        agree[wk] = {
            "n_farms": int(hm.sum()),
            "agree": float((px == fl[hm]).mean()),
            "n_flag_pixels": int(px.sum()),
            "n_flag_polygon": int(fl[hm].sum()),
        }
        log(
            f"  training farms {wk}: {fl[m].sum():,} of {m.sum():,} flagged "
            f"({fl[m].mean():.1%}); held-out polygon vs pixel agreement {agree[wk]['agree']:.3f}"
        )
    poly_info = {
        "n_no_geometry_or_outside_hansen": int((n_poly == 0).sum()),
        "n_all_touched_fallback": int(fb.sum()),
        "ids_not_in_gpkg": len(missing),
    }
    flag_df = pd.concat(flag_rows, ignore_index=True)
    flag_df.to_parquet(a.out / "young_farm_flags.parquet", index=False)
    log(f"Wrote {a.out / 'young_farm_flags.parquet'} ({len(flag_df):,} rows)")

    # ---- evaluation before / after
    sets, _skipped, _ = rq.build_sets(hold, a.bootstrap, a.seed)
    sets = {n: s for n, s in sets.items() if n in EVAL_SETS}
    results: dict[str, dict] = {}
    table: dict[tuple, dict] = {}
    for head in a.heads:
        m = models[head]
        key = m["config_key"]
        pipe = joblib.load(m["path"])
        inputs = [i for i in rq.inputs_for(m, years, None, False) if i.kind == "window"]
        for inp in inputs:
            ref_doc = json.loads((a.results / key / f"{inp.key}.json").read_text())
            thresholds = {k: float(v) for k, v in ref_doc["thresholds"].items()}
            log(f"{key} {inp.key} thresholds {thresholds}")
            probs = {
                k: rq.predict(pipe, hold.X[k], years, inp, a.chunk)
                for k in {k for s in sets.values() for k in s.keys}
            }
            fl_w = flags[inp.key]
            for name, s in sets.items():
                proba = np.concatenate([probs[k] for k in s.keys])
                ev = ce.evaluate(
                    s.es,
                    proba,
                    s.draws,
                    thresholds,
                    mean_primary_sources=rq.MEAN_PRIMARY_SOURCES,
                    wilson=s.small_set,
                )
                before = trim(ev.summary)
                assert_reproduces(before, ref_doc["sets"][name], f"{key}/{inp.key}/{name}")
                uflag = np.array([fl_w.get(u, False) for u in s.es.unit_id.tolist()])
                keep = ~uflag[s.es.pixel_unit]
                n_rm = {
                    "units": int(uflag.sum()),
                    "cocoa_units": int((uflag & (s.es.unit_y == 1)).sum()),
                    "background_units": int((uflag & (s.es.unit_y == 0)).sum()),
                    "pixels": int((~keep).sum()),
                }
                if uflag.any():
                    es_f = subset_eval_set(s.es, keep, ce)
                    draws_f = ce.make_draws(es_f.cells, a.bootstrap, a.seed)
                    ev_f = ce.evaluate(
                        es_f,
                        proba[keep],
                        draws_f,
                        thresholds,
                        mean_primary_sources=rq.MEAN_PRIMARY_SOURCES,
                        wilson=int(es_f.cells.size) < rq.SMALL_SET_CELLS,
                    )
                    after = trim(ev_f.summary)
                    note = None
                else:
                    after = before
                    note = (
                        "no unit flagged"
                        + (
                            f" (Hansen v1.12 ends {HANSEN_LAST_YEAR}: no loss year after "
                            f"{window_last_year(inp.key)})"
                            if not window_can_flag(window_last_year(inp.key))
                            else ""
                        )
                        + "; after = before"
                    )
                results.setdefault(key, {}).setdefault(inp.key, {})[name] = {
                    "before": before,
                    "after": after,
                    "removed": n_rm,
                    "note": note,
                    "thresholds": thresholds,
                }
                table[(head, inp.key, name)] = {
                    "before": row_numbers(before),
                    "after": row_numbers(after),
                    "removed": n_rm,
                }
                log(
                    f"  {name:<10} removed {n_rm['units']} units; AUROC "
                    f"{f3(table[(head, inp.key, name)]['before']['auroc'])} -> "
                    f"{f3(table[(head, inp.key, name)]['after']['auroc'])}"
                )
            del probs

    # ---- write
    payload = {
        "experiment": ["T3"],
        "rule": {
            "flag": f"loss share >= {SHARE_MIN} of the unit's area (pixel count) in Hansen "
            f"loss after the window's last year, treecover2000 >= {TC_MIN}",
            "after_the_window": "loss year > last window year",
            "hansen": f"GFC-2024-v1.12, loss years 2001-{HANSEN_LAST_YEAR}",
            "windows_that_cannot_flag": [
                wk for wk, y in zip(win_keys, last_years, strict=True) if not window_can_flag(y)
            ],
            "removal": "flagged units of both classes removed; fresh bootstrap draws "
            "(seed, n) on the remaining cells; before and after are not paired",
            "spec": spec["protocol"]["young_farm_filter"],
        },
        "flagged_counts": counts,
        "training_ghana_farms_flagged": train_share,
        "training_flag_share_after_2021": train_share["window_2019-2021"],
        "heldout_farm_polygon_vs_pixel": agree,
        "polygon_method": poly_info,
        "class_drop": class_drop,
        "results": results,
    }
    data_paths = {
        "run": str(a.run),
        "cache": str(cache),
        "coords": str(a.coords),
        "hansen_dir": str(HDIR),
        "ghana_gpkg": str(cc.GHANA_COCOA_GPKG),
        "b1_results": str(a.results),
        "drop_classes": a.drop_classes or None,
    }
    seeds = {"bootstrap": a.seed, "n_draws": a.bootstrap, "training": run_cfg.get("seed")}
    ce.write_result(
        a.out / "t3_result.json", payload, spec["version"], data_paths, seeds, started=t0
    )

    lines = [
        "T3: RQ1 rows with young-farm-flagged units removed (flag: >= 10% of unit pixels in",
        "Hansen loss after the window's last year, treecover2000 >= 30). Hansen v1.12 ends 2024,",
        "so windows 2022-2024 and 2023-2025 flag nothing (after = before).",
        "before = the --results rq1_eval numbers (asserted identical); after = flagged units removed,",
        "fresh 2000-draw seed-0 cell bootstrap. det/com = primary unit detection (recall) and",
        "commission (FPR); t* = own t*, ma = matched area.",
        "",
        "flagged held-out units per component and window:",
    ]
    for short, c in counts.items():
        lines.append(
            f"  {short:<13}"
            + "".join(
                f" {wk.removeprefix('window_')}: {c[wk]['n_flagged']}/{c[wk]['n_units']}"
                for wk in win_keys
            )
            + f"  (pixels without Hansen: {c['n_pixels_no_hansen']})"
        )
    lines.append("training Ghana farms flagged (polygon method):")
    for wk, v in train_share.items():
        lines.append(
            f"  {wk.removeprefix('window_')}: {v['n_flagged']}/{v['n_farms']} ({v['share_flagged']:.1%})"
        )
    lines.append("held-out farms, polygon vs pixel flag agreement:")
    for wk, v in agree.items():
        lines.append(
            f"  {wk.removeprefix('window_')}: {v['agree']:.3f} (pixel {v['n_flag_pixels']}, polygon {v['n_flag_polygon']})"
        )
    lines.append("")
    hdr = (
        f"{'head':<4} {'input':<17} {'set':<10} {'':<6} {'units':>6} {'AUROC':>6} {'CI':>11} "
        f"{'det t*':>7} {'com t*':>7} {'det ma':>7} {'com ma':>7}  removed (cocoa/bg)"
    )
    lines.append(hdr)
    for (head, ik, name), r in table.items():
        for tag in ("before", "after"):
            n = r[tag]
            rm = r["removed"]
            lines.append(
                f"{head:<4} {ik:<17} {name:<10} {tag:<6} {n['n_units']:>6} {f3(n['auroc']):>6} "
                f"{ci(n['auroc_ci']):>11} {f3(n['det_own_t_star']):>7} {f3(n['com_own_t_star']):>7} "
                f"{f3(n.get('det_matched_area')):>7} {f3(n.get('com_matched_area')):>7}"
                + (
                    f"  {rm['units']} ({rm['cocoa_units']}/{rm['background_units']})"
                    if tag == "after"
                    else ""
                )
            )
    (a.out / "t3_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
