"""E4m: a released embedding map (OlmoEarth by default) against the Kalischek 2023 cocoa map
on the held-out pixels of E4, plus the young-farm filter for that map (revision
Q10 and Q14 iii, 2026-11-24).

Why maps: E4 re-extracts the held-out pixel coordinates with the AEF reader and supports
AEF runs only. Our OlmoEarth (and TESSERA) maps are written on the AEF tile grids (c2_maps:
a pixel centre takes the product pixel that contains it), and so are the Kalischek tiles.
So the released probability map prob_<tile>.tif, read at E4's held-out pixel coordinates
(heldout_pixel_coords.npz: grid tile, row, col in cache row order), gives that product's
probability on exactly the pixels where E4 read Kalischek. The map model is the product's
G-run model (trained without the held-out blocks; checked against --expect-model if given).
Map values are floor(100 p) (255 nodata), so p >= t is exact for t on the 0.01 grid.

Held-out units, sets and draws are E4's: the AEF cache's held-out arrays (AEF's own test
sites, the units of the E4 comparison of AEF with Kalischek), the class drop of E4
(galamsey), rq1_eval.SETS restricted to E4's components, compass_eval.make_draws on the cells
of the full set with --bootstrap and --seed (so the draws equal E4's). Pixels where the
Kalischek map or either window of our map is nodata are dropped from every row (one matched
pixel set for all comparisons); units left without a pixel are dropped.

Operating points (shares on the AOI sample pixels valid in Kalischek and in our 2019-2021
map; for 2023-2025 in Kalischek and our 2023-2025 map):
    own_share       ours: the map's binary threshold of --t-own (2019-2021: its own t* on the
                    map grid; 2023-2025: its area-matched threshold); Kalischek: the 0.01-grid
                    threshold whose share is closest to ours at own_share in 2019-2021
    kal065_share    Kalischek: the published 0.65; ours: the threshold whose share is closest
                    to Kalischek's share at 0.65 (about 23%)
Comparisons (paired, same draws; ours minus Kalischek): per window, own_share vs own_share
(headline, the E4 wording rule) and kal065_share vs kalischek_065. Verdict as E4:
comparable / higher / lower on these units from the detection interval (field-set cocoa
units) and the commission interval (Ghana other-land-use units).

Young-farm filter (--young-farm-flags, T3's young_farm_flags.parquet): for our 2019-2021 map
on field_sets and ghana, the evaluation before and after removing the units flagged for
2019-2021 (both classes), the after-set with fresh draws on its cells (as T3; not paired).
Reported: flagged units, pixel AUROC and site AUROC (unit mean) before and after.

    uv run python scripts/e4m_kalischek_maps.py \\
        --e4 data/results/E4_G \\
        --map 2019-2021=data/maps/olmo_gh/window_2019-2021 \\
        --map 2023-2025=data/maps/olmo_gh_o4/window_2023-2025 \\
        --young-farm-flags data/results/T3_G/young_farm_flags.parquet \\
        --out data/results/E4M_olmo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402
import e4_kalischek_units as e4  # noqa: E402
import rq1_eval  # noqa: E402

WINDOWS = e4.WINDOWS
MAP_NODATA = 255
COMPARISONS = (
    ("w2019-2021_own_vs_kal_own", "2019-2021", "own_share", "own_share"),
    ("w2019-2021_kal065share_vs_kal_065", "2019-2021", "kal065_share", "kalischek_065"),
    ("w2023-2025_own_vs_kal_own", "2023-2025", "own_share", "own_share"),
    ("w2023-2025_kal065share_vs_kal_065", "2023-2025", "kal065_share", "kalischek_065"),
)
HEADLINE = "w2019-2021_own_vs_kal_own"
T0 = time.time()


def _log(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def parse_map_args(items: list[str]) -> dict[str, Path]:
    out = {}
    for it in items:
        w, _, d = it.partition("=")
        if w not in WINDOWS or not d:
            raise SystemExit(f"--map {it!r}: give <window>=<dir> with window in {WINDOWS}")
        out[w] = Path(d)
    if set(out) != set(WINDOWS):
        raise SystemExit(f"--map: give both windows {WINDOWS}")
    return out


def sample_map(
    map_dir: Path,
    tiles: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    kal_dir: Path | None = None,
) -> np.ndarray:
    """uint8 map values (floor(100 p), 255 nodata) at (tile, row, col); a tile without a
    prob_<tile>.tif gives nodata for its pixels."""
    import rasterio

    out = np.full(len(tiles), MAP_NODATA, np.uint8)
    tiles = np.asarray(tiles).astype(str)
    for t in np.unique(tiles):
        sel = np.flatnonzero(tiles == t)
        path = map_dir / f"prob_{t}.tif"
        if not path.is_file():
            _log(f"  {map_dir.name}: no {path.name} ({sel.size:,} pixels nodata)")
            continue
        with rasterio.open(path) as src:
            band = src.read(1)
            if kal_dir is not None:
                kp = e4.kalischek_tile_path(kal_dir, t)
                with rasterio.open(kp) as ks:
                    if ks.transform != src.transform or ks.shape != src.shape:
                        raise SystemExit(f"{path}: grid differs from the Kalischek tile {kp}")
        r, c = rows[sel].astype(np.int64), cols[sel].astype(np.int64)
        inside = (r >= 0) & (r < band.shape[0]) & (c >= 0) & (c < band.shape[1])
        out[sel[inside]] = band[r[inside], c[inside]]
    return out


def to_prob(v: np.ndarray) -> np.ndarray:
    return v.astype(np.float64) / 100.0


def share_threshold(sample: np.ndarray, share: float) -> tuple[float, float]:
    t, got = ce.threshold_for_share(sample, share, step=e4.MAP_GRID)
    return float(t), float(got)


def build_sets(hold: Any, coords: dict, ours: dict[str, dict[str, np.ndarray]]) -> dict:
    """Per set: labels, unit arrays, Kalischek and our probabilities on the full held-out
    pixels, and the matched mask (Kalischek and both windows of our map valid)."""
    out = {}
    for name in e4.SET_NAMES:
        _, keys = rq1_eval.SETS[name]
        keys = tuple(k for k in keys if k in hold.X)

        def cat(f: Any, keys: tuple = keys) -> np.ndarray:
            return np.concatenate([f(k) for k in keys])

        kal = cat(lambda k: coords[f"{k}_kalischek_p100"])
        o = {w: cat(lambda k, w=w: ours[w][k]) for w in WINDOWS}
        valid = (kal != e4.KALISCHEK_NODATA) & np.logical_and.reduce(
            [o[w] != MAP_NODATA for w in WINDOWS]
        )
        out[name] = {
            "keys": keys,
            "y": cat(lambda k: np.full(len(hold.X[k]), e4.COMPONENTS[k], np.int8)),
            "units": cat(lambda k: hold.meta[k]["units"]),
            "sources": cat(lambda k: hold.meta[k]["sources"]),
            "cells": cat(lambda k: hold.meta[k]["cells"]),
            "cls": cat(lambda k: hold.meta[k]["cls"]),
            "kal": kal,
            "ours": o,
            "valid": valid,
        }
    return out


def auc_text(blk: dict | None) -> str:
    if not blk or not blk.get("point"):
        return "n/a"
    return e4.fmt_ci(
        {"point": blk["point"].get("auroc"), "ci95": (blk.get("ci95") or {}).get("auroc")}
    )


def eval_kw(es: Any) -> dict:
    small = int(es.cells.size) < rq1_eval.SMALL_SET_CELLS
    return {"mean_primary_sources": rq1_eval.MEAN_PRIMARY_SOURCES, "wilson": small}


def young_farm(sets: dict, flags_path: Path, t_own: float, n_draws: int, seed: int) -> dict:
    """Our 2019-2021 map before and after removing the units flagged for 2019-2021."""
    import pandas as pd

    fl = pd.read_parquet(flags_path)
    # T3's after-set uses the pixel-method flags only (the polygon flags are a cross-check)
    fl = fl[(fl["window"] == "2019-2021") & (fl["method"] == "pixels") & fl["flag"].astype(bool)]
    flagged = set(fl["unit_id"].astype(str))
    out = {"flags": str(flags_path), "n_flagged_units_in_file": len(flagged), "sets": {}}
    for name in ("field_sets", "ghana"):
        s = sets[name]
        v = s["valid"]
        units = s["units"][v].astype(str)
        p = to_prob(s["ours"]["2019-2021"][v])
        res = {}
        for tag, keep in (
            ("before", np.ones(v.sum(), bool)),
            ("after", ~np.isin(units, list(flagged))),
        ):
            es = ce.make_eval_set(
                s["y"][v][keep], units[keep], s["sources"][v][keep], s["cells"][v][keep],
                s["cls"][v][keep],
            )  # fmt: skip
            draws = ce.make_draws(es.cells, n_draws, seed)
            ev = ce.evaluate(es, p[keep], draws, {"own_share": t_own}, **eval_kw(es))
            tf = ev.summary["threshold_free"]
            res[tag] = {
                "composition": ce.composition(es),
                "n_units": int(es.n_units),
                "n_cells": int(es.cells.size),
                "pixel_auroc": tf["pixel"],
                "site_auroc": tf.get("unit_mean"),
            }
        res["n_units_removed"] = res["before"]["n_units"] - res["after"]["n_units"]
        out["sets"][name] = res
        _log(
            f"young farm {name}: removed {res['n_units_removed']} units; site AUROC "
            f"{auc_text(res['before']['site_auroc'])} -> {auc_text(res['after']['site_auroc'])}"
        )
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--e4", type=Path, required=True, help="E4 output of the AEF G run")
    p.add_argument("--map", action="append", required=True, help="<window>=<map dir>, both windows")
    p.add_argument("--aoi-sample", type=Path, default=None, help="default: E4's AEF AOI sample")
    p.add_argument("--aux-pixels", type=Path, default=None, help="default: E4's aux_pixels.npz")
    p.add_argument("--cache", type=Path, default=None, help="default: E4's cache")
    p.add_argument("--years", default="2019,2020,2021,2022,2023,2024,2025")
    p.add_argument("--expect-model", default=None, help="substring the maps' model_path must hold")
    p.add_argument("--young-farm-flags", type=Path, default=None)
    p.add_argument("--product", default="olmo")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=200_000)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    maps = parse_map_args(args.map)
    e4res = json.loads((args.e4 / "e4_result.json").read_text())
    dp = e4res["data_paths"]
    root = args.e4.resolve().parents[2]  # .../<repo>/data/results/E4_x -> <repo>
    rel = lambda s: Path(s) if Path(s).is_absolute() else root / s  # noqa: E731
    cache = args.cache or cc.remap_path(Path(dp["cache"]))
    aux_path = args.aux_pixels or rel(dp["aux_pixels"])
    aoi_path = args.aoi_sample or (REPO / "data/results/aoi_sample_aef_2019-2025.npz")
    dropped = list(dp.get("drop_classes") or [])
    kal_dir = cc.remap_path(Path(dp["kalischek_tiles"]))
    years = [int(y) for y in args.years.split(",")]
    manifests = {w: json.loads((maps[w] / "manifest.json").read_text()) for w in WINDOWS}
    for w, m in manifests.items():
        if args.expect_model and args.expect_model not in str(m.get("model_path")):
            raise SystemExit(f"{maps[w]}: model {m.get('model_path')} lacks {args.expect_model!r}")
        if m.get("nodata") != MAP_NODATA:
            raise SystemExit(f"{maps[w]}: nodata {m.get('nodata')} is not {MAP_NODATA}")
    t_own = {"2019-2021": float(manifests["2019-2021"]["t_star_on_map_grid"]),
             "2023-2025": float(manifests["2023-2025"]["t_matched"])}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)

    _log(f"Loading the held-out arrays of {cache} ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    with np.load(args.e4 / "heldout_pixel_coords.npz", allow_pickle=False) as z:
        coords = {k: z[k] for k in z.files if k != "meta_json"}
    with np.load(args.e4 / "kalischek_pixels.npz", allow_pickle=False) as z:
        coords.update({k: z[k] for k in z.files if k != "meta_json"})
    for k in e4.COMPONENTS:
        if not np.array_equal(
            coords[f"{k}_units"].astype(str), np.asarray(hold.meta[k]["units"]).astype(str)
        ):
            raise SystemExit(f"{k}: E4 coordinates are out of step with the cache rows")
    class_drop = None
    if dropped:
        masks = rq1_eval.class_drop_masks(hold, dropped)
        coords = e4.drop_coords(coords, masks, e4.COMPONENTS)
        class_drop = rq1_eval.drop_classes(hold, dropped, args.chunk)

    _log("Reading our maps at the held-out pixels ...")
    ours = {
        w: {
            k: sample_map(
                maps[w], coords[f"{k}_tile"], coords[f"{k}_row"], coords[f"{k}_col"], kal_dir
            )
            for k in e4.COMPONENTS
            if k in hold.X
        }
        for w in WINDOWS
    }

    _log("Shares on the AOI sample ...")
    with np.load(aoi_path, allow_pickle=False) as z:
        a_tile, a_row, a_col = z["tile"], z["row"], z["col"]
    with np.load(aux_path, allow_pickle=False) as z:
        kal_aoi = z["kalischek_p100"]
        for key, ref in (("tile", a_tile), ("row", a_row), ("col", a_col)):
            if key in z.files and not np.array_equal(z[key].astype(str), ref.astype(str)):
                raise SystemExit(f"{aux_path} {key} differs from the AOI sample {aoi_path}")
    aoi = {w: sample_map(maps[w], a_tile, a_row, a_col) for w in WINDOWS}
    kal_ok = kal_aoi != e4.KALISCHEK_NODATA
    shares: dict[str, Any] = {"n_sample": len(kal_aoi), "grid": e4.MAP_GRID}
    ops: dict[str, dict[str, float]] = {}
    v19 = kal_ok & (aoi["2019-2021"] != MAP_NODATA)
    s_own = float((to_prob(aoi["2019-2021"][v19]) >= t_own["2019-2021"]).mean())
    t_kal_own, s_kal_own = share_threshold(to_prob(kal_aoi[v19]), s_own)
    s_kal065 = float((to_prob(kal_aoi[v19]) >= e4.PUBLISHED_THRESHOLD).mean())
    ops["kalischek"] = {"own_share": t_kal_own, "kalischek_065": e4.PUBLISHED_THRESHOLD}
    shares["kalischek"] = {"own_share": s_kal_own, "kalischek_065": s_kal065}
    for w in WINDOWS:
        vw = kal_ok & (aoi[w] != MAP_NODATA)
        pw = to_prob(aoi[w][vw])
        # Kalischek's share at 0.65 on the pixels valid in this window's map
        s_kal065_w = float((to_prob(kal_aoi[vw]) >= e4.PUBLISHED_THRESHOLD).mean())
        t_k, s_k = share_threshold(pw, s_kal065_w)
        ops[f"ours_{w}"] = {"own_share": t_own[w], "kal065_share": t_k}
        shares[f"ours_{w}"] = {
            "n_valid": int(vw.sum()),
            "own_share": float((pw >= t_own[w]).mean()),
            "kal065_share": s_k,
            "kalischek_share_065_on_these_pixels": s_kal065_w,
        }
    _log(f"operating points {ops}; shares {shares}")

    sets = build_sets(hold, coords, ours)
    sets_out: dict[str, Any] = {}
    evs: dict[str, dict[str, Any]] = {}
    for name, s in sets.items():
        es_full = ce.make_eval_set(s["y"], s["units"], s["sources"], s["cells"], s["cls"])
        draws = ce.make_draws(es_full.cells, args.bootstrap, args.seed)
        v = s["valid"]
        es = ce.make_eval_set(s["y"][v], s["units"][v], s["sources"][v], s["cells"][v], s["cls"][v])
        kw = eval_kw(es)
        evs[name] = {
            "kalischek": ce.evaluate(es, to_prob(s["kal"][v]), draws, ops["kalischek"], **kw)
        }
        for w in WINDOWS:
            evs[name][w] = ce.evaluate(es, to_prob(s["ours"][w][v]), draws, ops[f"ours_{w}"], **kw)
        e4_fp = e4res["sets"][name]["bootstrap"]["fingerprint"]
        if draws.fingerprint != e4_fp:
            raise SystemExit(f"{name}: draws differ from E4's (fingerprint), units out of step")
        sets_out[name] = {
            "components": list(s["keys"]),
            "circular": name in e4.CIRCULAR_SETS,
            "composition": ce.composition(es),
            "composition_full": ce.composition(es_full),
            "matched_units": e4.matched_counts(s["units"], v),
            "n_pixels_dropped_nodata": int((~v).sum()),
            "draws_fingerprint_equals_E4": draws.fingerprint == e4_fp,
            "products": {
                "kalischek": evs[name]["kalischek"].summary,
                **{f"ours_{w}": evs[name][w].summary for w in WINDOWS},
            },
        }
        _log(f"set {name}: {es.n_units:,}/{es_full.n_units:,} units; draws equal E4: "
             f"{sets_out[name]['draws_fingerprint_equals_E4']}")  # fmt: skip

    comparisons: dict[str, Any] = {}
    for cid, w, our_op, kal_op in COMPARISONS:
        per_set = {}
        for name in e4.SET_NAMES:
            a = e4.rename_ops(evs[name][w], {our_op: "cmp"})
            b = e4.rename_ops(evs[name]["kalischek"], {kal_op: "cmp"})
            d = ce.paired_delta(a, b)
            lvl = evs[name][w].summary["primary_level"]
            per_set[name] = {
                "composition": evs[name][w].summary["composition"],
                "same_composition": d["same_composition"],
                "level": lvl,
                **e4.delta_metrics(d, lvl),
            }
        det = per_set["field_sets"]["detection"]
        com = per_set["ghana"]["commission"]
        verdict = e4.verdict(det["ci95"] if det else None, com["ci95"] if com else None)
        comparisons[cid] = {
            "composition": {
                "field_sets": per_set["field_sets"]["composition"],
                "ghana": per_set["ghana"]["composition"],
            },
            "ours": {"window": w, "operating_point": our_op, "threshold": ops[f"ours_{w}"][our_op]},
            "kalischek": {"operating_point": kal_op, "threshold": ops["kalischek"][kal_op]},
            "detection_field_set_cocoa_units": det,
            "commission_ghana_other_land_use_units": com,
            **verdict,
            "headline": cid == HEADLINE,
            "by_set": per_set,
        }
        _log(
            f"{cid}: detection {e4.fmt_ci(det)}, commission {e4.fmt_ci(com)} -> {verdict['verdict']}"
        )

    yf = None
    if args.young_farm_flags is not None:
        yf = young_farm(sets, args.young_farm_flags, t_own["2019-2021"], args.bootstrap, args.seed)

    payload = {
        "experiment": "E4m",
        "product": args.product,
        "maps": {w: str(maps[w]) for w in WINDOWS},
        "map_models": {w: manifests[w].get("model_path") for w in WINDOWS},
        "map_git": {w: manifests[w].get("git_hash") for w in WINDOWS},
        "operating_points": ops,
        "aoi_shares": shares,
        "offset_note": e4.OFFSET_NOTE,
        "units_note": "AEF's own held-out units and pixels (E4); our map read at those pixels",
        "sets": sets_out,
        "comparisons": comparisons,
        "young_farm": yf,
        "class_drop": class_drop,
    }
    data_paths = {"e4": str(args.e4), "cache": str(cache), "aux_pixels": str(aux_path),
                  "aoi_sample": str(aoi_path), "drop_classes": dropped or None}  # fmt: skip
    seeds = {"bootstrap": args.seed, "n_draws": args.bootstrap}
    bad = ce._uncomposed_points(payload)
    if bad:  # keep the numbers, then fail loudly
        (args.out / "e4m_payload_unvalidated.json").write_text(
            json.dumps(ce._jsonable(payload), indent=1)
        )
        raise SystemExit(f"metric blocks without composition: {bad[:5]}")
    ce.write_result(args.out / "e4m_result.json", payload, e4res.get("spec_version"), data_paths,
                    seeds, started=T0)  # fmt: skip
    _log(f"wrote {args.out / 'e4m_result.json'}")


if __name__ == "__main__":
    main()
