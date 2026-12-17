"""O2: the operating threshold t_op per product (plan 4f item 4), its held-out scores and maps.

The rule, fixed in writing on 2026-11-05 before further test reads (plan 4f item 4):
per product, on the pixel OOF probabilities of the 2019-2021 window XGB (oof_rerun.py:
the same grouped H3 folds, weights and fits as the G run), with the b1-shares row weights
normalised within each class,

    t_op = argmin_t [ (1 - pi) FPR_w(t) + pi FNR_w(t) ],  t on the 0.01 map grid,

ties to the higher t, where FPR_w(t) = sum_{y=0, p>=t} w / sum_{y=0} w and FNR_w(t) =
sum_{y=1, p<t} w / sum_{y=1} w, and pi = the Kalischek P >= 0.65 cocoa share on the
604,095-pixel AOI sample (fixed before the run, the same for all products). The Kalischek
tiles store rint(100 P), so the test k >= 65 means P >= 0.645, as in kalischek_share_check
and the paper's other uses of 0.65. On the grid a
uint8 P x 100 map (floor(100 p)) calls a pixel cocoa at t = k/100 exactly when p >= k/100
(compass_eval.quantise_threshold), so t_op applies to the maps unchanged.
Sensitivity rows (descriptive; the held-out sets were already read for O1): Youden J (the
same rule with pi = 0.5) and the oracle thresholds, the highest grid t whose weighted OOF
recall reaches 90 % and 95 %. The run's own t* (weighted OOF F1-max) is reported next to
them.

Subcommands
    pi      (a) pi from the Kalischek 2023 map (kalischek_prob_<tile>_uint8.tif, P x 100,
            255 nodata, on the AEF tile grids) read at the (tile, row, col) of the AEF AOI
            sample, as kalischek_band_check.read_kalischek / kalischek_share_check do:
            pi = share of P >= 0.65 among the pixels with a Kalischek value. Computed once:
            refuses to overwrite --out. Writes pi.json (value, counts, source paths, sample
            sha256, Kalischek tile files with size and mtime).
    t-op    (b) per product, from <oof npz> and pi.json: t_op, the sensitivity rows, the
            weighted OOF recall/FPR/loss on the grid. Refuses an OOF file whose t* check did
            not pass (a --max-rows smoke file needs --allow-unchecked). Writes one JSON.
    eval    (c) t_op on the held-out sets via the rq1_eval path: the run's window model on
            the cache's held-out arrays (rq1_eval.load_holdout, drop_classes, --units-from
            restriction, build_sets with --bootstrap/--seed, predict), compass_eval.evaluate
            at own_t_star and matched_area (read from the --results output, so the rows
            line up with GH/GS) plus t_op and the sensitivity thresholds; site (unit) and
            pixel recall, FPR, the called-cocoa rate per background class, and the pixel FPR
            per ForTy class on the forest block. Each set's bootstrap fingerprint and its
            own-t* point must equal the --results file (else it refuses), so the intervals
            pair with GH (own units) or GS (--units-from, common units). --save-pixels
            writes pixels_<config>_<window>.npz per window for o1_curves.py --pixels.
    maps    (d) t_op on the C2 map rasters prob_<tile>.tif (uint8 P x 100, nodata 255):
            bin_op_<tile>.tif (0/1, 255 nodata, the prob raster's profile) under
            --maps-out/<label>/<window>/, and the mapped share inside the study area with
            map_aoi_shares' mask (CIV + Ghana land, first-match tile partition, 43 distinct
            tiles). Per tile the bin_tstar count is recomputed from prob at the manifest's
            t* on the map grid and must equal bin_tstar_<tile>.tif (convention check). The
            2023-2025 maps of the G model take the G t_op (the U1 maps will take the U1
            model's own t_op, plan 4f item 4).

    uv run python scripts/operating_threshold.py pi --out data/results/O2/pi.json
    uv run python scripts/operating_threshold.py t-op --oof data/results/OOF_olmo/oof_window_2019-2021_xgb.npz \\
        --pi data/results/O2/pi.json --product olmo --out data/results/O2/t_op_olmo.json
    uv run python scripts/operating_threshold.py eval --run RUN --cache CACHE \\
        --results data/results/h200_g/GS_olmo --units-from G_aef G_tessera G_olmo G_olmo64 \\
        --t-op data/results/O2/t_op_olmo.json --drop-classes galamsey --out data/results/O2/eval_GS_olmo
    uv run python scripts/operating_threshold.py maps --job olmo=data/maps/olmo_gh:data/results/O2/t_op_olmo.json \\
        --maps-out data/maps/o2 --out data/results/O2/map_op_shares.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

T0 = time.time()
GRID_STEP = 0.01
GRID = np.round(np.arange(round(1 / GRID_STEP) + 1) * GRID_STEP, 10)
K_T = 0.65  # Kalischek cocoa: P >= 0.65 (their F1-optimal threshold)
N_AOI = 604_095
AOI_SAMPLE = REPO / "data/results/aoi_sample_aef_2019-2025.npz"  # aoi_sample.py
RECALL_TARGETS = (0.90, 0.95)
TIE_TOL = 1e-12
NODATA = 255
WINDOWS = ("2019-2021", "2023-2025")
DEFAULT_OOF_NAME = "oof_window_2019-2021_xgb.npz"
CONFIG_KEY = "2019-2021_xgb"  # the window XGB the rule is fixed for


def check_config_key(key: str | None, where: str) -> None:
    if key != CONFIG_KEY:
        raise SystemExit(f"{where}: config_key {key!r}, the O2 rule is for {CONFIG_KEY}")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, cwd=REPO
        ).strip()
    except Exception:
        return "unknown"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# (a) pi
# --------------------------------------------------------------------------------------
def kalischek_share(k: np.ndarray, t: float = K_T) -> dict[str, Any]:
    """Share of P >= t among the pixels with a Kalischek value (uint8 P x 100, 255
    nodata), as kalischek_share_check's kalischek_share['0.65']."""
    k = np.asarray(k)
    if k.dtype != np.uint8:
        raise ValueError("Kalischek values must be uint8 P x 100")
    valid = k != NODATA
    if not valid.any():
        raise ValueError("no Kalischek value at any sample pixel")
    cocoa = k[valid] >= round(t * 100)
    return {
        "pi": float(cocoa.mean()),
        "threshold": t,
        "n_sample": int(k.size),
        "n_valid": int(valid.sum()),
        "n_nodata": int((~valid).sum()),
        "n_cocoa": int(cocoa.sum()),
        "pi_over_all_sample_pixels": float(cocoa.sum() / k.size),
    }


def pi_main(args: argparse.Namespace) -> None:
    import kalischek_band_check as kb

    if args.out.exists():
        raise SystemExit(f"{args.out} exists: pi is computed once (delete it by hand to redo)")
    z = np.load(args.aoi_sample, allow_pickle=False)
    tile, row, col = z["tile"].astype(str), z["row"], z["col"]
    if args.expect_n and len(tile) != args.expect_n:
        raise SystemExit(f"AOI sample has {len(tile):,} pixels, expected {args.expect_n:,}")
    _log(f"AOI sample {len(tile):,} pixels, {len(np.unique(tile))} tiles; reading Kalischek")
    if args.kalischek_dir is not None:
        kb.KDIR = args.kalischek_dir
    k = kb.read_kalischek(tile, row, col)
    res = kalischek_share(k)
    files = {}
    for t in sorted(np.unique(tile).tolist()):
        p = Path(kb.KDIR) / f"kalischek_prob_{t}_uint8.tif"
        files[t] = (
            {"name": p.name, "size": p.stat().st_size, "mtime": p.stat().st_mtime}
            if p.exists()
            else None
        )
    doc = {
        **res,
        "rule": "pi = share of Kalischek 2023 P >= 0.65 among the AOI sample pixels with a "
        "Kalischek value (plan 4f item 4); fixed before the t_op runs, same for all products",
        "rounding_note": "the Kalischek tiles store rint(100 P): k >= 65 means P >= 0.645, "
        "consistent with kalischek_share_check and the paper's other uses of 0.65",
        "aoi_sample": str(args.aoi_sample),
        "aoi_sample_sha256": file_sha256(args.aoi_sample),
        "kalischek_dir": str(kb.KDIR),
        "kalischek_tiles": files,
        "read_by": "kalischek_band_check.read_kalischek at the sample's (tile, row, col)",
        "git_hash": _git_hash(),
        "host": platform.node(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.check_against is not None:
        ref = json.loads(args.check_against.read_text())
        want = ref.get("kalischek_share_065", (ref.get("kalischek_share") or {}).get("0.65"))
        doc["check_against"] = {"path": str(args.check_against), "value": want}
        if want is not None and abs(float(want) - res["pi"]) > 1e-12:
            raise SystemExit(f"pi {res['pi']!r} differs from {args.check_against}: {want!r}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    _log(f"pi = {res['pi']:.6f} ({res['n_cocoa']:,} of {res['n_valid']:,}); wrote {args.out}")


# --------------------------------------------------------------------------------------
# (b) t_op
# --------------------------------------------------------------------------------------
def weighted_rates(
    p: np.ndarray, y: np.ndarray, w: np.ndarray | None, thresholds: np.ndarray = GRID
) -> dict[str, np.ndarray]:
    """Weighted recall and FPR (calls p >= t) at each threshold; the weights are
    normalised within each class (each rate divides by its class total)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(bool)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=np.float64)
    if not (len(p) == len(y) == len(w)):
        raise ValueError("p, y and w differ in length")
    if np.isnan(p).any():
        raise ValueError("NaN probabilities")
    t = np.asarray(thresholds, dtype=np.float64)
    out = {}
    for name, m in (("recall", y), ("fpr", ~y)):
        if not m.any():
            raise ValueError(f"no {'positive' if name == 'recall' else 'negative'} rows")
        order = np.argsort(p[m], kind="stable")
        ps, cw = p[m][order], np.cumsum(w[m][order])
        tot = cw[-1]
        if tot <= 0:
            raise ValueError("class weights sum to zero")
        below = np.searchsorted(ps, t, side="left")  # rows with p < t
        w_below = np.where(below > 0, cw[np.maximum(below - 1, 0)], 0.0)
        out[name] = (tot - w_below) / tot
    return out


def cost_threshold(
    recall: np.ndarray, fpr: np.ndarray, pi: float, thresholds: np.ndarray = GRID
) -> tuple[int, np.ndarray]:
    """Index of argmin_t (1 - pi) FPR(t) + pi FNR(t), ties (within TIE_TOL) to the
    highest t, and the loss per threshold."""
    if not 0.0 < pi < 1.0:
        raise ValueError("pi must lie in (0, 1)")
    loss = (1.0 - pi) * np.asarray(fpr) + pi * (1.0 - np.asarray(recall))
    best = int(np.flatnonzero(loss <= loss.min() + TIE_TOL)[-1])
    return best, loss


def recall_threshold(recall: np.ndarray, target: float) -> int | None:
    """Index of the highest threshold whose recall reaches `target` (None if none)."""
    ok = np.flatnonzero(np.asarray(recall) >= target - TIE_TOL)
    return int(ok[-1]) if ok.size else None


def operating_points(
    p: np.ndarray, y: np.ndarray, w: np.ndarray | None, pi: float, t_star: float | None = None
) -> dict[str, Any]:
    """t_op and the sensitivity rows on the grid, plus the curves."""
    r = weighted_rates(p, y, w, GRID)
    i_op, loss = cost_threshold(r["recall"], r["fpr"], pi)
    i_j, loss_j = cost_threshold(r["recall"], r["fpr"], 0.5)

    def row(i: int | None, rule: str, lss: np.ndarray | None = None) -> dict[str, Any]:
        if i is None:
            return {"rule": rule, "threshold": None}
        return {
            "rule": rule,
            "threshold": float(GRID[i]),
            "recall_w": float(r["recall"][i]),
            "fpr_w": float(r["fpr"][i]),
            "fnr_w": float(1 - r["recall"][i]),
            **({"loss": float(lss[i])} if lss is not None else {}),
        }

    out: dict[str, Any] = {
        "t_op": row(i_op, f"argmin (1-pi) FPR_w + pi FNR_w, pi={pi:.6f}, ties to higher t", loss),
        "sensitivity": {
            "youden_j": row(
                i_j, "argmin 0.5 FPR_w + 0.5 FNR_w (max Youden J), ties to higher t", loss_j
            ),
            **{
                f"oof_recall_{round(100 * tg)}": row(
                    recall_threshold(r["recall"], tg),
                    f"highest grid t with weighted OOF recall >= {tg:.2f} (oracle, descriptive)",
                )
                for tg in RECALL_TARGETS
            },
        },
        "curve": {
            "threshold": GRID.tolist(),
            "recall_w": r["recall"].tolist(),
            "fpr_w": r["fpr"].tolist(),
            "loss": loss.tolist(),
        },
    }
    if t_star is not None:
        rs = weighted_rates(p, y, w, np.array([t_star]))
        out["own_t_star"] = {
            "rule": "the run's weighted OOF F1-max (continuous, not on the grid)",
            "threshold": float(t_star),
            "recall_w": float(rs["recall"][0]),
            "fpr_w": float(rs["fpr"][0]),
        }
    return out


def load_oof(path: Path, allow_unchecked: bool = False) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    status = (meta.get("t_star_check") or {}).get("status")
    if status != "passed" and not allow_unchecked:
        raise SystemExit(
            f"{path}: t* check {status!r}, not 'passed' (a --max-rows smoke file); "
            "--allow-unchecked for tests only"
        )
    return {"oof": z["oof"], "y": z["y"], "weight": z["weight"], "meta": meta}


def t_op_main(args: argparse.Namespace) -> None:
    pi_doc = json.loads(args.pi.read_text())
    pi = float(pi_doc["pi"])
    d = load_oof(args.oof, args.allow_unchecked)
    meta = d["meta"]
    check_config_key(meta.get("config_key"), str(args.oof))
    res = operating_points(d["oof"], d["y"], d["weight"], pi, meta.get("t_star"))
    doc = {
        "product": args.product,
        "pi": pi,
        "pi_source": str(args.pi),
        "pi_doc": {k: pi_doc.get(k) for k in ("n_sample", "n_valid", "aoi_sample_sha256")},
        "oof": str(args.oof),
        "oof_sha256": file_sha256(args.oof),
        "oof_t_star_check": meta.get("t_star_check"),
        "run": meta.get("run"),
        "config_key": meta.get("config_key"),
        "n_rows": len(d["y"]),
        "grid_step": GRID_STEP,
        "weights": "b1-shares row weights of the run, normalised within each class",
        **res,
        "git_hash": _git_hash(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    s = res["sensitivity"]
    _log(
        f"{args.product}: t_op {res['t_op']['threshold']} (recall_w {res['t_op']['recall_w']:.4f}, "
        f"fpr_w {res['t_op']['fpr_w']:.4f}); Youden {s['youden_j']['threshold']}, "
        f"R90 {s['oof_recall_90']['threshold']}, R95 {s['oof_recall_95']['threshold']}; "
        f"wrote {args.out}"
    )


def thresholds_of(t_op_doc: dict) -> dict[str, float]:
    """Operating point name -> threshold of a t-op JSON (t_op and the sensitivity rows)."""
    out = {"t_op": float(t_op_doc["t_op"]["threshold"])}
    for k, v in t_op_doc["sensitivity"].items():
        if v.get("threshold") is not None:
            out[k] = float(v["threshold"])
    return out


# --------------------------------------------------------------------------------------
# (c) held-out evaluation
# --------------------------------------------------------------------------------------
def check_line_up(ev_summary: dict, ref_set: dict, where: str) -> None:
    """Our set must be the --results set: same draws and the same own-t* point."""
    fp, ref_fp = ev_summary["bootstrap"]["fingerprint"], ref_set["bootstrap"]["fingerprint"]
    if fp != ref_fp:
        raise SystemExit(f"{where}: bootstrap fingerprint {fp} differs from --results {ref_fp}")
    lvl = ref_set["primary_level"]
    a = ev_summary["operating_points"]["own_t_star"][lvl]["point"]
    b = ref_set["operating_points"]["own_t_star"][lvl]["point"]
    for m in ("recall", "fpr"):
        va, vb = a.get(m), b.get(m)
        if (va is None) != (vb is None) or (va is not None and abs(va - vb) > 1e-9):
            raise SystemExit(f"{where}: own-t* {lvl} {m} {va} differs from --results {vb}")


def compact(summary: dict, ops: list[str]) -> dict[str, Any]:
    """Unit (primary, mean) and pixel recall/FPR, per-class called-cocoa rates."""
    out: dict[str, Any] = {"primary_level": summary["primary_level"]}
    for op in ops:
        blk = summary["operating_points"][op]
        row: dict[str, Any] = {"threshold": blk["threshold"]}
        for lvl in (summary["primary_level"], "unit_mean", "pixel"):
            if lvl not in blk:
                continue
            b = blk[lvl]
            row[lvl] = {
                m: {"point": b["point"].get(m), "ci95": b["ci95"].get(m)}
                for m in ("recall", "fpr", "precision")
            }
            row[lvl]["per_class_called_cocoa"] = b.get("per_class_called_cocoa")
        out[op] = row
    return out


def save_pixels(path: Path, sets: dict, pb: dict[str, np.ndarray], keep: tuple[str, ...]) -> None:
    """Per set: probability, label, unit cell (the bootstrap cluster) per pixel, the
    set's cells, the component and the class per pixel (o1_curves.py --pixels)."""
    import rq1_eval

    arrays: dict[str, np.ndarray] = {}
    comp_names = np.array(list(rq1_eval.COMPONENTS))
    for sname in keep:
        if sname not in sets:
            continue
        s = sets[sname]
        es = s.es
        p = np.concatenate([pb[k] for k in s.keys])
        comp = np.concatenate(
            [np.full(len(pb[k]), list(rq1_eval.COMPONENTS).index(k), np.int8) for k in s.keys]
        )
        cls_names, cls_idx = np.unique(es.pixel_cls.astype(str), return_inverse=True)
        arrays |= {
            f"{sname}__proba": p.astype(np.float32),
            f"{sname}__y": es.y.astype(np.int8),
            f"{sname}__cell": es.pixel_cell.astype(np.int32),
            f"{sname}__cells": es.cells.astype(str),
            f"{sname}__component": comp,
            f"{sname}__cls": cls_idx.astype(np.int16),
            f"{sname}__cls_names": cls_names,
        }
    np.savez_compressed(path, component_names=comp_names, **arrays)


def eval_main(args: argparse.Namespace) -> None:
    import compass_eval as ce
    import rq1_eval
    from compass_models import load_model

    run, results = Path(args.run), Path(args.results)
    run_cfg = json.loads((run / "run_config.json").read_text())
    cache = cc_remap(args.cache)
    years = [int(y) for y in run_cfg["years"]]
    a, b = (int(x) for x in (run_cfg.get("windows") or ["2019-2021"])[0].split("-"))
    train = list(range(a, b + 1))
    dropped = rq1_eval.parse_drop_classes(args.drop_classes) if args.drop_classes else []
    dp = rq1_eval.check_results_run(results, run)
    have = sorted(dp.get("drop_classes") or [])
    if have != sorted(dropped):
        raise SystemExit(f"{results} dropped {have}, this run drops {dropped}")
    summary = json.loads((results / "rq1_eval_summary.json").read_text())
    restr = summary.get("units_restriction")
    if bool(dp.get("units_from")) != bool(args.units_from):
        raise SystemExit(
            f"{results} units_from {dp.get('units_from')!r}: give the same --units-from "
            "(GS: the four G folders) or none (GH)"
        )
    t_doc = json.loads(args.t_op.read_text())
    extra = thresholds_of(t_doc)
    model = rq1_eval.find_model(run, args.head, "concat", train)
    key = model["config_key"]
    if t_doc.get("config_key") and t_doc["config_key"] != key:
        raise SystemExit(f"t_op is of {t_doc['config_key']}, the model {key}")
    if t_doc.get("run") and Path(t_doc["run"]).name != run.name:
        raise SystemExit(f"t_op is of the run {t_doc['run']}, not {run}")
    pipe = load_model(model["path"])
    _log(f"model {model['path']}; thresholds {extra}")

    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    class_drop = rq1_eval.drop_classes(hold, dropped, args.chunk) if dropped else None
    units_info = None
    if args.units_from:
        keep, _ = rq1_eval.read_unit_ids_all([Path(p) for p in args.units_from])
        sha = hashlib.sha256("\n".join(keep.tolist()).encode()).hexdigest()
        want = (restr or {}).get("unit_ids_sha256")
        if want and want != sha:
            raise SystemExit(f"--units-from unit list sha256 {sha[:12]} differs from {want[:12]}")
        if not want:
            _log("WARNING: --results records no unit_ids_sha256: unit list check skipped")
        units_info = {"n_units": len(keep), "unit_ids_sha256": sha,
                      "unit_sha_check": "passed" if want else "skipped (no sha in --results)",
                      "components": rq1_eval.restrict_units(hold, keep, args.chunk)}  # fmt: skip
    sets, skipped, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    out: dict[str, Any] = {
        "what": "O2: held-out scores at t_op (plus own t*, matched area, sensitivity rows)",
        "run": str(run),
        "results": str(results),
        "cache": str(cache),
        "config_key": key,
        "t_op_file": str(args.t_op),
        "t_op": t_doc["t_op"],
        "pi": t_doc.get("pi"),
        "drop_classes": dropped,
        "class_drop": class_drop,
        "units_from": [str(p) for p in args.units_from or []] or None,
        "units_restriction": units_info,
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "skipped_sets": skipped,
        "windows": {},
        "git_hash": _git_hash(),
        "host": platform.node(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for w in args.windows.split(","):
        a, b = (int(x) for x in w.split("-"))
        inp = rq1_eval.window_input(list(range(a, b + 1)))
        ref = json.loads((results / key / f"{inp.key}.json").read_text())
        thr = {k: float(v) for k, v in ref["thresholds"].items()
               if k in ("own_t_star", "matched_area") and v is not None}  # fmt: skip
        thr |= extra
        _log(f"{inp.key}: predicting {sum(len(v) for v in hold.X.values()):,} held-out px")
        pb = {k: rq1_eval.predict(pipe, hold.X[k], years, inp, args.chunk) for k in hold.X}
        wres: dict[str, Any] = {"thresholds": thr, "sets": {}}
        for sname, s in sets.items():
            p = np.concatenate([pb[k] for k in s.keys])
            ev = ce.evaluate(s.es, p, s.draws, thr,
                             mean_primary_sources=rq1_eval.MEAN_PRIMARY_SOURCES,
                             wilson=s.small_set)  # fmt: skip
            if sname not in ref["sets"]:
                raise SystemExit(
                    f"{inp.key}/{sname}: the set is not in --results; its draws and units "
                    "cannot be checked against GH/GS"
                )
            check_line_up(ev.summary, ref["sets"][sname], f"{inp.key}/{sname}")
            row = {"summary": compact(ev.summary, list(thr)),
                   "bootstrap": ev.summary["bootstrap"]}  # fmt: skip
            fc = rq1_eval.forty_class_fpr(hold, s, p, thr)
            if fc is not None:
                row["forest_forty_class"] = fc
            wres["sets"][sname] = row
            op = row["summary"]["t_op"]
            lvl = row["summary"]["primary_level"]
            _log(
                f"  {sname}: t_op {thr['t_op']:.2f} unit R {op[lvl]['recall']['point']} "
                f"FPR {op[lvl]['fpr']['point']}; px R {op['pixel']['recall']['point']} "
                f"FPR {op['pixel']['fpr']['point']}"
            )
        out["windows"][w] = wres
        if args.save_pixels:
            save_pixels(args.out / f"pixels_{key}_{inp.key}.npz", sets, pb,
                        ("field_sets", "coldci", "map_derived"))  # fmt: skip
        del pb
    out["elapsed_s"] = time.time() - T0
    (args.out / "o2_eval.json").write_text(json.dumps(ce._jsonable(out), indent=1) + "\n")
    _log(f"wrote {args.out / 'o2_eval.json'}")


def cc_remap(p: Path) -> Path:
    import compass_common as cc

    q = cc.remap_path(p)
    if q is None or not q.is_file():
        raise SystemExit(f"--cache {p} not found")
    return q


# --------------------------------------------------------------------------------------
# (d) maps
# --------------------------------------------------------------------------------------
def binarise(prob: np.ndarray, t: float) -> np.ndarray:
    """uint8 P x 100 (nodata 255) -> 0/1 at grid threshold t (value >= 100 t), 255 kept."""
    k = round(t * 100)
    if abs(k - t * 100) > 1e-6:
        raise ValueError(f"threshold {t} is not on the 0.01 map grid")
    out = (prob >= k).astype(np.uint8)
    out[prob == NODATA] = NODATA
    return out


def map_tile(tile: str, jobs: dict[str, dict], bounds: dict, maps_out: str | None) -> dict:
    """bin_op and AOI counts of one tile for every job (label/window)."""
    import map_aoi_shares as mas
    import rasterio

    t0 = time.time()
    mask = grid = None
    res: dict[str, dict] = {}
    for key, job in jobs.items():
        d = Path(job["dir"])
        with rasterio.open(d / f"prob_{tile}.tif") as src:
            if grid is None:
                grid = (src.shape, src.transform)
                mask = mas.aoi_mask(tile, src.shape, src.transform, bounds)
            elif (src.shape, src.transform) != grid:
                raise SystemExit(f"{tile}: {d} has another grid than the first job")
            prob = src.read(1)
            profile = src.profile.copy()
        with rasterio.open(d / f"bin_tstar_{tile}.tif") as src:
            bt = src.read(1)
        valid = (prob != NODATA) & mask
        b_op = binarise(prob, job["t_op"])
        b_ts = binarise(prob, job["t_star_on_map_grid"])
        n_ts_file = int((valid & (bt == 1)).sum())
        n_ts = int((valid & (b_ts == 1)).sum())
        if n_ts != n_ts_file:
            raise SystemExit(f"{key} {tile}: t* count from prob {n_ts} != bin_tstar {n_ts_file}")
        if maps_out:
            od = Path(maps_out) / key
            od.mkdir(parents=True, exist_ok=True)
            tmp = od / f".bin_op_{tile}.tmp.tif"
            with rasterio.open(tmp, "w", **profile) as dst:
                dst.write(b_op, 1)
            tmp.replace(od / f"bin_op_{tile}.tif")
        res[key] = {
            "n_valid_aoi": int(valid.sum()),
            "n_op": int((valid & (b_op == 1)).sum()),
            "n_tstar": n_ts,
        }
    return {"tile": tile, "n_aoi": int(mask.sum()), "jobs": res,
            "elapsed_s": round(time.time() - t0, 1)}  # fmt: skip


def parse_job(spec: str) -> tuple[str, Path, Path]:
    label, rest = spec.split("=", 1)
    d, t = rest.split(":", 1)
    return label, Path(d), Path(t)


def maps_main(args: argparse.Namespace) -> None:
    import compass_common as cc
    import map_aoi_shares as mas

    jobs: dict[str, dict] = {}
    for spec in args.job:
        label, d, tp = parse_job(spec)
        t_doc = json.loads(tp.read_text())
        check_config_key(t_doc.get("config_key"), str(tp))
        t_op = float(t_doc["t_op"]["threshold"])
        for w in WINDOWS:
            mp = d / f"window_{w}" / "manifest.json"
            man = json.loads(mp.read_text())
            check_config_key(man.get("config_key"), str(mp))
            if man.get("skipped"):
                raise SystemExit(f"{mp}: skipped tiles {man['skipped']}")
            if t_doc.get("run") and Path(man["model_path"]).parent.name != Path(t_doc["run"]).name:
                raise SystemExit(f"{mp}: map model {man['model_path']} is not of {t_doc['run']}")
            jobs[f"{label}/window_{w}"] = {
                "dir": str(d / f"window_{w}"),
                "t_op": t_op,
                "t_op_file": str(tp),
                "t_op_from": "G model OOF (2019-2021); the U1 maps take the U1 model's own t_op",
                "t_star_on_map_grid": float(man["t_star_on_map_grid"]),
                "t_matched": float(man["t_matched"]),
                "manifest_sha256": file_sha256(mp),
                "model_path": man["model_path"],
            }
    first = Path(next(iter(jobs.values()))["dir"])
    bounds = mas.tile_bounds(first.parent, first.name)
    tiles = args.tiles.split(",") if args.tiles else cc.distinct_aef_tiles()
    if set(tiles) & set(cc.AEF_TILE_DUPLICATES):
        raise SystemExit("duplicate tiles requested")
    maps_out = str(args.maps_out) if args.maps_out else None
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(map_tile, t, jobs, bounds, maps_out) for t in tiles]
        for f in futs:
            r = f.result()
            _log(f"{r['tile']}: {r['n_aoi']:,} AOI px, {r['elapsed_s']} s")
            rows.append(r)
    totals = {}
    for key, job in jobs.items():
        nv = sum(r["jobs"][key]["n_valid_aoi"] for r in rows)
        no = sum(r["jobs"][key]["n_op"] for r in rows)
        nt = sum(r["jobs"][key]["n_tstar"] for r in rows)
        totals[key] = {**job, "n_valid_aoi": nv, "n_op": no, "n_tstar": nt,
                       "share_op": no / nv, "share_tstar": nt / nv}  # fmt: skip
        _log(f"{key}: share at t_op {job['t_op']:.2f} = {no / nv:.4f} (t* {nt / nv:.4f})")
    doc = {
        "note": "study-area pixels (CIV + Ghana land, first-match tile partition, "
        "map_aoi_shares mask); shares over the valid map pixels there; a mapped share is not "
        "an area estimate (Olofsson et al. 2014)",
        "tiles": tiles,
        "n_tiles": len(tiles),
        "jobs": totals,
        "per_tile": rows,
        "maps_out": maps_out,
        "git_hash": _git_hash(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    _log(f"wrote {args.out}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pi", help="(a) pi from Kalischek at the AOI sample")
    p.add_argument("--aoi-sample", type=Path, default=AOI_SAMPLE, help="the AEF AOI sample")
    p.add_argument("--kalischek-dir", type=Path, default=None)
    p.add_argument("--expect-n", type=int, default=N_AOI, help="0 to skip the size check")
    p.add_argument("--check-against", type=Path, default=None,
                   help="a Kband meta.json / kalischek_share_check.json to compare with")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("t-op", help="(b) t_op per product from the OOF file")
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--pi", type=Path, required=True)
    p.add_argument("--product", required=True)
    p.add_argument("--allow-unchecked", action="store_true",
                   help="accept an OOF file without a passed t* check (smoke tests only)")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("eval", help="(c) held-out evaluation at t_op")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True, help="GH_<e> or GS_<e>")
    p.add_argument("--units-from", nargs="+", default=None, help="as for GS (common units)")
    p.add_argument("--t-op", type=Path, required=True)
    p.add_argument("--head", default="xgb")
    p.add_argument("--drop-classes", default="galamsey")
    p.add_argument("--windows", default=",".join(WINDOWS))
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=200_000)
    p.add_argument("--save-pixels", action="store_true")
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("maps", help="(d) t_op on the map rasters")
    p.add_argument("--job", action="append", required=True,
                   help="label=<map job folder>:<t_op json>")  # fmt: skip
    p.add_argument("--maps-out", type=Path, default=None, help="bin_op tif root (none: counts)")
    p.add_argument("--tiles", default=None, help="comma list (tests); default the 43 distinct")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    {"pi": pi_main, "t-op": t_op_main, "eval": eval_main, "maps": maps_main}[args.cmd](args)


if __name__ == "__main__":
    main()
