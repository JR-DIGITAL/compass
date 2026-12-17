"""Tuning subsample for the XGBoost hyperparameter search (scripts/supplement/xgb_tune.py).

Rebuilds the training rows of a G run exactly as aef_yearwindow_sweep.py --fit-only does
(same dataset cache, --drop-train-classes, b1-share weights with the adjusted reference
shares of the run, grouped five-fold split with the run's seed), then keeps a random share
of the training units of every source and class with all their pixels, and writes the
window's features of those rows. The folds are assigned on the full training set before
the subsample, so every row keeps the fold it has in the real fit. The held-out arrays of
the cache are never read.

Output (npz): X (rows x window*dims, float32), y, weight (b1-share weight, mean 1 per class
on the full set), fold (0..4), unit, source, plus meta_json (run, cache, shares, counts).

    uv run python scripts/supplement/xgb_tune_extract.py \\
        --run data/results/h200_gh/runs/tessera/yrwindow_20261101_054822_drop-galamsey \\
        --cache <dataset_cache_dir>/tessera/<cache>.npz --share 0.25 \\
        --out data/results/xgb_tune/tessera_sub25.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import aef_yearwindow_sweep as sw
import compass_common as cc
import numpy as np

WINDOW = [2019, 2020, 2021]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True, help="G run folder (run_config.json)")
    ap.add_argument("--cache", type=Path, required=True, help="the run's dataset cache (npz)")
    ap.add_argument("--share", type=float, default=0.25, help="share of training units kept")
    ap.add_argument("--seed", type=int, default=0, help="seed of the unit subsample")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rc = json.loads((a.run / "run_config.json").read_text())
    if Path(rc["dataset_cache"]).name != a.cache.name:
        raise SystemExit(f"--cache {a.cache.name} is not the run's cache {rc['dataset_cache']}")
    drop = rc.get("drop_train_classes") or []
    shares = (rc.get("train_class_drop") or {}).get("reference_shares_adjusted") or rc.get(
        "weighting_reference_shares"
    )
    if rc.get("weighting") != "b1-shares" or not shares:
        raise SystemExit("expected a b1-shares run with reference shares in run_config.json")
    log(f"loading {a.cache} (memory maps)")
    data = sw.load_dataset_cache(a.cache, mmap=True)
    years = [int(y) for y in rc["years"]]
    n_c = len(data["cocoa_stack"])
    y = np.concatenate([np.ones(n_c), np.zeros(len(data["background_stack"]))]).astype(int)
    if drop:
        keep, info = sw.train_class_drop(
            y, data["units"], data["sources"], sw.point_classes(data), drop
        )
        log(f"drop {drop}: {info['rows_before']:,} -> {info['rows_after']:,} training rows")
    else:
        keep = np.ones(len(y), bool)
    y = y[keep]
    groups = np.asarray(data["groups"])[keep]
    units = np.asarray(data["units"], dtype=object)[keep]
    sources = np.asarray(data["sources"], dtype=object)[keep]
    weight = cc.b1_share_weights(y, sources, shares)
    log("grouped five-fold split (as the sweep)")
    splits = cc.make_cv_splits(y, groups, rc.get("cv") or "grouped", seed=int(rc.get("seed", 0)))
    fold = np.full(len(y), -1, np.int8)
    for k, (_, te) in enumerate(splits):
        fold[te] = k
    if (fold < 0).any():
        raise SystemExit("rows without a fold")

    # unit subsample: a random share of the units of every (class, source)
    rng = np.random.default_rng(a.seed)
    take = np.zeros(len(y), bool)
    counts = {}
    for c in (0, 1):
        for s in np.unique(sources[y == c]):
            m = (y == c) & (sources == s)
            u = np.unique(units[m])
            k = max(1, round(a.share * len(u)))
            pick = set(rng.choice(u, size=k, replace=False).tolist())
            sel = m & np.isin(units, list(pick))
            take |= sel
            counts[f"{c}:{s}"] = {"units": int(k), "units_all": len(u), "rows": int(sel.sum())}
    log(f"subsample: {take.sum():,} of {len(y):,} rows ({take.mean():.1%})")

    # rows of the subsample in stack order (cocoa rows, then background rows)
    kept_idx = np.flatnonzero(keep)
    sel_idx = kept_idx[take]
    rows = [sel_idx[sel_idx < n_c], sel_idx[sel_idx >= n_c] - n_c]
    X_raw = sw.StackedRows([data["cocoa_stack"], data["background_stack"]], rows=rows)
    log(f"reading the {WINDOW[0]}-{WINDOW[-1]} slice of {len(sel_idx):,} rows")
    X = sw.slice_window(X_raw, years, WINDOW).astype(np.float32, copy=False)
    log(f"X {X.shape}, {X.nbytes / 2**30:.1f} GiB")
    meta = {
        "run": str(a.run),
        "cache": str(a.cache),
        "window": WINDOW,
        "years": years,
        "drop_train_classes": drop,
        "reference_shares": shares,
        "share": a.share,
        "seed": a.seed,
        "cv_seed": int(rc.get("seed", 0)),
        "counts": counts,
        "n_rows_full": len(y),
        "fold_rows": np.bincount(fold[take], minlength=5).tolist(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        X=X,
        y=y[take].astype(np.int8),
        weight=weight[take].astype(np.float32),
        fold=fold[take],
        unit=units[take].astype(str),
        source=sources[take].astype(str),
        meta_json=np.array(json.dumps(meta)),
    )
    log(f"wrote {a.out} ({a.out.stat().st_size / 2**30:.1f} GiB)")


if __name__ == "__main__":
    main()
