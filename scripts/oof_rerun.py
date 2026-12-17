"""OOF predictions of a G run's window XGB: a CV-only rerun (plan 4f item 3, input of O2).

The main no-mining fits (`aef_yearwindow_sweep.py --spec-b1 --fit-only --weighting
b1-shares --drop-train-classes galamsey`, the G runs) log the out-of-fold threshold t* but
do not save the OOF probabilities. This script reruns only the cross-validation of the
window model (training window 2019-2021, head xgb by default) on the run's dataset cache,
exactly as the sweep did it, and saves the pixel OOF probabilities. The final model is not
refitted: the run's model_<key>.joblib stays the reference.

What is reproduced, and from where:
    training rows   training_window.load_training_rows (the run's dropped training classes,
                    the adjusted reference shares, the training-window slice; cocoa rows
                    first, then background, as the sweep's StackedRows)
    weights         TrainingRows.weights() = cc.b1_share_weights on the kept rows (the
                    sweep's sample_weight_full)
    folds           cc.make_cv_splits(y, groups, run cv strategy, seed=run seed): the
                    grouped H3 folds of the sweep (StratifiedGroupKFold)
    fits            cc.run_cv(..., "f1", class_weight=balanced, sample_weight=w,
                    model=head, model_params={"random_state": head seed},
                    threshold_weighted=True), the sweep's call
Then the weighted OOF F1-max t* must equal the run's logged t* (metrics.json
windows[<key>]["oof_threshold"]) within 1e-9, and the fold sizes the logged ones; else the
script refuses: nothing is saved but <out>/oof_<...>.refused.json with both values.

Refused runs: a run without b1-shares weighting or without dropped training classes (the
old B1 runs: no drop, earlier set-up), a run whose logged threshold is not the OOF one,
and a run without metrics for the key. --run and --cache are required; the cache must be
the run's (training_window.check_cache: file name and cache key).

--max-rows (smoke tests only) subsamples the kept rows (training_window, rng --seed): the
folds and fits then differ from the run's, so the t* assertion cannot hold. It is skipped
and recorded as skipped, and the output is named oof_<...>_maxrows<N>.npz, never the
name operating_threshold.py reads by default. --n-jobs caps the xgb threads (a check on
2026-11-05: xgboost hist with row weights gave identical probabilities at 1, 3 and 4
threads); should the t* check refuse on another host, retry with the run host's core count
(run_config "host"; the paper's workstation: 24) before suspecting the set-up.

Output <out>/oof_window_<a>-<b>_<head>.npz (np.savez, uncompressed):
    oof       float32 (n,) OOF probability per training row
    y         int8 (n,) 1 cocoa
    weight    float64 (n,) b1-shares row weight (mean 1 per class)
    fold      int8 (n,) fold of the row (run_cv fold_id)
    group     int32 (n,) index into group_names (the H3 CV group key)
    source    int8 (n,) index into source_names (row source: coldci, ghana_farm, ...)
    group_names, source_names   str arrays
    meta_json JSON: run, cache, set-up, seeds, t* (rerun and logged), check, timings
and <out>/oof_window_<a>-<b>_<head>.json with the same meta.

    uv run python scripts/oof_rerun.py --run data/aef/yrwindow_20261101_054601_drop-galamsey \\
        --cache <AEF dataset cache> --out data/results/OOF_aef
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import training_window as tw  # noqa: E402

T0 = time.time()
T_TOL = 1e-9
HEAD = "xgb"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, cwd=REPO
        ).strip()
    except Exception:
        return "unknown"


def result_key(window: list[int], head: str) -> str:
    """The sweep's metrics key of a concat window model ('2019-2021' for lr)."""
    wk = f"{window[0]}-{window[-1]}"
    return wk if head == "lr" else f"{wk}_{head}"


def out_stem(window: list[int], head: str, max_rows: int | None) -> str:
    stem = f"oof_window_{window[0]}-{window[-1]}_{head}"
    return stem + (f"_maxrows{max_rows}" if max_rows else "")


def check_run(run_cfg: dict, metrics: dict, key: str) -> dict:
    """Refuse old B1 runs and runs this rerun cannot reproduce; returns the logged
    metrics entry of `key`."""
    if (run_cfg.get("weighting") or "none") != "b1-shares":
        raise SystemExit(
            "run is not weighted b1-shares: an old B1 run (or another set-up); the OOF "
            "rerun is for the no-mining G runs only"
        )
    if not run_cfg.get("drop_train_classes"):
        raise SystemExit(
            "run drops no training classes: an old B1 run; the OOF rerun is for the "
            "no-mining G runs (--drop-train-classes galamsey) only"
        )
    if run_cfg.get("cv", "grouped") != "grouped":
        raise SystemExit(f"run cv {run_cfg.get('cv')!r}: only grouped folds are reproduced")
    entry = (metrics.get("windows") or {}).get(key)
    if entry is None:
        raise SystemExit(f"metrics.json has no window model {key!r}")
    if entry.get("threshold_source") != "oof":
        raise SystemExit(
            f"{key}: logged threshold_source {entry.get('threshold_source')!r}, not 'oof' "
            "(a pre-2026-10 run)"
        )
    if entry.get("oof_threshold") is None:
        raise SystemExit(f"{key}: metrics.json logs no oof_threshold")
    return entry


def model_params(run_cfg: dict, n_jobs: int | None) -> dict | None:
    """The sweep's head override: random_state = the run's head seed (run_config
    'head_seed', else 'seed'); none when both are the registry default. n_jobs caps
    the threads (not a model parameter of the result)."""
    seed = int(run_cfg.get("seed", cc.RANDOM_STATE))
    head_seed = int(run_cfg.get("head_seed", seed))
    params: dict[str, Any] = {}
    if not (seed == cc.RANDOM_STATE and head_seed == cc.RANDOM_STATE):
        params["random_state"] = head_seed
    if n_jobs is not None:
        params["n_jobs"] = int(n_jobs)
    return params or None


def compare(res: dict, entry: dict, max_rows: int | None) -> dict:
    """The t* and fold-size check against the logged metrics."""
    t_new = float(res["oof_threshold"])
    t_log = float(entry["oof_threshold"])
    folds_log = [f.get("n_test") for f in (entry.get("cv") or {}).get("per_fold") or []]
    folds_new = [f["n_test"] for f in res["per_fold"]]
    auc_log = [f.get("roc_auc") for f in (entry.get("cv") or {}).get("per_fold") or []]
    auc_new = [f["roc_auc"] for f in res["per_fold"]]
    out = {
        "t_star_rerun": t_new,
        "t_star_logged": t_log,
        "abs_diff": abs(t_new - t_log),
        "tolerance": T_TOL,
        "fold_n_test_rerun": folds_new,
        "fold_n_test_logged": folds_log,
        "fold_auroc_rerun": auc_new,
        "fold_auroc_logged": auc_log,
    }
    if max_rows:
        out["status"] = "skipped"
        out["reason"] = (
            f"--max-rows {max_rows}: a subsample has other folds and fits than the run, so "
            "its t* cannot equal the logged one"
        )
        return out
    ok_t = abs(t_new - t_log) <= T_TOL
    ok_f = not folds_log or folds_log == folds_new
    out["status"] = "passed" if ok_t and ok_f else "refused"
    return out


def save_npz(path: Path, res: dict, rows: tw.TrainingRows, w: np.ndarray, meta: dict) -> None:
    g_names, g_idx = np.unique(np.asarray(rows.groups).astype(str), return_inverse=True)
    s_names, s_idx = np.unique(np.asarray(rows.sources).astype(str), return_inverse=True)
    if len(s_names) > 127:
        raise ValueError("too many sources for int8 codes")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        oof=np.asarray(res["oof_proba"], dtype=np.float32),
        y=np.asarray(rows.y, dtype=np.int8),
        weight=np.asarray(w, dtype=np.float64),
        fold=np.asarray(res["fold_id"], dtype=np.int8),
        group=g_idx.astype(np.int32),
        source=s_idx.astype(np.int8),
        group_names=g_names,
        source_names=s_names,
        meta_json=np.array(json.dumps(meta, default=str)),
    )
    tmp.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="G sweep run folder (required)")
    ap.add_argument(
        "--cache", type=Path, required=True, help="the run's dataset cache .npz (required)"
    )
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--head", default=HEAD, help="window head (default xgb)")
    ap.add_argument(
        "--window", default=None, help="training window a-b (default: the run's first window)"
    )
    ap.add_argument("--n-jobs", type=int, default=None, help="xgb threads (default: all)")
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument(
        "--max-rows", type=int, default=None, help="subsample the rows (smoke test only)"
    )
    ap.add_argument("--seed", type=int, default=0, help="rng of --max-rows only")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run = Path(args.run)
    run_cfg = json.loads((run / "run_config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    cache = cc.remap_path(args.cache)
    if cache is None or not cache.is_file():
        raise SystemExit(f"--cache {args.cache} not found")
    years = [int(y) for y in run_cfg["years"]]
    wspec = args.window or run_cfg["windows"][0]
    a, b = (int(x) for x in wspec.split("-"))
    window = list(range(a, b + 1))
    key = result_key(window, args.head)
    entry = check_run(run_cfg, metrics, key)
    setup = tw.setup_from_run(run_cfg, None, cache)
    seed = int(run_cfg.get("seed", 0))
    params = model_params(run_cfg, args.n_jobs)
    cv = run_cfg.get("cv", "grouped")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = out_stem(window, args.head, args.max_rows)
    _log(f"run {run.name}, key {key}, set-up {setup.record()}, seed {seed}, params {params}")

    timings: dict[str, float] = {}
    t = time.time()
    rows = tw.load_training_rows(
        cache, years, window, setup, args.chunk, max_rows=args.max_rows, seed=args.seed
    )
    timings["load_s"] = time.time() - t
    _log(f"{len(rows.y):,} training rows, {rows.X.shape[1]} features")
    w = rows.weights()
    if w is None:  # setup_from_run refuses unweighted runs above; defensive
        raise SystemExit("no b1-shares weights")
    y = rows.y.astype(int)  # the sweep's y_full dtype
    t = time.time()
    splits = cc.make_cv_splits(y, rows.groups, cv, seed=seed, fold_map=None)
    res = cc.run_cv(
        rows.X,
        y,
        None,
        splits,
        "f1",
        label=key,
        class_weight="balanced",
        sample_weight=w,
        model=args.head,
        model_params=params,
        threshold_weighted=True,
    )
    timings["cv_s"] = time.time() - t
    check = compare(res, entry, args.max_rows)
    meta = {
        "what": "OOF probabilities of the CV-only rerun of a G run's window model",
        "run": str(run),
        "cache": str(cache),
        "config_key": key,
        "head": args.head,
        "window": window,
        "years": years,
        "cv": cv,
        "seed": seed,
        "model_params": params,
        "n_jobs": args.n_jobs,
        "training": rows.record(),
        "train_class_drop": rows.train_class_drop,
        "n_rows": len(rows.y),
        "n_pos": int(rows.y.sum()),
        "t_star_check": check,
        "t_star": float(res["oof_threshold"]),
        "train_median_threshold": float(res["train_median_threshold"]),
        "per_fold": res["per_fold"],
        "timings": timings,
        "git_hash": _git_hash(),
        "host": __import__("platform").node(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if check["status"] == "refused":
        p = args.out / f"{stem}.refused.json"
        p.write_text(json.dumps(meta, indent=1, default=str) + "\n")
        _log(
            f"REFUSED: rerun t* {check['t_star_rerun']!r} vs logged {check['t_star_logged']!r} "
            f"(|diff| {check['abs_diff']:.3g}), folds {check['fold_n_test_rerun']} vs "
            f"{check['fold_n_test_logged']}; nothing saved but {p}"
        )
        return 1
    if np.isnan(res["oof_proba"]).any():
        raise SystemExit("rows outside every test fold: OOF incomplete")
    save_npz(args.out / f"{stem}.npz", res, rows, w, meta)
    (args.out / f"{stem}.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    _log(f"t* check {check['status']} (rerun {check['t_star_rerun']:.6f}); wrote {stem}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
