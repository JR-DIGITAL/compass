"""
Evaluation-only companion to aef_yearwindow_sweep.py -- scores the models a
sweep run already saved on MORE year windows than the sweep itself does, with
no retraining.

The sweep scores each window model on the H3 spatial holdout (Ghana + COLD-CI)
for just its train window ("same") and the last same-length window
("shifted"). This script re-loads the saved models + the sweep's cached wide
dataset and adds:

1. Sliding windows: every run of len(train window) consecutive years inside the
   cached years (default 6 years, 3-year window -> 2020-2022, 2021-2023,
   2022-2024, 2023-2025), keyed "window_<start>-<end>".
2. Single-year probe: each cached year y repeated N times ([y, y, y]) fed to the
   N*64-dim window model, keyed "single_year_x3_<y>". This is an OUT-OF-
   DISTRIBUTION probe -- the model never saw identical years stacked -- so read
   it as a sensitivity check, not as a single-year model.
3. Pooled models (meta.json "mode": "pooled", 64-dim input), if the run has
   any: scored per single year ([y]), keyed "pooled_<y>". Runs without pooled
   models skip this silently.

Thresholds are the ones fixed at training time (metrics.json windows[...]
["threshold"], or pooled[...]["threshold"]) -- nothing is re-tuned. Before
anything else, each concat head's train-window and shifted-window scores are
recomputed and compared with metrics.json's stored "*_same_window" /
"*_shifted_window"; a mismatch (wrong cache or wrong slicing) exits non-zero.

Confidence intervals (--bootstrap B, default 1000; 0 disables them and leaves the
output exactly as without this feature). Neighbouring pixels are not independent, so
the CIs are a CLUSTER bootstrap over H3 cells: per set (ghana, coldci, all) the
clusters are the unique H3 cells of that set (cocoa and background samples of one cell
share a cluster; the cell id is the group key's trailing H3 index, the prefix only
names the source). Each replicate draws n_cells cells with replacement and a sample's
weight is how often its cell was drawn. The draws are made ONCE per set from --seed and
reused for every head and every eval key, so the bootstrap is PAIRED: for each head and
eval key other than the train window the CI of metric(eval) - metric(train window) comes
from the same replicates ("delta_vs_train"). Percentile 95% intervals (2.5/97.5).
Efficiency: predictions are computed once per (head, eval, set) and reused; P/R/F1 are
weighted sums of per-cell TP/FP/FN counts; AUROC and AUPRC come from one pass over the
score-sorted samples per replicate (numba kernel, parallel over replicates), with tied
scores grouped as sklearn does (AUROC ties count half; AUPRC steps only at distinct
thresholds). The weighted metrics are tested against sklearn's sample_weight in
tests/test_window_eval_bootstrap.py; point estimates are still sweep.eval_holdout's.

The run folder is only read. Only the four holdout arrays are loaded from the
dataset cache (the training stacks, ~5 GB, are never touched).

Usage:
    uv run python scripts/aef_window_eval.py --run data/aef/yrwindow_20261007_011407 \\
        --out data/results/rq1_window_eval/window_eval.json
    uv run python scripts/aef_window_eval.py --run <run> --out <json> --heads lr,xgb --windows 2021-2023,2022-2024
    uv run python scripts/aef_window_eval.py --run <run> --out <json> --cache <dataset_cache.npz>
    uv run python scripts/aef_window_eval.py --run <run> --out <json> --bootstrap 2000 --seed 1
    uv run python scripts/aef_window_eval.py --run <run> --out <json> --bootstrap 0   # no CIs
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import aef_yearwindow_sweep as sweep
import numpy as np
from compass_models import load_model

try:
    from numba import njit, prange
except ImportError:  # pure-python fallback: correct but very slow, fine for tests
    prange = range

    def njit(*_a: object, **_k: object) -> Callable:
        return lambda f: f


if TYPE_CHECKING:
    from collections.abc import Callable

cc = sweep.cc
cm = sweep.cm
_log = sweep._log

HOLDOUT_KEYS = (
    "ghana_cocoa_holdout",
    "ghana_bg_holdout",
    "coldci_cocoa_holdout",
    "coldci_bg_holdout",
)
METRIC_KEYS = ("auroc", "auprc", "f1", "precision", "recall")
# Float noise in the stored scores: RF probabilities (float32 tree sums) reproduce only to
# ~1e-6 between the sweep and a chunked re-predict (B1 pooled rf, 2026-10-09: max 1.5e-6).
CHECK_TOL = 1e-5
CI_LEVEL = (2.5, 97.5)
SET_NAMES = ("ghana", "coldci", "all")
GROUP_KEYS = tuple(f"{k}_groups" for k in HOLDOUT_KEYS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score saved yearwindow-sweep models on more year windows (no retraining)"
    )
    p.add_argument("--run", required=True, type=Path, help="sweep run folder (read only)")
    p.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="dataset cache .npz (default: located via dataset_cache_key() from the run's "
        "run_config.json, else the sweep's argparse defaults)",
    )
    p.add_argument(
        "--windows",
        default=None,
        help="comma list of 'startyear-endyear' ranges to score (default: every window of the "
        "model's length inside the cached years)",
    )
    p.add_argument(
        "--heads",
        default=None,
        help="comma subset of {" + ",".join(cm.MODEL_KEYS) + "} (default: every head in the run)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output json (default: <run>/window_eval.json -- the run folder is often read-only)",
    )
    p.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="cluster-bootstrap replicates over H3 cells for 95%% CIs (0 = off, default 1000)",
    )
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    return p.parse_args()


def resolve_cache(run: Path, region: str, cache_arg: Path | None) -> Path:
    if cache_arg is not None:
        return cache_arg
    cfg_path = run / "run_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        # Runs since the I12 flags record the cache path and need the config-based key
        # (the flags add tags that the fields below do not cover).
        # Through remap_path, so a run folder copied from another host finds its cache.
        recorded = cc.remap_path(cfg.get("dataset_cache") or None)
        if recorded and recorded.exists():
            _log(f"Using the dataset cache recorded in {cfg_path.name}")
            return recorded
        if "dataset_cache" in cfg or "dedupe_tiles" in cfg:
            cells = None
            if cfg.get("holdout_cells_path"):
                cells = set(cc.read_holdout_cells(cfg["holdout_cells_path"])[0])
            key = sweep.dataset_cache_key_from_config(cfg, holdout_cells=cells)
            return sweep.dataset_cache_dir(cfg.get("embedding", "aef")) / f"{key}.npz"
        _log(f"Using {cfg_path.name} for the dataset cache key")
        years, holdout_frac = cfg["years"], cfg["holdout_frac"]
        forest_source, class_weight = cfg["forest_source"], cfg["class_weight"]
        ring_buffer, region = cfg["ring_buffer"], cfg["region"]
        # I10 label rules; absent from run_config.json files written before they existed.
        min_bg_ha = cfg.get("coldci_min_background_ha")
        cssvd_ho = cfg.get("score_cssvd_holdout", False)
    else:
        _log("No run_config.json -- using the sweep's argparse defaults for the cache key")
        years, holdout_frac = list(sweep.DEFAULT_YEARS), 0.20
        forest_source, class_weight, ring_buffer = "forty2020", "balanced", None
        min_bg_ha, cssvd_ho = None, False
    key = sweep.dataset_cache_key(
        years,
        holdout_frac,
        forest_source,
        class_weight,
        ring_buffer,
        region,
        coldci_min_background_ha=min_bg_ha,
        score_cssvd_holdout=cssvd_ho,
    )
    return cc.AEF_OUT_ROOT / "_dataset_cache" / f"{key}.npz"


def cache_years(cache: Path) -> list[int]:
    """Years of the cached stacks, parsed from the cache file name."""
    tag = cache.name.split("_years", 1)[1].split("_hf", 1)[0]
    return [int(v) for v in tag.split("-")]


def discover_models(run: Path, heads: set[str] | None) -> list[dict]:
    """One entry per saved model: meta.json fields + joblib path + result key."""
    found = []
    for meta_path in sorted(run.glob("model_*.meta.json")):
        meta = json.loads(meta_path.read_text())
        if heads is not None and meta["model"] not in heads:
            continue
        pipe_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".joblib"))
        found.append({**meta, "path": pipe_path})
    return found


def h3_cell_ids(groups: np.ndarray) -> np.ndarray:
    """H3 cell of each group key: the trailing '_'-token ('ghana_neg_tile_86752b137ffffff'
    -> '86752b137ffffff'), so cocoa and background samples of a cell share an id."""
    return np.array([g.rsplit("_", 1)[1] for g in groups.tolist()], dtype=object)


@njit(parallel=True, cache=False)
def _rank_metrics_kernel(
    ci: np.ndarray, y: np.ndarray, gend: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted AUROC / AUPRC per replicate. Samples are sorted by DESCENDING score;
    `gend[i]` marks the last sample of a tie group; `W[b, c]` = replicate b's weight of
    cell c, so sample i weighs W[b, ci[i]]."""
    B = W.shape[0]
    n = ci.shape[0]
    auc = np.empty(B)
    ap = np.empty(B)
    for b in prange(B):
        tp = 0.0
        fp = 0.0
        dtp = 0.0
        dfp = 0.0
        num = 0.0
        aps = 0.0
        for i in range(n):
            w = float(W[b, ci[i]])
            if y[i] == 1:
                dtp += w
            else:
                dfp += w
            if gend[i]:
                num += dfp * (tp + 0.5 * dtp)  # negatives below higher positives; ties half
                tp += dtp
                fp += dfp
                if dtp > 0.0:
                    aps += dtp * (tp / (tp + fp))  # sklearn step: dRecall * precision
                dtp = 0.0
                dfp = 0.0
        if tp > 0.0 and fp > 0.0:
            auc[b] = num / (tp * fp)
            ap[b] = aps / tp
        else:
            auc[b] = np.nan
            ap[b] = np.nan
    return auc, ap


def weighted_metrics(
    proba: np.ndarray, y: np.ndarray, cell: np.ndarray, threshold: float, W: np.ndarray
) -> dict[str, np.ndarray]:
    """{metric: (B,)} for B integer cell-weight rows `W` (B x n_cells); `cell` = integer
    cell index per sample, `y` in {0, 1}. W = ones gives the plain metrics; integer
    weights equal sklearn's metrics with sample_weight = W[b][cell]."""
    n_cells = W.shape[1]
    pred = proba >= threshold
    pos = y == 1
    tp, fp, fn = (
        W @ np.bincount(cell, weights=m, minlength=n_cells).astype(np.float64)
        for m in (pred & pos, pred & ~pos, ~pred & pos)
    )

    def ratio(
        a: np.ndarray, b: np.ndarray
    ) -> np.ndarray:  # 0 where undefined, like zero_division=0
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    out = {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }
    order = np.argsort(-proba, kind="stable")
    s_sorted = proba[order]
    gend = np.ones(len(order), dtype=np.bool_)
    gend[:-1] = s_sorted[1:] != s_sorted[:-1]
    out["auroc"], out["auprc"] = _rank_metrics_kernel(
        cell[order].astype(np.int32),
        y[order].astype(np.int8),
        gend,
        np.ascontiguousarray(W, dtype=np.int64),
    )
    return out


def draw_weights(n_cells: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """B x n_cells draw counts: each replicate draws n_cells cells with replacement."""
    draws = rng.integers(0, n_cells, size=(B, n_cells))
    return np.stack([np.bincount(row, minlength=n_cells) for row in draws]).astype(np.int64)


def ci95(x: np.ndarray) -> list[float]:
    lo, hi = np.nanpercentile(x, CI_LEVEL)
    return [float(lo), float(hi)]


class Bootstrap:
    """Cell index of every holdout sample per set (row order of metrics_for's sets: all
    cocoa, then all background) and the replicate draws, shared by all heads/evals."""

    def __init__(self, d: dict, B: int, seed: int) -> None:
        gh_c, gh_b, cd_c, cd_b = (h3_cell_ids(d[k]) for k in GROUP_KEYS)
        sets = {
            "ghana": np.concatenate([gh_c, gh_b]),
            "coldci": np.concatenate([cd_c, cd_b]),
            "all": np.concatenate([gh_c, cd_c, gh_b, cd_b]),
        }
        self.B, self.seed = B, seed
        self.cell: dict[str, np.ndarray] = {}
        self.W: dict[str, np.ndarray] = {}
        self.n_cells: dict[str, int] = {}
        for i, (name, ids) in enumerate(sets.items()):
            uniq, inv = np.unique(ids.astype(str), return_inverse=True)
            self.cell[name] = inv.astype(np.int64)
            self.n_cells[name] = len(uniq)
            self.W[name] = draw_weights(len(uniq), B, np.random.default_rng([seed, i]))

    def info(self) -> dict:
        return {"B": self.B, "seed": self.seed, "unit": "H3 cell", "n_cells": self.n_cells}


class Recorder:
    """Wraps a pipeline so the predict_proba output eval_holdout computes is kept for the
    bootstrap (predictions are made once and reused)."""

    def __init__(self, pipe: object) -> None:
        self.pipe, self.proba = pipe, None

    def predict_proba(self, X):
        out = self.pipe.predict_proba(X)
        self.proba = out[:, 1]
        return out


def attach_deltas(res: dict, reps: dict, train_key: str) -> None:
    """delta_vs_train per set for every eval key != train, from the paired replicates."""
    for ek, r in res.items():
        if ek == train_key:
            continue
        for name in SET_NAMES:
            base = res[train_key][name]
            if r[name] is None or base is None:
                continue
            r[name]["delta_vs_train"] = {
                k: {
                    "point": r[name][k] - base[k],
                    "ci95": ci95(reps[ek][name][k] - reps[train_key][name][k]),
                }
                for k in METRIC_KEYS
            }


def metrics_for(
    pipe, cols: tuple, threshold: float, label: str, boot: Bootstrap | None = None
) -> tuple[dict, dict | None]:
    """({ghana, coldci, all} eval_holdout metrics, replicates); `cols` = the four prepared
    arrays (gh cocoa, gh bg, coldci cocoa, coldci bg) already in the model's input shape.
    With `boot`, each set also gets ci95 / n_cells, and the per-set replicate arrays
    {set: {metric: (B,)}} are returned for the paired deltas (else None)."""
    gh_c, gh_b, cd_c, cd_b = cols
    _log(f"  {label}")
    sets = {
        "ghana": (gh_c, gh_b, "Ghana"),
        "coldci": (cd_c, cd_b, "COLD-CI"),
        "all": (
            np.concatenate([gh_c, cd_c], axis=0),
            np.concatenate([gh_b, cd_b], axis=0),
            "All (Ghana+COLD-CI)",
        ),
    }
    out, reps = {}, {}
    for name, (xc, xb, lbl) in sets.items():
        rec = Recorder(pipe)
        r = out[name] = sweep.eval_holdout(rec, xc, xb, threshold, lbl)
        if boot is not None and r is not None:
            y = np.concatenate([np.ones(r["n_pos"], np.int8), np.zeros(r["n_neg"], np.int8)])
            reps[name] = weighted_metrics(rec.proba, y, boot.cell[name], threshold, boot.W[name])
            r["ci95"] = {k: ci95(reps[name][k]) for k in METRIC_KEYS}
            r["n_cells"] = boot.n_cells[name]
    return out, (reps if boot is not None else None)


def prepare(d: dict, years: list[int], window: list[int], repeat: int = 1) -> tuple:
    """The four holdout arrays sliced to `window`; `repeat` stacks the slice's
    single year `repeat` times (single_year_xN probe)."""
    if repeat > 1:
        (yr,) = window
        return tuple(np.tile(sweep.year_slice(d[k], years, yr), (1, repeat)) for k in HOLDOUT_KEYS)
    return tuple(sweep.slice_window(d[k], years, window) for k in HOLDOUT_KEYS)


def compare(stored: dict | None, got: dict | None) -> float:
    """Max abs difference over the metrics; n_pos/n_neg must match exactly (inf if not)."""
    if stored is None or got is None:
        return 0.0 if stored is got else math.inf
    if stored["n_pos"] != got["n_pos"] or stored["n_neg"] != got["n_neg"]:
        return math.inf
    return max(abs(stored[k] - got[k]) for k in METRIC_KEYS)


def fmt_cell(r: dict | None) -> str:
    a = r and r["all"]
    if not a:
        return "n/a"
    ci = a.get("ci95")
    auroc = f"{a['auroc']:.3f}" + (f" [{ci['auroc'][0]:.2f},{ci['auroc'][1]:.2f}]" if ci else "")
    return f"{auroc}/{a['f1']:.3f}/{a['recall']:.3f}"


def fmt_delta(r: dict | None) -> str:
    """dAUROC and dRecall vs the train window (all set) with CIs."""
    dl = r and r["all"] and r["all"].get("delta_vs_train")
    if not dl:
        return "-"
    return " ".join(
        f"{dl[k]['point']:+.3f} [{dl[k]['ci95'][0]:+.3f},{dl[k]['ci95'][1]:+.3f}]"
        for k in ("auroc", "recall")
    )


def main() -> None:
    args = parse_args()
    run: Path = args.run
    out_path: Path = args.out or run / "window_eval.json"
    heads = set(args.heads.split(",")) if args.heads else None
    if heads is not None and not heads <= set(cm.MODEL_KEYS):
        raise SystemExit(f"--heads must be a subset of {cm.MODEL_KEYS}")

    metrics = json.loads((run / "metrics.json").read_text())
    models = discover_models(run, heads)
    if not models:
        raise SystemExit(f"no model_*.meta.json found in {run} (heads={args.heads})")
    region = models[0]["region"]
    cache = resolve_cache(run, region, args.cache)
    years = cache_years(cache)
    _log(f"Run: {run}")
    _log(f"Cache: {cache}  (years {years})")
    if not cache.exists():
        raise SystemExit(f"dataset cache not found: {cache}")

    _log("Loading the four holdout arrays ...")
    with np.load(cache, allow_pickle=True) as z:
        d = {k: z[k] for k in HOLDOUT_KEYS}
    _log("  " + "  ".join(f"{k}={d[k].shape}" for k in HOLDOUT_KEYS))
    boot = None
    if args.bootstrap > 0:
        with np.load(cache, allow_pickle=True) as z:
            missing = [k for k in GROUP_KEYS if k not in z.files]
            if missing:
                raise SystemExit(f"cache lacks {missing} -- needed for --bootstrap (use 0)")
            groups = {k: z[k] for k in GROUP_KEYS}
        for k in HOLDOUT_KEYS:
            if len(groups[k + "_groups"]) != len(d[k]):
                raise SystemExit(f"{k}_groups length != {k} length")
        boot = Bootstrap(groups, args.bootstrap, args.seed)
        _log(f"Cluster bootstrap: B={args.bootstrap} seed={args.seed} n_cells={boot.n_cells}")

    results: dict[str, dict] = {}
    checks: dict[str, dict] = {}
    failed: list[str] = []
    summary: dict[str, dict[str, dict]] = {}  # eval key -> head label -> result

    for m in models:
        mode, head, window = m["mode"], m["model"], m["years"]
        key = m["config_key"]
        label = head if mode == "concat" else f"{head}(pooled)"
        n = len(window)
        if mode == "concat":
            block = metrics["windows"].get(key)
        else:
            block = metrics.get("pooled", {}).get(key)
        if block is None:
            _log(f"WARNING: {key} not in metrics.json -- skipping")
            continue
        threshold = float(block["threshold"])
        _log(f"\n{'=' * 60}\n{key}  mode={mode} head={head} thr={threshold:.4f}\n{'=' * 60}")
        pipe = load_model(m["path"])
        res: dict[str, dict] = {}
        reps: dict[str, dict] = {}

        if mode == "concat":
            wins = [list(range(s, s + n)) for s in range(years[0], years[-1] - n + 2)]
            if args.windows:
                wins = [sweep.parse_window(w) for w in args.windows.split(",")]
                bad = [w for w in wins if len(w) != n or not set(w) <= set(years)]
                if bad:
                    raise SystemExit(f"--windows {bad} must be {n} consecutive years in {years}")
            # The check always scores the train + shifted window, requested or not.
            train_w = window
            shifted_w = sweep.later_window_same_length(window, years)
            to_run = {f"{w[0]}-{w[-1]}": w for w in wins}
            for w in (train_w, shifted_w):
                to_run.setdefault(f"{w[0]}-{w[-1]}", w)
            for wk, w in to_run.items():
                r, rp = metrics_for(pipe, prepare(d, years, w), threshold, f"window {wk}", boot)
                if w in wins:
                    res[f"window_{wk}"] = r
                    reps[f"window_{wk}"] = rp
                if wk == f"{train_w[0]}-{train_w[-1]}":
                    got = {
                        "ghana_same_window": r["ghana"],
                        "coldci_same_window": r["coldci"],
                        "all_same_window": r["all"],
                    }
                elif wk == f"{shifted_w[0]}-{shifted_w[-1]}":
                    got = {
                        "ghana_shifted_window": r["ghana"],
                        "coldci_shifted_window": r["coldci"],
                        "all_shifted_window": r["all"],
                    }
                else:
                    continue
                for field, g in got.items():
                    diff = compare(block[field], g)
                    checks.setdefault(key, {})[field] = diff
                    if diff > CHECK_TOL:
                        failed.append(f"{key}.{field} (max abs diff {diff})")
            for yr in years:
                ek = f"single_year_x{n}_{yr}"
                res[ek], reps[ek] = metrics_for(
                    pipe,
                    prepare(d, years, [yr], repeat=n),
                    threshold,
                    f"single_year_x{n} {yr}",
                    boot,
                )
            train_key = f"window_{window[0]}-{window[-1]}"
            if boot is not None and train_key in res:
                attach_deltas(res, reps, train_key)
        else:
            for yr in years:
                r, _ = metrics_for(pipe, prepare(d, years, [yr]), threshold, f"pooled {yr}", boot)
                res[f"pooled_{yr}"] = r
                stored = block["per_year"][str(yr)]
                for field in ("ghana", "coldci"):
                    diff = compare(stored[field], r[field])
                    checks.setdefault(key, {})[f"{field}_{yr}"] = diff
                    if diff > CHECK_TOL:
                        failed.append(f"{key}.{field}_{yr} (max abs diff {diff})")

        results[key] = {"head": head, "mode": mode, "threshold": threshold, "eval": res}
        for ek, r in res.items():
            summary.setdefault(ek, {})[label] = r
        del pipe

    if not any(m["mode"] == "pooled" for m in models):
        _log("\nNo pooled models in this run -- pooled_<year> scoring skipped")

    labels = list(dict.fromkeys(lbl for row in summary.values() for lbl in row))
    _log(f"\n{'=' * 100}\nSUMMARY (cells: all-AUROC / all-F1 / all-recall)\n{'=' * 100}")
    w = 36 if boot is not None else 22
    _log(f"{'eval key':<28}" + "".join(f"{lbl:>{w}}" for lbl in labels))
    for ek, row in summary.items():
        _log(f"{ek:<28}" + "".join(f"{fmt_cell(row.get(lbl)):>{w}}" for lbl in labels))
    if boot is not None:
        _log(
            f"\n{'=' * 100}\nDELTA vs train window, all set (dAUROC [CI]  dRecall [CI])\n{'=' * 100}"
        )
        _log(f"{'eval key':<28}" + "".join(f"{lbl:>{2 * w}}" for lbl in labels))
        for ek, row in summary.items():
            cells = [fmt_delta(row.get(lbl)) for lbl in labels]
            if any(c != "-" for c in cells):
                _log(f"{ek:<28}" + "".join(f"{c:>{2 * w}}" for c in cells))

    _log("\nCHECK vs metrics.json (max abs diff per stored field)")
    for key, fields in checks.items():
        _log(f"  {key}: max diff {max(fields.values()):.3g}")

    out = {
        "run": str(run),
        "cache": str(cache),
        "years": years,
        "note": "single_year_x<N> = year repeated N times fed to the N-year window model "
        "(out-of-distribution probe); thresholds fixed from metrics.json, no retraining",
        "check": {"tolerance": CHECK_TOL, "passed": not failed, "max_abs_diff": checks},
        "heads": results,
    }
    if boot is not None:
        out["bootstrap"] = boot.info()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    _log(f"\nWrote {out_path}")
    if failed:
        raise SystemExit(
            "CHECK FAILED -- recomputed scores differ from metrics.json (wrong cache or "
            "wrong slicing?): " + "; ".join(failed)
        )


if __name__ == "__main__":
    main()
