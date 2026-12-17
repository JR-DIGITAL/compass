"""X1-X4: transfer between the countries and the label ladder (experiments.yaml
rq3_transfer; table tab:rq3-transfer, figure fig:rq3-ladder).

Every model here is trained on a subset of the B1 training rows of the dataset cache, so
labels, buffers and held-out cells are those of B1 and the main difference between the
rows of the table is which rows were available for training (each subset gets its own
grouped five-fold split and its own t*; the head's random_state follows the seed as in
B1):

    civ      COLD-CI cocoa and background, CSSVD plots, and the forest and WorldCover
             blocks whose 2 km block centre lies in Côte d'Ivoire
    ghana    Ghana cocoa farms and other-land-use points, and the blocks in Ghana
    ladder   civ plus a fraction f of the Ghana label cells (H3 cells holding Ghana farms
             or points; every Ghana row of a drawn cell joins; f in --ladder, cells drawn
             with --ladder-seeds, f = 1 once); blocks centred outside both countries are
             in no subset, so the f = 1 rung is not the B1 model
    all      the B1 model of the same head (reference; reloaded, not retrained; scored in
             the same loop so every paired difference uses one set of draws)

Blocks whose centre falls in neither country (sea, neighbours) are in no regional
subset and are counted. Per model and head: grouped five-fold CV (cc.make_cv_splits on
the subset, seed 0) for the out-of-fold t* (F1-max, as in B1), then one fit on the
subset; prediction of the cached held-out pixels for the training window 2019-2021 and
the forward window 2023-2025; the matched-area threshold on the 0.01 grid from the AOI
sample at the B1 reference share of the same head (rq1_eval_summary.json
reference_shares); rq1_eval's evaluation sets (ghana, coldci, cssvd, field_sets,
map_derived) with the seed-0 draws, so detection, commission, per-class commission (X4)
and paired differences (model minus B1) are comparable with every other table.

X1 is the ghana model on the coldci and cssvd sets; X2 the 2x2 (civ and ghana models on
the ghana and coldci sets, plus the field sets and map-derived blocks); X3 the ladder on
the ghana set.

Training set-up as the run's (training_window.py): the run's dropped training classes
(--drop-train-classes, galamsey on the no-mining set-up) are left out of every subset, and
with the run's --weighting b1-shares every subset is fitted with the run's per-row source
weights renormalised over the sources present in the subset, its t* the weighted F1-max
(as the sweep's run_cv). The held-out classes of --drop-classes (default: the training
drop) are dropped before the sets, as rq1_eval --drop-classes; the --results rq1_eval
output must have dropped the same. Heads default to xgb; a head without a concat model of
the training window in --run is refused. Subset weights: CIV-only and Ghana-only get the
b1-shares weights renormalised over their sources (training_window RENORM); the ladder
rungs keep the full-set row weights of their rows, rescaled to mean 1 per class (RESTRICT),
so Ghana's weight grows with f; the f = 0 rung is config ladder_0 (the civ rows, RESTRICT
weights; rq1_paper_tables.ladder_points uses it, civ stays the RENORM row of the 2x2);
"weight_mode" per config in x2_result.json. --run and
--results are required; --seed and the head seed must be the run's (--allow-seed-override).

Writes <out>/x2_result.json, x2_summary.txt, units_<config>_<window>.parquet,
model_<config>.joblib (+ .meta.json), oof/<config>_<head>.npz (out-of-fold
probabilities, fit_config/save_oof), cost_log.json.

    uv run python scripts/x2_transfer.py [--heads xgb,lr] [--ladder 0.1,0.25,0.5]
        [--ladder-seeds 0,1,2] [--skip-ladder] [--drop-train-classes galamsey]
        [--drop-classes galamsey]
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.prepared import prep
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402
import training_window as tw  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

RUN = REPO / "data/aef/yrwindow_20261011_091359"  # old B1 (x5_distance default only)
RESULTS = REPO / "data/results/B1_aef"
AOI = REPO / "data/results/aoi_sample_aef_2019-2025.npz"
OUT = REPO / "data/results/X2_transfer"
WINDOWS = ("2019-2021", "2023-2025")
CIV_SOURCES = {"coldci", "cssvd"}
GHANA_SOURCES = {"ghana_farm", "ghana_point"}
BLOCK_SOURCES = {"forest", "worldcover"}
T0 = time.time()
RUN_HELP = (
    "sweep run folder whose models are the reference and whose run_config sets the "
    "training set-up (weighting, dropped classes, seeds); required, no default"
)
RESULTS_HELP = "rq1_eval output of --run (reference shares, drop check); required"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def row_country(units: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """'civ', 'ghana' or 'none' per training row. Labelled sources by origin; the bulk
    negative blocks by the country holding their 2 km block centre."""
    out = np.full(len(units), "none", dtype=object)
    out[np.isin(sources, list(CIV_SOURCES))] = "civ"
    out[np.isin(sources, list(GHANA_SOURCES))] = "ghana"
    is_block = np.isin(sources, list(BLOCK_SOURCES))
    keys = np.unique(units[is_block])
    geoms = {c: prep(cc.load_country_geom(c)) for c in ("civ", "gha")}
    block_country: dict[str, str] = {}
    for k in keys.tolist():
        _, i, j = k.split(":")[1].rsplit("_", 2)
        lon = (int(i) + 0.5) * cc.BLOCK_DEG
        lat = (int(j) + 0.5) * cc.BLOCK_DEG
        pt = Point(lon, lat)
        if geoms["civ"].contains(pt):
            block_country[k] = "civ"
        elif geoms["gha"].contains(pt):
            block_country[k] = "ghana"
        else:
            block_country[k] = "none"
    bc = np.array([block_country[k] for k in units[is_block].tolist()], dtype=object)
    out[is_block] = bc
    counts = {
        "blocks_total": len(keys),
        "blocks_civ": int(sum(v == "civ" for v in block_country.values())),
        "blocks_ghana": int(sum(v == "ghana" for v in block_country.values())),
        "blocks_none": int(sum(v == "none" for v in block_country.values())),
    }
    return out, counts


def ladder_cells(cells: np.ndarray, f: float, seed: int) -> set:
    """The cells of a ladder rung: round(f * len(cells)) of `cells` (unique, sorted group
    keys) drawn without replacement with the rung's generator (seed 1000 * seed +
    round(100 * f)), so every rung of a fraction and seed draws the same cells."""
    rng = np.random.default_rng(1000 * seed + round(100 * f))
    k = round(f * len(cells))
    return set(rng.choice(cells, k, replace=False).tolist())


def ladder_rung_mask(country: np.ndarray, groups: np.ndarray, chosen: set) -> np.ndarray:
    """A ladder rung's rows: the CIV rows plus every Ghana row (labels and Ghana blocks)
    whose group key is one of the drawn cells (chosen); ladder_0 is country == 'civ'."""
    return (country == "civ") | ((country == "ghana") & np.isin(groups, list(chosen)))


def make_pipe(head: str, seed: int, n_jobs: int | None = None) -> Any:
    """B1's pipeline (StandardScaler, head with class_weight balanced); the head's
    random_state follows the seed like aef_yearwindow_sweep's model_params. n_jobs caps
    the threads of rf and xgb (None keeps the registry default, -1)."""
    pipe = cc.build_pipeline(None, class_weight="balanced", model=head)
    if seed != cc.RANDOM_STATE:
        pipe.set_params(clf__random_state=seed)
    if n_jobs is not None and head in ("rf", "xgb"):
        pipe.set_params(clf__n_jobs=n_jobs)
    return pipe


def fit_pipe(pipe: Any, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None) -> Any:
    """pipe.fit, with per-row weights for the head only (they multiply with the balanced
    class weights inside the head, compass_models.balanced_row_weights / sklearn)."""
    if sample_weight is None:
        return pipe.fit(X, y)
    return pipe.fit(X, y, clf__sample_weight=sample_weight)


LEAN_CHUNK = 1 << 20  # rows per batch of the lean xgb path (1.5 GB at 384 float32 dims)


_PEAK_BEFORE_RESET = 0.0  # process peak (GiB) before the last reset_step_peak


def _proc_rss() -> tuple[float | None, float | None]:
    """(VmRSS, VmHWM) of this process in GiB (Linux /proc)."""
    try:
        vals = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0]) / 2**20
        return vals.get("VmRSS"), vals.get("VmHWM")
    except OSError:
        return None, None


def rss_gib() -> tuple[float | None, float | None]:
    """(current, peak) resident set size of this process in GiB; the peak is the
    process peak, also across reset_step_peak calls."""
    rss, hwm = _proc_rss()
    return rss, None if hwm is None else max(hwm, _PEAK_BEFORE_RESET)


def reset_step_peak() -> None:
    """Start a new step peak: VmHWM is reset to the current RSS (/proc/self/clear_refs
    5), the process peak so far is kept for rss_gib."""
    global _PEAK_BEFORE_RESET
    _, peak = rss_gib()
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return
    _PEAK_BEFORE_RESET = max(_PEAK_BEFORE_RESET, peak or 0.0)


def _rss_note() -> str:
    """RSS now and the peak since the last reset_step_peak (VmHWM)."""
    rss, step = _proc_rss()
    return f"RSS {fmt(rss)} GiB, step peak {fmt(step)} GiB"


def _row_batches(n: int, idx: np.ndarray | None, chunk: int) -> Iterator[slice | np.ndarray]:
    """Row selectors of `chunk` rows: slices of range(n) (idx None: views, no copy) or
    consecutive pieces of idx (in its order)."""
    if idx is None:
        for s in range(0, n, chunk):
            yield slice(s, min(s + chunk, n))
    else:
        for s in range(0, len(idx), chunk):
            yield idx[s : s + chunk]


def _xgb_row_iter(
    X: np.ndarray, y: np.ndarray, w: np.ndarray | None, idx: np.ndarray | None, chunk: int
) -> Any:
    """xgboost.DataIter over the rows idx of X (all rows when None) in batches of chunk
    rows, with labels y and weights w aligned to those rows (len(idx) or len(X)): the
    QuantileDMatrix is built from these batches, so no fold-sized copy of X exists."""
    import xgboost as xgb

    class RowIter(xgb.DataIter):
        def __init__(self) -> None:
            self._sel = list(_row_batches(len(X), idx, chunk))
            self._pos = 0  # row offset into y/w (they hold the selected rows only)
            self._k = 0
            super().__init__(release_data=True)

        def next(self, input_data: Any) -> bool:
            if self._k == len(self._sel):
                return False
            sel = self._sel[self._k]
            n = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel)
            part = slice(self._pos, self._pos + n)
            input_data(
                data=np.asarray(X[sel], dtype=np.float32),
                label=y[part],
                weight=None if w is None else w[part],
            )
            self._pos += n
            self._k += 1
            return True

        def reset(self) -> None:
            self._pos = 0
            self._k = 0

    return RowIter()


def fit_xgb_lean(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    seed: int,
    n_jobs: int | None,
    idx: np.ndarray | None = None,
    chunk: int | None = None,
) -> Any:
    """The xgb head of make_pipe fitted on the rows idx of X (all rows when None)
    without a copy of them and without the StandardScaler: a QuantileDMatrix is built
    from row batches of X (_xgb_row_iter), then xgboost.train with the XGBClassifier
    parameters of compass_models.XGBClassifierSafe (class_weight balanced multiplied
    into sample_weight, as its fit). Tree splits are invariant to the scaler's per-feature
    affine map, so this differs from fit_pipe only by the histogram cuts (computed on
    raw instead of scaled values, batch by batch). y and sample_weight are full length
    (len(X)). Returns Pipeline([("clf", head)]): predict_proba takes raw features."""
    import xgboost as xgb
    from compass_models import balanced_row_weights
    from sklearn.pipeline import Pipeline

    chunk = chunk or LEAN_CHUNK
    head = make_pipe("xgb", seed, n_jobs).named_steps["clf"]
    y_sel = y if idx is None else y[idx]
    classes, y_enc = np.unique(np.asarray(y_sel), return_inverse=True)
    if len(classes) != 2:
        raise ValueError(f"lean xgb: {len(classes)} classes in the fit rows, needs 2")
    sw = None if sample_weight is None else (sample_weight if idx is None else sample_weight[idx])
    wt = balanced_row_weights(y_enc, head.class_weight, sw)
    clf = xgb.XGBClassifier(
        n_estimators=head.n_estimators,
        learning_rate=head.learning_rate,
        max_depth=head.max_depth,
        subsample=head.subsample,
        colsample_bytree=head.colsample_bytree,
        tree_method=head.tree_method,
        eval_metric=head.eval_metric,
        n_jobs=head.n_jobs,
        random_state=head.random_state,
    )
    params = {k: v for k, v in clf.get_xgb_params().items() if v is not None}
    params["objective"] = "binary:logistic"
    it = _xgb_row_iter(X, y_enc.astype(np.float32), wt, idx, chunk)
    dm = xgb.QuantileDMatrix(it, missing=np.nan, nthread=head.n_jobs)
    del it, wt, y_enc, sw
    booster = xgb.train(params, dm, num_boost_round=head.n_estimators)
    del dm
    gc.collect()
    clf.load_model(bytearray(booster.save_raw("ubj")))
    del booster
    head.classes_ = classes
    head.n_features_in_ = X.shape[1]
    head._xgb_ = clf
    return Pipeline([("clf", head)])


def predict_rows(pipe: Any, X: np.ndarray, idx: np.ndarray, chunk: int | None = None) -> np.ndarray:
    """P(class 1) for the rows idx of X, batch by batch (no copy of all of X[idx])."""
    chunk = chunk or LEAN_CHUNK
    out = np.empty(len(idx), dtype=np.float32)
    for s in range(0, len(idx), chunk):
        out[s : s + chunk] = pipe.predict_proba(X[idx[s : s + chunk]])[:, 1]
    return out


def select_threshold_f1(p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None) -> float:
    """t* = argmax F1 on the out-of-fold probabilities (cc.select_threshold); with
    sample_weight the weighted F1 (the same per-row weights as the fit, without the class
    weights, as the unweighted t* ignores them too)."""
    if sample_weight is None:
        return float(cc.select_threshold(p, y, "f1"))
    prec, rec, thr = precision_recall_curve(y, p, sample_weight=sample_weight)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0.0)
    return float(thr[int(np.argmax(f1[:-1]))])


def save_oof(
    path: Path,
    oof: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    groups: np.ndarray,
    fold: np.ndarray,
    sources: np.ndarray | None,
    t_star: float,
) -> Path:
    """The out-of-fold probabilities of one config: oof (float32), y (int8), weights
    (the fit's per-row weights; empty when unweighted), groups (CV group keys), fold (the
    test fold of each row), source (row source; empty when not given) and the logged
    t_star, for an operating threshold set later (no threshold is computed here)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        oof=np.asarray(oof, np.float32),
        y=np.asarray(y, np.int8),
        weights=np.zeros(0) if weights is None else np.asarray(weights, np.float64),
        groups=np.asarray(groups).astype(str),
        fold=np.asarray(fold, np.int8),
        source=np.zeros(0, str) if sources is None else np.asarray(sources).astype(str),
        t_star=np.float64(t_star),
    )
    return path


def fit_config(
    name: str,
    head: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    cost: Any,
    out: Path,
    sample_weight: np.ndarray | None = None,
    n_jobs: int | None = None,
    head_seed: int | None = None,
    oof_dir: Path | None = None,
    sources: np.ndarray | None = None,
    lean: bool = False,
    mem_log: bool = False,
) -> tuple[Any, dict]:
    """Grouped five-fold CV for the OOF t* (F1-max; weighted F1 with sample_weight),
    then one fit on all rows; the model is written to out. sample_weight (per row,
    multiplied with the balanced class weights) and n_jobs (rf/xgb threads) default to
    B1's behaviour. seed draws the folds; head_seed (default: seed) is the head's
    random_state, as the sweep's --seed and --head-seed. With oof_dir the out-of-fold
    probabilities are saved (save_oof) so an operating threshold can be set later.

    lean (xgb only; other heads ignore it): every fit by fit_xgb_lean (no scaler, no
    X[tr] or X copy; QuantileDMatrix from row batches) and the OOF and fold predictions
    in batches (predict_rows). Folds, weights, t* and the OOF file are as without it;
    probabilities differ only by the histogram cuts. Peak memory per fit about X plus
    0.7 x the fit rows' features (the QuantileDMatrix: ~0.6 x resident, ~0.7 x while it
    is built) plus ~3 GiB (one chunk copy, float64 weights, int64 class inverse), instead
    of X plus about 2.8 x (folds) to 3.5 x (refit). mem_log logs RSS after each fold and
    fit step."""
    lean = lean and head == "xgb"
    sw = sample_weight
    hs = seed if head_seed is None else head_seed
    splits = cc.make_cv_splits(y, groups, "grouped", seed=seed)
    oof = np.full(len(y), np.nan, dtype=np.float32)
    fold = np.full(len(y), -1, dtype=np.int8)
    with cost.stage(f"cv:{name}:{head}", n_pixels=len(y), n_dims=X.shape[1]):
        for k, (tr, te) in enumerate(splits):
            if mem_log:
                reset_step_peak()
            if lean:
                pipe = fit_xgb_lean(X, y, sw, hs, n_jobs, idx=tr)
                if mem_log:
                    _log(f"    [{name} {head}] fold {k} fit: {_rss_note()}")
                if mem_log:
                    reset_step_peak()
                oof[te] = predict_rows(pipe, X, te)
            else:
                pipe = make_pipe(head, hs, n_jobs)
                fit_pipe(pipe, X[tr], y[tr], None if sw is None else sw[tr])
                if mem_log:
                    _log(f"    [{name} {head}] fold {k} fit: {_rss_note()}")
                    reset_step_peak()
                oof[te] = pipe.predict_proba(X[te])[:, 1]
            fold[te] = k
            del pipe
            gc.collect()
            auc = roc_auc_score(y[te], oof[te]) if len(np.unique(y[te])) == 2 else float("nan")
            extra = f", predict {_rss_note()}" if mem_log else ""
            _log(f"    [{name} {head}] fold {k}: AUROC {auc:.4f} n={len(te):,}{extra}")
    n_splits = len(splits)
    del splits
    t_star = select_threshold_f1(oof, y, sw)
    cv = {
        "auroc_oof": float(roc_auc_score(y, oof)),
        "auprc_oof": float(average_precision_score(y, oof)),
        "f1_oof_at_t_star": float(f1_score(y, oof >= t_star)),
        "n_splits": n_splits,
    }
    if sw is not None:
        cv["auroc_oof_weighted"] = float(roc_auc_score(y, oof, sample_weight=sw))
        cv["f1_oof_at_t_star_weighted"] = float(f1_score(y, oof >= t_star, sample_weight=sw))
    if mem_log:
        reset_step_peak()
    with cost.stage(f"fit:{name}:{head}", n_pixels=len(y), n_dims=X.shape[1]):
        if lean:
            pipe = fit_xgb_lean(X, y, sw, hs, n_jobs)
        else:
            pipe = make_pipe(head, hs, n_jobs)
            fit_pipe(pipe, X, y, sw)
    if mem_log:
        _log(f"  [{name} {head}] final fit: {_rss_note()}")
    oof_path = None
    if oof_dir is not None:
        oof_path = save_oof(oof_dir / f"{name}_{head}.npz", oof, y, sw, groups, fold, sources,
                            t_star)  # fmt: skip
    path = out / f"model_{name}_{head}.joblib"
    joblib.dump(pipe, path)
    info = {
        "t_star": t_star,
        "cv": cv,
        "model_path": str(path),
        "n_rows": len(y),
        "pos_frac": float(y.mean()),
        "head_seed": hs,
        "lean_xgb": lean,
        "scaler": not lean,
        "oof_path": None if oof_path is None else str(oof_path),
    }
    path.with_suffix(".meta.json").write_text(
        json.dumps({"config": name, "head": head, **info}, indent=1)
    )
    _log(
        f"  [{name} {head}] OOF AUROC {cv['auroc_oof']:.4f}, t*={t_star:.3f} ({time.time() - T0:.0f}s)"
    )
    return pipe, info


def load_training(
    cache: Path, years: list[int], train: list[int], max_rows: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """B1 training rows of the cache sliced to the training window: X_w (N, D), units,
    sources, groups, y (1 cocoa). --max-rows subsamples for quick tests. Loads every
    year of both stacks (l_labels.py only); the scripts on the no-mining set-up use
    training_window.load_training_rows (memory map, drop, weights)."""
    with np.load(cache, allow_pickle=True) as z:
        n_cocoa = int(z["cocoa_stack"].shape[0])
        X_raw = np.concatenate([z["cocoa_stack"], z["background_stack"]], axis=0)
        units, sources, groups = z["units"], z["sources"], z["groups"]
    y = np.zeros(len(units), dtype=np.int8)
    y[:n_cocoa] = 1
    if max_rows and max_rows < len(y):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(y), max_rows, replace=False))
        X_raw, units, sources, groups, y = (a[keep] for a in (X_raw, units, sources, groups, y))
    X_w = np.asarray(rq1_eval.sweep.slice_window(X_raw, years, train), dtype=np.float32)
    return X_w, units, sources, groups, y


def b1_reference_models(
    run: Path, results: Path, heads: list[str], train: list[int], n_rows: int
) -> dict[str, dict]:
    """The B1 concat model of every head, reloaded, as config 'all' (reference)."""
    b1 = {
        m["model"]: m
        for m in rq1_eval.awe.discover_models(run, set(heads))
        if m["mode"] == "concat" and list(m["years"]) == train
    }
    out = {}
    for head in heads:
        if head not in b1:
            raise SystemExit(f"no B1 concat {head} model on {train}")
        cfg = b1[head]["config_key"]
        doc = json.loads((results / cfg / "window_2019-2021.json").read_text())
        out[f"all:{head}"] = {
            "pipe": joblib.load(b1[head]["path"]),
            "meta": {
                "subset": "all",
                "config": "all",
                "head": head,
                "b1_config_key": cfg,
                "t_star": float(doc["thresholds"]["own_t_star"]),
                "n_rows": n_rows,
                "cv": None,
            },
        }
    return out


def score_configs(
    models: dict[str, dict],
    hold: Any,
    sets: dict[str, Any],
    aoi: Any,
    ref_shares: dict[str, dict],
    grid: float,
    cost: Any,
    out: Path,
    years: list[int],
    chunk: int,
    windows: tuple[str, ...] = WINDOWS,
    on_eval: Any = None,
) -> tuple[dict[str, Any], dict[tuple[str, str, str, str], ce.Evaluation]]:
    """Every model on every window: held-out probabilities, own t* and matched-area
    threshold (AOI sample at the B1 reference share of the head), rq1_eval's sets with
    their draws, a units parquet per model and window. Returns the per-config results
    and the Evaluations (for paired deltas). on_eval(ev, set, proba), when given, may add
    metric blocks to each Evaluation in place before it is stored (u1_yearly_update)."""
    used = {k for s in sets.values() for k in s.keys}  # only the arrays the sets score
    comps = [k for k in rq1_eval.COMPONENTS if k in hold.X and k in used]
    configs: dict[str, Any] = {}
    evals: dict[tuple[str, str, str, str], ce.Evaluation] = {}
    for key, mdl in models.items():
        name, head = key.split(":")
        pipe, meta = mdl["pipe"], mdl["meta"]
        cres: dict[str, Any] = {
            **{k: v for k, v in meta.items() if k != "model_path"},
            "model_path": meta.get("model_path"),
            "windows": {},
        }
        for w in windows:
            a, b = (int(x) for x in w.split("-"))
            inp = rq1_eval.window_input(list(range(a, b + 1)))
            with cost.stage(
                f"predict:{name}:{head}:{w}", n_pixels=sum(len(hold.X[k]) for k in comps)
            ):
                pb = {k: rq1_eval.predict(pipe, hold.X[k], years, inp, chunk) for k in comps}
                sample, _ = aoi.proba(f"{name}_{head}", inp, pipe, chunk)
            share_t = float(ce.mapped_share(sample, meta["t_star"]))
            t_m, share_m = ce.threshold_for_share(sample, ref_shares[head]["share"], step=grid)
            thr = {"own_t_star": meta["t_star"], "matched_area": float(t_m)}
            wres: dict[str, Any] = {
                "thresholds": thr,
                "mapped_share": {"own_t_star": share_t, "matched_area": float(share_m)},
                "sets": {},
            }
            rows = []
            for sname, s in sets.items():
                p = np.concatenate([pb[k] for k in s.keys])
                if getattr(s, "pixel_mask", None) is not None:  # a pixel subset of the keys
                    p = p[s.pixel_mask]
                ev = ce.evaluate(
                    s.es,
                    p,
                    s.draws,
                    thr,
                    mean_primary_sources=rq1_eval.MEAN_PRIMARY_SOURCES,
                    wilson=s.small_set,
                )
                if on_eval is not None:
                    on_eval(ev, s, p)
                evals[(name, head, w, sname)] = ev
                wres["sets"][sname] = {"summary": ev.summary}
                agg = ce.aggregate_units(s.es, p, thr["own_t_star"])
                agg_m = ce.aggregate_units(s.es, p, thr["matched_area"])
                by_mean = np.isin(s.es.unit_source, list(rq1_eval.MEAN_PRIMARY_SOURCES))
                rows.append(
                    pd.DataFrame(
                        {
                            "set": sname,
                            **dict(agg.items()),
                            "vote_matched_area": agg_m["vote"],
                            "primary_own_t_star": np.where(
                                by_mean, agg["mean_prob"] >= thr["own_t_star"], agg["vote"]
                            ),
                            "primary_matched_area": np.where(
                                by_mean, agg_m["mean_prob"] >= thr["matched_area"], agg_m["vote"]
                            ),
                        }
                    )
                )
            pd.concat(rows, ignore_index=True).to_parquet(
                out / f"units_{name}_{head}_{w}.parquet", index=False
            )
            cres["windows"][w] = wres
            fs = wres["sets"].get("ghana", {}).get("summary", {})
            lvl = fs.get("primary_level", "unit_vote")
            det = fs.get("operating_points", {}).get("own_t_star", {}).get(lvl, {}).get("point", {})
            _log(
                f"  {name} {head} {w}: t*={thr['own_t_star']:.3f} matched={thr['matched_area']:.2f} "
                f"share {share_t:.3f}; ghana recall {fmt(det.get('recall'))} fpr {fmt(det.get('fpr'))}"
            )
        configs[key] = cres
    return configs, evals


def add_deltas(
    configs: dict[str, Any],
    evals: dict[tuple[str, str, str, str], ce.Evaluation],
    sets: dict[str, Any],
    reference: str = "all",
    windows: tuple[str, ...] = WINDOWS,
) -> None:
    """Paired deltas (config minus the reference config of the same head) per window and set."""
    for key, cres in configs.items():
        name, head = key.split(":")
        if name == reference:
            continue
        for w in windows:
            for sname in sets:
                a_ev = evals.get((name, head, w, sname))
                b_ev = evals.get((reference, head, w, sname))
                if a_ev is None or b_ev is None:
                    continue
                cres["windows"][w]["sets"][sname][f"delta_vs_{reference}"] = ce.paired_delta(
                    a_ev, b_ev, on_missing="drop"
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help=RUN_HELP)
    ap.add_argument("--results", type=Path, required=True, help=RESULTS_HELP)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--aoi-sample", type=Path, default=AOI)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--heads", default="xgb,lr")
    ap.add_argument(
        "--drop-train-classes",
        default=None,
        help="check only: must equal the run's dropped training classes (default: the run's)",
    )
    ap.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes dropped before the sets (rq1_eval names; default: the "
        "training drop; 'none' keeps every class)",
    )
    ap.add_argument("--subsets", default="civ,ghana")
    ap.add_argument("--ladder", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--ladder-seeds", default="0,1,2")
    ap.add_argument("--skip-ladder", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="CV folds and draws; = the run's")
    ap.add_argument(
        "--head-seed", type=int, default=None, help="head random_state (default: the run's)"
    )
    ap.add_argument(
        "--allow-seed-override",
        action="store_true",
        help="fit with --seed/--head-seed other than the run's",
    )
    ap.add_argument(
        "--lean",
        action="store_true",
        help="fit xgb by fit_xgb_lean (no scaler, no fold copies; as u1_yearly_update)",
    )
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument(
        "--max-rows", type=int, default=None, help="subsample the training rows (quick test only)"
    )
    args = ap.parse_args()
    heads = args.heads.split(",")
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = cc.remap_path(args.cache) or cc.remap_path(run_cfg["dataset_cache"])
    years = [int(y) for y in run_cfg["years"]]
    train = [int(y) for y in run_cfg["windows"][0].split("-")]
    train = list(range(train[0], train[-1] + 1))
    setup = tw.setup_from_run(run_cfg, args.drop_train_classes, cache)
    _, head_seed = tw.resolve_seeds(run_cfg, args.seed, args.head_seed, args.allow_seed_override)
    dropped = tw.eval_drop(args.drop_classes, setup)
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    tw.check_heads(args.run, heads, train, summary)
    tw.check_results_drop(summary, dropped, str(args.results))
    ref_shares = summary["reference_shares"]
    grid = float(ref_shares[heads[0]].get("grid", 0.01))
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="X2 transfer", run=str(args.run), cache=str(cache))

    _log(f"Loading the training rows of the cache (set-up {setup.record()}) ...")
    with cost.stage("load_training"):
        rows = tw.load_training_rows(
            cache, years, train, setup, args.chunk, max_rows=args.max_rows, seed=args.seed
        )
    X_w, units, sources, groups, y = rows.X, rows.units, rows.sources, rows.groups, rows.y
    country, block_counts = row_country(units, sources)
    _log(
        f"rows per country {dict(zip(*np.unique(country, return_counts=True), strict=True))}; blocks {block_counts}"
    )

    def subset_info(mask: np.ndarray) -> dict:
        return {
            "n_rows": int(mask.sum()),
            "n_pos": int(y[mask].sum()),
            "n_units_by_source": {
                s: len(np.unique(units[mask & (sources == s)])) for s in np.unique(sources[mask])
            },
            "n_cells": len(np.unique(groups[mask])),
        }

    configs: list[tuple[str, np.ndarray, dict]] = []
    for sub in args.subsets.split(","):
        # "both": every training row with the run's source weights (RENORM over all
        # sources = the B1 weights), i.e. the B1 model refitted on the lean path; used to
        # measure the time and peak memory of the map classifier's fit
        m = np.ones(len(country), dtype=bool) if sub == "both" else country == sub
        configs.append((sub, m, {"subset": sub, "weight_mode": tw.RENORM}))
    # ladder rungs draw Ghana LABEL cells (cells holding Ghana farms or points); a rung adds
    # every Ghana row (labels and blocks) of the drawn cells to the CIV rows
    ghana_cells = np.unique(groups[np.isin(sources, list(GHANA_SOURCES))])
    if not args.skip_ladder:
        # f = 0: the civ rows with the rungs' weight mode (civ itself, RENORM, is the
        # 2x2 country row; on the map-derived blocks the two modes differ)
        configs.append(
            (
                "ladder_0",
                country == "civ",
                {
                    "subset": "ladder",
                    "ghana_cell_fraction": 0.0,
                    "ghana_cells": 0,
                    "ghana_cells_total": len(ghana_cells),
                    "cell_seed": None,
                    "weight_mode": tw.RESTRICT,
                },
            )
        )
        for f in (float(x) for x in args.ladder.split(",")):
            seeds = [int(x) for x in args.ladder_seeds.split(",")]
            if f >= 1.0:
                seeds = seeds[:1]  # every cell: one rung
            for s in seeds:
                chosen = ladder_cells(ghana_cells, f, s)
                k = len(chosen)
                m = ladder_rung_mask(country, groups, chosen)
                configs.append(
                    (
                        f"ladder_{round(100 * f)}_s{s}",
                        m,
                        {
                            "subset": "ladder",
                            "ghana_cell_fraction": f,
                            "ghana_cells": k,
                            "ghana_cells_total": len(ghana_cells),
                            "cell_seed": s,
                            "weight_mode": tw.RESTRICT,
                        },
                    )
                )

    models: dict[str, dict] = {}
    for name, mask, meta in configs:
        info = subset_info(mask)
        _log(
            f"config {name}: {info['n_rows']:,} rows, {info['n_pos']:,} cocoa, {info['n_cells']:,} cells"
        )
        w = rows.weights(mask, meta["weight_mode"])
        if w is None:
            meta = {**meta, "weight_mode": None}
        for head in heads:
            full = bool(mask.all())  # "both": no copy of the training rows
            pipe, finfo = fit_config(
                name, head, X_w if full else X_w[mask], y if full else y[mask],
                groups if full else groups[mask], args.seed, cost, args.out, w,
                head_seed=head_seed, oof_dir=args.out / "oof",
                sources=sources if full else sources[mask], lean=args.lean,
            )  # fmt: skip
            models[f"{name}:{head}"] = {
                "pipe": pipe,
                "meta": {**meta, **info, **finfo, "config": name, "head": head},
            }
    del X_w
    rows.X = None  # the training rows are not needed for scoring

    models.update(b1_reference_models(args.run, args.results, heads, train, len(y)))

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    class_drop = tw.drop_holdout(hold, dropped, args.chunk)
    sets, skipped, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    aoi = rq1_eval.AoiSample(args.aoi_sample)

    result: dict[str, Any] = {
        **tw.provenance(rows, dropped, class_drop),
        "git_hash": _git_hash(),
        "b1_run": str(args.run),
        "cache": str(cache),
        "training_window": train,
        "windows": list(WINDOWS),
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "block_country_counts": block_counts,
        "rows_by_country": {
            k: int(v) for k, v in zip(*np.unique(country, return_counts=True), strict=True)
        },
        "reference_shares": {h: ref_shares[h] for h in heads},
        "skipped_sets": skipped,
        "configs": {},
    }
    result["configs"], evals = score_configs(
        models, hold, sets, aoi, ref_shares, grid, cost, args.out, years, args.chunk
    )
    add_deltas(result["configs"], evals, sets)
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "x2_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    lines = [f"X2 transfer: configs {sorted(result['configs'])}"]
    for key, cres in result["configs"].items():
        for w in WINDOWS:
            parts = []
            for sname in ("ghana", "coldci", "cssvd", "field_sets", "map_derived"):
                s = cres["windows"][w]["sets"].get(sname)
                if not s:
                    continue
                sm = s["summary"]
                lvl = sm.get("primary_level", "unit_vote")
                op = sm["operating_points"]["own_t_star"][lvl]["point"]
                parts.append(f"{sname} R {fmt(op.get('recall'))} FPR {fmt(op.get('fpr'))}")
            lines.append(f"  {key:22s} {w}: " + " | ".join(parts))
    (args.out / "x2_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
