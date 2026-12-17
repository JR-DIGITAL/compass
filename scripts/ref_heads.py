"""Reference heads on the no-mining G set-up (paper reviewer pre-emption, 2026-11-05): a tuned
logistic regression and a kNN baseline, fitted on the training rows of a G run and scored
exactly like the main heads (same held-out units, same bootstrap draws, paired with them).

    lrtuned  StandardScaler, LogisticRegression (lbfgs, class_weight balanced, the run's
             b1-shares row weights, as the main lr head), C in --lr-grid.
    knn      evaluation baseline only, declared in advance NOT eligible as map head. The
             score of a pixel is the distance-weighted share of cocoa among its k nearest
             reference rows (weight 1 / (cosine distance + 1e-6)), k in --k-grid. Cosine
             distance on the raw vectors for AEF (the int8 values q; unit norm per year
             only with --dequantise-aef), standardised then
             cosine for TESSERA and OlmoEarth (--knn-standardise auto). The reference set is
             class-balanced (as many background as cocoa rows), at most --knn-max-ref rows,
             drawn with --seed; within each class the rows per source follow the run's
             reference shares (adjusted for the training drop, renormalised over the
             sources present), so the b1-shares weighting is carried by the sampling. The
             largest class size that keeps every source's share is used, capped at
             --knn-max-ref / 2. Neighbours by exact brute force in torch on the GPU
             (query batches from half the free GPU memory, or --knn-mem-gb); the CPU is
             refused at full scale (days) unless --max-rows or --allow-cpu-knn. Exact
             similarity ties are broken in torch.topk order (not guaranteed stable on the
             GPU). Nodata rows (an all-zero year block, AEF) never enter a reference set
             and are scored 0.5, the no-information score of the balanced reference (the
             evaluation refuses NaN; counted in the config; GH's held-out sets hold none).

    mlp      comparison classifier, declared in advance NOT eligible as map head (revision
             triage Q9, 2026-11-24): StandardScaler, compass_models.TorchMLPClassifier with
             the Ball-style setting of mlp_tune.py (branch mlp-tuning, b701ebd; chosen there
             by CV on training pixels only): 2 x 256, dropout 0.5, weight decay 1e-2,
             learning rate 1e-3, batch 1024, early stopping on whole groups (the run's H3
             cells, 10% of the rows), class_weight balanced and the run's b1-shares row
             weights, as the main heads. No grid: one setting, CV only for the OOF scores
             (t*) and the CV AUROC. Needs CUDA at full scale (--allow-cpu-mlp otherwise).

--dequantise-aef (AEF runs only; heads lr, knn and mlp): the reference heads see the
dequantised AEF embedding e = sign(q) (|q| / 127.5)^2 instead of the int8 values q the main
heads use (triage Q14). The training rows are transformed once; every reference head used for
scoring gets aef_dequantise in front (a FunctionTransformer step in the saved lr and mlp
pipelines, the DequantisedInput wrapper around the kNN head), so held-out and AOI scoring
see the same input. For kNN the dequantisation comes before the optional standardisation
and the L2 normalisation of KNNHead._prep, so the cosine works on e (each 64-d year block
of e has about unit length, up to quantisation; the 192-d vector is then normalised as a
whole). The paired heads of the run keep their q input. All-zero (nodata) rows stay zero,
so the kNN nodata rule is unchanged.

Grid choice (lr and knn): mean over the run's own spatial H3 CV folds (cc.make_cv_splits,
"grouped", --seed, on the kept training rows of the training window, the sweep's split) of
the per-fold AUROC weighted with the run's b1-shares row weights (unweighted AUROC
recorded too); ties go to the first grid value. Inner CV only: the held-out sets are never
seen. For kNN each fold's reference set is drawn from its training folds as above. The
out-of-fold scores of the chosen value give t* (weighted F1-max, x2_transfer
.select_threshold_f1, as the sweep's run_cv); then lrtuned is refitted on the full training
window with the chosen C and kNN gets its reference set from the full training window.

Scoring (x2_transfer.score_configs, as l_ablation and x2): rq1_eval's held-out sets of the
cache with --drop-classes (default: the training drop, galamsey on G) and the --results
draws (n_draws and seed of its summary), on the training window 2019-2021 and the forward
window 2023-2025, at own t* and at the matched-area threshold; mapped_share.own_t_star is
taken at t* on the 0.01 map grid, as rq1_eval writes it. The matched share is the
head's own mapped share at t* (on the 0.01 map grid) on the training window of the AOI
sample, as rq1_eval's "from this run" share (--matched-share own, default), or the share of
a head of --results (--matched-share xgb; use it with a GS output, whose shares are fixed).
The run's own models of --pair-heads (default xgb,lr) are reloaded and scored in the same
loop (config "all"; their numbers reproduce --results), and every reference head gets the
paired differences delta_vs_all_<head> (reference head minus the run's head, same draws).

GH pairing: --results GH_<product> (own units). GS pairing: --units-from with the same
folders as the GS output (the held-out units every product kept; checked by the sha256 of
the unit ids against its units_restriction) and --results GS_<product> (its fixed shares;
--pair-heads xgb, --matched-share xgb; --matched-share own is refused with --units-from).

Refuses: a run that is not the G set-up (b1-shares weighting with dropped training classes,
spec_b1; the old B1 runs are unweighted), a cache that is not the run's, an rq1_eval output
of another run or another drop, an AOI sample other than the one --results used, seeds other
than the run's (--allow-seed-override).

Writes <out>/ref_heads_result.json (config: chosen C and k, CV scores per grid value, rows,
reference-set composition; per head and window the rq1_eval-style set summaries and the
paired deltas), ref_heads_summary.txt, units_ref_<head>_<window>.parquet (and
units_all_<head>_<window>.parquet of the paired heads), model_ref_lrtuned.joblib (+
.meta.json), knn_reference_rows.npz (row indices into the kept training rows), cost_log.json.

Memory (RSS logged per stage): the kept training rows X of the training window (float32,
memory-mapped stacks, only the window's years read; AEF 21.4 M x 192 ~16 GB, OlmoEarth
128-d x 3 years ~33 GB, plus ~5 GB of unit metadata) stay in RAM. The LR CV fits the scaler
by partial_fit over row chunks and fills the standardised training fold straight into one
float64 array (lbfgs works in float64; sklearn then makes no copy), shared by the C values,
plus the float32 standardised test fold: ~2.8 X, AEF ~50 GB, OlmoEarth ~97 GB with the
metadata.
The final refit holds X plus one float64 copy of every row: AEF ~55 GB, OlmoEarth ~105 GB
with the metadata, the peak of the run. (Pipeline.fit on X would add a float32 scaled copy:
AEF ~65-70 GB, OlmoEarth ~135-140 GB.) kNN holds its reference set (<= 2 M rows) and one
query batch of similarities.

    uv run python scripts/ref_heads.py --run <G run> --results <GH_product> --cache <npz> \\
        --aoi-sample <aoi npz> --out data/results/REF_<product> [--heads lr,knn] \\
        [--max-rows 200000 for a smoke run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import compass_models  # noqa: E402
import rq1_eval  # noqa: E402
import training_window as tw  # noqa: E402
import x2_transfer as xt  # noqa: E402

LR_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
K_GRID = (5, 10, 20, 50)
HEADS = ("lr", "knn", "mlp")
HEAD_NAME = {"lr": "lrtuned", "knn": "knn", "mlp": "mlp"}  # head names in keys and parquets
# mlp_tune.py BALL_STYLE (b701ebd); es_split "groups" = fit(groups=...) below
MLP_PARAMS = {
    "n_hidden_layers": 2,
    "hidden_dim": 256,
    "dropout": 0.5,
    "weight_decay": 1e-2,
    "learning_rate": 1e-3,
    "batch_size": 1024,
}
MLP_SETTING = "ball_style"
CONFIG = "ref"
REFERENCE = "all"  # x2_transfer.b1_reference_models' config name
EPS = 1e-6
LR_MAX_ITER = 2000  # as compass_models._build_lr without PCA
NODATA_SCORE = 0.5  # kNN score of a nodata row (balanced reference: no information)
T0 = time.time()
_log = xt._log


@contextmanager
def stage(cost: Any, name: str, **kw: Any) -> Iterator[Any]:
    """cost.stage plus a log line with the RSS at its end."""
    with cost.stage(name, **kw) as st:
        yield st
    _log(f"  stage {name} done ({rss_text()})")


def rss_text() -> str:
    """Current and peak RSS of this process, for the stage logs."""
    cur = compass_cost._current_rss_mib()
    peak = compass_cost._peak_rss_mib()
    return (
        f"RSS {cur / 1024:.1f} GB, peak {peak / 1024:.1f} GB"
        if cur
        else f"peak RSS {peak / 1024:.1f} GB"
    )


# ---------------------------------------------------------------------------- checks


def refuse_run(run_cfg: dict) -> None:
    """Only the no-mining G set-up: b1-shares weighting, dropped training classes, the
    B1 spec. The old B1 runs (unweighted, no drop) are refused."""
    if run_cfg.get("weighting") != "b1-shares" or not run_cfg.get("drop_train_classes"):
        raise SystemExit(
            "--run is not a G run (weighting b1-shares with drop_train_classes); the old B1 "
            "runs are refused: the reference heads pair with the G models"
        )
    if not run_cfg.get("spec_b1"):
        raise SystemExit("--run was not fitted with --spec-b1")
    if not run_cfg.get("windows"):
        raise SystemExit("--run records no training window")


def unit_ids_sha256(keep: np.ndarray) -> str:
    """sha256 of the sorted unit ids, as rq1_eval records it (units_restriction)."""
    return hashlib.sha256("\n".join(np.asarray(keep, dtype=str).tolist()).encode()).hexdigest()


def check_results(
    results: Path, run: Path, dropped: list[str], units_sha: str | None = None
) -> dict:
    """rq1_eval.check_results_drop (same run, same drop, own units). With units_sha (the
    --units-from restriction) the output must be one restricted to the same unit ids:
    its units_restriction.unit_ids_sha256 must equal units_sha (paths differ by host)."""
    if units_sha is None:
        return rq1_eval.check_results_drop(results, dropped, run)
    dp = rq1_eval.check_results_run(results, run)
    have = sorted(dp.get("drop_classes") or [])
    if have != sorted(dropped):
        raise SystemExit(f"{results} dropped {have}, this run drops {sorted(dropped)}")
    summ = json.loads((Path(results) / "rq1_eval_summary.json").read_text())
    theirs = (summ.get("units_restriction") or {}).get("unit_ids_sha256")
    if theirs != units_sha:
        raise SystemExit(
            f"--units-from: its unit ids (sha256 {units_sha[:12]}) differ from those of "
            f"{results} ({theirs[:12] if theirs else 'own units, no restriction'})"
        )
    return dp


def check_aoi(aoi_path: Path, summary: dict) -> str | None:
    """The AOI sample must be the one --results used (its sha256)."""
    want = summary.get("aoi_sample_sha256")
    have = rq1_eval.file_sha256(aoi_path)
    if want and have != want:
        raise SystemExit(f"--aoi-sample {aoi_path} is not the AOI sample of --results")
    return have


def parse_grid(text: str, cast: type) -> list:
    vals = [cast(v) for v in text.split(",") if v.strip()]
    if not vals or len(set(vals)) != len(vals):
        raise SystemExit(f"grid {text!r}: give distinct values")
    return vals


# ---------------------------------------------------------------------------- grid choice


def fold_auroc(y: np.ndarray, p: np.ndarray, w: np.ndarray | None) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p, sample_weight=w))


def choose(scores: dict[Any, list[float]]) -> Any:
    """Grid value with the highest mean fold score; ties to the first value."""
    best, best_v = None, -np.inf
    for v, s in scores.items():
        if np.all(np.isnan(np.asarray(s, float))):
            continue
        m = float(np.nanmean(s))
        if m > best_v:
            best, best_v = v, m
    if best is None:
        raise SystemExit("no grid value has a finite CV score")
    return best


def cv_record(
    folds: dict[Any, list[float]], folds_unw: dict[Any, list[float]], chosen: Any
) -> dict:
    return {
        "metric": "mean per-fold AUROC, b1-shares weighted (ties: first grid value)",
        "chosen": chosen,
        "per_value": {
            str(v): {
                "mean_auroc_weighted": float(np.nanmean(folds[v])),
                "mean_auroc": float(np.nanmean(folds_unw[v])),
                "fold_auroc_weighted": folds[v],
                "fold_auroc": folds_unw[v],
            }
            for v in folds
        },
    }


# ---------------------------------------------------------------------------- tuned LR


def lr_estimator(C: float, head_seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=LR_MAX_ITER,
        random_state=head_seed,
        class_weight="balanced",
    )


def lr_pipeline(C: float, head_seed: int) -> Any:
    """The main heads' pipeline (cc.build_pipeline, StandardScaler + lr, balanced) at C."""
    pipe = cc.build_pipeline(None, class_weight="balanced", model="lr")
    pipe.set_params(clf__C=C, clf__solver="lbfgs", clf__random_state=head_seed)
    return pipe


def _chunks(n: int, chunk: int) -> list[slice]:
    return [slice(s, min(s + chunk, n)) for s in range(0, n, chunk)]


def fit_scaler(X: np.ndarray, rows: np.ndarray | None, chunk: int) -> StandardScaler:
    """StandardScaler of X[rows] (None: every row) by partial_fit over row chunks, so the
    float32 fold copy X[rows] is never made."""
    sc = StandardScaler()
    n = len(X) if rows is None else len(rows)
    for sl in _chunks(n, chunk):
        sc.partial_fit(X[sl] if rows is None else X[rows[sl]])
    return sc


def scaled64(X: np.ndarray, rows: np.ndarray | None, sc: StandardScaler, chunk: int) -> np.ndarray:
    """sc.transform(X[rows]) as one float64 array (what lbfgs works on: sklearn makes no
    further copy), filled chunk by chunk."""
    n = len(X) if rows is None else len(rows)
    out = np.empty((n, X.shape[1]), np.float64)
    for sl in _chunks(n, chunk):
        out[sl] = sc.transform(X[sl] if rows is None else X[rows[sl]])
    return out


def refit_lr(
    X: np.ndarray, y: np.ndarray, w: np.ndarray | None, C: float, head_seed: int, chunk: int
) -> Pipeline:
    """The lr_pipeline at C fitted on every row, built from its fitted steps so the peak
    is X plus one float64 copy (Pipeline.fit would add a float32 scaled copy)."""
    sc = fit_scaler(X, None, chunk)
    Xs = scaled64(X, None, sc, chunk)
    clf = lr_estimator(C, head_seed).fit(Xs, y, sample_weight=w)
    del Xs
    return Pipeline([("scaler", sc), ("clf", clf)])


def tune_lr(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    grid: list[float],
    head_seed: int,
    n_jobs: int = 1,
    chunk: int = 200_000,
) -> tuple[dict, dict[float, np.ndarray]]:
    """Grouped CV over the C grid; one standardised float64 copy of each training fold is
    shared by the C fits (n_jobs threads). Returns the CV record and the OOF per C."""
    from joblib import Parallel, delayed

    oof = {C: np.full(len(y), np.nan, np.float32) for C in grid}
    folds: dict[float, list[float]] = {C: [] for C in grid}
    folds_unw: dict[float, list[float]] = {C: [] for C in grid}
    n_iter: dict[float, list[int]] = {C: [] for C in grid}
    for k, (tr, te) in enumerate(splits):
        sc = fit_scaler(X, tr, chunk)
        Xtr = scaled64(X, tr, sc, chunk)
        Xte = sc.transform(X[te])
        wtr = None if w is None else w[tr]

        def fit_one(C: float, Xtr: np.ndarray = Xtr, tr: np.ndarray = tr, wtr: Any = wtr) -> Any:
            return lr_estimator(C, head_seed).fit(Xtr, y[tr], sample_weight=wtr)

        fits = Parallel(n_jobs=n_jobs, backend="threading")(delayed(fit_one)(C) for C in grid)
        for C, est in zip(grid, fits, strict=True):
            p = est.predict_proba(Xte)[:, 1]
            oof[C][te] = p
            folds[C].append(fold_auroc(y[te], p, None if w is None else w[te]))
            folds_unw[C].append(fold_auroc(y[te], p, None))
            n_iter[C].append(int(np.max(est.n_iter_)))
        del Xtr, Xte
        _log(
            f"  [lrtuned] fold {k}: "
            + " ".join(f"C={C:g}:{folds[C][-1]:.4f}" for C in grid)
            + f" (n={len(te):,}, {time.time() - T0:.0f}s, {rss_text()})"
        )
    chosen = choose(folds)
    rec = cv_record(folds, folds_unw, chosen)
    for C in grid:
        rec["per_value"][str(C)]["n_iter_max_per_fold"] = n_iter[C]
    return rec, oof


# ---------------------------------------------------------------------------- MLP


def mlp_estimator(head_seed: int) -> Any:
    return compass_models.TorchMLPClassifier(
        **MLP_PARAMS, random_state=head_seed, class_weight="balanced"
    )


def scaled32(X: np.ndarray, rows: np.ndarray | None, sc: StandardScaler, chunk: int) -> np.ndarray:
    """sc.transform(X[rows]) as one float32 array, filled chunk by chunk."""
    n = len(X) if rows is None else len(rows)
    out = np.empty((n, X.shape[1]), np.float32)
    for sl in _chunks(n, chunk):
        out[sl] = sc.transform(X[sl] if rows is None else X[rows[sl]])
    return out


def fit_mlp(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    groups: np.ndarray,
    rows: np.ndarray | None,
    head_seed: int,
    chunk: int,
) -> Pipeline:
    """StandardScaler + mlp_estimator fitted on X[rows] (None: every row), the
    early-stopping split over whole groups. Peak: X plus one float32 scaled copy (plus the
    classifier's train/validation split of it and its GPU copy)."""
    sc = fit_scaler(X, rows, chunk)
    Xs = scaled32(X, rows, sc, chunk)
    sel = slice(None) if rows is None else rows
    clf = mlp_estimator(head_seed).fit(
        Xs, y[sel], sample_weight=None if w is None else w[sel], groups=groups[sel]
    )
    del Xs
    return Pipeline([("scaler", sc), ("clf", clf)])


def mlp_fit_record(pipe: Pipeline) -> dict:
    clf = pipe.named_steps["clf"]
    return {
        "es_split_used": clf.es_split_used_,
        "best_epoch": clf.best_epoch_,
        "n_epochs_run": clf.n_epochs_run_,
        "device": clf.device_,
    }


def cv_mlp(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    groups: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    head_seed: int,
    chunk: int,
) -> tuple[dict, np.ndarray]:
    """Grouped CV of the one MLP setting: OOF scores and per-fold AUROC (no grid)."""
    oof = np.full(len(y), np.nan, np.float32)
    folds: list[float] = []
    folds_unw: list[float] = []
    fits = []
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        pipe = fit_mlp(X, y, w, groups, tr, head_seed, chunk)
        p = np.empty(len(te), np.float32)
        for sl in _chunks(len(te), chunk):
            p[sl] = pipe.predict_proba(X[te[sl]])[:, 1]
        oof[te] = p
        folds.append(fold_auroc(y[te], p, None if w is None else w[te]))
        folds_unw.append(fold_auroc(y[te], p, None))
        fits.append({**mlp_fit_record(pipe), "fit_s": round(time.time() - t0, 1)})
        del pipe
        _log(
            f"  [mlp] fold {k}: AUROC {folds[-1]:.4f}, epochs {fits[-1]['n_epochs_run']} "
            f"(best {fits[-1]['best_epoch']}, {fits[-1]['es_split_used']} split), "
            f"{fits[-1]['fit_s']:.0f}s (n={len(te):,}, {time.time() - T0:.0f}s, {rss_text()})"
        )
    rec = cv_record({MLP_SETTING: folds}, {MLP_SETTING: folds_unw}, MLP_SETTING)
    rec["per_value"][MLP_SETTING]["fits"] = fits
    return rec, oof


# ---------------------------------------------------------------------------- AEF dequantisation


# defined in compass_models so that pickles record compass_models.aef_dequantise
aef_dequantise = compass_models.aef_dequantise


def dequantise_rows(X: np.ndarray, chunk: int) -> np.ndarray:
    """aef_dequantise over row chunks, in place where X is a writable float32 array."""
    if X.dtype != np.float32 or not X.flags.writeable:
        X = np.array(X, dtype=np.float32)
    for sl in _chunks(len(X), chunk):
        X[sl] = aef_dequantise(X[sl])
    return X


class DequantisedInput:
    """A fitted head that is not an sklearn estimator (the KNNHead) with aef_dequantise in
    front of predict_proba, the only method the scoring calls (rq1_eval.predict, AoiSample)."""

    def __init__(self, head: Any) -> None:
        self.head = head

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.head.predict_proba(aef_dequantise(X))


def with_input_transform(pipe: Any, dequantise: bool) -> Any:
    """pipe, with aef_dequantise in front when dequantise: a FunctionTransformer step for a
    fitted sklearn Pipeline, DequantisedInput for any other fitted head (KNNHead)."""
    if not dequantise:
        return pipe
    if not isinstance(pipe, Pipeline):
        return DequantisedInput(pipe)
    return Pipeline([("dequantise", FunctionTransformer(aef_dequantise)), *pipe.steps])


# ---------------------------------------------------------------------------- kNN


def reference_rows(
    y: np.ndarray,
    sources: np.ndarray,
    shares: dict[str, dict[str, float]] | None,
    max_ref: int,
    seed: int,
    pool: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Sorted row indices of a class-balanced kNN reference set from `pool` (default every
    row): n rows per class, n = min(max_ref // 2, the largest class size that keeps every
    source at its reference share given its available rows); within a class
    round(share * n) rows per source (shares renormalised over the sources present in the
    pool; uniform when shares is None), drawn without replacement (rng seed)."""
    pool = np.arange(len(y)) if pool is None else np.asarray(pool)
    rng = np.random.default_rng([seed, 11])
    plan: dict[int, dict[str, tuple[float, np.ndarray]]] = {}
    n_cap = max_ref // 2
    for c, cname in ((1, "cocoa"), (0, "background")):
        rows_c = pool[y[pool] == c]
        if not len(rows_c):
            raise SystemExit(f"kNN reference: no {cname} rows")
        if shares is None:
            plan[c] = {"*": (1.0, rows_c)}
            n_cap = min(n_cap, len(rows_c))
            continue
        src_c = sources[rows_c]
        present = {s: v for s, v in shares[cname].items() if v > 0 and (src_c == s).any()}
        if not present:
            raise SystemExit(f"kNN reference: no {cname} rows of a reference source")
        tot = sum(present.values())
        plan[c] = {s: (v / tot, rows_c[src_c == s]) for s, v in present.items()}
        n_cap = min(n_cap, *(int(len(r) / f) for f, r in plan[c].values()))
    out, comp = [], {}
    for c, cname in ((1, "cocoa"), (0, "background")):
        comp[cname] = {}
        for s, (f, rows_s) in plan[c].items():
            m = min(len(rows_s), round(f * n_cap))
            out.append(rng.choice(rows_s, m, replace=False))
            comp[cname][s] = int(m)
    idx = np.sort(np.concatenate(out))
    info = {"n_per_class_target": int(n_cap), "n_rows": len(idx), "rows_per_source": comp}
    return idx, info


def _device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--knn-device cuda: no CUDA device")
    return name


def nodata_rows(X: np.ndarray, block: int, chunk: int = 200_000) -> np.ndarray:
    """True for rows with an all-zero year block (AEF nodata) in a (n, T * block) matrix."""
    out = np.zeros(len(X), bool)
    for sl in _chunks(len(X), chunk):
        Z = np.asarray(X[sl]).reshape(sl.stop - sl.start, -1, block)
        out[sl] = np.all(Z == 0, axis=2).any(axis=1)
    return out


class KNNHead:
    """Brute-force cosine kNN with a distance-weighted positive share as score. fit()
    keeps the (optionally standardised) L2-normalised reference rows and their labels;
    predict_proba() works on any feature chunk (rq1_eval.predict, the AOI sample).
    Nodata rows (an all-zero year block, `block` dims per year) get NODATA_SCORE, the
    no-information score of the balanced reference set, not a tie-order score (the
    evaluation refuses NaN; counted in n_nodata_). Exact ties in similarity are broken
    in torch.topk order, which is not guaranteed stable on the GPU. mem_gb None sizes the
    query batch from the free device memory (cuda) or 2 GB (cpu)."""

    def __init__(
        self,
        k: int,
        standardise: bool,
        device: str = "cpu",
        mem_gb: float | None = None,
        block: int | None = None,
    ) -> None:
        self.k = int(k)
        self.standardise = standardise
        self.device = device
        self.mem_gb = mem_gb
        self.block = block
        self.n_nodata_ = 0
        self._ref_t = None
        self._y_t = None

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("_ref_t", "_y_t")}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state, _ref_t=None, _y_t=None)

    def _prep(self, X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=np.float32)
        if self.standardise:
            Z = (Z - self.mean_) / self.scale_
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        return (Z / np.maximum(n, 1e-12)).astype(np.float32, copy=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNHead:
        X = np.asarray(X, dtype=np.float32)
        if self.block and nodata_rows(X, self.block).any():
            raise ValueError("kNN reference holds nodata rows; draw it from valid rows only")
        if self.standardise:
            self.mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
            sd = X.std(axis=0, dtype=np.float64)
            self.scale_ = np.where(sd > 0, sd, 1.0).astype(np.float32)
        self.ref_ = self._prep(X)
        self.y_ = np.asarray(y, dtype=np.float32)
        self._ref_t = self._y_t = None
        return self

    def _batch(self) -> int:
        """Query rows per similarity batch (similarities plus topk workspace)."""
        per_row = 8 * len(self.ref_)
        if self.mem_gb is not None:
            return max(1, int(self.mem_gb * 1e9 / per_row))
        if self.device.startswith("cuda"):
            import torch

            free, _ = torch.cuda.mem_get_info(torch.device(self.device))
            return max(1, int(0.5 * free / per_row))
        return max(1, int(2e9 / per_row))

    def neighbours(self, X: np.ndarray, kmax: int) -> tuple[np.ndarray, np.ndarray]:
        """(cosine similarity, label) of the kmax nearest reference rows, nearest first."""
        import torch

        if self._ref_t is None:
            self._ref_t = torch.from_numpy(self.ref_).to(self.device)
            self._y_t = torch.from_numpy(self.y_).to(self.device)
        kmax = min(int(kmax), len(self.ref_))
        Q = self._prep(X)
        b = self._batch()
        sims = np.empty((len(Q), kmax), np.float32)
        labs = np.empty((len(Q), kmax), np.float32)
        with torch.no_grad():
            for s in range(0, len(Q), b):
                q = torch.from_numpy(Q[s : s + b]).to(self.device)
                v, i = torch.topk(q @ self._ref_t.T, kmax, dim=1)
                sims[s : s + b] = v.cpu().numpy()
                labs[s : s + b] = self._y_t[i].cpu().numpy()
        return sims, labs

    def scores(self, X: np.ndarray, ks: list[int]) -> dict[int, np.ndarray]:
        """Score per k in ks from one neighbour search; nodata rows NODATA_SCORE."""
        sims, labs = self.neighbours(X, max(ks))
        bad = nodata_rows(X, self.block) if self.block else np.zeros(len(X), bool)
        self.n_nodata_ += int(bad.sum())
        out = {}
        for k in ks:
            p = knn_score(sims, labs, k)
            p[bad] = NODATA_SCORE
            out[k] = p
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.scores(X, [self.k])[self.k]
        return np.column_stack([1.0 - p, p])


def knn_score(sims: np.ndarray, labs: np.ndarray, k: int) -> np.ndarray:
    """Distance-weighted positive share of the first k neighbours (nearest first);
    weight 1 / (cosine distance + EPS)."""
    d = np.clip(1.0 - sims[:, :k].astype(np.float64), 0.0, 2.0)
    wt = 1.0 / (d + EPS)
    return (wt * labs[:, :k]).sum(axis=1) / wt.sum(axis=1)


def tune_knn(
    X: np.ndarray,
    y: np.ndarray,
    sources: np.ndarray,
    w: np.ndarray | None,
    shares: dict | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    grid: list[int],
    standardise: bool,
    max_ref: int,
    seed: int,
    device: str,
    mem_gb: float | None,
    chunk: int,
    block: int | None = None,
    valid: np.ndarray | None = None,
) -> tuple[dict, dict[int, np.ndarray]]:
    """Grouped CV over the k grid: per fold a reference set from the valid rows (not
    nodata) of the training folds, the max(grid) nearest neighbours of the test fold
    once, then every k from them (nodata test rows NODATA_SCORE)."""
    kmax = max(grid)
    oof = {k: np.full(len(y), np.nan, np.float32) for k in grid}
    folds: dict[int, list[float]] = {k: [] for k in grid}
    folds_unw: dict[int, list[float]] = {k: [] for k in grid}
    ref_info = []
    for f, (tr, te) in enumerate(splits):
        pool = tr if valid is None else tr[valid[tr]]
        ridx, info = reference_rows(y, sources, shares, max_ref, seed + 1 + f, pool=pool)
        head = KNNHead(kmax, standardise, device, mem_gb, block).fit(X[ridx], y[ridx])
        for s in range(0, len(te), chunk):
            rows = te[s : s + chunk]
            for k, p in head.scores(X[rows], grid).items():
                oof[k][rows] = p
        info["n_nodata_test_rows"] = head.n_nodata_
        ref_info.append(info)
        for k in grid:
            folds[k].append(fold_auroc(y[te], oof[k][te], None if w is None else w[te]))
            folds_unw[k].append(fold_auroc(y[te], oof[k][te], None))
        del head
        _log(
            f"  [knn] fold {f}: ref {info['n_rows']:,} rows; "
            + " ".join(f"k={k}:{folds[k][-1]:.4f}" for k in grid)
            + f" (n={len(te):,}, {time.time() - T0:.0f}s, {rss_text()})"
        )
    chosen = choose(folds)
    rec = cv_record(folds, folds_unw, chosen)
    rec["fold_reference_sets"] = ref_info
    return rec, oof


# ---------------------------------------------------------------------------- scoring


class CachedAoi:
    """rq1_eval.AoiSample whose proba() results are kept per (config key, input), so the
    own-share step and score_configs predict the AOI sample once and the mapped shares
    can be recomputed on the map grid afterwards."""

    def __init__(self, aoi: Any) -> None:
        self.aoi = aoi
        self.samples: dict[tuple[str, str], tuple[np.ndarray | None, bool]] = {}

    def proba(self, config_key: str, inp: Any, pipe: Any, chunk: int) -> tuple:
        key = (config_key, inp.key)
        if key not in self.samples:
            self.samples[key] = self.aoi.proba(config_key, inp, pipe, chunk)
        return self.samples[key]


def grid_mapped_shares(configs: dict[str, Any], aoi: CachedAoi, grid: float) -> None:
    """mapped_share.own_t_star on the map grid (t* quantised to `grid`), as rq1_eval
    writes it; score_configs reports it at the raw t*."""
    for key, cres in configs.items():
        name, head = key.split(":")
        for w, wres in cres.get("windows", {}).items():
            got = aoi.samples.get((f"{name}_{head}", f"window_{w}"))
            if got is None or got[0] is None or not got[0].size:
                continue
            t = wres["thresholds"]["own_t_star"]
            wres["mapped_share"]["own_t_star"] = float(
                ce.mapped_share(got[0], ce.quantise_threshold(t, grid))
            )
            wres["mapped_share"]["own_t_star_grid"] = grid


def matched_shares(
    models: dict[str, dict],
    summary_shares: dict[str, dict],
    how: str,
    aoi: Any,
    train: list[int],
    grid: float,
    chunk: int,
) -> dict[str, dict]:
    """Reference shares for score_configs: the summary's, plus one per reference head:
    its own mapped share at t* (on the map grid) on the training window of the AOI sample
    ('own'), or the share of the summary's head `how`."""
    out = dict(summary_shares)
    inp = rq1_eval.window_input(train)
    for key, m in models.items():
        name, head = key.split(":")
        if name != CONFIG:
            continue
        if how != "own":
            if how not in summary_shares:
                raise SystemExit(f"--matched-share {how}: --results has no share for it")
            out[head] = {**summary_shares[how], "from": f"--matched-share {how}"}
            continue
        sample, _ = aoi.proba(f"{name}_{head}", inp, m["pipe"], chunk)
        if sample is None or not sample.size:
            raise SystemExit("--matched-share own needs an AOI sample with embeddings")
        t_g = ce.quantise_threshold(m["meta"]["t_star"], grid)
        out[head] = {
            "share": float(ce.mapped_share(sample, t_g)),
            "t_star": m["meta"]["t_star"],
            "t_star_on_map_grid": t_g,
            "grid": grid,
            "n_sample": int(sample.size),
            "window": f"{train[0]}-{train[-1]}",
            "from": "own t* on the training window (as rq1_eval 'this run')",
        }
    return out


def add_pair_deltas(
    configs: dict[str, Any],
    evals: dict[tuple[str, str, str, str], ce.Evaluation],
    sets: dict[str, Any],
    pair_heads: list[str],
    windows: tuple[str, ...] = xt.WINDOWS,
) -> None:
    """delta_vs_all_<head>: reference head minus the run's head, per window and set."""
    for key, cres in configs.items():
        name, head = key.split(":")
        if name != CONFIG:
            continue
        for w in windows:
            for sname in sets:
                a_ev = evals.get((name, head, w, sname))
                for ph in pair_heads:
                    b_ev = evals.get((REFERENCE, ph, w, sname))
                    if a_ev is None or b_ev is None:
                        continue
                    cres["windows"][w]["sets"][sname][f"delta_vs_{REFERENCE}_{ph}"] = (
                        ce.paired_delta(a_ev, b_ev, on_missing="drop")
                    )


def summary_lines(result: dict) -> list[str]:
    lines = [f"Reference heads on {result['run']} ({result['embedding']})"]
    for head, cfg in result["config"].items():
        lines.append(f"  {head}: chosen {cfg['cv']['chosen']}, t*={xt.fmt(cfg['t_star'])}")
        for v, r in cfg["cv"]["per_value"].items():
            lines.append(
                f"      {v:>8s}: CV AUROC w {r['mean_auroc_weighted']:.4f} "
                f"unw {r['mean_auroc']:.4f}"
            )
    for key, cres in result["configs"].items():
        for w, wres in cres["windows"].items():
            parts = []
            for sname in ("field_sets", "ghana", "coldci", "cssvd"):
                s_ = wres["sets"].get(sname)
                if not s_:
                    continue
                sm = s_["summary"]
                lvl = sm.get("primary_level", "unit_vote")
                op = sm["operating_points"]["own_t_star"][lvl]["point"]
                auc = sm["threshold_free"]["pixel"]["point"].get("auroc")
                parts.append(
                    f"{sname} AUROC {xt.fmt(auc)} R {xt.fmt(op.get('recall'))} "
                    f"FPR {xt.fmt(op.get('fpr'))}"
                )
            lines.append(f"  {key:14s} {w}: " + " | ".join(parts))
    return lines


# ---------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True, help=xt.RUN_HELP + " (a G run)")
    ap.add_argument("--results", type=Path, required=True, help=xt.RESULTS_HELP)
    ap.add_argument("--cache", type=Path, required=True, help="the run's dataset cache")
    ap.add_argument("--aoi-sample", type=Path, required=True, help="the AOI sample of --results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--heads", default="lr,knn", help="lr (tuned), knn and/or mlp")
    ap.add_argument(
        "--dequantise-aef",
        action="store_true",
        help="reference heads on the dequantised AEF embedding (AEF runs; lr, knn, mlp)",
    )
    ap.add_argument(
        "--allow-cpu-mlp",
        action="store_true",
        help="fit the MLP on the CPU at full scale (refused otherwise unless --max-rows)",
    )
    ap.add_argument("--lr-grid", default=",".join(f"{c:g}" for c in LR_GRID))
    ap.add_argument("--k-grid", default=",".join(str(k) for k in K_GRID))
    ap.add_argument("--knn-max-ref", type=int, default=2_000_000)
    ap.add_argument(
        "--knn-standardise",
        choices=("auto", "on", "off"),
        default="auto",
        help="standardise before cosine (auto: off for AEF, on otherwise)",
    )
    ap.add_argument("--knn-device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument(
        "--knn-mem-gb",
        type=float,
        default=None,
        help="similarity batch (GB; default: half the free GPU memory, 2 GB on the CPU)",
    )
    ap.add_argument(
        "--allow-cpu-knn",
        action="store_true",
        help="run kNN on the CPU at full scale (refused otherwise unless --max-rows)",
    )
    ap.add_argument("--pair-heads", default="xgb,lr", help="the run's heads to pair with")
    ap.add_argument("--matched-share", default="own", help="own, or a head of --results (e.g. xgb)")
    ap.add_argument(
        "--units-from",
        type=Path,
        nargs="+",
        default=None,
        help="restrict the held-out units as rq1_eval --units-from (GS pairing)",
    )
    ap.add_argument("--drop-train-classes", default=None, help="check only: must be the run's drop")
    ap.add_argument("--drop-classes", default=None, help="held-out drop (default: training)")
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help="default: --results' n_draws (another value only with --max-rows)",
    )
    ap.add_argument("--seed", type=int, default=0, help="CV folds, draws, kNN sets; = run's")
    ap.add_argument("--head-seed", type=int, default=None)
    ap.add_argument("--allow-seed-override", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None, help="smoke runs only")
    ap.add_argument("--n-jobs", type=int, default=1, help="threads: LR grid, torch on CPU")
    ap.add_argument("--chunk", type=int, default=200_000)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    heads = [h for h in args.heads.split(",") if h]
    if not heads or any(h not in HEADS for h in heads):
        raise SystemExit(f"--heads: choose from {HEADS}")
    pair_heads = [h for h in args.pair_heads.split(",") if h]
    if args.units_from is not None and args.matched_share == "own":
        raise SystemExit(
            "--units-from (GS pairing) needs the GS output's fixed share: --matched-share xgb"
        )
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    refuse_run(run_cfg)
    cache = cc.remap_path(args.cache)
    years = [int(y) for y in run_cfg["years"]]
    a, b = (int(x) for x in run_cfg["windows"][0].split("-"))
    train = list(range(a, b + 1))
    if f"{train[0]}-{train[-1]}" != xt.WINDOWS[0]:
        raise SystemExit(f"run training window {train} is not {xt.WINDOWS[0]}")
    setup = tw.setup_from_run(run_cfg, args.drop_train_classes, cache)
    seed, head_seed = tw.resolve_seeds(run_cfg, args.seed, args.head_seed, args.allow_seed_override)
    dropped = tw.eval_drop(args.drop_classes, setup)
    keep_units = units_sha = unit_files = None
    if args.units_from is not None:
        keep_units, unit_files = rq1_eval.read_unit_ids_all(args.units_from)
        units_sha = unit_ids_sha256(keep_units)
    check_results(args.results, args.run, dropped, units_sha)
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    seeds = summary.get("seeds") or {}
    if seeds.get("bootstrap") is not None and seeds["bootstrap"] != seed:
        raise SystemExit(f"--results drew with seed {seeds['bootstrap']}, --seed is {seed}")
    n_draws = args.bootstrap or int(seeds.get("n_draws") or 2000)
    if seeds.get("n_draws") and n_draws != seeds["n_draws"] and not args.max_rows:
        raise SystemExit(f"--bootstrap {n_draws} differs from --results' {seeds['n_draws']}")
    aoi_sha = check_aoi(args.aoi_sample, summary)
    tw.check_heads(args.run, pair_heads, train, summary)
    ref_shares = summary["reference_shares"]
    grid = float(ref_shares[pair_heads[0]].get("grid") or 0.01)
    embedding = str(run_cfg.get("embedding", ""))
    if args.dequantise_aef and embedding != "aef":
        raise SystemExit("--dequantise-aef: AEF runs only")
    if "mlp" in heads and not (args.max_rows or args.allow_cpu_mlp):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                "MLP on the CPU at full scale: no CUDA device; run on a GPU, or pass "
                "--max-rows (smoke) or --allow-cpu-mlp"
            )
    standardise = {"on": True, "off": False}.get(args.knn_standardise, embedding != "aef")
    device = _device(args.knn_device) if "knn" in heads else None
    if device == "cpu" and not (args.max_rows or args.allow_cpu_knn):
        raise SystemExit(
            "kNN on the CPU at full scale takes days (no CUDA device, or --knn-device cpu): "
            "run on a GPU, or pass --max-rows (smoke) or --allow-cpu-knn"
        )
    mem_gb = args.knn_mem_gb
    if device == "cpu":
        import torch

        torch.set_num_threads(max(1, args.n_jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="reference heads", run=str(args.run), cache=str(cache))

    _log(f"Loading the training rows (years {train}, set-up {setup.record()}) ...")
    with stage(cost, "load_training"):
        rows = tw.load_training_rows(
            cache, years, train, setup, args.chunk, max_rows=args.max_rows, seed=seed
        )
    X, y = rows.X, rows.y
    w = rows.weights()
    if args.dequantise_aef:
        with stage(cost, "dequantise_aef", n_pixels=len(y)):
            X = dequantise_rows(X, args.chunk)
    splits = cc.make_cv_splits(y, rows.groups, "grouped", seed=seed)
    _log(f"{len(y):,} rows ({int(y.sum()):,} cocoa), {X.shape[1]} features, {len(splits)} folds")

    models: dict[str, dict] = {}
    config: dict[str, Any] = {}
    input_name = "aef_dequantised" if args.dequantise_aef else "as_cached"
    if "lr" in heads:
        lr_grid = parse_grid(args.lr_grid, float)
        with stage(cost, "cv:lrtuned", n_pixels=len(y), n_dims=X.shape[1], n_values=len(lr_grid)):
            rec, oof = tune_lr(X, y, w, splits, lr_grid, head_seed, args.n_jobs, args.chunk)
        C = rec["chosen"]
        t_star = xt.select_threshold_f1(oof[C], y, w)
        del oof
        with stage(cost, "fit:lrtuned", n_pixels=len(y), n_dims=X.shape[1]):
            pipe = with_input_transform(
                refit_lr(X, y, w, C, head_seed, args.chunk), args.dequantise_aef
            )
        path = args.out / f"model_{CONFIG}_lrtuned.joblib"
        joblib.dump(pipe, path)
        meta = {"config": CONFIG, "head": "lrtuned", "C": C, "t_star": t_star,
                "model_path": str(path), "n_rows": len(y), "head_seed": head_seed,
                "n_iter": int(np.max(pipe.named_steps["clf"].n_iter_))}  # fmt: skip
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        config["lrtuned"] = {"grid": lr_grid, "cv": rec, "t_star": t_star, "C": C,
                             "solver": "lbfgs", "max_iter": LR_MAX_ITER,
                             "n_iter_final": meta["n_iter"],
                             "input": input_name}  # fmt: skip
        models[f"{CONFIG}:lrtuned"] = {"pipe": pipe, "meta": meta}
        _log(f"  [lrtuned] C={C:g}, t*={t_star:.3f} ({time.time() - T0:.0f}s)")
    if "knn" in heads:
        k_grid = parse_grid(args.k_grid, int)
        block = X.shape[1] // len(train)
        valid = ~nodata_rows(X, block, args.chunk)
        with stage(cost, "cv:knn", n_pixels=len(y), n_dims=X.shape[1], device=device):
            rec, oof = tune_knn(
                X, y, rows.sources, w, rows.reference_shares, splits, k_grid, standardise,
                args.knn_max_ref, seed, device, mem_gb, args.chunk, block, valid,
            )  # fmt: skip
        k = rec["chosen"]
        t_star = xt.select_threshold_f1(oof[k], y, w)
        del oof
        ridx, rinfo = reference_rows(
            y, rows.sources, rows.reference_shares, args.knn_max_ref, seed,
            pool=np.flatnonzero(valid),
        )  # fmt: skip
        rinfo["n_nodata_training_rows"] = int((~valid).sum())
        knn_head = KNNHead(k, standardise, device, mem_gb, block).fit(X[ridx], y[ridx])
        np.savez_compressed(args.out / "knn_reference_rows.npz", rows=ridx, seed=seed)
        meta = {"config": CONFIG, "head": "knn", "k": k, "t_star": t_star, "n_rows": len(y),
                "model_path": None, "map_head_eligible": False}  # fmt: skip
        config["knn"] = {"grid": k_grid, "cv": rec, "t_star": t_star, "k": k,
                         "distance": "cosine", "standardise": standardise,
                         "weights": "1 / (cosine distance + 1e-6)", "device": device,
                         "nodata_score": NODATA_SCORE,
                         "max_ref": args.knn_max_ref, "reference_set": rinfo,
                         "input": input_name, "map_head_eligible": False}  # fmt: skip
        models[f"{CONFIG}:knn"] = {
            "pipe": with_input_transform(knn_head, args.dequantise_aef),
            "meta": meta,
        }
        _log(f"  [knn] k={k}, t*={t_star:.3f}, ref {rinfo['n_rows']:,} ({time.time() - T0:.0f}s)")
    if "mlp" in heads:
        with stage(cost, "cv:mlp", n_pixels=len(y), n_dims=X.shape[1]):
            rec, oof = cv_mlp(X, y, w, rows.groups, splits, head_seed, args.chunk)
        t_star = xt.select_threshold_f1(oof, y, w)
        del oof
        with stage(cost, "fit:mlp", n_pixels=len(y), n_dims=X.shape[1]):
            t0 = time.time()
            pipe = fit_mlp(X, y, w, rows.groups, None, head_seed, args.chunk)
            final = {**mlp_fit_record(pipe), "fit_s": round(time.time() - t0, 1)}
            pipe = with_input_transform(pipe, args.dequantise_aef)
        path = args.out / f"model_{CONFIG}_mlp.joblib"
        joblib.dump(pipe, path)
        meta = {"config": CONFIG, "head": "mlp", "setting": MLP_SETTING, "t_star": t_star,
                "model_path": str(path), "n_rows": len(y), "head_seed": head_seed,
                "map_head_eligible": False, "final_fit": final}  # fmt: skip
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        fits_all = [*rec["per_value"][MLP_SETTING]["fits"], final]
        config["mlp"] = {"setting": MLP_SETTING, "params": MLP_PARAMS,
                         "es_split_requested": "groups",
                         "n_fits_row_split_fallback": sum(
                             f["es_split_used"] != "groups" for f in fits_all),
                         "devices": sorted({f["device"] for f in fits_all}),
                         "cv": rec, "t_star": t_star, "final_fit": final, "input": input_name,
                         "map_head_eligible": False}  # fmt: skip
        models[f"{CONFIG}:mlp"] = {"pipe": pipe, "meta": meta}
        _log(f"  [mlp] t*={t_star:.3f}, final fit {final} ({time.time() - T0:.0f}s)")
    rows.X = X = None

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    class_drop = tw.drop_holdout(hold, dropped, args.chunk)
    restriction = None
    if keep_units is not None:
        _log(f"Restricting to the {keep_units.size:,} units of --units-from ...")
        restriction = {
            "paths": [str(p) for p in args.units_from],
            "files": unit_files,
            "n_unit_ids": int(keep_units.size),
            "unit_ids_sha256": units_sha,
            "components": rq1_eval.restrict_units(hold, keep_units, args.chunk),
        }
    sets, skipped, _ = rq1_eval.build_sets(hold, n_draws, seed)
    aoi = CachedAoi(rq1_eval.AoiSample(args.aoi_sample))
    shares = matched_shares(models, ref_shares, args.matched_share, aoi, train, grid, args.chunk)
    models.update(xt.b1_reference_models(args.run, args.results, pair_heads, train, len(y)))
    configs, evals = xt.score_configs(
        models, hold, sets, aoi, shares, grid, cost, args.out, years, args.chunk
    )
    grid_mapped_shares(configs, aoi, grid)
    add_pair_deltas(configs, evals, sets, pair_heads)
    _log(f"scored ({rss_text()})")
    if "knn" in heads:
        config["knn"]["n_nodata_scored_rows"] = knn_head.n_nodata_
    result: dict[str, Any] = {
        **tw.provenance(rows, dropped, class_drop),
        "git_hash": xt._git_hash(),
        "run": str(args.run),
        "results": str(args.results),
        "embedding": embedding,
        "cache": str(cache),
        "aoi_sample": str(args.aoi_sample),
        "aoi_sample_sha256": aoi_sha,
        "units_from": restriction,
        "training_window": train,
        "windows": list(xt.WINDOWS),
        "bootstrap": {"n_draws": n_draws, "seed": seed},
        "seed": seed,
        "head_seed": head_seed,
        "n_rows": len(y),
        "n_pos": int(y.sum()),
        "n_splits": len(splits),
        "pair_heads": pair_heads,
        "matched_share": args.matched_share,
        "reference_input": input_name,
        "reference_shares": {h: shares[h] for h in shares if h in pair_heads or h in config},
        "skipped_sets": skipped,
        "config": config,
        "configs": configs,
    }
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "ref_heads_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    lines = summary_lines(result)
    (args.out / "ref_heads_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
