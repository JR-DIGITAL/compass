"""XGBoost hyperparameter search for the operational map (Methods: Classifiers).

Optuna (TPE) search over XGBoost settings on a tuning subsample (scripts/supplement/xgb_tune_extract.py):
grouped five-fold cross-validation inside the training blocks, the same folds and weights
as the real fit; the held-out blocks are never touched. Score: site AUROC over the field
units (Ghana farms and surveyed sites, CSSVD plots) of each validation fold, each unit
scored by the mean probability of its pixels, averaged over the folds. A trial reports
the running mean after each fold to a median pruner. The pruner compares the best value so
far, and fold 0 is the easiest fold, so it rarely fires (2026-11-11: 0 pruned for TESSERA
and OlmoEarth, 7 of 35 for AEF). The number of boosting rounds is set by early stopping on
the validation fold (up to --max-rounds). That score favours the searched settings, so only
the --confirm numbers (fixed rounds) count. Search of 2026-11-11: at most 0.006 gain in
the cross-validated site AUROC, so the models were not refitted.

Trial 0 is the paper's fixed setting (400 rounds, depth 6, learning rate 0.1, subsample and
column subsample 0.8), so every trial is read against it.

Several worker processes share one study through a journal file, so the GPU can run
several trials at once (--workers N). A worker waits while another program uses the GPU
(nvidia-smi shows a process that is not one of ours), so other jobs keep priority.

    uv run --extra tune python scripts/supplement/xgb_tune.py --data data/results/xgb_tune/tessera_sub25.npz \\
        --study data/results/xgb_tune/tessera --trials 60 --workers 2
    uv run --extra tune python scripts/supplement/xgb_tune.py --study data/results/xgb_tune/tessera --report
    uv run --extra tune python scripts/supplement/xgb_tune.py --data data/results/xgb_tune/tessera_sub25.npz \\
        --study data/results/xgb_tune/tessera --confirm
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASELINE = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
    "gamma": 0.0,
}
BASELINE_ROUNDS = 400
FIELD_SOURCES = ("ghana_farm", "ghana_point", "cssvd")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} w{os.getpid()}] {msg}", flush=True)


def our_pids(study_dir: Path) -> set[int]:
    f = study_dir / "pids.txt"
    ids = {os.getpid(), os.getppid()}
    if f.exists():
        ids |= {int(x) for x in f.read_text().split(",") if x}
    return ids


def foreign_gpu_procs(ours: set[int], share: tuple[str, ...] = ()) -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = [r.strip() for r in out.splitlines() if r.strip()]
    return [r for r in rows if int(r.split(",")[0]) not in ours and not any(n in r for n in share)]


def wait_for_gpu(
    study_dir: Path, device: str = "cuda", share: tuple[str, ...] = (), poll: int = 60
) -> None:
    """Wait while a program that is not one of our workers uses the GPU.

    Only the study's own workers count as ours: run one study at a time, or the workers of two
    studies wait for each other (an XGBoost process keeps its GPU context between fits).
    """
    if device == "cpu":
        return
    while procs := foreign_gpu_procs(our_pids(study_dir), share):
        log(f"GPU used by another program ({procs}): waiting")
        time.sleep(poll)


def site_auroc(p: np.ndarray, y: np.ndarray, unit: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    _, inv = np.unique(unit, return_inverse=True)
    s = np.bincount(inv, weights=p) / np.bincount(inv)
    yu = np.bincount(inv, weights=y) / np.bincount(inv)
    return float(roc_auc_score(yu > 0.5, s))


def balanced(y: np.ndarray) -> np.ndarray:
    n, n1 = len(y), int(y.sum())
    return np.where(y == 1, n / (2 * n1), n / (2 * (n - n1)))


class Folds:
    """The tuning data on the GPU-side: per fold the training and validation rows."""

    def __init__(self, path: Path) -> None:
        d = np.load(path, allow_pickle=False)
        self.X = d["X"]
        self.y = d["y"].astype(np.float32)
        self.w = d["weight"].astype(np.float32)
        self.fold = d["fold"]
        self.unit = d["unit"]
        self.field = np.isin(d["source"], FIELD_SOURCES)
        self.meta = json.loads(str(d["meta_json"]))
        self.k = int(self.fold.max()) + 1


def fit_fold(
    F: Folds,
    k: int,
    params: dict,
    rounds: int,
    early: int | None,
    device: str,
    at: list[int] | None = None,
) -> tuple:
    import xgboost as xgb

    tr, va = F.fold != k, F.fold == k
    w_tr = F.w[tr] * balanced(F.y[tr])
    dtr = xgb.QuantileDMatrix(F.X[tr], label=F.y[tr], weight=w_tr, max_bin=256)
    dva = xgb.QuantileDMatrix(F.X[va], label=F.y[va], weight=F.w[va] * balanced(F.y[va]), ref=dtr)
    p = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "device": device,
        "seed": 0,
        "verbosity": 0,
        **params,
    }
    bst = xgb.train(
        p,
        dtr,
        num_boost_round=rounds,
        evals=[(dva, "val")],
        early_stopping_rounds=early,
        verbose_eval=False,
    )
    m = F.field[va]
    if at is not None:  # site AUROC after each of these round counts (no early stopping)
        return [
            site_auroc(bst.predict(dva, iteration_range=(0, r))[m], F.y[va][m], F.unit[va][m])
            for r in at
        ], rounds
    it = (0, bst.best_iteration + 1) if early else (0, rounds)
    prob = bst.predict(dva, iteration_range=it)
    auc = site_auroc(prob[m], F.y[va][m], F.unit[va][m])
    return auc, it[1]


def worker(args: argparse.Namespace, n_trials: int) -> None:
    import optuna

    F = Folds(args.data)
    log(f"data {F.X.shape}, folds {np.bincount(F.fold).tolist()}, field rows {F.field.sum():,}")
    # each worker has its own sampler seed (set per launch by main): with one seed, workers
    # draw the same settings, and a restart with the same seeds repeats the earlier draws
    study = load_study(args, create=False, seed=args._wid)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 100.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
        base = all(abs(params[k] - BASELINE[k]) < 1e-12 for k in BASELINE)
        rounds, early = (BASELINE_ROUNDS, None) if base else (args.max_rounds, args.early)
        aucs, iters = [], []
        t0 = time.time()
        for k in range(F.k):
            wait_for_gpu(args.study, args.device, tuple(args.share_gpu_with))
            auc, n_it = fit_fold(F, k, params, rounds, early, args.device)
            aucs.append(auc)
            iters.append(n_it)
            trial.report(float(np.mean(aucs)), k)
            if not base and trial.should_prune():
                trial.set_user_attr("folds_done", k + 1)
                trial.set_user_attr("seconds", time.time() - t0)
                raise optuna.TrialPruned
        trial.set_user_attr("fold_auroc", aucs)
        trial.set_user_attr("rounds", iters)
        trial.set_user_attr("seconds", time.time() - t0)
        trial.set_user_attr("baseline", base)
        log(f"trial {trial.number}: site AUROC {np.mean(aucs):.4f} ({time.time() - t0:.0f}s)")
        return float(np.mean(aucs))

    # a failing trial (e.g. GPU out of memory) is recorded as failed; the worker goes on
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True, catch=(Exception,))


def load_study(args: argparse.Namespace, create: bool, seed: int = 0):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    args.study.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(args.study / "journal.log")))
    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=10, multivariate=True, constant_liar=True
    )
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    if create:
        study = optuna.create_study(
            study_name="xgb", storage=storage, direction="maximize", sampler=sampler,
            pruner=pruner, load_if_exists=True,
        )  # fmt: skip
        # the baseline again if an earlier launch lost it (stopped while it ran)
        base_done = any(
            t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs.get("baseline")
            for t in study.trials
        )
        waiting = any(t.state == optuna.trial.TrialState.WAITING for t in study.trials)
        if not base_done and not waiting:
            study.enqueue_trial(BASELINE)
        return study
    return optuna.load_study(study_name="xgb", storage=storage, sampler=sampler, pruner=pruner)


def report(args: argparse.Namespace) -> None:
    import optuna

    study = load_study(args, create=False)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    base = [t for t in done if t.user_attrs.get("baseline")]
    if not done:
        raise SystemExit("no completed trial yet")
    best = study.best_trial
    out = {
        "n_complete": len(done),
        "n_pruned": len(pruned),
        "baseline": None if not base else {"value": base[0].value, **base[0].user_attrs},
        "best": {
            "number": best.number,
            "value": best.value,
            "params": best.params,
            **best.user_attrs,
        },
        # biased towards the tuned trials: their rounds were set by early stopping on the scored
        # folds, the baseline runs a fixed 400; --confirm gives the fixed-round comparison
        "gain_over_baseline": None if not base else best.value - base[0].value,
        # settings for the full refit (aef_yearwindow_sweep.py --xgb-params): the search's
        # best values and the mean early-stopping round count over its folds
        "refit_params": {
            **best.params,
            "n_estimators": round(
                float(np.mean(best.user_attrs.get("rounds") or [BASELINE_ROUNDS]))
            ),
        },
        "seconds_total": sum(t.user_attrs.get("seconds", 0) for t in study.trials),
    }
    (args.study / "best.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def confirm(args: argparse.Namespace) -> None:
    """Best setting and baseline at fixed round counts, no early stopping, same folds.

    The search's gain is biased towards the tuned trials (rounds set by early stopping on the
    scored folds). Here both settings run a fixed number of rounds: the best setting at its
    refit round count n and at 1.5n and 2n (does site AUROC still rise with more rounds?), the
    baseline at 400, 800 and 1200. Writes confirm.json next to best.json.
    """
    best = json.loads((args.study / "best.json").read_text())
    F = Folds(args.data)
    n = int(best["refit_params"]["n_estimators"])
    runs = {
        "best": ({k: v for k, v in best["refit_params"].items() if k != "n_estimators"},
                 [n, round(1.5 * n), 2 * n]),
        "baseline": (BASELINE, [BASELINE_ROUNDS, 2 * BASELINE_ROUNDS, 3 * BASELINE_ROUNDS]),
    }  # fmt: skip
    out = {}
    for name, (params, at) in runs.items():
        per_fold = []
        for k in range(F.k):
            wait_for_gpu(args.study, args.device, tuple(args.share_gpu_with))
            aucs, _ = fit_fold(F, k, params, max(at), None, args.device, at=at)
            per_fold.append(aucs)
            log(
                f"{name} fold {k}: "
                + ", ".join(f"{r}: {a:.4f}" for r, a in zip(at, aucs, strict=True))
            )
        mean = np.mean(per_fold, axis=0)
        out[name] = {
            "params": params,
            "rounds": at,
            "site_auroc": mean.tolist(),
            "fold_site_auroc": per_fold,
        }
    # paired per fold, each setting at its first round count (the one the refit would use)
    d = np.array([f[0] for f in out["best"]["fold_site_auroc"]]) - np.array(
        [f[0] for f in out["baseline"]["fold_site_auroc"]]
    )
    out["gain_fixed_rounds"] = {"mean": float(d.mean()), "per_fold": d.tolist()}
    (args.study / "confirm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("gain_fixed_rounds",)}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, help="tuning subsample (xgb_tune_extract.py)")
    ap.add_argument("--study", type=Path, required=True, help="folder of the study journal")
    ap.add_argument("--trials", type=int, default=60, help="trials in total (all workers)")
    ap.add_argument("--workers", type=int, default=1, help="processes sharing the GPU")
    ap.add_argument("--max-rounds", type=int, default=2000)
    ap.add_argument("--early", type=int, default=50, help="early-stopping rounds")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--share-gpu-with",
        action="append",
        default=[],
        metavar="NAME",
        help="run next to GPU programs whose name contains NAME (e.g. an idle llama-server)",
    )
    ap.add_argument("--report", action="store_true", help="write best.json and stop")
    ap.add_argument("--confirm", action="store_true", help="fixed-round check of best.json")
    ap.add_argument("--_worker", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--_wid", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.report:
        report(args)
        return
    if args.confirm:
        confirm(args)
        return
    if args._worker:
        worker(args, args._worker)
        return
    import optuna

    study = load_study(args, create=True)
    # trials left RUNNING by stopped workers: no worker runs now, so mark them failed
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
            log(f"trial {t.number} was left running: marked failed")
    done = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    # a waiting trial (the enqueued baseline) is not started yet: the workers run it first
    started = [t for t in study.trials if t.state in done]
    left = max(0, args.trials - len(started))
    if not left:
        log("study complete")
        return
    per = [left // args.workers + (i < left % args.workers) for i in range(args.workers)]
    cmd = [sys.executable, __file__, "--data", str(args.data), "--study", str(args.study),
           "--max-rounds", str(args.max_rounds), "--early", str(args.early),
           "--device", args.device,
           *(x for n in args.share_gpu_with for x in ("--share-gpu-with", n)),
           "--_worker"]  # fmt: skip
    seed0 = 1000 * len(study.trials)  # new seeds on every launch
    procs = [
        subprocess.Popen([*cmd, str(n), "--_wid", str(seed0 + i + 1)])
        for i, n in enumerate(per)
        if n
    ]
    # the workers read each other's pids from this file, so none waits for a sibling
    ours = {os.getpid(), *(p.pid for p in procs)}
    (args.study / "pids.txt").write_text(",".join(map(str, sorted(ours))))
    for p in procs:
        p.wait()
    report(args)


if __name__ == "__main__":
    main()
