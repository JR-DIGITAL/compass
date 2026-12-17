"""E0: binary versus multiclass model on the same field-set units (experiments.yaml
rq2_errors.E0), plus the multiclass confusion matrix per held-out unit for E6.

The multiclass model is trained on exactly the B1 training rows of the dataset cache
(same pixels, same H3 groups, same CV folds, same per-row weights) with the background
rows relabelled by their label source:

    cocoa                 COLD-CI cocoa polygons, Ghana cocoa farms, CSSVD plots
    coldci_background     COLD-CI background polygons (no class in the release)
    galamsey, oil_palm, rubber, degraded_forest
                          Ghana other-land-use points (CLASS attribute)
    forest                ForTy2020 forest blocks
    worldcover_background WorldCover 2021 blocks of cc.WORLDCOVER_NEG_CLASSES
                          (the class code per block is not in the cache)

Per head (default xgb, the map head, and lr): grouped five-fold CV with the B1 folds
gives out-of-fold P(cocoa), from which the cocoa-vs-rest t* is picked like B1's
(F1-max, cc.select_threshold); then one fit on every training row. The B1 binary model
of the same head is loaded from the run folder. Both are applied to the cached held-out
pixels of the training window 2019-2021 and the forward window 2023-2025 and scored with
rq1_eval's evaluation sets and the seed-0 cluster bootstrap draws, so the paired
differences (multiclass minus binary) come from one set of replicates:

    own_t_star   binary at its B1 t*, multiclass at its cocoa-vs-rest t* on P(cocoa)
    argmax       multiclass pixel call "argmax class is cocoa" (its natural decision),
                 against the binary model at its t*

The E0 rule (spec): multiclass becomes the RQ2 model only if the paired 95 percent
intervals of (multiclass minus binary) unit-vote F1 and AUPRC on the field sets both
exclude zero in its favour. The verdict is evaluated at both multiclass operating
points and with the unit-mean and the pixel AUPRC; the result file says which.

Training set-up as the run's (training_window.py): the run's dropped training classes
(--drop-train-classes; galamsey on the no-mining set-up) are left out of the training rows
and out of the multiclass classes. The multiclass fit gets exactly the B1 binary fit's
effective row weights (binary_row_weights: the balanced cocoa/background class weights
times, with the run's --weighting b1-shares, the per-row source weights, computed per fit
on that fit's rows as the binary head does) and no multiclass class weights, so only the
label granularity differs from B1. Its cocoa-vs-rest t* is the F1-max of the F1 weighted
with the b1-shares weights (unweighted for an unweighted run), as the sweep's run_cv.
--run and --results are required; the run's seed and head_seed must equal --seed.
Held-out classes of
--drop-classes (default: the training drop) are dropped before the sets, as rq1_eval
--drop-classes; the --results rq1_eval output must have dropped the same. Heads default
to xgb; a head without a binary concat model of the training window in --run is refused.

E6: for every held-out unit, the reference class (cls of the cache) and the multiclass
call by majority of the pixel argmax (ties: the class with the lower index), per window;
confusion matrices per window and a units parquet with unit ids.

Writes <out>/e0_result.json, e0_summary.txt, e6_confusion.json,
e6_units_<head>_<window>.parquet, model_<head>.joblib (+ .meta.json), cost_log.json.

    uv run python scripts/supplement/e0_multiclass.py [--heads xgb,lr] [--skip-cv]
        [--drop-train-classes galamsey] [--drop-classes galamsey]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import compass_models as cm  # noqa: E402
import rq1_eval  # noqa: E402
import training_window as tw  # noqa: E402
import x2_transfer as xt  # noqa: E402

OUT = REPO / "data/results/E0_multiclass"
SPEC = REPO / "experiments.yaml"
WINDOWS = ("2019-2021", "2023-2025")
GHANA_CLASS = {
    "Galamsey": "galamsey",
    "Oil Palm": "oil_palm",
    "Rubber": "rubber",
    "Open/Degraded Forest": "degraded_forest",
}
CLASS_NAMES = [
    "cocoa",
    "coldci_background",
    "galamsey",
    "oil_palm",
    "rubber",
    "degraded_forest",
    "forest",
    "worldcover_background",
]
CLASS_SOURCES = {
    "cocoa": ["coldci (class cocoa)", "ghana_farm", "cssvd"],
    "coldci_background": ["coldci (class background)"],
    "galamsey": ["ghana_point CLASS Galamsey"],
    "oil_palm": ["ghana_point CLASS Oil Palm"],
    "rubber": ["ghana_point CLASS Rubber"],
    "degraded_forest": ["ghana_point CLASS Open/Degraded Forest"],
    "forest": ["forest (ForTy2020 blocks)"],
    "worldcover_background": [
        f"worldcover blocks of classes {sorted(cc.WORLDCOVER_NEG_CLASSES)} (code per block not in the cache)"
    ],
}
# --drop-train-classes names (cc.class_slug, as sweep.train_class_drop) -> E0 class
E0_CLASS_OF_DROP = {
    "galamsey": "galamsey",
    "oil_palm": "oil_palm",
    "rubber": "rubber",
    "open_degraded_forest": "degraded_forest",
    "background": "coldci_background",
    "forest": "forest",
    "worldcover": "worldcover_background",
}
COCOA = CLASS_NAMES.index("cocoa")  # 0: cocoa stays first under every drop
T0 = time.time()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def class_names_after_drop(drop: list[str] | None) -> list[str]:
    """CLASS_NAMES without the classes of --drop-train-classes (sweep names)."""
    unknown = sorted(set(drop or []) - set(E0_CLASS_OF_DROP))
    if unknown:
        raise SystemExit(f"--drop-train-classes {unknown} have no E0 class")
    gone = {E0_CLASS_OF_DROP[c] for c in drop or []}
    return [c for c in CLASS_NAMES if c not in gone]


def training_classes(
    attrs: pd.DataFrame,
    y_bin: np.ndarray,
    units: np.ndarray,
    sources: np.ndarray,
    class_names: list[str] = CLASS_NAMES,
) -> np.ndarray:
    """Index into class_names per training row (y_bin 1 = cocoa); a row whose class is
    not in class_names (a dropped class left in the rows) is refused."""
    idx = {c: i for i, c in enumerate(class_names)}

    def code(name: str) -> int:
        if name not in idx:
            raise SystemExit(f"training rows of class {name} are not in the classes {class_names}")
        return idx[name]

    y = np.full(len(units), -1, dtype=np.int8)
    pos = np.asarray(y_bin) == 1
    bad = set(np.unique(sources[pos]).tolist()) - {"coldci", "ghana_farm", "cssvd"}
    if bad:
        raise SystemExit(f"unexpected cocoa sources {bad}")
    y[pos] = code("cocoa")
    neg = ~pos
    for src, name in (("forest", "forest"), ("worldcover", "worldcover_background")):
        m = neg & (sources == src)
        if m.any():
            y[m] = code(name)
    m = neg & (sources == "coldci")
    if m.any():
        cls = attrs.loc[units[m], "cls"].to_numpy()
        if not np.all(cls == "background"):
            raise SystemExit("a COLD-CI background row is not of class background")
        y[m] = code("coldci_background")
    m = neg & (sources == "ghana_point")
    if m.any():
        cls = attrs.loc[units[m], "CLASS"].to_numpy()
        unknown = set(cls.tolist()) - set(GHANA_CLASS)
        if unknown:
            raise SystemExit(f"unknown Ghana other-land-use classes {unknown}")
        y[m] = np.array([code(GHANA_CLASS[c]) for c in cls], dtype=np.int8)
    if (y < 0).any():
        raise SystemExit(f"unlabelled rows from sources {set(sources[y < 0].tolist())}")
    return y


def make_pipe(head: str, seed: int) -> Any:
    """B1's pipeline (StandardScaler, head) WITHOUT class weights: the binary balanced
    weights come in as row weights (binary_row_weights), not as multiclass 'balanced'. The
    head's random_state follows the run seed like aef_yearwindow_sweep (model_params)."""
    pipe = cc.build_pipeline(None, class_weight=None, model=head)
    if seed != cc.RANDOM_STATE:
        pipe.set_params(clf__random_state=seed)
    return pipe


def binary_row_weights(y_bin: np.ndarray, b1: np.ndarray | None) -> np.ndarray:
    """B1's effective per-row weights on these rows: sklearn's balanced weights of the
    binary labels (compass_models.balanced_row_weights) times the b1-shares weights."""
    return np.asarray(cm.balanced_row_weights(y_bin, "balanced", b1), dtype=np.float64)


def fit_multiclass(
    head: str,
    X: np.ndarray,
    y_class: np.ndarray,
    y_bin: np.ndarray,
    splits: list | None,
    b1: np.ndarray | None,
    seed: int,
    cost: Any,
    class_names: list[str],
) -> tuple[Any, dict]:
    """CV (OOF P(cocoa), cocoa-vs-rest t* = F1-max weighted with b1) and the final fit;
    every fit gets binary_row_weights of its own rows. splits None: t* from the full
    fit's training probabilities (quick test only)."""
    n_cls = len(class_names)
    info: dict[str, Any] = {"head": head, "cv": None}
    t_star = None
    if splits is not None:
        oof = np.full(len(y_class), np.nan, dtype=np.float32)
        oof_arg = np.full(len(y_class), -1, dtype=np.int8)
        with cost.stage(f"cv:{head}", n_pixels=len(y_class), n_dims=X.shape[1]):
            for k, (tr, te) in enumerate(splits):
                pipe = make_pipe(head, seed)
                fit(pipe, X[tr], y_class[tr],
                    binary_row_weights(y_bin[tr], None if b1 is None else b1[tr]))  # fmt: skip
                p = pipe.predict_proba(X[te])
                classes = np.asarray(pipe.named_steps["clf"].classes_)
                oof[te] = p[:, int(np.flatnonzero(classes == COCOA)[0])]
                oof_arg[te] = classes[p.argmax(axis=1)]
                _log(
                    f"  [{head}] fold {k}: cocoa AUROC {roc_auc_score(y_bin[te], oof[te]):.4f} "
                    f"macro F1 {f1_score(y_class[te], oof_arg[te], average='macro'):.4f} "
                    f"n={len(te):,}"
                )
        t_star = float(cc.select_threshold(oof, y_bin, "f1", b1))
        info["cv"] = {
            "t_star_oof_f1max": t_star,
            "cocoa_auroc_oof": float(roc_auc_score(y_bin, oof)),
            "cocoa_auprc_oof": float(average_precision_score(y_bin, oof)),
            "cocoa_f1_oof_at_t_star": float(f1_score(y_bin, oof >= t_star)),
            "cocoa_f1_oof_argmax": float(f1_score(y_bin, oof_arg == COCOA)),
            "macro_f1_oof_argmax": float(f1_score(y_class, oof_arg, average="macro")),
            "per_class_f1_oof_argmax": dict(
                zip(class_names, f1_score(y_class, oof_arg, average=None).tolist(), strict=True)
            ),
            "n_splits": len(splits),
        }
        _log(f"  [{head}] OOF cocoa AUROC {info['cv']['cocoa_auroc_oof']:.4f}, t*={t_star:.3f}")
    with cost.stage(f"fit:{head}", n_pixels=len(y_class), n_dims=X.shape[1]):
        pipe = make_pipe(head, seed)
        fit(pipe, X, y_class, binary_row_weights(y_bin, b1))
        if list(pipe.named_steps["clf"].classes_) != list(range(n_cls)):
            raise SystemExit("final fit saw fewer classes than class_names")
    if splits is None:
        p = pipe.predict_proba(X)[:, COCOA]
        t_star = float(cc.select_threshold(p, y_bin, "f1", b1))
        info["t_star_source"] = "training probabilities (no CV)"
    info["t_star"] = t_star
    info["t_star_weighted"] = b1 is not None
    info["row_weights"] = "binary balanced" + (" x b1-shares" if b1 is not None else "")
    return pipe, info


def fit(pipe: Any, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None) -> Any:
    """pipe.fit with per-row weights for the head (x2_transfer.fit_pipe)."""
    if sample_weight is None:
        return pipe.fit(X, y)
    return pipe.fit(X, y, clf__sample_weight=sample_weight)


def proba_all(
    pipe: Any, X: np.ndarray, years: list[int], inp: Any, chunk: int, n_classes: int
) -> np.ndarray:
    out = np.empty((len(X), n_classes), dtype=np.float32)
    for s in range(0, len(X), chunk):
        out[s : s + chunk] = pipe.predict_proba(rq1_eval.features(X[s : s + chunk], years, inp))
    return out


def unit_argmax_call(
    es: ce.EvalSet, arg: np.ndarray, n_classes: int = len(CLASS_NAMES)
) -> tuple[np.ndarray, int]:
    """Majority class per unit of the pixel argmax. A tie goes against cocoa (like the
    binary unit vote, where a tie is not cocoa): among tied classes the non-cocoa class
    with the lower index wins. Returns the calls and the number of tied units."""
    counts = np.zeros((es.n_units, n_classes), dtype=np.int64)
    np.add.at(counts, (es.pixel_unit, arg), 1)
    top = counts.max(axis=1)
    tied = (counts == top[:, None]).sum(axis=1) > 1
    order = np.arange(n_classes)
    rank = np.where(order == COCOA, n_classes, order)  # cocoa last among ties
    call = np.array(
        [
            int(sorted(np.flatnonzero(counts[i] == top[i]), key=lambda c: rank[c])[0])
            for i in range(es.n_units)
        ],
        dtype=np.int64,
    )
    return call, int(tied.sum())


def find_key(doc: Any, key: str) -> Any:
    """First value of `key` anywhere in a nested mapping (the spec's E0 block)."""
    if isinstance(doc, dict):
        if key in doc:
            return doc[key]
        for v in doc.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def fmt(v: float | None, spec: str = "+.3f") -> str:
    return "n/a" if v is None else format(v, spec)


def fmt_ci(ci: Any) -> str:
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "[n/a]"


def rule(delta: dict, f1_path: tuple[str, ...], auprc_path: tuple[str, ...]) -> dict:
    """E0 rule on one paired delta: both intervals exclude zero in favour of multiclass."""

    def get(path: tuple[str, ...]) -> dict:
        d: Any = delta
        for p in path:
            d = d[p]
        return d

    f1, ap = get(f1_path), get(auprc_path)
    f1_ci, ap_ci = f1["ci95"], ap["ci95"]
    wins = all(ci[0] is not None and ci[0] > 0 for ci in (f1_ci, ap_ci))
    return {
        "unit_vote_f1_delta": f1["point"],
        "unit_vote_f1_ci95": f1_ci,
        "auprc_delta": ap["point"],
        "auprc_ci95": ap_ci,
        "multiclass_wins": bool(wins),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help=xt.RUN_HELP)
    ap.add_argument("--results", type=Path, required=True, help=xt.RESULTS_HELP)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--spec", type=Path, default=SPEC)
    ap.add_argument("--heads", default="xgb")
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
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument(
        "--skip-cv",
        action="store_true",
        help="no CV: t* from the full fit's training probabilities (quick test only)",
    )
    ap.add_argument(
        "--max-rows", type=int, default=None, help="subsample the training rows (quick test only)"
    )
    args = ap.parse_args()
    heads = args.heads.split(",")
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = cc.remap_path(args.cache) or cc.remap_path(run_cfg["dataset_cache"])
    years = [int(y) for y in run_cfg["years"]]
    spec = yaml.safe_load(args.spec.read_text())
    train = [int(y) for y in spec["protocol"]["training_window"]]
    train = list(range(train[0], train[-1] + 1))
    if run_cfg["class_weight"] != "balanced" or run_cfg["seed"] != args.seed:
        raise SystemExit("B1 run config differs from the E0 assumptions (balanced, seed)")
    tw.resolve_seeds(run_cfg, args.seed, args.seed, False)  # E0 heads use --seed: = run head_seed
    setup = tw.setup_from_run(run_cfg, args.drop_train_classes, cache)
    dropped = tw.eval_drop(args.drop_classes, setup)
    class_names = class_names_after_drop(setup.drop_train_classes)
    n_cls = len(class_names)
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    tw.check_heads(args.run, heads, train, None)
    tw.check_results_drop(summary, dropped, str(args.results))
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="E0 multiclass", run=str(args.run), cache=str(cache))

    _log(f"Loading the training rows of the cache (set-up {setup.record()}) ...")
    with cost.stage("load_training"):
        rows = tw.load_training_rows(
            cache, years, train, setup, args.chunk, args.max_rows, args.seed, keep_attrs=True
        )
    X_w, units, sources, groups, y_bin = rows.X, rows.units, rows.sources, rows.groups, rows.y
    rows.X = None  # X_w holds them
    y_class = training_classes(cc.unit_attrs_frame(rows.extra), y_bin, units, sources, class_names)
    # the b1-shares weights of the binary B1 fit (None for an unweighted run): in the row
    # weights of every multiclass fit and in its t*
    b1 = rows.weights()
    class_counts = {c: int((y_class == i).sum()) for i, c in enumerate(class_names)}
    unit_counts = {c: len(np.unique(units[y_class == i])) for i, c in enumerate(class_names)}
    _log(f"training rows {len(y_class):,} x {X_w.shape[1]} dims; pixels per class {class_counts}")
    splits = None
    if not args.skip_cv:
        splits = cc.make_cv_splits(y_bin, groups, run_cfg.get("cv", "grouped"), seed=args.seed)

    models: dict[str, dict] = {}
    for head in heads:
        pipe, info = fit_multiclass(
            head, X_w, y_class, y_bin, splits, b1, args.seed, cost, class_names
        )
        t_star = info["t_star"]
        path = args.out / f"model_{head}.joblib"
        joblib.dump(pipe, path)
        meta = {
            "head": head,
            "classes": class_names,
            "class_sources": {c: CLASS_SOURCES[c] for c in class_names},
            "train_years": train,
            "t_star_cocoa_vs_rest": t_star,
            "n_rows": len(y_class),
            "class_pixels": class_counts,
            "class_units": unit_counts,
            "class_weight": None,
            "row_weights": info["row_weights"],
            "training": rows.record(),
            "b1_run": str(args.run),
            "cache": str(cache),
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        info["model_path"] = str(path)
        models[head] = {"pipe": pipe, "info": info}
        _log(f"  [{head}] model saved ({time.time() - T0:.0f}s)")
    del X_w

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    class_drop = tw.drop_holdout(hold, dropped, args.chunk)
    sets, skipped, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    comps = [k for k in rq1_eval.COMPONENTS if k in hold.X]

    b1_models = {
        m["model"]: m
        for m in rq1_eval.awe.discover_models(args.run, set(heads))
        if m["mode"] == "concat" and list(m["years"]) == train
    }
    result: dict[str, Any] = {
        **tw.provenance(rows, dropped, class_drop),
        "classes": class_names,
        "class_sources": {c: CLASS_SOURCES[c] for c in class_names},
        "class_pixels": class_counts,
        "class_units": unit_counts,
        "n_training_rows": len(y_class),
        "training_window": train,
        "windows": list(WINDOWS),
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "skipped_sets": skipped,
        "heads": {},
        "git_hash": _git_hash(),
        "b1_run": str(args.run),
        "cache": str(cache),
    }
    confusion: dict[str, Any] = {"classes": class_names, "heads": {}}
    for head in heads:
        pipe = models[head]["pipe"]
        info = models[head]["info"]
        bm = b1_models.get(head)
        if bm is None:
            raise SystemExit(f"no B1 concat {head} model on {train} in {args.run}")
        b1_pipe = joblib.load(bm["path"])
        cfg = bm["config_key"]
        hres: dict[str, Any] = {"multiclass": info, "b1_config_key": cfg, "windows": {}}
        hconf: dict[str, Any] = {}
        for w in WINDOWS:
            a, b = (int(x) for x in w.split("-"))
            inp = rq1_eval.window_input(list(range(a, b + 1)))
            doc = json.loads((args.results / cfg / f"{inp.key}.json").read_text())
            thr_b1 = {k: float(v) for k, v in doc["thresholds"].items()}
            _log(
                f"[{head}] predicting {inp.key} (binary t* {thr_b1['own_t_star']:.3f}, multiclass t* {info['t_star']:.3f}) ..."
            )
            with cost.stage(f"predict:{head}:{w}", n_pixels=sum(len(hold.X[k]) for k in comps)):
                pm = {k: proba_all(pipe, hold.X[k], years, inp, args.chunk, n_cls) for k in comps}
                pb = {
                    k: rq1_eval.predict(b1_pipe, hold.X[k], years, inp, args.chunk) for k in comps
                }
            wres: dict[str, Any] = {"thresholds_binary": thr_b1, "sets": {}}
            unit_rows = []
            for name, s in sets.items():
                sel = list(s.keys)
                p_mc = np.concatenate([pm[k][:, COCOA].astype(np.float64) for k in sel])
                arg = np.concatenate([pm[k].argmax(axis=1) for k in sel])
                p_arg = (arg == COCOA).astype(np.float64)
                p_b = np.concatenate([pb[k] for k in sel])
                kw = {"mean_primary_sources": rq1_eval.MEAN_PRIMARY_SOURCES, "wilson": s.small_set}
                ev_b = ce.evaluate(
                    s.es,
                    p_b,
                    s.draws,
                    {"own_t_star": thr_b1["own_t_star"], "matched_area": thr_b1["matched_area"]},
                    **kw,
                )
                ev_t = ce.evaluate(s.es, p_mc, s.draws, {"own_t_star": info["t_star"]}, **kw)
                ev_a = ce.evaluate(s.es, p_arg, s.draws, {"own_t_star": 0.5}, **kw)
                d_t = ce.paired_delta(ev_t, ev_b, on_missing="drop")
                d_a = ce.paired_delta(ev_a, ev_b, on_missing="drop")
                d_a["delta"].pop("threshold_free", None)  # a 0/1 array has no ranking
                lvl = ev_b.summary.get("primary_level", "unit_vote")
                verdicts = {}
                for opname, d in (("own_t_star", d_t), ("argmax", d_a)):
                    for ap_lvl in ("unit_mean", "pixel"):
                        verdicts[f"{opname}__auprc_{ap_lvl}"] = rule(
                            {**d["delta"], "threshold_free": d_t["delta"]["threshold_free"]},
                            ("operating_points", "own_t_star", "unit_vote", "f1"),
                            ("threshold_free", ap_lvl, "auprc"),
                        )
                wres["sets"][name] = {
                    "primary_level": lvl,
                    "binary": ev_b.summary,
                    "multiclass_t_star": ev_t.summary,
                    "multiclass_argmax": ev_a.summary,
                    "delta_t_star_minus_binary": d_t,
                    "delta_argmax_minus_binary": d_a,
                    "rule": verdicts,
                }
                # E6 units
                call, n_ties = unit_argmax_call(s.es, arg, n_cls)
                wres["sets"][name]["e6_tied_units"] = n_ties
                unit_rows.append(
                    pd.DataFrame(
                        {
                            "set": name,
                            "unit_id": s.es.unit_id,
                            "source": s.es.unit_source,
                            "reference_cls": s.es.unit_cls,
                            "y": s.es.unit_y,
                            "cell": s.es.cells[s.es.unit_cell],
                            "n_pixels": s.es.unit_n_pixels,
                            "call": [class_names[c] for c in call],
                            "mean_p_cocoa": np.bincount(
                                s.es.pixel_unit, weights=p_mc, minlength=s.es.n_units
                            )
                            / s.es.unit_n_pixels,
                            "mean_p_binary": np.bincount(
                                s.es.pixel_unit, weights=p_b, minlength=s.es.n_units
                            )
                            / s.es.unit_n_pixels,
                        }
                    )
                )
                fs = wres["sets"][name]["rule"]["own_t_star__auprc_unit_mean"]
                _log(
                    f"  {name}: unit-vote F1 delta {fmt(fs['unit_vote_f1_delta'])} "
                    f"{fmt_ci(fs['unit_vote_f1_ci95'])}, unit-mean AUPRC delta "
                    f"{fmt(fs['auprc_delta'])} {fmt_ci(fs['auprc_ci95'])} -> "
                    f"{'multiclass' if fs['multiclass_wins'] else 'binary'}"
                )
            ut = pd.concat(unit_rows, ignore_index=True)
            ut.to_parquet(args.out / f"e6_units_{head}_{w}.parquet", index=False)
            # confusion: reference cls (as in the cache) x multiclass call, units of every set
            # that are not duplicated across sets (ghana/cssvd are subsets of field_sets)
            base = ut[ut["set"].isin(["field_sets", "coldci", "map_derived"])]
            cm = pd.crosstab(base["reference_cls"], base["call"])
            hconf[w] = {
                "n_units": len(base),
                "rows_reference_cls": cm.index.tolist(),
                "cols_call": cm.columns.tolist(),
                "matrix": cm.to_numpy().tolist(),
                "by_source": {
                    src: pd.crosstab(g["reference_cls"], g["call"]).to_dict()
                    for src, g in base.groupby("source")
                },
            }
            hres["windows"][w] = wres
        result["heads"][head] = hres
        confusion["heads"][head] = hconf

    # E0 verdict: field sets, map head first in --heads, own t*, unit-mean AUPRC (primary),
    # with the other three readings beside it
    head0 = heads[0]
    fs = result["heads"][head0]["windows"][WINDOWS[0]]["sets"]["field_sets"]["rule"]
    result["e0_decision"] = {
        "head": head0,
        "window": WINDOWS[0],
        "set": "field_sets",
        "primary_reading": "own_t_star__auprc_unit_mean",
        "readings": fs,
        "rq2_model": "multiclass"
        if fs["own_t_star__auprc_unit_mean"]["multiclass_wins"]
        else "binary",
        "rule": find_key(spec, "E0")["rule"],
    }
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "e0_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    (args.out / "e6_confusion.json").write_text(json.dumps(confusion, indent=1))
    lines = [
        f"E0: binary vs multiclass ({', '.join(heads)}), classes {class_names}",
        f"training rows {len(y_class):,}; pixels per class {class_counts}",
        f"decision ({head0}, {WINDOWS[0]}, field sets): RQ2 model = {result['e0_decision']['rq2_model']}",
    ]
    for head in heads:
        for w in WINDOWS:
            for name, s in result["heads"][head]["windows"][w]["sets"].items():
                r = s["rule"]
                for key, v in r.items():
                    lines.append(
                        f"  {head} {w} {name:11s} {key:28s} F1 {fmt(v['unit_vote_f1_delta'])} "
                        f"{fmt_ci(v['unit_vote_f1_ci95'])}  AUPRC {fmt(v['auprc_delta'])} "
                        f"{fmt_ci(v['auprc_ci95'])}  -> {'multiclass' if v['multiclass_wins'] else 'binary'}"
                    )
    (args.out / "e0_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
