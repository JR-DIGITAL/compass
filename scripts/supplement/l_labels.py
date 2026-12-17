"""L1-L3: how many labels, from where (experiments.yaml rq4_labels_cost; figure
fig:rq4-labels, table tab:rq4-provenance).

Every model is trained on a subset of the B1 training rows of the dataset cache with the
helpers of scripts/x2_transfer.py (same labels, buffers, held-out cells and draws as B1;
each subset with its own grouped five-fold split and OOF F1-max t*; head random_state
follows the seed as in B1). The background rows are always all of B1's; only the cocoa
polygons change:

    L1  label-count curve: n cocoa polygons drawn uniformly from the pooled B1 cocoa units
        (COLD-CI cocoa polygons, Ghana farms, CSSVD plots), n in --sizes, seeds in
        --seeds; "all" is the B1 model (the capped pool; the caps are the unit counts per
        source printed in the result)
    L2  provenance curves: every cocoa polygon of one source only (coldci, ghana_farm,
        cssvd), same negatives
    L3  provenance at equal n: n = min(--equal-n, smallest source pool) polygons per
        source, seeds in --seeds, evaluated on every held-out set

Per config and head: fit, held-out prediction for the training window 2019-2021 and the
forward window 2023-2025, own t* and matched-area threshold, rq1_eval's sets with the
seed-0 draws, units parquet, paired deltas against the B1 model.

Writes <out>/l_result.json, l_summary.txt, units_<config>_<head>_<window>.parquet,
model_<config>_<head>.joblib (+ .meta.json), cost_log.json.

    uv run python scripts/supplement/l_labels.py [--heads xgb,lr] [--sizes 25,50,100,250,500,1000]
        [--seeds 0,1,2] [--equal-n 500] [--only l1,l2,l3]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402
import x2_transfer as xt  # noqa: E402

OUT = REPO / "data/results/L_labels"
COCOA_SOURCES = ("coldci", "ghana_farm", "cssvd")
T0 = time.time()
_log = xt._log


def cocoa_pool(units: np.ndarray, sources: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Cocoa units per source (COLD-CI rows with y = 1 are the cocoa polygons)."""
    pool = {}
    for src in COCOA_SOURCES:
        m = (sources == src) & (y == 1)
        pool[src] = np.unique(units[m])
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=xt.RUN)
    ap.add_argument("--results", type=Path, default=xt.RESULTS)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--aoi-sample", type=Path, default=xt.AOI)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--heads", default="xgb,lr")
    ap.add_argument("--sizes", default="25,50,100,250,500,1000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--equal-n", type=int, default=500)
    ap.add_argument("--only", default="l1,l2,l3")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--max-rows", type=int, default=None, help="quick test only")
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="run anyway with the old loader (unweighted, galamsey kept); L1-L3 are not in "
        "the paper (2026-11-03)",
    )
    args = ap.parse_args()
    if not args.legacy:
        raise SystemExit(
            "l_labels.py (L1-L3) is dropped from the paper (2026-11-03). It uses the "
            "old loader x2_transfer.load_training: unweighted fits with the galamsey points "
            "kept, unlike the no-mining set-up. RQ4 is l_ablation.py. Pass --legacy to run "
            "it anyway."
        )
    heads = args.heads.split(",")
    parts = set(args.only.split(","))
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = args.cache or cc.remap_path(run_cfg["dataset_cache"])
    years = [int(y) for y in run_cfg["years"]]
    train = [int(y) for y in run_cfg["windows"][0].split("-")]
    train = list(range(train[0], train[-1] + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="L1-L3 labels", run=str(args.run), cache=str(cache))
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    ref_shares = summary["reference_shares"]
    grid = float(ref_shares[heads[0]].get("grid", 0.01))

    _log("Loading the training rows of the cache ...")
    X_w, units, sources, groups, y = xt.load_training(cache, years, train, args.max_rows, args.seed)
    pool = cocoa_pool(units, sources, y)
    caps = {k: len(v) for k, v in pool.items()}
    all_units = np.concatenate(list(pool.values()))
    bg = y == 0
    _log(f"cocoa polygons per source {caps}, background rows {int(bg.sum()):,}")

    configs: list[tuple[str, np.ndarray, dict]] = []
    seeds = [int(s) for s in args.seeds.split(",")]
    if "l1" in parts:
        for n in (int(x) for x in args.sizes.split(",")):
            for s in seeds:
                rng = np.random.default_rng(10_000 + 100 * s + n)
                chosen = rng.choice(all_units, min(n, len(all_units)), replace=False)
                m = bg | np.isin(units, chosen)
                by_src = {k: int(np.isin(chosen, v).sum()) for k, v in pool.items()}
                configs.append(
                    (
                        f"l1_n{n}_s{s}",
                        m,
                        {
                            "part": "l1",
                            "n_polygons": len(chosen),
                            "seed": s,
                            "polygons_by_source": by_src,
                        },
                    )
                )
    if "l2" in parts:
        for src, u in pool.items():
            m = bg | np.isin(units, u)
            configs.append((f"l2_{src}", m, {"part": "l2", "source": src, "n_polygons": len(u)}))
    if "l3" in parts:
        n_eq = min(args.equal_n, min(caps.values()))
        for src, u in pool.items():
            for s in seeds:
                rng = np.random.default_rng(20_000 + 100 * s)
                chosen = rng.choice(u, n_eq, replace=False)
                m = bg | np.isin(units, chosen)
                configs.append(
                    (
                        f"l3_{src}_s{s}",
                        m,
                        {"part": "l3", "source": src, "n_polygons": int(n_eq), "seed": s},
                    )
                )

    models: dict[str, dict] = {}
    for name, mask, meta in configs:
        info = {
            "n_rows": int(mask.sum()),
            "n_pos": int(y[mask].sum()),
            "n_cells": len(np.unique(groups[mask])),
        }
        _log(
            f"config {name}: {info['n_rows']:,} rows, {info['n_pos']:,} cocoa px, {meta.get('n_polygons')} polygons, {info['n_cells']:,} cells"
        )
        for head in heads:
            try:
                pipe, finfo = xt.fit_config(
                    name, head, X_w[mask], y[mask], groups[mask], args.seed, cost, args.out
                )
            except ValueError as e:  # too few positive groups for a grouped five-fold split
                _log(f"  [{name} {head}] CV failed ({e}); t* from the training probabilities")
                pipe = xt.make_pipe(head, args.seed)
                pipe.fit(X_w[mask], y[mask])
                p = pipe.predict_proba(X_w[mask])[:, 1]
                t_star = float(xt.cc.select_threshold(p, y[mask], "f1"))
                finfo = {
                    "t_star": t_star,
                    "cv": None,
                    "t_star_source": "training probabilities (CV failed)",
                    "n_rows": int(mask.sum()),
                    "pos_frac": float(y[mask].mean()),
                }
            models[f"{name}:{head}"] = {
                "pipe": pipe,
                "meta": {**meta, **info, **finfo, "config": name, "head": head},
            }
    del X_w
    models.update(xt.b1_reference_models(args.run, args.results, heads, train, len(y)))

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    sets, skipped, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    aoi = rq1_eval.AoiSample(args.aoi_sample)
    result: dict[str, Any] = {
        "git_hash": xt._git_hash(),
        "b1_run": str(args.run),
        "cache": str(cache),
        "training_window": train,
        "windows": list(xt.WINDOWS),
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "cocoa_pool_caps": caps,
        "n_background_rows": int(bg.sum()),
        "sizes": [int(x) for x in args.sizes.split(",")],
        "seeds": seeds,
        "equal_n": min(args.equal_n, min(caps.values())),
        "reference_shares": {h: ref_shares[h] for h in heads},
        "skipped_sets": skipped,
        "configs": {},
    }
    result["configs"], evals = xt.score_configs(
        models, hold, sets, aoi, ref_shares, grid, cost, args.out, years, args.chunk
    )
    xt.add_deltas(result["configs"], evals, sets)
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "l_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    lines = [f"L1-L3: caps {caps}, equal n {result['equal_n']}"]
    for key, cres in result["configs"].items():
        for w in xt.WINDOWS:
            parts_ = []
            for sname in ("field_sets", "ghana", "coldci", "cssvd"):
                s_ = cres["windows"][w]["sets"].get(sname)
                if not s_:
                    continue
                sm = s_["summary"]
                lvl = sm.get("primary_level", "unit_vote")
                op = sm["operating_points"]["own_t_star"][lvl]["point"]
                auc = sm["threshold_free"]["pixel"]["point"].get("auroc")
                parts_.append(
                    f"{sname} AUROC {xt.fmt(auc)} R {xt.fmt(op.get('recall'))} FPR {xt.fmt(op.get('fpr'))}"
                )
            lines.append(f"  {key:24s} {w}: " + " | ".join(parts_))
    (args.out / "l_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
