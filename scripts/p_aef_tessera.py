"""Paired differences between two products (default AEF minus TESSERA) on the common test sites (plan step 5,
"TESSERA mirror fill and full AEF vs TESSERA comparison").

Reads the unit tables of the two common-unit runs of rq1_eval (each product scored on the
units the other kept: data/results/B1_aef_on_tessera_units and
data/results/B1_tessera_on_aef_units). Per head, model (three-year model, and the single-year model as
`<prefix>_pooled`), input and evaluation set (rq1_eval.SETS), the two tables must hold the same units. The bootstrap draws are rebuilt with compass_eval.make_draws on the set's cells and
must carry the fingerprint that rq1_eval recorded on both sides, so every replicate is the
same resample of held-out blocks for both products. A 2 km map-derived square can straddle
two cells and take a different one per product (n_sites_other_cell); each product keeps its
own assignment, as in its rq1_eval result. Both runs must have dropped the same held-out
classes (rq1_eval --drop-classes, data_paths "drop_classes"). Before any difference is reported,
each side's point value and interval are recomputed from its unit table and checked
against its rq1_eval result file.

Metrics (site level, rq1_eval's primary rule: unit mean for point sources, majority vote
otherwise):
    recall (detection rate) and fpr (false-positive rate) at own_t_star (training
    threshold) and matched_area (area-matched threshold), and the site-level AUROC on the
    unit mean probability (threshold_free unit_mean). Pixel-level AUROC is not paired: the
    two products keep different pixels inside a site.
Delta = AEF minus TESSERA, percentile 95 % interval over the shared draws. Sets with fewer
than rq1_eval.SMALL_SET_CELLS cells are reported, not compared (no delta).

Any two products: --a/--b name the two common-unit runs and --name-a/--name-b the products
(defaults AEF and TESSERA); result keys and labels follow the names.

Writes <out>/p_result.json and <out>/p_summary.txt.

    uv run python scripts/p_aef_tessera.py [--heads xgb,lr,rf,mlp] [--out data/results/P_aef_tessera]
    uv run python scripts/p_aef_tessera.py --name-a olmo --a data/results/B1_olmo_on_aef_units \
        --name-b aef --b data/results/B1_aef_on_olmo_units --out data/results/P_olmo_aef
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402

AEF = REPO / "data/results/B1_aef_on_tessera_units"
TESSERA = REPO / "data/results/B1_tessera_on_aef_units"
OUT = REPO / "data/results/P_aef_tessera"
OPS = ("own_t_star", "matched_area")
RATES = ("recall", "fpr")
TOL = 1e-9


def _log(msg: str) -> None:
    print(msg, flush=True)


def inputs_of(run: Path, config: str) -> list[str]:
    return sorted(p.stem for p in (run / config).glob("*.json"))


def config_key(prefix: str, head: str) -> str:
    """rq1_eval's config key: logistic regression has no head suffix."""
    return prefix if head == "lr" else f"{prefix}_{head}"


def unit_rows(run: Path, config: str, inp: str, keys: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_parquet(run / f"units_{config}_{inp}.parquet")
    df = df[df["component"].isin(keys)].copy()
    return df.sort_values(["component", "unit_id"]).reset_index(drop=True)


def metrics(df: pd.DataFrame, draws: ce.Draws, op: str | None) -> tuple[dict, dict]:
    """(point, replicates) for one product: rates at `op`, or the unit-mean AUROC."""
    cell = np.searchsorted(draws.cells, df["cell"].astype(str).to_numpy())
    if not np.array_equal(draws.cells[cell], df["cell"].astype(str).to_numpy()):
        raise SystemExit("unit cells missing from the draws")
    y = df["y"].to_numpy().astype(np.int8)
    score = df["mean_prob"].to_numpy()
    ones = np.ones((1, draws.cells.size), dtype=draws.weights.dtype)
    kw: dict[str, Any] = {"score": score, "y": y, "cell": cell}
    if op is None:
        kw.update(pred=None, rank=True)
        keep = ("auroc",)
    else:
        kw.update(pred=df[f"primary_{op}"].to_numpy().astype(bool), rank=False)
        keep = RATES
    rep = ce.weighted_metrics(weights=draws.weights, **kw)
    pt = ce.weighted_metrics(weights=ones, **kw)
    return {k: float(pt[k][0]) for k in keep}, {k: rep[k] for k in keep}


def check_side(name: str, res: dict, point: dict, reps: dict, op: str | None, primary: str) -> None:
    """Recomputed point and interval must equal the rq1_eval result file."""
    if op is None:
        blk = res["threshold_free"]["unit_mean"]
    else:
        blk = res["operating_points"][op][primary]
    for k, v in point.items():
        ref_pt, ref_ci = blk["point"][k], blk["ci95"][k]
        ci = ce._ci(reps[k])
        ok_pt = (ref_pt is None and np.isnan(v)) or abs(ref_pt - v) <= TOL
        ok_ci = all(
            (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= TOL)
            for a, b in zip(ref_ci, ci, strict=True)
        )
        if not (ok_pt and ok_ci):
            raise SystemExit(
                f"{name} {op or 'threshold_free'} {k}: recomputed {v} {ci} != rq1_eval "
                f"{ref_pt} {ref_ci}"
            )


def check_same_share(doc_a: dict, doc_b: dict, where: str) -> None:
    """A run with a fixed matched-area share (rq1_eval --reference-share) is compared only
    with a run that used the same share; two runs with their own shares are compared as
    before (each product at its own mapped area)."""
    ma = [d.get("matched_area") or {} for d in (doc_a, doc_b)]
    fixed = [m.get("reference_from") == "--reference-share" for m in ma]
    if any(fixed) and (not all(fixed) or ma[0]["reference_share"] != ma[1]["reference_share"]):
        raise SystemExit(
            f"{where}: matched-area reference shares differ "
            f"({[(m.get('reference_from'), m.get('reference_share')) for m in ma]})"
        )


def check_same_drop(doc_a: dict, doc_b: dict, where: str) -> None:
    """Two rq1_eval outputs are paired only when they dropped the same held-out classes
    (rq1_eval --drop-classes) and their runs the same training classes (the sweep's
    --drop-train-classes, rq1_eval's "train_class_drop"); absent or null = none dropped."""
    drops = [sorted((d.get("data_paths") or {}).get("drop_classes") or []) for d in (doc_a, doc_b)]
    if drops[0] != drops[1]:
        raise SystemExit(f"{where}: dropped held-out classes differ ({drops[0]} vs {drops[1]})")
    train = [sorted((d.get("train_class_drop") or {}).get("classes") or []) for d in (doc_a, doc_b)]
    if train[0] != train[1]:
        raise SystemExit(f"{where}: dropped training classes differ ({train[0]} vs {train[1]})")


def compare(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    draws: ce.Draws,
    res_a: dict,
    res_b: dict,
    names: tuple[str, str] = ("aef", "tessera"),
) -> dict[str, Any]:
    """Paired product a minus product b per operating point and metric."""
    out: dict[str, Any] = {}
    ops = [o for o in OPS if o in res_a["operating_points"] and o in res_b["operating_points"]]
    for op in (*ops, None):
        key = op or "threshold_free_unit_mean"
        pa, ra = metrics(df_a, draws, op)
        pb, rb = metrics(df_b, draws, op)
        check_side(names[0], res_a, pa, ra, op, res_a["primary_level"])
        check_side(names[1], res_b, pb, rb, op, res_b["primary_level"])
        blk = {}
        for k in pa:
            ci = ce._ci(ra[k] - rb[k])
            excl = None if None in ci else bool(ci[0] > 0 or ci[1] < 0)
            blk[k] = {
                names[0]: pa[k],
                names[1]: pb[k],
                "delta": pa[k] - pb[k],
                "ci95": ci,
                "excludes_zero": excl,
            }
        out[key] = blk
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", "--aef", dest="aef", type=Path, default=AEF)
    ap.add_argument("--b", "--tessera", dest="tessera", type=Path, default=TESSERA)
    ap.add_argument("--name-a", default="aef")
    ap.add_argument("--name-b", default="tessera")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--heads", default="xgb,lr,rf,mlp")
    ap.add_argument("--config-prefix", default="2019-2021")
    args = ap.parse_args()

    na, nb = args.name_a, args.name_b
    if na == nb:
        raise SystemExit("--name-a and --name-b must differ")
    if {na, nb} & {"delta", "ci95", "excludes_zero", "note"}:
        raise SystemExit("--name-a/--name-b must not be a result key (delta, ci95, ...)")
    result: dict[str, Any] = {
        f"{na}_run": str(args.aef),
        f"{nb}_run": str(args.tessera),
        "names": [na, nb],
        "delta": f"{na.upper()} minus {nb.upper()}",
        "level": "site (rq1_eval primary rule); AUROC on the site mean probability",
        "results": {},
    }
    lines = [
        f"Paired {na.upper()} - {nb.upper()} on the common test sites (95 % percentile intervals)"
    ]
    configs = [
        config_key(prefix, head)
        for prefix in (args.config_prefix, f"{args.config_prefix}_pooled")
        for head in args.heads.split(",")
    ]
    for config in configs:
        ins = inputs_of(args.aef, config)
        if not ins:
            raise SystemExit(f"{config}: no results in {args.aef}")
        if ins != inputs_of(args.tessera, config):
            raise SystemExit(f"{config}: the two runs have different inputs")
        for inp in ins:
            doc_a = json.loads((args.aef / config / f"{inp}.json").read_text())
            doc_t = json.loads((args.tessera / config / f"{inp}.json").read_text())
            check_same_share(doc_a, doc_t, f"{config}/{inp}")
            check_same_drop(doc_a, doc_t, f"{config}/{inp}")
            res_a, res_t = doc_a["sets"], doc_t["sets"]
            for set_name, (_block, keys) in rq1_eval.SETS.items():
                if set_name not in res_a or set_name not in res_t:
                    continue
                a = unit_rows(args.aef, config, inp, keys)
                t = unit_rows(args.tessera, config, inp, keys)
                same = ["component", "unit_id", "y"]
                if len(a) != len(t) or not a[same].astype(str).equals(t[same].astype(str)):
                    raise SystemExit(
                        f"{config}/{inp}/{set_name}: unit sets differ ({len(a)} vs {len(t)})"
                    )
                # a 2 km map-derived square can straddle two H3 cells; its cell follows the
                # pixels a product kept, so a few sites sit in another (drawn) cell per side
                n_other = int((a["cell"].astype(str) != t["cell"].astype(str)).sum())
                boot = res_a[set_name]["bootstrap"]
                cells = pd.concat([a["cell"], t["cell"]]).astype(str)
                draws = ce.make_draws(cells, boot["n_draws"], boot["seed"])
                for side, res in ((na, res_a), (nb, res_t)):
                    if res[set_name]["bootstrap"]["fingerprint"] != draws.fingerprint:
                        raise SystemExit(f"{config}/{inp}/{set_name}: {side} draws differ")
                small = bool(res_a[set_name]["small_set"])
                blk = compare(a, t, draws, res_a[set_name], res_t[set_name], (na, nb))
                if small:
                    for m in blk.values():
                        for v in m.values():
                            v.update(ci95=None, excludes_zero=None, note="small set, not compared")
                result["results"].setdefault(config, {}).setdefault(inp, {})[set_name] = {
                    "n_sites": len(a),
                    "n_sites_other_cell": n_other,
                    "n_cells": int(draws.cells.size),
                    "draws_fingerprint": draws.fingerprint,
                    "small_set": small,
                    **blk,
                }
                for op, m in blk.items():
                    for k, v in m.items():
                        ci = v["ci95"]
                        if ci is None:
                            cis = "small set"
                        elif None in ci:
                            cis = "n/a"
                        else:
                            cis = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
                        lines.append(
                            f"{config:22s} {inp:22s} {set_name:12s} {op:24s} {k:6s} "
                            f"{na.upper()} {v[na]:.3f} {nb.upper()} {v[nb]:.3f} "
                            f"d {v['delta']:+.3f} {cis}{' *' if v['excludes_zero'] else ''}"
                        )
            _log(f"  {config} {inp}: done")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "p_result.json").write_text(json.dumps(result, indent=1))
    (args.out / "p_summary.txt").write_text("\n".join(lines) + "\n")
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
