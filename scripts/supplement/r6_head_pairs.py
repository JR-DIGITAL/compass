"""R6 (SRS paper revision, 2026-11-24): product contrasts per classifier, paired site AUROC.

For each comparison classifier and the map classifier, the product differences (AEF minus
TESSERA, AEF minus OlmoEarth, TESSERA minus OlmoEarth) of the site AUROC on the common test
sites, field sets and COLD-CI set, both windows. No refits: reads the per-site predictions that
scripts/ref_heads.py wrote (units_ref_<head>_<window>.parquet, units_all_xgb_<window>.parquet).

Heads and runs (common units, --units-from, GS draws):
    mlp      h200_rv/RMS_<p>     (MLP comparison classifier)
    knn      h200_rk/RHKS_<p>    (k 5-200 chosen by CV)
    lrtuned  h200_rh/RHS_<p>     (C chosen by CV)
    xgb      h200_rv/RMS_<p>     (the run's map classifier, re-scored in the same run)

Opt-in heads (not in the default --heads; revision, 2026-11-26), the same classifier with
AEF on its dequantised embedding (ref_heads.py --dequantise-aef, common units) and TESSERA and
OlmoEarth from the runs above (their input is unchanged):
    lrtuned_deq  AEF h200_rd/RHDS_aef,  TESSERA and OlmoEarth h200_rh/RHS_<p>
    knn_deq      AEF h200_rd/RHKDS_aef, TESSERA and OlmoEarth h200_rk/RHKS_<p>
Use them with --out <root>/R6D_head_pairs so the R6 output stays as it is:
    uv run python scripts/supplement/r6_head_pairs.py --heads lrtuned_deq,knn_deq --out <root>/R6D_head_pairs
Every run's reference_input is checked (aef_dequantised for the AEF run of a _deq head,
as_cached for every other run).

Scoring follows scripts/supplement/r5_retrain_pairs.py: site AUROC on the unit mean probability,
compass_eval.weighted_metrics(rank=True), compass_eval.make_draws on the set's H3 cells with
the n_draws and seed stored in the run. Checks before any number is written (stops otherwise):
  * every product's table holds the same (set, unit_id, y, cell) rows for a set and window;
  * the rebuilt draws carry the fingerprint stored in each run's ref_heads_result.json;
  * the recomputed point AUROC and interval of each product equal the stored unit_mean values.

    OMP_NUM_THREADS=8 nice -n 19 uv run python scripts/supplement/r6_head_pairs.py
Writes r6_result.json and r6_summary.txt to <root>/R6_head_pairs/.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import compass_eval as ce
import numpy as np
import pandas as pd
from r5_retrain_pairs import auroc, sha256

COMPASS = Path(__file__).resolve().parents[2]
ROOT = cc.RESULTS_ROOT
PRODUCTS = ("aef", "tessera", "olmo")
SETS = ("field_sets", "coldci")
WINDOWS = ("2019-2021", "2023-2025")
HEADS = {
    "mlp": ("h200_rv/RMS_{p}", "ref:mlp", "units_ref_mlp_{w}.parquet"),
    "knn": ("h200_rk/RHKS_{p}", "ref:knn", "units_ref_knn_{w}.parquet"),
    "lrtuned": ("h200_rh/RHS_{p}", "ref:lrtuned", "units_ref_lrtuned_{w}.parquet"),
    "xgb": ("h200_rv/RMS_{p}", "all:xgb", "units_all_xgb_{w}.parquet"),
}
DEFAULT_HEADS = ",".join(HEADS)
# opt-in: AEF dequantised (own run folder), TESSERA and OlmoEarth as in the head named first
DEQ_HEADS = {
    "lrtuned_deq": ("lrtuned", "h200_rd/RHDS_aef"),
    "knn_deq": ("knn", "h200_rd/RHKDS_aef"),
}
for _h, (_base, _aef) in DEQ_HEADS.items():
    HEADS[_h] = ({"aef": _aef, "*": HEADS[_base][0]}, *HEADS[_base][1:])


def run_dir(run_t: str | dict, p: str) -> str:
    """Run folder of product p: a template, or per product with '*' for the others."""
    if isinstance(run_t, dict):
        run_t = run_t.get(p, run_t["*"])
    return run_t.format(p=p)


def want_input(head: str, p: str) -> str:
    return "aef_dequantised" if head in DEQ_HEADS and p == "aef" else "as_cached"


TOL = 1e-9


def table(path: Path, set_key: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df["set"] == set_key]  # ref_heads writes one row per unit and set
    if df.empty:
        raise SystemExit(f"{path}: no rows of set {set_key}")
    return df.sort_values(["set", "unit_id"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default <root>/R6_head_pairs")
    ap.add_argument("--heads", default=DEFAULT_HEADS, help=f"default {DEFAULT_HEADS}; "
                    f"opt-in {','.join(DEQ_HEADS)}")  # fmt: skip
    a = ap.parse_args(argv)
    deq = any(h in DEQ_HEADS for h in a.heads.split(","))
    out = a.out or a.root / ("R6D_head_pairs" if deq else "R6_head_pairs")
    if deq and out.resolve() == (a.root / "R6_head_pairs").resolve():
        raise SystemExit("dequantised heads must not write into R6_head_pairs (paper R6 macros)")
    git = subprocess.run(
        ["git", "-C", str(COMPASS), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            [
                "git",
                "-C",
                str(COMPASS),
                "status",
                "--porcelain",
                "scripts/supplement/r6_head_pairs.py",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    result: dict = {
        "what": "site AUROC (unit mean probability) product differences per classifier, common "
        "test sites, paired cluster bootstrap with the stored draws",
        "script": "scripts/supplement/r6_head_pairs.py",
        "compass_commit": git,
        "script_uncommitted": dirty,
        "inputs": {},
        "heads": {},
    }
    lines = []
    for head in a.heads.split(","):
        run_t, cfg_key, unit_t = HEADS[head]
        docs, files = {}, {}
        for p in PRODUCTS:
            d = a.root / run_dir(run_t, p)
            f = d / "ref_heads_result.json"
            docs[p] = json.loads(f.read_text())
            if not docs[p].get("units_from"):
                raise SystemExit(f"{f}: not a common-unit run")
            got = docs[p].get("reference_input") or "as_cached"
            if got != want_input(head, p):
                raise SystemExit(f"{f}: reference input {got}, {head} needs {want_input(head, p)}")
            files[p] = {"result": f}
        for w in WINDOWS:
            for s in SETS:
                tabs, blks = {}, {}
                for p in PRODUCTS:
                    uf = a.root / run_dir(run_t, p) / unit_t.format(w=w)
                    files[p][f"units_{w}"] = uf
                    tabs[p] = table(uf, s)
                    blks[p] = docs[p]["configs"][cfg_key]["windows"][w]["sets"][s]["summary"]
                cols = ["set", "unit_id", "y", "cell"]
                ref = tabs[PRODUCTS[0]][cols].astype(str)
                for p in PRODUCTS[1:]:
                    if not tabs[p][cols].astype(str).equals(ref):
                        raise SystemExit(f"{head} {w} {s}: {p} units differ from {PRODUCTS[0]}")
                b0 = blks[PRODUCTS[0]]["bootstrap"]
                nd, seed = int(b0["n_draws"]), int(b0["seed"])
                draws = ce.make_draws(ref["cell"], nd, seed)
                for p in PRODUCTS:
                    b = blks[p]["bootstrap"]
                    if b["fingerprint"] != draws.fingerprint or int(b["n_draws"]) != nd:
                        raise SystemExit(f"{head} {w} {s} {p}: stored draws != rebuilt")
                y = ref["y"].astype(int).to_numpy().astype(np.int8)
                cell = np.searchsorted(draws.cells, ref["cell"].to_numpy())
                vals = {}
                for p in PRODUCTS:
                    score = tabs[p]["mean_prob"].to_numpy().astype(np.float64)
                    pt, rep = auroc(score, y, cell, draws)
                    ci = ce._ci(rep)
                    st = blks[p]["threshold_free"]["unit_mean"]
                    if abs(pt - st["point"]["auroc"]) > TOL or any(
                        abs(x - z) > TOL for x, z in zip(ci, st["ci95"]["auroc"], strict=True)
                    ):
                        raise SystemExit(f"{head} {w} {s} {p}: recomputed {pt} {ci} != stored")
                    vals[p] = (pt, rep, ci)
                blk = result["heads"].setdefault(head, {}).setdefault(w, {})[s] = {
                    "n_sites": len(ref),
                    "n_cells": int(draws.cells.size),
                    "draws_fingerprint": draws.fingerprint,
                    "auroc": {p: {"point": v[0], "ci95": v[2]} for p, v in vals.items()},
                    "pairs": {},
                }
                for pa, pb in itertools.combinations(PRODUCTS, 2):
                    d_rep = vals[pa][1] - vals[pb][1]
                    ci = ce._ci(d_rep)
                    delta = vals[pa][0] - vals[pb][0]
                    blk["pairs"][f"{pa}-{pb}"] = {
                        "delta": delta,
                        "ci95": ci,
                        "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
                        "p_boot": float(2 * min(np.mean(d_rep <= 0), np.mean(d_rep >= 0))),
                    }
                    lines.append(
                        f"{head:8s} {w} {s:10s} {pa}-{pb}: {delta:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
                    )
        result["inputs"][head] = {
            p: {k: {"path": str(f), "sha256": sha256(f)} for k, f in fs.items()}
            for p, fs in files.items()
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "r6_result.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "r6_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / 'r6_result.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
