"""R5 (SRS paper revision, 2026-11-24): retrained minus transferred, paired site AUROC.

On the 2023-2025 embeddings, the XGBoost model retrained on 2023-2025 (GT4 runs) against the
2019-2021 model applied to 2023-2025 (GH runs), each product (AEF, TESSERA, OlmoEarth) on its
own test sites, field sets and COLD-CI set. No refits: reads the saved per-site predictions
(units_*.parquet, written by rq1_eval) of both runs.

Scoring follows rq1_eval and scripts/supplement/r4_common_sites.py: site AUROC on the unit mean
probability (mean_prob), compass_eval.weighted_metrics(rank=True), point with unit weights,
replicates with compass_eval.make_draws on the set's H3 cells (n_draws and seed of the
stored window JSON). The difference per replicate gives the paired percentile interval.

Checks before any number is written (the script stops otherwise):
  * both runs hold the same (component, unit_id, y, cell) rows for each set;
  * the rebuilt draws carry the fingerprint stored in the window JSON of both runs;
  * the recomputed point AUROC and interval of each run equal its stored unit_mean values.

Run from the repository root:
    OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 nice -n 19 uv run python scripts/supplement/r5_retrain_pairs.py
Writes r5_result.json and r5_summary.txt to <root>/R5_retrain_pairs/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import compass_eval as ce
import numpy as np
import pandas as pd
import rq1_eval

COMPASS = Path(__file__).resolve().parents[2]
ROOT = cc.RESULTS_ROOT
PRODUCTS = ("aef", "tessera", "olmo")
SETS = ("field_sets", "coldci")
WIN = "2023-2025"
TOL = 1e-9


def inputs(root: Path, p: str) -> dict[str, dict[str, Path]]:
    return {
        "transferred": {
            "units": root / f"h200_gh/results/GH_{p}/units_2019-2021_xgb_window_{WIN}.parquet",
            "json": root / f"h200_gh/results/GH_{p}/2019-2021_xgb/window_{WIN}.json",
        },
        "retrained": {
            "units": root / f"h200_gt4/results/GT4_{p}/units_2023-2025_xgb_window_{WIN}.parquet",
            "json": root / f"h200_gt4/results/GT4_{p}/2023-2025_xgb/window_{WIN}.json",
        },
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path: Path, set_key: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df["component"].isin(rq1_eval.SETS[set_key][1])]
    return df.sort_values(["component", "unit_id"]).reset_index(drop=True)


def auroc(score: np.ndarray, y: np.ndarray, cell: np.ndarray, draws: ce.Draws):
    """(point, replicates) of the site AUROC, as r4_common_sites.auroc."""
    ones = np.ones((1, draws.cells.size), dtype=draws.weights.dtype)
    kw = {"score": score, "y": y, "cell": cell, "pred": None, "rank": True}
    pt = ce.weighted_metrics(weights=ones, **kw)["auroc"][0]
    rep = ce.weighted_metrics(weights=draws.weights, **kw)["auroc"]
    return float(pt), rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="results root (GH, GT4 runs)")
    ap.add_argument("--out", type=Path, default=None, help="default <root>/R5_retrain_pairs")
    a = ap.parse_args(argv)
    out = a.out or a.root / "R5_retrain_pairs"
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
                "scripts/supplement/r5_retrain_pairs.py",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    result: dict = {
        "what": "site AUROC (unit mean probability), XGBoost retrained on 2023-2025 (GT4) minus "
        "the 2019-2021 model applied to 2023-2025 (GH), own test sites, paired cluster "
        "bootstrap with the stored draws",
        "script": "scripts/supplement/r5_retrain_pairs.py",
        "compass_commit": git,
        "script_uncommitted": dirty,
        "window": WIN,
        "inputs": {},
        "products": {},
    }
    lines = []
    for p in PRODUCTS:
        files = inputs(a.root, p)
        result["inputs"][p] = {
            run: {k: {"path": str(f), "sha256": sha256(f)} for k, f in fs.items()}
            for run, fs in files.items()
        }
        docs = {run: json.loads(fs["json"].read_text()) for run, fs in files.items()}
        for run, d in docs.items():
            if d.get("head") != "xgb" or (d.get("input") or {}).get("key") != f"window_{WIN}":
                raise SystemExit(f"{files[run]['json']}: not window xgb on {WIN}")
        for s in SETS:
            tabs = {run: table(fs["units"], s) for run, fs in files.items()}
            cols = ["component", "unit_id", "y", "cell"]
            ref = tabs["transferred"][cols].astype(str)
            if not tabs["retrained"][cols].astype(str).equals(ref):
                raise SystemExit(f"{p} {s}: units differ between the GH and GT4 tables")
            boots = {run: d["sets"][s]["bootstrap"] for run, d in docs.items()}
            nd, seed = boots["transferred"]["n_draws"], boots["transferred"]["seed"]
            draws = ce.make_draws(ref["cell"], nd, seed)
            for run, b in boots.items():
                if b["fingerprint"] != draws.fingerprint or b["n_draws"] != nd:
                    raise SystemExit(f"{p} {s} {run}: stored draws {b} != rebuilt")
            y = ref["y"].astype(int).to_numpy().astype(np.int8)
            cell = np.searchsorted(draws.cells, ref["cell"].to_numpy())
            vals = {}
            for run, tab in tabs.items():
                pt, rep = auroc(tab["mean_prob"].to_numpy().astype(np.float64), y, cell, draws)
                ci = ce._ci(rep)
                blk = docs[run]["sets"][s]["threshold_free"]["unit_mean"]
                if abs(pt - blk["point"]["auroc"]) > TOL or any(
                    abs(x - z) > TOL for x, z in zip(ci, blk["ci95"]["auroc"], strict=True)
                ):
                    raise SystemExit(f"{p} {s} {run}: recomputed {pt} {ci} != stored {blk}")
                vals[run] = (pt, rep, ci)
            d_rep = vals["retrained"][1] - vals["transferred"][1]
            ci = ce._ci(d_rep)
            delta = vals["retrained"][0] - vals["transferred"][0]
            result["products"].setdefault(p, {})[s] = {
                "n_sites": len(ref),
                "n_cells": int(draws.cells.size),
                "n_draws": int(nd),
                "seed": int(seed),
                "draws_fingerprint": draws.fingerprint,
                "transferred": {"point": vals["transferred"][0], "ci95": vals["transferred"][2]},
                "retrained": {"point": vals["retrained"][0], "ci95": vals["retrained"][2]},
                "retrained_minus_transferred": {
                    "delta": delta,
                    "ci95": ci,
                    "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
                    "frac_draws_le0": float(np.mean(d_rep <= 0)),
                },
            }
            lines.append(
                f"{p:8s} {s:10s} n {len(ref):6d} cells {draws.cells.size:4d}  retrained "
                f"{vals['retrained'][0]:.4f} - transferred {vals['transferred'][0]:.4f} = "
                f"{delta:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "r5_result.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "r5_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / 'r5_result.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
