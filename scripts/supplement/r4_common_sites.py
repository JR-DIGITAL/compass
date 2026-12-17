"""R4 (paper revision, 2026-11-16): RQ4 label-share models scored on the RQ1
common test sites of the field sets, with paired cluster-bootstrap differences.

No refits. Reads the saved per-site predictions of the RQ4 ablation runs (AG_<p>, written by
scripts/l_ablation.py) and restricts them to the common test sites of the GS runs (the RQ1
main tables: each product scored on the units kept by all of AEF, TESSERA, OlmoEarth and
the OlmoEarth 64-d slice). Scoring and bootstrap follow scripts/p_aef_tessera.py exactly:
site AUROC on the unit mean probability (mean_prob, the mean over a site's valid pixels),
compass_eval.weighted_metrics(rank=True), draws from compass_eval.make_draws on the set's
H3 cells with the GS run's n_draws and seed, checked against the GS fingerprint.

Checks before any number is written:
  * the GS field-set tables of the three products hold the same (component, unit_id, y,
    cell) rows, and the rebuilt draws carry the GS fingerprint;
  * the GS point AUROC and interval recomputed from each GS table equal the GS result file;
  * every AG table holds every common site, with the same y and cell as GS.

Run from the repository root:
    OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 uv run python scripts/supplement/r4_common_sites.py
Writes r4_result.json, r4_scores.csv, r4_diffs.csv, r4_summary.txt to
<results_root>/R4_common_sites. The code is as run, except for the paths.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COMPASS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPASS / "scripts"))
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402

ROOT = cc.RESULTS_ROOT
GS = {p: ROOT / f"h200_g/GS_{p}" for p in ("aef", "tessera", "olmo")}
AG = {p: ROOT / f"h200_ag/AG_{p}" for p in ("aef", "tessera", "olmo")}
OUT = cc.RESULTS_ROOT / "R4_common_sites"
WINDOWS = ("2019-2021", "2023-2025")
SET = "field_sets"
KEYS = rq1_eval.SETS[SET][1]
SHARES = ("share5", "share10", "share25", "share50")
SEEDS = ("s0", "s1", "s2")
SINGLE = ("base", "w_none", "px25_s0", "px100_s0", "px300_s0")
TOL = 1e-9


def gs_table(p: str, w: str) -> pd.DataFrame:
    df = pd.read_parquet(GS[p] / f"units_2019-2021_xgb_window_{w}.parquet")
    df = df[df["component"].isin(KEYS)]
    return df.sort_values(["component", "unit_id"]).reset_index(drop=True)


def gs_doc(p: str, w: str) -> dict:
    return json.loads((GS[p] / "2019-2021_xgb" / f"window_{w}.json").read_text())


def auroc(score: np.ndarray, y: np.ndarray, cell: np.ndarray, draws: ce.Draws):
    """(point, replicates) of the site AUROC, as p_aef_tessera.metrics(op=None)."""
    ones = np.ones((1, draws.cells.size), dtype=draws.weights.dtype)
    kw = {"score": score, "y": y, "cell": cell, "pred": None, "rank": True}
    pt = ce.weighted_metrics(weights=ones, **kw)["auroc"][0]
    rep = ce.weighted_metrics(weights=draws.weights, **kw)["auroc"]
    return float(pt), rep


def main() -> None:
    result: dict = {
        "what": "RQ4 AG models on the GS common test sites, field sets, site AUROC",
        "gs_runs": {p: str(v) for p, v in GS.items()},
        "ag_runs": {p: str(v) for p, v in AG.items()},
        "compass_commit": subprocess.run(
            ["git", "-C", str(COMPASS), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip(),
        "windows": {},
    }
    score_rows, diff_rows, lines = [], [], []
    for w in WINDOWS:
        tabs = {p: gs_table(p, w) for p in GS}
        cols = ["component", "unit_id", "y", "cell"]
        ref = tabs["aef"][cols].astype(str)
        for p in ("tessera", "olmo"):
            if not tabs[p][cols].astype(str).equals(ref):
                raise SystemExit(f"{w}: GS common sites differ between aef and {p}")
        docs = {p: gs_doc(p, w) for p in GS}
        boot = docs["aef"]["sets"][SET]["bootstrap"]
        draws = ce.make_draws(ref["cell"], boot["n_draws"], boot["seed"])
        for p in GS:
            if docs[p]["sets"][SET]["bootstrap"]["fingerprint"] != draws.fingerprint:
                raise SystemExit(f"{w}: {p} GS draws differ")
        y = ref["y"].astype(int).to_numpy().astype(np.int8)
        cell = np.searchsorted(draws.cells, ref["cell"].to_numpy())
        uid = ref["unit_id"].to_numpy()
        # GS recomputation check (RQ1 main values)
        gs_vals = {}
        for p in GS:
            pt, rep = auroc(tabs[p]["mean_prob"].to_numpy(), y, cell, draws)
            blk = docs[p]["sets"][SET]["threshold_free"]["unit_mean"]
            ci = ce._ci(rep)
            if abs(pt - blk["point"]["auroc"]) > TOL or any(
                abs(a - b) > TOL for a, b in zip(ci, blk["ci95"]["auroc"], strict=True)
            ):
                raise SystemExit(f"{w} {p}: GS recomputation {pt} {ci} != {blk}")
            gs_vals[p] = {"point": pt, "ci95": ci}
        # AG scores on the common sites
        scores: dict[tuple[str, str], tuple[float, np.ndarray, np.ndarray]] = {}
        info: dict = {}
        for p in AG:
            configs = list(SINGLE) + [f"{s}_{d}" for s in SHARES for d in SEEDS]
            for c in configs:
                f = AG[p] / f"units_{c}_xgb_{w}.parquet"
                a = pd.read_parquet(f)
                a = a[a["set"] == SET].set_index("unit_id")
                n_own = len(a)
                missing = np.setdiff1d(uid, a.index.to_numpy())
                if missing.size:
                    raise SystemExit(f"{w} {p} {c}: {missing.size} common sites missing")
                a = a.loc[uid]
                if not np.array_equal(a["y"].to_numpy().astype(np.int8), y):
                    raise SystemExit(f"{w} {p} {c}: y differs from GS")
                if not np.array_equal(a["cell"].astype(str).to_numpy(), ref["cell"].to_numpy()):
                    raise SystemExit(f"{w} {p} {c}: cell differs from GS")
                s = a["mean_prob"].to_numpy().astype(np.float64)
                pt, rep = auroc(s, y, cell, draws)
                scores[p, c] = (pt, rep, s)
                info[p, c] = n_own
                if c == "base":
                    gs_s = tabs[p]["mean_prob"].to_numpy()
                    info[p, "base_vs_gs_maxabs"] = float(np.max(np.abs(s - gs_s)))
            # combined share draws: mean of AUROCs (per replicate) and mean of probabilities
            for sh in SHARES:
                pts = [scores[p, f"{sh}_{d}"][0] for d in SEEDS]
                reps = np.mean([scores[p, f"{sh}_{d}"][1] for d in SEEDS], axis=0)
                scores[p, f"{sh}_meanauroc"] = (float(np.mean(pts)), reps, None)
                ens = np.mean([scores[p, f"{sh}_{d}"][2] for d in SEEDS], axis=0)
                pt, rep = auroc(ens, y, cell, draws)
                scores[p, f"{sh}_meanprob"] = (pt, rep, ens)
        wres: dict = {
            "n_sites": int(len(ref)),
            "n_cells": int(draws.cells.size),
            "draws_fingerprint": draws.fingerprint,
            "n_draws": boot["n_draws"],
            "seed": boot["seed"],
            "gs_main": gs_vals,
            "ag_base_vs_gs_mean_prob_maxabs": {p: info[p, "base_vs_gs_maxabs"] for p in AG},
            "scores": {},
            "diffs": {},
        }
        lines.append(f"== {w}: field sets, {len(ref)} common sites, {draws.cells.size} cells, "
                     f"draws {draws.fingerprint}")
        for p in AG:
            lines.append(f"  GS main {p:8s} {gs_vals[p]['point']:.4f}  "
                         f"AG base on common {scores[p, 'base'][0]:.4f}  "
                         f"max|mean_prob diff| {info[p, 'base_vs_gs_maxabs']:.2e}")
        for (p, c), (pt, rep, _s) in scores.items():
            ci = ce._ci(rep)
            wres["scores"].setdefault(p, {})[c] = {"point": pt, "ci95": ci,
                                                   "n_own_sites": info.get((p, c))}
            score_rows.append({"window": w, "product": p, "config": c, "auroc": pt,
                               "lo": ci[0], "hi": ci[1], "n_own_sites": info.get((p, c))})
        comps = [("olmo", "base", "aef", "base"), ("tessera", "base", "aef", "base"),
                 ("olmo", "base", "tessera", "base")]
        for sh in ("share5", "share10", "share25"):
            for v in (*SEEDS, "meanauroc", "meanprob"):
                c = f"{sh}_{v}"
                comps += [("olmo", c, "aef", "base"), ("tessera", c, "aef", "base"),
                          ("olmo", c, "tessera", "base")]
        for pa, ca, pb, cb in comps:
            d_rep = scores[pa, ca][1] - scores[pb, cb][1]
            ci = ce._ci(d_rep)
            delta = scores[pa, ca][0] - scores[pb, cb][0]
            excl = bool(ci[0] > 0 or ci[1] < 0)
            key = f"{pa}:{ca} - {pb}:{cb}"
            wres["diffs"][key] = {"a": scores[pa, ca][0], "b": scores[pb, cb][0],
                                  "delta": delta, "ci95": ci, "excludes_zero": excl,
                                  "frac_draws_le0": float(np.mean(d_rep <= 0))}
            diff_rows.append({"window": w, "a": f"{pa}:{ca}", "b": f"{pb}:{cb}",
                              "auroc_a": scores[pa, ca][0], "auroc_b": scores[pb, cb][0],
                              "delta": delta, "lo": ci[0], "hi": ci[1],
                              "excludes_zero": excl, "frac_draws_le0": float(np.mean(d_rep <= 0))})
            lines.append(f"  {key:42s} {scores[pa, ca][0]:.4f} - {scores[pb, cb][0]:.4f} = "
                         f"{delta:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]{' *' if excl else ''}")
        result["windows"][w] = wres
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r4_result.json").write_text(json.dumps(result, indent=1))
    pd.DataFrame(score_rows).to_csv(OUT / "r4_scores.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT / "r4_diffs.csv", index=False)
    (OUT / "r4_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
