"""Pooled-year check (2026-12-09): do year-to-year changes of the pooled-year models follow the observation counts?

Code of the pooled-year check of 2026-12-09 (flicker_vs_obs.py). The printed tables are those
of the original; new are the input and output folder, the JSON for the paper generator
(scripts/paper_tables_v2.py, pooled_years_section) and one extra column (Spearman of the
signed probability change against the signed Sentinel-1 count change, for the wording).

Sources:
    <results_root>/h200_gh/results/GH_<p>/units_2019-2021_pooled_xgb_pooled_<year>.parquet
        per-site mean probability (mean_prob) and call of the pooled-year XGBoost model, 2019-2025
    <out>/obs_counts_units.parquet  (scripts/supplement/pooled_years_obs_counts.py) per-site mean
        Sentinel-2 and Sentinel-1 observation counts per year (TESSERA v1.1 dClimate layers),
        for the field-set sites and a COLD-CI sample
Sites: those with counts (all field-set sites, 3,000 COLD-CI units per class).

Per product and pair of consecutive years: Spearman rho of |change in mean probability|
against |change in S2 count| and against |change in S1 count| (the README's "per site the
drop follows the radar loss": rho(|dprob|, |dS1|) for 2021 -> 2022, when Sentinel-1B was
lost), rho of the signed changes (S2 and S1), the median |dS2| and the mean probability
change; and the share of sites whose call changes within 2019-2021 per minimum S2 count.

Outputs (--out, default <results_root>/POOLED_years):
    flicker_vs_obs.txt        the tables of flicker_vs_obs.py (plus the rho(dprob,dS1) column)
    pooled_years_obs.json     per product and year pair: the rho values, n sites, mean S1 and
                              S2 count per year; inputs with SHA256, script SHA256, git commit

Run from the repository root (seconds):
    uv run python scripts/supplement/pooled_years_obs_flicker.py
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

import _paths  # noqa: F401  (puts scripts/ on sys.path)
import compass_common as cc
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
R = cc.RESULTS_ROOT / "h200_gh" / "results"
OUT = cc.RESULTS_ROOT / "POOLED_years"
PROD = {"AEF": "GH_aef", "TESSERA": "GH_tessera", "OlmoEarth": "GH_olmo"}
SLUG = {"AEF": "aef", "TESSERA": "tessera", "OlmoEarth": "olmo"}
FIELD = ["cssvd_cocoa_holdout", "ghana_cocoa_holdout", "ghana_bg_holdout"]
USED: dict[str, str] = {}


def sha256(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p: Path) -> pd.DataFrame:
    USED[str(p)] = sha256(p)
    return pd.read_parquet(p)


def git_commit() -> str:
    def run(*a: str) -> str:
        return subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout.strip()

    dirty = run("git", "status", "--porcelain", "--untracked-files=no")
    return run("git", "rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def analyse(obs_path: Path) -> dict:
    obs = read(obs_path)
    s2 = obs.pivot_table(index=["component", "unit_id"], columns="year", values="s2")
    s1 = obs.pivot_table(index=["component", "unit_id"], columns="year", values="s1")
    pd.set_option("display.width", 220)
    res = {}
    for p, d in PROD.items():
        t = {
            y: read(R / d / f"units_2019-2021_pooled_xgb_pooled_{y}.parquet").set_index(
                ["component", "unit_id"]
            )
            for y in range(2019, 2026)
        }
        prob = pd.DataFrame({y: t[y]["mean_prob"] for y in t})
        call = pd.DataFrame({y: t[y]["primary_matched_area"] for y in t})
        meta = t[2019][["y", "n_pixels"]]
        idx = prob.index.intersection(s2.index)
        print(f"\n===== {p}: sites with counts {len(idx)}")
        df = meta.loc[idx].copy()
        df["unstable"] = call.loc[idx, [2019, 2020, 2021]].nunique(axis=1) > 1
        df["s2_min"] = s2.loc[idx, [2019, 2020, 2021]].min(axis=1)
        df["s2_range"] = s2.loc[idx, [2019, 2020, 2021]].max(axis=1) - df["s2_min"]
        df["set"] = np.where(idx.get_level_values(0).isin(FIELD), "field", "COLD-CI")
        df["s2_min_bin"] = pd.cut(df.s2_min, [0, 15, 20, 25, 30, 40, 200])
        print("-- unstable share by min S2 count 2019-21 (rows: bin; cols: set, truth)")
        print(
            df.groupby(["s2_min_bin", "set", "y"], observed=True)["unstable"]
            .mean()
            .unstack(["set", "y"])
            .round(3)
        )
        print(df.groupby(["s2_min_bin"], observed=True).size().rename("n").to_frame().T)
        out, pairs = [], {}
        for a in range(2019, 2025):
            b = a + 1
            dp = (prob.loc[idx, b] - prob.loc[idx, a]).abs()
            ds2 = (s2.loc[idx, b] - s2.loc[idx, a]).abs()
            ds1 = (s1.loc[idx, b] - s1.loc[idx, a]).abs()
            sdp = prob.loc[idx, b] - prob.loc[idx, a]
            sds2 = s2.loc[idx, b] - s2.loc[idx, a]
            sds1 = s1.loc[idx, b] - s1.loc[idx, a]
            r1 = spearmanr(dp, ds2, nan_policy="omit")[0]
            r2 = spearmanr(dp, ds1, nan_policy="omit")[0]
            r3 = spearmanr(sdp, sds2, nan_policy="omit")[0]
            r4 = spearmanr(sdp, sds1, nan_policy="omit")[0]
            out.append(
                (
                    f"{a}->{b}",
                    round(r1, 3),
                    round(r2, 3),
                    round(r3, 3),
                    round(float(ds2.median()), 1),
                    round(float(sdp.mean()), 3),
                    round(r4, 3),
                )
            )
            pairs[f"{a}-{b}"] = {
                "rho_absdprob_absds2": float(r1),
                "rho_absdprob_absds1": float(r2),
                "rho_dprob_ds2": float(r3),
                "rho_dprob_ds1": float(r4),
                "median_absds2": float(ds2.median()),
                "mean_dprob": float(sdp.mean()),
                "n_sites": len(idx),
            }
        cols = [
            "years",
            "rho(|dprob|,|dS2|)",
            "rho(|dprob|,|dS1|)",
            "rho(dprob,dS2)",
            "median |dS2|",
            "mean dprob",
        ]
        print(pd.DataFrame(out, columns=[*cols, "rho(dprob,dS1)"]).to_string(index=False))
        res[SLUG[p]] = {
            "pairs": pairs,
            "n_sites": len(idx),
            "mean_s1": {str(y): float(s1.loc[idx, y].mean()) for y in range(2019, 2026)},
            "mean_s2": {str(y): float(s2.loc[idx, y].mean()) for y in range(2019, 2026)},
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--obs", type=Path, default=None, help="default <out>/obs_counts_units.parquet")
    args = ap.parse_args()
    obs = args.obs or args.out / "obs_counts_units.parquet"
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = analyse(obs)
    (args.out / "flicker_vs_obs.txt").write_text(buf.getvalue())
    print(buf.getvalue())
    doc = {
        "script": "scripts/supplement/pooled_years_obs_flicker.py",
        "script_sha256": sha256(__file__),
        "git_commit": git_commit(),
        "obs_counts": str(obs),
        "sites": "held-out sites with observation counts: all field-set sites, 3,000 COLD-CI units per class",
        "products": res,
        "inputs": dict(sorted(USED.items())),
        "elapsed_s": round(time.time() - t0, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out / "pooled_years_obs.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out / 'pooled_years_obs.json'}")


if __name__ == "__main__":
    main()
