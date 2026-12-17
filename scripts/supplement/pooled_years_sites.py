"""Pooled-year check (2026-12-09): per-year rates and year-to-year call changes of the held-out sites.

Code of the pooled-year check of 2026-12-09 (site_consistency.py and flicker_drivers.py). The
printed tables are those of the two scripts; new are the output folder, the JSON for the paper generator
(scripts/paper_tables_v2.py, section pooled_years_section) and its checks.

Models: the pooled-year XGBoost heads of the GH runs (trained on 2019, 2020 and 2021 as
separate samples, one embedding year per row) and the stacked window model (2019-2021
embeddings concatenated), each product on its own held-out sites. Sources, per product
(<results_root>/h200_gh/results/GH_<p>):
    units_2019-2021_pooled_xgb_pooled_<year>.parquet   per-site calls, years 2019-2025
    units_2019-2021_xgb_window_<w>.parquet             per-site calls, stacked windows
    2019-2021_pooled_xgb/pooled_<year>.json            rates with 95 % intervals, thresholds
    2019-2021_xgb/window_2019-2021.json                the same for the stacked model
A site's call is primary_matched_area: the primary rule of rq1_eval (mean probability for
points and CSSVD plots, pixel vote for polygons) at the area-matched threshold of the model
and input year (thresholds.matched_area of the JSON; it moves from year to year).

Checks (stop otherwise): per product and year, the field-set detection rate and
false-positive rate counted from the unit table equal the JSON's unit_primary points (1e-12)
and the JSON's primary level is unit_primary. The JSON intervals are copied into the output.

Outputs (--out, default <results_root>/POOLED_years):
    site_consistency.txt     the tables of site_consistency.py
    flicker_drivers.txt      the tables of flicker_drivers.py
    pooled_years_sites.json  per product: field-set rates per year (2019-2025) and of the
                             stacked 2019-2021 model with intervals and thresholds; share of
                             sites whose call is not the same in 2019, 2020 and 2021 per set
                             (field sets, COLD-CI, map-derived) and class; the same share by
                             site size (1-4, 5-20, 21-100, >100 pixels, all held-out sets);
                             inputs with SHA256, script SHA256, git commit

Run from the repository root (about a minute, < 2 GB):
    uv run python scripts/supplement/pooled_years_sites.py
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
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
R = cc.RESULTS_ROOT / "h200_gh" / "results"
OUT = cc.RESULTS_ROOT / "POOLED_years"
PROD = {"AEF": "GH_aef", "TESSERA": "GH_tessera", "OlmoEarth": "GH_olmo"}
SLUG = {"AEF": "aef", "TESSERA": "tessera", "OlmoEarth": "olmo"}
YEARS = range(2019, 2026)
IN_YEARS = (2019, 2020, 2021)
WINS = ["2019-2021", "2020-2022", "2021-2023", "2022-2024", "2023-2025"]
FIELD = ["cssvd_cocoa_holdout", "ghana_cocoa_holdout", "ghana_bg_holdout"]
SETS = {
    "cssvd_cocoa_holdout": "field",
    "ghana_cocoa_holdout": "field",
    "ghana_bg_holdout": "field",
    "coldci_cocoa_holdout": "COLD-CI",
    "coldci_bg_holdout": "COLD-CI",
    "forest_bg_holdout": "map-derived",
    "worldcover_bg_holdout": "map-derived",
}
SIZE_BINS = [0, 4, 20, 100, 1e6]
SIZE_LABELS = ["1-4 px", "5-20", "21-100", ">100"]
TOL = 1e-12
USED: dict[str, str] = {}


def sha256(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p: Path) -> pd.DataFrame:
    USED[str(p)] = sha256(p)
    return pd.read_parquet(p)


def load_json(p: Path) -> dict:
    USED[str(p)] = sha256(p)
    return json.loads(p.read_text())


def git_commit() -> str:
    def run(*a: str) -> str:
        return subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout.strip()

    dirty = run("git", "status", "--porcelain", "--untracked-files=no")
    return run("git", "rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


# ---------------------------------------------------------------- site_consistency.py


def site_consistency() -> None:
    for p, d in PROD.items():
        tabs = {
            f"p{y}": read(R / d / f"units_2019-2021_pooled_xgb_pooled_{y}.parquet") for y in YEARS
        }
        tabs |= {f"w{w}": read(R / d / f"units_2019-2021_xgb_window_{w}.parquet") for w in WINS}
        base = tabs["p2019"][["component", "unit_id", "y", "source"]]
        print(f"\n===== {p}  (components: {sorted(base.component.unique())})")
        for thr in ("matched_area", "own_t_star"):
            call = pd.DataFrame(
                {
                    k: t.set_index(["component", "unit_id"])[f"primary_{thr}"]
                    for k, t in tabs.items()
                }
            )
            prob = pd.DataFrame(
                {k: t.set_index(["component", "unit_id"])["mean_prob"] for k, t in tabs.items()}
            )
            call = call.join(base.set_index(["component", "unit_id"]))
            prob = prob.join(base.set_index(["component", "unit_id"])[["y"]])
            comp = call.index.get_level_values(0)
            field = comp.isin(FIELD)
            cold = comp.str.startswith("coldci")
            mapd = comp.isin(["forest_bg_holdout", "worldcover_bg_holdout"])
            for setname, m in (
                ("field sets", field),
                ("COLD-CI", cold),
                ("map-derived non-cocoa", mapd),
            ):
                sub = call[m]
                if not len(sub):
                    continue
                print(
                    f"-- {thr}, {setname}: n={len(sub)} (cocoa {int((sub.y == 1).sum())}, "
                    f"non-cocoa {int((sub.y == 0).sum())})"
                )
                for lab, yy in (("cocoa", 1), ("non-cocoa", 0)):
                    s = sub[sub.y == yy]
                    if not len(s):
                        continue
                    rate = "det" if yy else "FPR"
                    py = " ".join(f"{y}:{s[f'p{y}'].mean():.2f}" for y in YEARS)
                    wy = " ".join(f"{w}:{s[f'w{w}'].mean():.2f}" for w in WINS)
                    fl_p = " ".join(
                        f"{a}-{a + 1}:{(s[f'p{a}'] != s[f'p{a + 1}']).mean():.3f}"
                        for a in range(2019, 2025)
                    )
                    fl_w = " ".join(
                        f"{WINS[i][:4]}->{WINS[i + 1][:4]}:"
                        f"{(s[f'w{WINS[i]}'] != s[f'w{WINS[i + 1]}']).mean():.3f}"
                        for i in range(4)
                    )
                    inc = s[[f"p{y}" for y in IN_YEARS]]
                    unstable = (inc.nunique(axis=1) > 1).mean()
                    print(f"  {lab:9s} {rate} pooled  {py}")
                    print(f"  {lab:9s} {rate} stacked {wy}")
                    print(f"  {lab:9s} flips pooled  {fl_p}")
                    print(f"  {lab:9s} flips stacked {fl_w}")
                    print(
                        f"  {lab:9s} pooled call not constant over 2019/2020/2021: {unstable:.3f}"
                    )
            if thr == "matched_area":
                pr = prob[prob.index.get_level_values(0).isin(FIELD)]
                sd = pr[[f"p{y}" for y in IN_YEARS]].std(axis=1)
                print(
                    f"-- mean_prob SD across pooled 2019/20/21 (field sets): median {sd.median():.3f}, "
                    f"p90 {sd.quantile(0.9):.3f}"
                )


# ---------------------------------------------------------------- flicker_drivers.py


def flicker_table() -> pd.DataFrame:
    rows = []
    for p, d in PROD.items():
        t = {
            y: read(R / d / f"units_2019-2021_pooled_xgb_pooled_{y}.parquet").set_index(
                ["component", "unit_id"]
            )
            for y in IN_YEARS
        }
        thr = load_json(R / d / "2019-2021_pooled_xgb/pooled_2020.json")["thresholds"][
            "matched_area"
        ]
        df = t[2019][["source", "cls", "y", "n_pixels"]].copy()
        calls = pd.DataFrame({y: t[y]["primary_matched_area"] for y in t})
        probs = pd.DataFrame({y: t[y]["mean_prob"] for y in t})
        df["unstable"] = calls.nunique(axis=1) > 1
        df["margin"] = (probs.mean(axis=1) - thr).abs()
        df["prob_sd"] = probs.std(axis=1)
        df["set"] = [SETS[c] for c in df.index.get_level_values(0)]
        df["product"] = p
        rows.append(df.reset_index())
    df = pd.concat(rows)
    df["size_bin"] = pd.cut(df.n_pixels, SIZE_BINS, labels=SIZE_LABELS)
    return df


def flicker_drivers(df: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)

    def tab(g: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        return (
            g.groupby(by + ["product"])["unstable"]
            .agg(["mean", "size"])
            .unstack("product")
            .round(3)
        )

    print("== by set and truth")
    print(tab(df, ["set", "y"]))
    nc = df[(df.set == "field") & (df.y == 0)]
    print("\n== field non-cocoa by class (cls)")
    print(tab(nc, ["cls"]))
    print("\n== all non-cocoa by site size")
    print(tab(df[df.y == 0], ["size_bin"]))
    print("\n== all cocoa by site size")
    print(tab(df[df.y == 1], ["size_bin"]))
    df = df.copy()
    df["margin_bin"] = pd.cut(
        df.margin,
        [-1, 0.05, 0.1, 0.2, 0.3, 1],
        labels=["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", ">0.3"],
    )
    print("\n== all sites by margin |mean prob - threshold|")
    print(tab(df, ["margin_bin"]))
    print("\n== share of sites within 0.1 of the threshold, by set and truth")
    print(
        df.assign(near=df.margin < 0.1)
        .groupby(["set", "y", "product"])["near"]
        .mean()
        .unstack("product")
        .round(3)
    )
    print("\n== median year-to-year SD of mean prob, by set and truth")
    print(df.groupby(["set", "y", "product"])["prob_sd"].median().unstack("product").round(3))


# ---------------------------------------------------------------- JSON for the generator


def field_rates(units: pd.DataFrame, res_path: Path) -> dict:
    """Field-set detection rate and FPR at the area-matched threshold from the unit table,
    checked against the rq1_eval JSON (unit_primary point); the JSON's intervals."""
    res = load_json(res_path)
    fs = res["sets"]["field_sets"]
    if fs["primary_level"] != "unit_primary":
        raise SystemExit(f"{res_path}: field-set primary level {fs['primary_level']}")
    op = fs["operating_points"]["matched_area"]["unit_primary"]
    u = units[units.component.isin(FIELD)]
    det = float(u.loc[u.y == 1, "primary_matched_area"].mean())
    fpr = float(u.loc[u.y == 0, "primary_matched_area"].mean())
    for name, mine, key in (("detection rate", det, "recall"), ("false-positive rate", fpr, "fpr")):
        if abs(mine - float(op["point"][key])) > TOL:
            raise SystemExit(f"{res_path}: field {name} {op['point'][key]} vs unit table {mine}")
    return {
        "t_matched": float(res["thresholds"]["matched_area"]),
        "target_share": float(res["matched_area"]["reference_share"]),
        "target_reference": res["matched_area"]["reference"],
        "det": det,
        "det_ci95": [float(x) for x in op["ci95"]["recall"]],
        "fpr": fpr,
        "fpr_ci95": [float(x) for x in op["ci95"]["fpr"]],
        "n_cocoa": int((u.y == 1).sum()),
        "n_non_cocoa": int((u.y == 0).sum()),
        "result_json": str(res_path),
        "result_json_sha256": sha256(res_path),
    }


def share(s: pd.Series) -> dict:
    return {"share": float(s.mean()), "n": len(s), "n_changed": int(s.sum())}


def summary_json(df: pd.DataFrame) -> dict:
    out = {}
    for p, d in PROD.items():
        rec: dict = {"years": {}, "stacked": {}}
        for y in YEARS:
            u = read(R / d / f"units_2019-2021_pooled_xgb_pooled_{y}.parquet")
            rec["years"][str(y)] = field_rates(u, R / d / f"2019-2021_pooled_xgb/pooled_{y}.json")
        u = read(R / d / "units_2019-2021_xgb_window_2019-2021.parquet")
        rec["stacked"]["2019-2021"] = field_rates(u, R / d / "2019-2021_xgb/window_2019-2021.json")
        g = df[df["product"] == p]
        rec["flip_2019_2021"] = {
            st: {
                lab: share(g[(g.set == st) & (g.y == yy)]["unstable"])
                for lab, yy in (("cocoa", 1), ("non_cocoa", 0))
            }
            for st in ("field", "COLD-CI", "map-derived")
        }
        rec["flip_2019_2021_by_size"] = {
            b: {
                "cocoa": share(g[(g.size_bin == b) & (g.y == 1)]["unstable"]),
                "non_cocoa": share(g[(g.size_bin == b) & (g.y == 0)]["unstable"]),
                "all": share(g[g.size_bin == b]["unstable"]),
            }
            for b in SIZE_LABELS
        }
        out[SLUG[p]] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, fn in (("site_consistency.txt", site_consistency), ("flicker_drivers.txt", None)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if fn is not None:
                fn()
            else:
                df = flicker_table()
                flicker_drivers(df)
        (args.out / name).write_text(buf.getvalue())
        print(buf.getvalue())
    doc = {
        "script": "scripts/supplement/pooled_years_sites.py",
        "script_sha256": sha256(__file__),
        "git_commit": git_commit(),
        "gh_results": {SLUG[p]: str(R / d) for p, d in PROD.items()},
        "call": "primary_matched_area (primary rule at the area-matched threshold of model and year)",
        "field_components": FIELD,
        "flip_definition": "share of sites whose call is not the same in 2019, 2020 and 2021 (pooled-year model)",
        "size_bins_px": SIZE_LABELS,
        "size_sets": "all held-out sets (field sets, COLD-CI, map-derived)",
        "products": summary_json(df),
    }
    doc["inputs"] = dict(sorted(USED.items()))
    doc["elapsed_s"] = round(time.time() - t0, 1)
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (args.out / "pooled_years_sites.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out / 'pooled_years_sites.json'}")


if __name__ == "__main__":
    main()
