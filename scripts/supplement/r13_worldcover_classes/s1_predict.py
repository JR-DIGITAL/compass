"""R13 step 1: re-apply the RQ1 main-run XGBoost (window 2019-2021, concat) to the cached
held-out map-derived pixels (forest_bg_holdout, worldcover_bg_holdout) for windows
2019-2021 and 2023-2025; restrict to the units of the rq1_eval unit table; check unit
mean_prob / vote against the unit table. Writes per-pixel arrays.
Usage: s1_predict.py <product> [<model.joblib> [<cache_root>]]; the dataset cache is the one
.npz in the product's cache folder (aef_yearwindow_sweep.dataset_cache_dir, root <cache_root>
when given), the model defaults to the GH run's model_2019-2021_xgb.joblib under results_root."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import aef_yearwindow_sweep as sw
import compass_common as cc
import rq1_eval as rq
from rq1_eval import Input

OUT = cc.RESULTS_ROOT / "R13_worldcover_classes"
G = cc.RESULTS_ROOT / "h200_g"
RUNS = cc.RESULTS_ROOT / "h200_gh/runs"
MODELS = {
    "aef": RUNS / "aef/yrwindow_20261101_054601_drop-galamsey/model_2019-2021_xgb.joblib",
    "tessera": RUNS / "tessera/yrwindow_20261101_054822_drop-galamsey/model_2019-2021_xgb.joblib",
    "olmo": RUNS / "olmo/yrwindow_20261101_070058_drop-galamsey/model_2019-2021_xgb.joblib",
}
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
WINDOWS = {"2019-2021": [2019, 2020, 2021], "2023-2025": [2023, 2024, 2025]}
COMPS = ["forest_bg_holdout", "worldcover_bg_holdout"]

prod = sys.argv[1]
cache = [p for p in sw.dataset_cache_dir(prod, sys.argv[3] if len(sys.argv) > 3 else None).glob("*.npz")][0]
res = json.load(open(G / f"GS_{prod}/2019-2021_xgb/window_2019-2021.json"))
assert res["data_paths"]["cache"].endswith(cache.name), "cache name differs from the result's"
pipe = joblib.load(Path(sys.argv[2]) if len(sys.argv) > 2 else MODELS[prod])
out = {}
with np.load(cache, allow_pickle=True) as z:
    for k in COMPS:
        units = z[f"{k}_units"].astype(str)
        groups = z[f"{k}_groups"].astype(str)
        tiles = z[f"{k}_tiles"].astype(str)
        X = cc.npz_member_memmap(cache, k)
        out[f"{k}_units_all"] = units
        out[f"{k}_groups_all"] = groups
        out[f"{k}_tiles_all"] = tiles
        out[f"{k}_n_all"] = np.array(len(units))
        if k == "forest_bg_holdout":
            out[f"{k}_forty_class_all"] = z[f"{k}_forty_class"].astype(np.int8)
        for wn, w in WINDOWS.items():
            t0 = time.time()
            p = rq.predict(pipe, X, YEARS, Input(f"window_{wn}", "window", tuple(w)), 262_144)
            out[f"{k}_p_{wn}_all"] = p.astype(np.float64)
            print(prod, k, wn, len(p), f"{time.time()-t0:.0f}s", flush=True)
        # year-0 and year-4 raw vectors for the later location step (AEF int8; others float32)
        out[f"{k}_y2019_all"] = np.asarray(X[:, 0, :])
        out[f"{k}_y2025_all"] = np.asarray(X[:, 6, :])
np.savez(OUT / f"s1_pixels_{prod}.npz", **out)

# check against the unit tables
checks = {}
for wn in WINDOWS:
    ut = pd.read_parquet(G / f"GS_{prod}/units_2019-2021_xgb_window_{wn}.parquet")
    thr = json.load(open(G / f"GS_{prod}/2019-2021_xgb/window_{wn}.json"))["thresholds"]["matched_area"]
    for k in COMPS:
        u = ut[ut.component == k].set_index("unit_id")
        units = out[f"{k}_units_all"]; p = out[f"{k}_p_{wn}_all"]
        keep = np.isin(units, u.index.values.astype(str))
        df = pd.DataFrame({"u": units[keep], "p": p[keep], "a": p[keep] >= thr})
        g = df.groupby("u").agg(n=("p", "size"), mp=("p", "mean"), na=("a", "sum"))
        g = g.join(u[["n_pixels", "mean_prob", "n_above_matched_area", "vote_matched_area"]])
        checks[f"{k}|{wn}"] = {
            "units": len(g), "units_table": len(u), "pixels_kept": int(keep.sum()),
            "n_pixels_equal": bool((g.n == g.n_pixels).all()),
            "max_abs_mean_prob_diff": float((g.mp - g.mean_prob).abs().max()),
            "n_above_equal_share": float((g.na == g.n_above_matched_area).mean()),
            "vote_equal_share": float(((2 * g.na > g.n) == g.vote_matched_area).mean()),
            "threshold": thr,
        }
print(json.dumps(checks, indent=1))
json.dump(checks, open(OUT / f"s1_checks_{prod}.json", "w"), indent=1)
