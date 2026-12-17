"""R5: paired after-minus-before on the same test sites and the same cluster-bootstrap draws
(compass_eval.make_draws on the sites' H3 cells, 2000 draws, seed 0), plus AEF minus OlmoEarth /
TESSERA with the before and the after AEF scores. Site metrics from the rq1_eval unit tables
(p_robust.contrast for the site AUROC on the unit mean, p_aef_tessera.metrics for the detection
and false-positive rates of the primary rule at the area-matched threshold). Pixel AUROC
replicates are recomputed from the pixel probabilities on the same draws (pixels weighted by
their cell's draw count, as rq1_eval).
Usage: r5_pair.py <eval_before> <eval_after> <GS_olmo> <GS_tessera> <cache.npz> <extract_corrected.npz> <run> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402
import joblib  # noqa: E402
import p_aef_tessera as pat  # noqa: E402
import p_robust  # noqa: E402
import rq1_eval  # noqa: E402

YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
CFG = "2019-2021_xgb"
INPUTS = ("window_2019-2021", "window_2023-2025")
SETS = {"field_sets": rq1_eval.SETS["field_sets"][1], "ghana": rq1_eval.SETS["ghana"][1]}
bdir, adir, odir, tdir, cache, f_cor, run, out = (Path(a) for a in sys.argv[1:9])


def rows(d: Path, inp: str, keys) -> pd.DataFrame:
    return pat.unit_rows(d, CFG, inp, keys)


def restrict(df: pd.DataFrame, ids: set) -> pd.DataFrame:
    k = df["component"].astype(str) + "|" + df["unit_id"].astype(str)
    return df[k.isin(ids)].sort_values(["component", "unit_id"]).reset_index(drop=True)


def ids(df):
    return set((df["component"].astype(str) + "|" + df["unit_id"].astype(str)).tolist())


def rate_block(a, b, draws):
    pa, ra = pat.metrics(a, draws, "matched_area")
    pb, rb = pat.metrics(b, draws, "matched_area")
    o = {}
    for k in pa:
        o[k] = {"after": pa[k], "before": pb[k], "delta": pa[k] - pb[k],
                "after_ci95": ce._ci(ra[k]), "before_ci95": ce._ci(rb[k]), "delta_ci95": ce._ci(ra[k] - rb[k])}
    return o


# pixel arrays: before = cache, after = corrected extract
pipe = joblib.load(run / "model_2019-2021_xgb.joblib")
px = {}
zc = np.load(f_cor)
with np.load(cache, allow_pickle=True) as z:
    for k in rq1_eval.SETS["field_sets"][1]:
        mm = cc.npz_member_memmap(cache, k)
        px[("before", k)] = (np.asarray(mm if mm is not None else z[k]), z[f"{k}_units"].astype(str))
        px[("after", k)] = (zc[k], zc[f"{k}_units"].astype(str))
probs = {}
for (side, k), (X, u) in px.items():
    for inp in INPUTS:
        a, b = (int(v) for v in inp.split("_")[1].split("-"))
        probs[(side, k, inp)] = rq1_eval.predict(pipe, X, YEARS, rq1_eval.window_input(list(range(a, b + 1))), 262_144)


def pixel_auroc(side, keys, inp, df, draws):
    cell_of = dict(zip(df["unit_id"].astype(str), df["cell"].astype(str), strict=True))
    sc, yy, cl = [], [], []
    for k in keys:
        X, u = px[(side, k)]
        keep = np.isin(u, df.loc[df.component == k, "unit_id"].astype(str).to_numpy())
        sc.append(probs[(side, k, inp)][keep])
        yy.append(np.full(keep.sum(), rq1_eval.COMPONENTS[k], np.int8))
        cl.append(np.array([cell_of[x] for x in u[keep]]))
    s, y, c = np.concatenate(sc), np.concatenate(yy), np.concatenate(cl)
    ci = np.searchsorted(draws.cells, c)
    assert np.array_equal(draws.cells[ci], c)
    pt = ce.weighted_metrics(s, None, y, ci, np.ones((1, draws.cells.size)), rank=True)["auroc"][0]
    reps = ce.weighted_metrics(s, None, y, ci, draws.weights, rank=True)["auroc"]
    return float(pt), np.asarray(reps, float), int(len(s))


res = {}
for inp in INPUTS:
    for sname, keys in SETS.items():
        b, a = rows(bdir, inp, keys), rows(adir, inp, keys)
        common = ids(a) & ids(b)
        b2, a2 = restrict(b, common), restrict(a, common)
        cells = pd.concat([a2["cell"], b2["cell"]]).astype(str)
        draws = ce.make_draws(cells, 2000, 0)
        doc_b = json.loads((bdir / CFG / f"{inp}.json").read_text())
        doc_a = json.loads((adir / CFG / f"{inp}.json").read_text())
        r = {
            "n_sites_before_run": len(b), "n_sites_after_run": len(a), "n_sites_common": len(common),
            "n_cells": int(draws.cells.size), "draws_fingerprint": draws.fingerprint,
            "fingerprint_before_run": doc_b["sets"][sname]["bootstrap"]["fingerprint"],
            "fingerprint_after_run": doc_a["sets"][sname]["bootstrap"]["fingerprint"],
            "threshold_matched_area": [doc_b["matched_area"]["threshold"], doc_a["matched_area"]["threshold"]],
            "site_auroc_after_minus_before": p_robust.contrast(a2, b2, draws),
            "rates_matched_area": rate_block(a2, b2, draws),
            "site_auroc_ci95": {
                "before": ce._ci(p_robust.auroc_reps(b2, draws)[1]),
                "after": ce._ci(p_robust.auroc_reps(a2, draws)[1]),
            },
            "rq1_eval_point": {
                "before": {"site_auroc": doc_b["sets"][sname]["threshold_free"]["unit_mean"]["point"]["auroc"],
                           "pixel_auroc": doc_b["sets"][sname]["threshold_free"]["pixel"]["point"]["auroc"],
                           "pixel_ci95": doc_b["sets"][sname]["threshold_free"]["pixel"]["ci95"]["auroc"]},
                "after": {"site_auroc": doc_a["sets"][sname]["threshold_free"]["unit_mean"]["point"]["auroc"],
                          "pixel_auroc": doc_a["sets"][sname]["threshold_free"]["pixel"]["point"]["auroc"],
                          "pixel_ci95": doc_a["sets"][sname]["threshold_free"]["pixel"]["ci95"]["auroc"]},
            },
        }
        pb, rb, nb = pixel_auroc("before", keys, inp, b2, draws)
        pa, ra, na = pixel_auroc("after", keys, inp, a2, draws)
        d = ra - rb
        tail = min(np.sum(d <= 0), np.sum(d >= 0))
        r["pixel_auroc_after_minus_before"] = {
            "before": pb, "after": pa, "delta": pa - pb, "pct95": ce._ci(d),
            "before_ci95": ce._ci(rb), "after_ci95": ce._ci(ra),
            "p_boot": float(min(1.0, 2 * (1 + tail) / (d.size + 1))), "n_px_before": nb, "n_px_after": na,
        }
        # AEF minus OlmoEarth / TESSERA on the sites all three tables hold
        for name, d_other in (("olmo", odir), ("tessera", tdir)):
            o = rows(d_other, inp, keys)
            cm = common & ids(o)
            o3, a3, b3 = restrict(o, cm), restrict(a2, cm), restrict(b2, cm)
            dr = ce.make_draws(pd.concat([a3["cell"], o3["cell"]]).astype(str), 2000, 0)
            r[f"aef_minus_{name}"] = {
                "n_sites": len(cm), "n_sites_other_table": len(o), "draws_fingerprint": dr.fingerprint,
                "before": p_robust.contrast(b3, o3, dr),
                "after": p_robust.contrast(a3, o3, dr),
            }
        res.setdefault(inp, {})[sname] = r
        print(inp, sname, json.dumps({"site": r["site_auroc_after_minus_before"], "pix": r["pixel_auroc_after_minus_before"]}), flush=True)
json.dump(res, open(out, "w"), indent=1, default=float)
print("wrote", out)
