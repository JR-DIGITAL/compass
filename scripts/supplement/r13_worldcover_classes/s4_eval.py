"""R13 step 4: per-WorldCover-class called-cocoa rates of the map-derived WorldCover test
sites, RQ1 main runs (XGBoost, window 2019-2021 model; applied to 2019-2021 and 2023-2025),
shared area-matched threshold of each window JSON, unit vote (site rule) and pixel level,
cluster bootstrap with rq1_eval's draws for the map_derived set (compass_eval.make_draws on
the set's H3 cells, 2000 draws, seed 0; fingerprint checked against the window JSON).
Site class: majority WorldCover class of the site's located pixels with a single WorldCover
class (pixels whose candidates carry two classes are left out of the vote); a site whose
vote ties is reported as its own row. Pixel level: each pixel's own class."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc
import compass_eval as ce
import rq1_eval as rq

OUT = cc.RESULTS_ROOT / "R13_worldcover_classes"
G = cc.RESULTS_ROOT / "h200_g"
CLS = {20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up", 60: "bare/sparse", 80: "water"}
WC, FO = "worldcover_bg_holdout", "forest_bg_holdout"

def ci(x):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, [2.5, 97.5])] if x.size else [None, None]

def rate(W, num_cell, den_cell):
    pt = num_cell.sum() / den_cell.sum() if den_cell.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (W @ num_cell) / (W @ den_cell)
    return float(pt), ci(reps)

rows, kal_rows, checks = [], [], {}
import os
PRODS = sys.argv[1:] or ["aef", "tessera", "olmo"]
RES = Path(os.environ.get("R13_OUT", OUT))
for prod in PRODS:
    z = np.load(OUT / f"s1_pixels_{prod}.npz")
    loc = np.load(OUT / ("s2c_aef_location.npz" if prod == "aef" else f"s3_{prod}_location.npz"))
    for wn in ("2019-2021", "2023-2025"):
        res = json.load(open(G / f"GS_{prod}/2019-2021_xgb/window_{wn}.json"))
        md = res["sets"]["map_derived"]
        thr = res["thresholds"]["matched_area"]
        ut = pd.read_parquet(G / f"GS_{prod}/units_2019-2021_xgb_window_{wn}.parquet")
        parts = {}
        for k in (FO, WC):
            units = z[f"{k}_units_all"].astype(str)
            keep = np.isin(units, ut.loc[ut.component == k, "unit_id"].astype(str).values)
            parts[k] = dict(keep=keep, units=units[keep], groups=z[f"{k}_groups_all"].astype(str)[keep],
                            p=z[f"{k}_p_{wn}_all"][keep])
        units = np.concatenate([parts[k]["units"] for k in (FO, WC)])
        src = np.array(["forest"] * len(parts[FO]["units"]) + ["worldcover"] * len(parts[WC]["units"]), dtype=object)
        cells = rq.awe.h3_cell_ids(np.concatenate([parts[k]["groups"] for k in (FO, WC)]))
        p = np.concatenate([parts[k]["p"] for k in (FO, WC)])
        es = ce.make_eval_set(np.zeros(len(units), np.int8), units, src, cells, src)
        draws = ce.make_draws(es.cells, 2000, 0)
        assert draws.fingerprint == md["bootstrap"]["fingerprint"], (prod, wn, draws.fingerprint)
        W = draws.weights.astype(np.float64)
        cmap = np.searchsorted(draws.cells, es.cells)
        ucell = cmap[es.unit_cell]; pcell = ucell[es.pixel_unit]; nc = len(draws.cells)
        above = p >= thr
        n_above = np.bincount(es.pixel_unit, weights=above, minlength=es.n_units)
        vote = 2 * n_above > es.unit_n_pixels
        # reproduce the JSON's aggregate rates
        ref_u = md["operating_points"]["matched_area"]["unit_vote"]["per_class_called_cocoa"]
        ref_p = md["operating_points"]["matched_area"]["pixel"]["per_class_called_cocoa"]
        for c in ("forest", "worldcover"):
            um = es.unit_cls == c
            pu = rate(W, np.bincount(ucell[um], weights=vote[um], minlength=nc), np.bincount(ucell[um], minlength=nc).astype(float))
            pm = es.pixel_cls == c
            pp = rate(W, np.bincount(pcell[pm], weights=above[pm], minlength=nc), np.bincount(pcell[pm], minlength=nc).astype(float))
            checks[f"{prod}|{wn}|{c}"] = {"unit": pu, "unit_json": [ref_u[c]["point"], ref_u[c]["ci95"]],
                                          "pixel": pp, "pixel_json": [ref_p[c]["point"], ref_p[c]["ci95"]]}
            assert abs(pu[0] - ref_u[c]["point"]) < 1e-9 and abs(pp[0] - ref_p[c]["point"]) < 1e-9
            assert np.allclose(pu[1], ref_u[c]["ci95"]) and np.allclose(pp[1], ref_p[c]["ci95"])
        # WorldCover class per pixel (located rows only) and per site (majority)
        wc_sl = slice(len(parts[FO]["units"]), len(units))
        lc = np.asarray(loc["wc_cls"])[parts[WC]["keep"]].astype(int)
        kal = np.asarray(loc["kal_p100"])[parts[WC]["keep"]].astype(float)
        kal[kal == 255] = np.nan
        pix_cls = np.zeros(len(units), int); pix_cls[wc_sl] = lc
        pu_idx = es.pixel_unit
        dfp = pd.DataFrame({"u": pu_idx[wc_sl], "c": lc, "k": kal / 100})
        known = dfp[dfp.c > 0]
        cnt = known.groupby(["u", "c"]).size().unstack(fill_value=0)
        site_cls = np.zeros(es.n_units, int)
        maj = cnt.idxmax(axis=1); top = cnt.max(axis=1)
        ties = (cnt.eq(top, axis=0).sum(axis=1) > 1)
        site_cls[maj.index.values] = maj.values
        site_cls[ties[ties].index.values] = -2  # no single majority class: reported apart
        share_major = (top / cnt.sum(axis=1))
        wc_units = np.flatnonzero(es.unit_cls == "worldcover")
        n_pix_known = np.bincount(known.u, minlength=es.n_units)
        mixed = (cnt.gt(0).sum(axis=1) > 1)
        site_kal = dfp.groupby("u").k.mean()
        site_kal_full = np.full(es.n_units, np.nan); site_kal_full[site_kal.index.values] = site_kal.values
        info = {"sites": int(len(wc_units)), "sites_without_located_pixel": int((site_cls[wc_units] == 0).sum()),
                "sites_mixed_classes": int(mixed.sum()), "sites_majority_tie": int(ties.sum()),
                "median_majority_share_mixed": float(share_major[mixed].median()) if mixed.any() else None,
                "pixels": int(wc_sl.stop - wc_sl.start), "pixels_located_with_class": int((lc > 0).sum()),
                "pixels_ambiguous_class": int((lc == -1).sum()), "pixels_unlocated": int((lc == 0).sum())}
        checks[f"{prod}|{wn}|composition"] = info
        for code, name in list(CLS.items()) + [(-2, "tie (no majority class)"), (None, "all WorldCover")]:
            um = (es.unit_cls == "worldcover") & ((site_cls == code) if code else True)
            pm = (es.pixel_cls == "worldcover") & ((pix_cls == code) if code else True)
            ur = rate(W, np.bincount(ucell[um], weights=vote[um], minlength=nc), np.bincount(ucell[um], minlength=nc).astype(float))
            pr = rate(W, np.bincount(pcell[pm], weights=above[pm], minlength=nc), np.bincount(pcell[pm], minlength=nc).astype(float))
            rows.append({"product": prod, "window": wn, "threshold": thr, "class_code": 0 if code is None else code, "class": name,
                         "n_sites": int(um.sum()), "n_sites_called": int(vote[um].sum()),
                         "n_cells": int(np.unique(ucell[um]).size),
                         "site_rate": ur[0], "site_lo": ur[1][0], "site_hi": ur[1][1],
                         "n_pixels": int(pm.sum()), "pixel_rate": pr[0], "pixel_lo": pr[1][0], "pixel_hi": pr[1][1]})
        # Kalischek: called vs not-called WorldCover sites (site mean P over located pixels) and pixels
        um = (es.unit_cls == "worldcover")
        for lab, sel in (("called", um & vote), ("not called", um & ~vote)):
            sk = site_kal_full[sel]; sk = sk[np.isfinite(sk)]
            kal_rows.append({"product": prod, "window": wn, "level": "site", "group": lab, "n": int(sk.size),
                             "median_P": float(np.median(sk)), "mean_P": float(sk.mean()),
                             "share_P_ge_0.65": float((sk >= 0.65).mean()), "share_P_ge_0.40": float((sk >= 0.40).mean()),
                             "share_P_lt_0.20": float((sk < 0.20).mean())})
        pk = kal / 100; ab = above[wc_sl]
        for lab, sel in (("called", ab), ("not called", ~ab)):
            x = pk[sel]; x = x[np.isfinite(x)]
            kal_rows.append({"product": prod, "window": wn, "level": "pixel", "group": lab, "n": int(x.size),
                             "median_P": float(np.median(x)), "mean_P": float(x.mean()),
                             "share_P_ge_0.65": float((x >= 0.65).mean()), "share_P_ge_0.40": float((x >= 0.40).mean()),
                             "share_P_lt_0.20": float((x < 0.20).mean())})
        # per class Kalischek of called vs not-called sites
        for code, name in CLS.items():
            for lab, sel in (("called", um & vote), ("not called", um & ~vote)):
                s2 = sel & (site_cls == code)
                sk = site_kal_full[s2]; sk = sk[np.isfinite(sk)]
                if sk.size:
                    kal_rows.append({"product": prod, "window": wn, "level": f"site|{name}", "group": lab, "n": int(sk.size),
                                     "median_P": float(np.median(sk)), "mean_P": float(sk.mean()),
                                     "share_P_ge_0.65": float((sk >= 0.65).mean()), "share_P_ge_0.40": float((sk >= 0.40).mean()),
                                     "share_P_lt_0.20": float((sk < 0.20).mean())})
        # per-site table
        pd.DataFrame({"unit_id": es.unit_id[wc_units], "site_class": site_cls[wc_units],
                      "n_pixels": es.unit_n_pixels[wc_units], "n_pixels_with_class": n_pix_known[wc_units],
                      "called": vote[wc_units], "kalischek_mean_P": site_kal_full[wc_units],
                      "cell": es.cells[es.unit_cell[wc_units]]}).to_csv(RES / f"sites_{prod}_{wn}.csv", index=False)
df = pd.DataFrame(rows); dk = pd.DataFrame(kal_rows)
df.to_csv(RES / "per_class_rates.csv", index=False); dk.to_csv(RES / "kalischek_called_vs_not.csv", index=False)
json.dump(checks, open(RES / "s4_checks.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(df.to_string()); print(dk.to_string()); print(json.dumps({k: v for k, v in checks.items() if "composition" in k}, indent=1))
