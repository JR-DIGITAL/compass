"""R5: (1) the declared re-extraction must equal the v2 cache's held-out field-set arrays;
(2) membership change per test site, cache (declared transforms) vs corrected transforms.
A pixel is identified by its 7-year x 64-band int8 vector (pixel data are the same in both
reads; only the georeferencing differs), counted as a multiset within each site.
Usage: r5_membership.py <cache.npz> <extract_declared.npz> <extract_corrected.npz> <gs_units.parquet> <out.json>"""
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc  # noqa: E402

FIELD = ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout")
cache, f_dec, f_cor, f_units, out = sys.argv[1:6]


def load_cache(k):
    mm = cc.npz_member_memmap(cache, k)
    with np.load(cache, allow_pickle=True) as z:
        X = np.asarray(mm if mm is not None else z[k], dtype=np.float32)
        return X, z[f"{k}_units"].astype(str), z[f"{k}_groups"].astype(str)


def keys(X):
    Xi = np.ascontiguousarray(X.astype(np.int8).reshape(len(X), -1))
    assert np.array_equal(Xi.astype(np.float32).reshape(X.shape), X)
    return Xi.view(np.dtype((np.void, Xi.shape[1]))).ravel()


def by_unit(units, k):
    d = {}
    for u, kk in zip(units.tolist(), k.tolist(), strict=True):
        d.setdefault(u, Counter())[kk] += 1
    return d


zd, zc = np.load(f_dec), np.load(f_cor)
gs = pd.read_parquet(f_units, columns=["component", "unit_id"])
res = {"check_declared_equals_cache": {}, "membership": {}}
for k in FIELD:
    Xc, uc, gc = load_cache(k)
    same = {
        "n_cache": int(len(Xc)), "n_declared": int(len(zd[k])),
        "X_equal": bool(len(Xc) == len(zd[k]) and np.array_equal(Xc, zd[k])),
        "units_equal": bool(np.array_equal(uc, zd[f"{k}_units"].astype(str))),
        "groups_equal": bool(np.array_equal(gc, zd[f"{k}_groups"].astype(str))),
    }
    res["check_declared_equals_cache"][k] = same
    print(k, same, flush=True)
    b = by_unit(uc, keys(Xc))
    a = by_unit(zc[f"{k}_units"].astype(str), keys(zc[k]))
    gs_units = set(gs.loc[gs.component == k, "unit_id"].astype(str))
    for scope, sel in (("all_heldout", None), ("gs_common_units", gs_units)):
        ub = set(b) if sel is None else set(b) & sel
        ua = set(a) if sel is None else set(a) & sel
        allu = ub | ua
        n_changed = n_in = n_out = n_b = n_a = 0
        frac = []
        for u in allu:
            cb, ca = b.get(u, Counter()), a.get(u, Counter())
            inn, outt = sum((ca - cb).values()), sum((cb - ca).values())
            nb, na = sum(cb.values()), sum(ca.values())
            n_in += inn; n_out += outt; n_b += nb; n_a += na
            if inn or outt:
                n_changed += 1
            if nb:
                frac.append((inn + outt) / nb)
        frac = np.asarray(frac)
        res["membership"].setdefault(k, {})[scope] = {
            "sites_before": len(ub), "sites_after": len(ua),
            "sites_only_before": len(ub - ua), "sites_only_after": len(ua - ub),
            "sites_changed": n_changed, "sites_unchanged": len(allu) - n_changed,
            "px_before": n_b, "px_after": n_a, "px_entered": n_in, "px_left": n_out,
            "px_kept": n_b - n_out,
            "per_site_changed_share_of_before_px": {
                "median": float(np.median(frac)) if frac.size else None,
                "mean": float(frac.mean()) if frac.size else None,
                "p90": float(np.percentile(frac, 90)) if frac.size else None,
            },
        }
        print(k, scope, json.dumps(res["membership"][k][scope]), flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
