"""R5: rq1_eval.py on the field sets only, with the held-out field-set arrays either from the
v2 dataset cache ("before") or from an r5_extract.py file ("after", corrected transforms).
Everything after loading (class drop, --units-from, sets, draws, thresholds, unit tables) is
rq1_eval's own code. No repo file is edited.
Usage: r5_eval.py <before|after> <extract.npz or -> -- <rq1_eval args...>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import aef_window_eval as awe  # noqa: E402
import rq1_eval  # noqa: E402

FIELD = ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout")
mode, extract = sys.argv[1], sys.argv[2]
assert sys.argv[3] == "--"
rq1_argv = sys.argv[4:]

# Only the field-set components are loaded (the other sets are then skipped as empty).
rq1_eval.COMPONENTS = {k: v for k, v in rq1_eval.COMPONENTS.items() if k in FIELD}
_orig_load = rq1_eval.load_holdout


def load_holdout(cache, years, chunk):
    hold = _orig_load(cache, years, chunk)
    print(f"[r5] loaded from cache: " + ", ".join(f"{k} {hold.X[k].shape}" for k in hold.X), flush=True)
    if mode == "before":
        return hold
    z = np.load(extract, allow_pickle=False)
    assert str(z["mode"]) == "corrected", str(z["mode"])
    # Ghana point classes and areas: the cache's table, completed by the extract's records.
    with np.load(cache, allow_pickle=True) as zc:
        recs = json.loads(str(np.asarray(zc["unit_attrs_json"]).item()))
    recs += json.loads(str(z["unit_attrs_json"]))
    point_cls = {r["unit_id"]: r["CLASS"] for r in recs if "CLASS" in r}
    for r in recs:
        if "area_ha" in r and r["unit_id"] not in hold.area_ha:
            hold.area_ha[r["unit_id"]] = r["area_ha"]
    for k, label in rq1_eval.COMPONENTS.items():
        X = z[k]
        units, sources, groups = (z[f"{k}_{f}"].astype(object) for f in ("units", "sources", "groups"))
        hold.X[k] = X
        hold.meta[k] = {
            "units": units,
            "sources": sources,
            "cells": awe.h3_cell_ids(groups),
            "cls": rq1_eval.pixel_classes(units, sources, label, point_cls),
        }
        hold.nodata_rows[k] = rq1_eval.nodata_counts(X, years, chunk)
    print(f"[r5] replaced by {extract}: " + ", ".join(f"{k} {hold.X[k].shape}" for k in hold.X), flush=True)
    return hold


rq1_eval.load_holdout = load_holdout
rq1_eval.main(rq1_argv)
