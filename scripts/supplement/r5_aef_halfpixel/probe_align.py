"""R5 probe: do identical AEF data in tile overlaps align under declared vs corrected transforms?
Usage: probe_align.py <out.json> [<aef_dir>]  (default aef_dir: data_paths key aef_dir)"""
import json, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import Window
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc  # noqa: E402

D = sys.argv[2] if len(sys.argv) > 2 else str(cc.AEF_DIR)
P = 10 / 111320

def corrected(t):
    return Affine(P, 0, t.c - P / 2, 0, -P, t.f + P / 2)

def read_px(src, tr, lon, lat, n=20):
    col, row = ~tr * (lon, lat)
    col, row = int(np.floor(col)), int(np.floor(row))
    a = src.read(window=Window(col - n // 2, row - n // 2, n, n))
    return a

def probe(ta, tb, axis, year=2021):
    out = []
    with rasterio.open(f"{D}/aef_{ta}_{year}.tif") as A, rasterio.open(f"{D}/aef_{tb}_{year}.tif") as B:
        ba, bb = A.bounds, B.bounds
        if axis == "x":
            lo, hi = max(ba.left, bb.left), min(ba.right, bb.right)
            other = (max(ba.bottom, bb.bottom) + min(ba.top, bb.top)) / 2
        else:
            lo, hi = max(ba.bottom, bb.bottom), min(ba.top, bb.top)
            other = (max(ba.left, bb.left) + min(ba.right, bb.right)) / 2
        for frac in (0.1, 0.5, 0.9):
            v = lo + frac * (hi - lo)
            lon, lat = (v, other) if axis == "x" else (other, v)
            res = {"pair": f"{ta}/{tb}", "axis": axis, "frac": frac}
            for name, fa, fb in (("declared", A.transform, B.transform),
                                 ("corrected", corrected(A.transform), corrected(B.transform))):
                xa, xb = read_px(A, fa, lon, lat), read_px(B, fb, lon, lat)
                same = np.all(xa == xb, axis=0)
                res[name] = float(same.mean())
            out.append(res)
    return out

rows = probe("29NNH", "29NPH", "x") + probe("29NNH", "29NNJ", "y")
for r in rows:
    print(json.dumps(r))
json.dump(rows, open(sys.argv[1], "w"), indent=1)
