"""R13 step 3v: for a seeded sample of 30 rows that step 3 could not match (TESSERA or
OlmoEarth), read the product's 2019 vector at every native pixel centre of the row's 2 km
block (the backend's own _polygon_pixels) and look for the row; report whether it is found
(the read is exact, so the row was simply not among the AEF rows) and the WorldCover class
at the found pixel centre."""
import sys, json
from pathlib import Path
import numpy as np, rasterio
from shapely.geometry import box
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc, compass_embeddings as ce
OUT = cc.RESULTS_ROOT / "R13_worldcover_classes"
prod = sys.argv[1]; K = "worldcover_bg_holdout"; B = cc.BLOCK_DEG
s3 = np.load(OUT / f"s3_{prod}_location.npz"); z = np.load(OUT / f"s1_pixels_{prod}.npz")
units = z[f"{K}_units_all"].astype(str); v = np.ascontiguousarray(z[f"{K}_y2019_all"], np.float32)
p19 = z[f"{K}_p_2019-2021_all"]
un = np.flatnonzero(s3["nmatch"] == 0)
pick = np.sort(np.random.default_rng(0).choice(un, 30, replace=False))
rd = ce.open_reader(prod, [2019])
WC = sorted(cc.WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))
def wc_at(lon, lat):
    for p in WC:
        with rasterio.open(p) as s:
            b = s.bounds
            if b.left <= lon < b.right and b.bottom < lat <= b.top:
                return int(next(s.sample([(lon, lat)]))[0])
    return -1
out = []
for k in pick:
    bi, bj = cc.block_index(np.array([units[k]]))
    g = box(bi[0] * B, bj[0] * B, (bi[0] + 1) * B, (bj[0] + 1) * B)
    lon, lat = rd._dc._polygon_pixels(g)
    e = rd.read_points(lon, lat)[:, 0, :]
    hit = np.flatnonzero((e == v[k]).all(axis=1))
    rec = {"row": int(k), "unit": units[k], "n_block_px": int(len(lon)), "n_hits": int(len(hit)), "p_2019_2021": float(p19[k])}
    if len(hit):
        rec["lon"], rec["lat"] = float(lon[hit[0]]), float(lat[hit[0]])
        rec["wc_class_at_centre"] = wc_at(lon[hit[0]], lat[hit[0]])
    out.append(rec); print(rec, flush=True)
found = [r for r in out if r["n_hits"]]
summ = {"product": prod, "sampled": len(out), "found": len(found),
        "wc_class_counts": {str(c): sum(r["wc_class_at_centre"] == c for r in found) for c in sorted({r["wc_class_at_centre"] for r in found})},
        "rows": out}
json.dump(summ, open(OUT / f"s3v_{prod}_unmatched_sample.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
