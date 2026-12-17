"""R13 step 3 (TESSERA, OlmoEarth): the product's 2019 vector is read with the sweep's own
reader (compass_embeddings.open_reader, years [2019]) at every WorldCover candidate centre
found for the AEF rows (step 2), and each cached worldcover_bg_holdout row of the product is
matched by exact float32 equality to a candidate in its own 2 km block. Class per row: the
unique eligible WorldCover class among its matched candidates. Kalischek: that of the
AEF pixel holding the matched candidate (all matched candidates of one row share it or the
row is flagged)."""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import compass_common as cc
import compass_embeddings as ce

OUT = cc.RESULTS_ROOT / "R13_worldcover_classes"
ELIG = np.array([20, 30, 40, 50, 60, 80])
K = "worldcover_bg_holdout"
prod = sys.argv[1]
loc = np.load(OUT / "s2c_aef_location.npz")
cand_row, cx, cy, ccls = loc["cand_row"], loc["cand_lon"], loc["cand_lat"], loc["cand_cls"]
aef_units, aef_kal = loc["units"], loc["kal_p100"]
keep = np.isin(ccls, ELIG)
cand_row, cx, cy, ccls = cand_row[keep], cx[keep], cy[keep], ccls[keep]
cand_unit = aef_units[cand_row]; cand_kal = aef_kal[cand_row]
z = np.load(OUT / f"s1_pixels_{prod}.npz")
units = z[f"{K}_units_all"].astype(str); v19 = np.ascontiguousarray(z[f"{K}_y2019_all"], dtype=np.float32)
n = len(units)
print(f"{prod}: {n:,} rows, {len(cx):,} eligible candidates", flush=True)
t0 = time.time()
rd = ce.open_reader(prod, [2019])
emb = np.zeros((len(cx), v19.shape[1]), np.float32)
CH = 200_000
for s in range(0, len(cx), CH):
    emb[s:s + CH] = rd.read_points(cx[s:s + CH], cy[s:s + CH])[:, 0, :]
    print(f"  read {min(s+CH, len(cx)):,}/{len(cx):,} {time.time()-t0:.0f}s", flush=True)
if hasattr(rd, "close"):
    rd.close()
lut = {}
for q in range(len(cx)):
    if not emb[q].any():
        continue
    lut.setdefault((cand_unit[q], emb[q].tobytes()), []).append(q)
cls_row = np.zeros(n, np.int16); kal = np.full(n, 255, np.uint8); nmatch = np.zeros(n, np.int32)
kal_conflict = 0
for k in range(n):
    hits = lut.get((units[k], v19[k].tobytes()), [])
    nmatch[k] = len(hits)
    if not hits:
        continue
    u = np.unique(ccls[hits])
    cls_row[k] = u[0] if len(u) == 1 else -1
    kv = np.unique(cand_kal[hits])
    kal[k] = kv[0]
    kal_conflict += int(len(kv) > 1)
np.savez(OUT / f"s3_{prod}_location.npz", wc_cls=cls_row, kal_p100=kal, nmatch=nmatch, units=units)
summ = {"product": prod, "rows": int(n), "matched": int((nmatch > 0).sum()), "unmatched": int((nmatch == 0).sum()),
        "matched_several_candidates": int((nmatch > 1).sum()),
        "wc_unique_class": {int(c): int((cls_row == c).sum()) for c in ELIG},
        "wc_ambiguous": int((cls_row == -1).sum()), "kalischek_conflict_rows": kal_conflict,
        "read_seconds": round(time.time() - t0)}
print(json.dumps(summ, indent=1))
json.dump(summ, open(OUT / f"s3_{prod}_location_summary.json", "w"), indent=1)
