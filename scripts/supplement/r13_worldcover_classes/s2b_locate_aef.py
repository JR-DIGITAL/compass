"""R13 step 2b (supersedes step 2, which left rows with several identical 2019 vectors in the block unlocated; here those are resolved with the other cached years): locate every cached AEF worldcover_bg_holdout row on its AEF tile grid by an
exact match of its 2019 int8 vector inside the row's 2 km block (block bounds from the unit
id, tile from the cache's _tiles array), check a subset against 2025, then list the
WorldCover 2021 pixel centres inside the matched AEF pixel (the sampler draws WorldCover
pixel centres; the AEF read takes the pixel holding the point, rowcol floor) and read the
Kalischek P x 100 at the AEF pixel (tiles_uint8 share the AEF tile grid)."""
import sys, json, glob, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/
import aef_yearwindow_sweep as sw
import compass_common as cc

OUT = cc.RESULTS_ROOT / "R13_worldcover_classes"
KAL = str(cc.DATA_PATHS.get("kalischek_tiles_dir", cc.REPO_ROOT / "data/auxiliary/kalischek_tiles") / "kalischek_prob_{}_uint8.tif")
B = cc.BLOCK_DEG
WC_RES = 1 / 12000
ELIG = (20, 30, 40, 50, 60, 80)
K = "worldcover_bg_holdout"

z = np.load(OUT / "s1_pixels_aef.npz")
units = z[f"{K}_units_all"].astype(str); tiles = z[f"{K}_tiles_all"].astype(str)
v19 = z[f"{K}_y2019_all"]; v25 = z[f"{K}_y2025_all"]
assert np.array_equal(v19, np.round(v19)), "AEF cache values are not integers"
v19 = v19.astype(np.int8); v25 = v25.astype(np.int8)
RB = [p for p in sw.dataset_cache_dir("aef", sys.argv[1] if len(sys.argv) > 1 else None).glob("*.npz")][0]  # argv[1]: cache root
XALL = cc.npz_member_memmap(RB, K)  # (N, 7, 64) float32, all cached years
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
bi, bj = cc.block_index(units)
n = len(units)
WC_FILES = sorted(cc.WORLDCOVER_DIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif"))
wc_boxes = []
for p in WC_FILES:
    with rasterio.open(p) as s:
        wc_boxes.append((str(p), s.bounds))

tl = threading.local()
def src(path):
    d = getattr(tl, "d", None)
    if d is None:
        d = tl.d = {}
    if path not in d:
        d[path] = rasterio.open(path)
    return d[path]

def wc_classes(lon, lat):
    """WorldCover class at WorldCover pixel centres lon/lat (exact centres)."""
    out = np.zeros(len(lon), np.uint8)
    for p, b in wc_boxes:
        m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
        if not m.any():
            continue
        s = src(p)
        r, c = rasterio.transform.rowcol(s.transform, lon[m], lat[m])
        r, c = np.asarray(r), np.asarray(c)
        r0, c0 = r.min(), c.min()
        w = s.read(1, window=Window(c0, r0, c.max() - c0 + 1, r.max() - r0 + 1))
        out[m] = w[r - r0, c - c0]
    return out

def do_group(key):
    tile, i, j = key
    idx = np.flatnonzero((tiles == tile) & (bi == i) & (bj == j))
    s19 = src(cc.aef_tile_year_path(tile, 2019))
    T = s19.transform
    r0, c0 = rasterio.transform.rowcol(T, i * B, (j + 1) * B)
    r1, c1 = rasterio.transform.rowcol(T, (i + 1) * B, j * B)
    r0, c0 = max(0, r0 - 2), max(0, c0 - 2)
    r1, c1 = min(s19.height - 1, r1 + 2), min(s19.width - 1, c1 + 2)
    win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
    a = s19.read(window=win)  # (64, h, w) int8
    h, w = a.shape[1:]
    flat = np.ascontiguousarray(a.reshape(64, -1).T)
    lut = {}
    for q, b in enumerate(map(bytes, flat)):
        lut.setdefault(b, []).append(q)
    res = []
    for k in idx:
        hits = lut.get(bytes(v19[k]), [])
        if len(hits) > 1:  # identical 2019 vectors: keep the hits whose other years match too
            full = np.asarray(XALL[k]).astype(np.int8)
            for yi in range(1, 7):
                ay = src(cc.aef_tile_year_path(tile, YEARS[yi])).read(window=win).reshape(64, -1)
                hits = [q for q in hits if (ay[:, q] == full[yi]).all()]
                if len(hits) <= 1:
                    break
        if len(hits) != 1:
            res.append((k, -1, -1, len(hits)))
            continue
        q = hits[0]
        res.append((k, r0 + q // w, c0 + q % w, 1))
    return key, res, (tile, r0, c0, h, w)

groups = sorted({(t, int(a), int(b)) for t, a, b in zip(tiles, bi, bj)})
print(f"{n:,} rows in {len(groups):,} tile-blocks", flush=True)
row = np.full(n, -1, np.int64); col = np.full(n, -1, np.int64); nhit = np.zeros(n, np.int16)
t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    for g, (key, res, _) in enumerate(ex.map(do_group, groups)):
        for k, r, c, nh in res:
            row[k], col[k], nhit[k] = r, c, nh
        if g % 200 == 0:
            print(f"  {g}/{len(groups)} {time.time()-t0:.0f}s", flush=True)
ok = nhit == 1
print(f"located {ok.sum():,}/{n:,}; no hit {(nhit==0).sum():,}; several hits {(nhit>1).sum():,}", flush=True)

# 2025 check on every 10th tile-block, Kalischek and WorldCover for all located rows
rng = np.random.default_rng(0)
chk_groups = set(map(tuple, np.array(groups, dtype=object)[rng.choice(len(groups), len(groups)//10, replace=False)].tolist()))
kal = np.full(n, 255, np.uint8)
wc_cands = [None] * n
v25_ok = np.full(n, -1, np.int8)

def post(key):
    tile, i, j = key
    idx = np.flatnonzero((tiles == tile) & (bi == i) & (bj == j) & ok)
    if not len(idx):
        return []
    s19 = src(cc.aef_tile_year_path(tile, 2019)); T = s19.transform
    r, c = row[idx], col[idx]
    rr0, cc0 = r.min(), c.min()
    win = Window(cc0, rr0, c.max() - cc0 + 1, r.max() - rr0 + 1)
    out = []
    kv = src(KAL.format(tile)).read(1, window=win)[r - rr0, c - cc0]
    if key in chk_groups:
        a25 = src(cc.aef_tile_year_path(tile, 2025)).read(window=win)
        eq = [(a25[:, r[m] - rr0, c[m] - cc0] == v25[idx[m]]).all() for m in range(len(idx))]
    else:
        eq = [None] * len(idx)
    for m, k in enumerate(idx):
        # AEF pixel bounds; WorldCover centres whose floor rowcol on the AEF grid is (r, c)
        x0, y0 = T * (c[m], r[m]); x1, y1 = T * (c[m] + 1, r[m] + 1)
        lo_i = np.floor(x0 / WC_RES - 0.5) - 1; hi_i = np.ceil(x1 / WC_RES - 0.5) + 1
        lo_j = np.floor(y1 / WC_RES - 0.5) - 1; hi_j = np.ceil(y0 / WC_RES - 0.5) + 1
        gx = (np.arange(lo_i, hi_i + 1) + 0.5) * WC_RES
        gy = (np.arange(lo_j, hi_j + 1) + 0.5) * WC_RES
        X, Y = np.meshgrid(gx, gy); X, Y = X.ravel(), Y.ravel()
        rr, ccc = rasterio.transform.rowcol(T, X, Y)
        sel = (np.asarray(rr) == r[m]) & (np.asarray(ccc) == c[m])
        out.append((k, int(kv[m]), eq[m], X[sel], Y[sel]))
    return out

t0 = time.time()
cand_rows = []
with ThreadPoolExecutor(8) as ex:
    for g, res in enumerate(ex.map(post, groups)):
        for k, kv, eq, X, Y in res:
            kal[k] = kv
            if eq is not None:
                v25_ok[k] = int(bool(eq))
            cand_rows.append((k, X, Y))
        if g % 400 == 0:
            print(f"  post {g}/{len(groups)} {time.time()-t0:.0f}s", flush=True)
# WorldCover class of every candidate centre
ck = np.concatenate([np.full(len(X), k) for k, X, Y in cand_rows])
cx = np.concatenate([X for k, X, Y in cand_rows]); cy = np.concatenate([Y for k, X, Y in cand_rows])
ccls = np.zeros(len(cx), np.uint8)
for p, b in wc_boxes:
    m = (cx >= b.left) & (cx < b.right) & (cy > b.bottom) & (cy <= b.top)
    if m.any():
        sub = np.flatnonzero(m)
        # chunk by WC tile to keep windows small: read per 0.5-degree chunk
        s = src(p)
        r, c = rasterio.transform.rowcol(s.transform, cx[sub], cy[sub])
        r, c = np.asarray(r), np.asarray(c)
        key = (r // 2048) * 100 + (c // 2048)
        for kk in np.unique(key):
            mm = key == kk
            rr0, cc0 = r[mm].min(), c[mm].min()
            wv = s.read(1, window=Window(cc0, rr0, c[mm].max() - cc0 + 1, r[mm].max() - rr0 + 1))
            ccls[sub[mm]] = wv[r[mm] - rr0, c[mm] - cc0]
elig = np.isin(ccls, ELIG)
# per row: eligible classes among the candidates
cls_row = np.zeros(n, np.int16)  # unique eligible class, 0 none, -1 ambiguous
n_cand = np.zeros(n, np.int16); n_elig = np.zeros(n, np.int16)
order = np.argsort(ck, kind="stable")
ck_s, ccls_s, elig_s = ck[order], ccls[order], elig[order]
bounds = np.flatnonzero(np.r_[True, ck_s[1:] != ck_s[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    k = ck_s[a]
    cl = ccls_s[a:b][elig_s[a:b]]
    n_cand[k], n_elig[k] = b - a, len(cl)
    u = np.unique(cl)
    cls_row[k] = u[0] if len(u) == 1 else (0 if len(u) == 0 else -1)
np.savez(OUT / "s2b_aef_location.npz", row=row, col=col, nhit=nhit, kal_p100=kal, v25_ok=v25_ok,
         wc_cls=cls_row, n_cand=n_cand, n_elig=n_elig, cand_row=ck, cand_lon=cx, cand_lat=cy, cand_cls=ccls,
         units=units, tiles=tiles)
summ = {
    "rows": int(n), "tile_blocks": len(groups), "located": int(ok.sum()), "no_hit": int((nhit == 0).sum()),
    "several_hits": int((nhit > 1).sum()),
    "check_2025_rows": int((v25_ok >= 0).sum()), "check_2025_equal": int((v25_ok == 1).sum()),
    "wc_unique_class": {int(c): int((cls_row == c).sum()) for c in ELIG},
    "wc_ambiguous": int((cls_row == -1).sum()), "wc_no_eligible": int(((cls_row == 0) & ok).sum()),
    "n_cand_hist": {int(a): int(b) for a, b in zip(*np.unique(n_cand[ok], return_counts=True))},
    "kalischek_nodata_rows": int(((kal == 255) & ok).sum()),
}
print(json.dumps(summ, indent=1))
json.dump(summ, open(OUT / "s2b_aef_location_summary.json", "w"), indent=1)
