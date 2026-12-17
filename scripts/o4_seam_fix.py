"""O4: reduce the OlmoEarth inference-window seams from the C2 probability maps (map level).

Cause (Ai2, OlmoEarth v1.3 technical report, section 4.3 "Seamless windows"): each
2048 x 2048 px (20.48 km) inference window is run on its own, so its edge pixels see
context from one side only and the two windows differ across the edge. Ai2 later ran
windows with a 48 px margin (provenance windows/<year>.parquet, column context_pixels
0 or 48); "2025, most of 2024 and a small part of 2019 and 2023 were built before the
change". In our map AOI (zones 29-31, 1,498 windows) every 2019, 2020, 2021 and 2023
window has the margin; 2024: 1,281 without, 217 with; 2025: 1,494 without, 4 with. (The
1,498 are the windows that intersect the bounding box of the map tiles; the windows that
cover the map tiles are 1,014: 2024 891 without, 2025 all 1,014 without; the paper uses
the 1,014, scripts/o4_margin_counts.py, 2026-11-25.) So
the 2019-2021 map is clean and the 2023-2025 map (its model reads 2024 and 2025) shows
faint lines on the window grid (A2, scripts/a2_margin_check.py). Plan 4f item 5: fix at
map level only, embeddings frozen, no re-mirror.

Geometry (olmo_store docstring): each UTM zone (EPSG:326NN, zone from the longitude) has
a 10 m pixel grid with edge affine (10, 0, 0, 0, -10, 9502720); a window (shard) is
2048 x 2048 px, so a zone pixel (row, col) is a window-edge pixel if row % 2048 or
col % 2048 is 0 or 2047. A map pixel (AEF grid, EPSG:4326) takes the zone pixel that
contains its centre (c2_maps manifest 'grid'), so it is a seam pixel if that zone pixel is
a window-edge pixel. Pixels in the neighbour-zone retry band whose value came from the
other zone are not tracked (the retry only fires where the home zone has no data). All
window edges are treated, also the few where both windows had the margin.

Fix (default --fill blend --alpha 0.5 --radius 2 --band 1): the artefact is a step
between the two windows, not a bad edge pixel, so replacing an edge pixel by a neighbour
only moves the step. A seam pixel's P (uint8 P x 100, nodata 255) becomes
alpha * P + (1 - alpha) * M, M the mean of the valid non-seam pixels in the (2r+1)^2 box
(both sides of the edge), rounded. Tested 2026-11-07 on 30NVN and 29NNH with the
straddle metric below: blend about halves the step and spreads it over ~3 px while keeping
half the texture, it does not remove it (30NVN: edge pair |dP| 12.66 -> 8.09; the same
blend on step-free control lines takes them 8.24 -> 5.75, so the excess over a smoothed
step-free line drops from ~4.4 to ~2.3 points). --fill mean (alpha 0) over-smooths and
leaves a visible smooth line; --fill nearest and a 3 x 3 box make the step larger. Nothing else changes; nodata is never
filled or used. Then bin_tstar, bin_matched (manifest thresholds) and bin_op (--t-op
JSON, O2) are rebuilt from the fixed P with the c2_maps rule (P >= round(100 t)), and
GDAL statistics are written to prob_ as c2_maps does. Originals stay untouched; the
output goes to --out with a manifest.

Diagnostics per tile: straddle_abs_dp, mean |dP| of map-neighbour pairs across a window
edge (zone col or row 2047 | 0) against control pairs inside a window (1151 | 1152, off
chunk and shard-centre lines, same odd|even parity), before and after the fix, plus
"placebo": the control pairs after the same fill applied to the control lines (the fair
baseline for "after", since smoothing lowers |dP| on any line); the older gap metric (|P - box
mean excluding the line| on seam vs control pixels, before the fix); mapped share at each
threshold before and after. --diagnose-only writes no rasters.

    uv run python scripts/o4_seam_fix.py --maps data/maps/olmo_gh/window_2023-2025 \
        --t-op data/results/O2/t_op_olmo.json --out data/maps/olmo_gh_o4/window_2023-2025
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

NODATA = 255
WIN = 2048
X0, Y0, RES = 0.0, 9502720.0, 10.0
CONTROL = (1023 + 128, 1024 + 128)


def zone_px(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) in each point's home-zone grid (zone from the longitude)."""
    from pyproj import Transformer

    zone = (np.floor((lon + 180.0) / 6.0) + 1).astype(int)
    row = np.empty(lon.shape, np.int64)
    col = np.empty(lon.shape, np.int64)
    for z in np.unique(zone):
        m = zone == z
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:326{z:02d}", always_xy=True)
        x, y = tr.transform(lon[m], lat[m])
        col[m] = np.floor((x - X0) / RES).astype(np.int64)
        row[m] = np.floor((Y0 - y) / RES).astype(np.int64)
    return row, col


def masks(shape, transform, band: int = 1, block: int = 512):
    """seam (the `band` zone pixels on either side of every window edge) and control masks
    of a map grid, plus the zone row and col modulo 2048 (int16), computed in row blocks."""
    h, w = shape
    seam = np.zeros(shape, bool)
    ctrl = np.zeros(shape, bool)
    MR = np.zeros(shape, np.int16)
    MC = np.zeros(shape, np.int16)
    cols = np.arange(w) + 0.5
    for r0 in range(0, h, block):
        rows = np.arange(r0, min(r0 + block, h)) + 0.5
        cc, rr = np.meshgrid(cols, rows)
        lon = transform.c + transform.a * cc + transform.b * rr
        lat = transform.f + transform.d * cc + transform.e * rr
        zr, zc = zone_px(lon.ravel(), lat.ravel())
        mr, mc = zr % WIN, zc % WIN
        s = (mr < band) | (mr >= WIN - band) | (mc < band) | (mc >= WIN - band)
        ctl = [c0 + k for c0 in (CONTROL[0] - band + 1,) for k in range(2 * band)]
        c = np.isin(mr, ctl) | np.isin(mc, ctl)
        seam[r0 : r0 + len(rows)] = s.reshape(len(rows), w)
        ctrl[r0 : r0 + len(rows)] = (c & ~s).reshape(len(rows), w)
        MR[r0 : r0 + len(rows)] = mr.reshape(len(rows), w)
        MC[r0 : r0 + len(rows)] = mc.reshape(len(rows), w)
    return seam, ctrl, MR, MC


def straddle(prob: np.ndarray, MR: np.ndarray, MC: np.ndarray, a: int, b: int) -> tuple[float, int]:
    """mean |dP| over map-neighbour pairs (left/right, top/bottom) whose zone col (row) mod
    2048 is a on the first and b on the second pixel; a = 2047, b = 0 straddles a window
    edge, a = 1151, b = 1152 is the control inside a window."""
    tot, n = 0.0, 0
    for M, ax in ((MC, 1), (MR, 0)):
        p0 = prob[:, :-1] if ax == 1 else prob[:-1, :]
        p1 = prob[:, 1:] if ax == 1 else prob[1:, :]
        m0 = M[:, :-1] if ax == 1 else M[:-1, :]
        m1 = M[:, 1:] if ax == 1 else M[1:, :]
        sel = (m0 == a) & (m1 == b) & (p0 != NODATA) & (p1 != NODATA)
        d = np.abs(p0[sel].astype(np.int16) - p1[sel].astype(np.int16))
        tot += float(d.sum())
        n += int(d.size)
    return (tot / n if n else float("nan")), n


def box_fill(prob: np.ndarray, exclude: np.ndarray, r: int) -> np.ndarray:
    """mean P of the valid pixels not in `exclude` in the (2r+1)^2 box (NaN if none)."""
    from scipy.ndimage import uniform_filter

    ok = (prob != NODATA) & ~exclude
    v = np.where(ok, prob, 0).astype(np.float32)
    k = 2 * r + 1
    s = uniform_filter(v, size=k, mode="constant")
    n = uniform_filter(ok.astype(np.float32), size=k, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0.5 / k**2, s / n, np.nan)


def nearest_fill(prob: np.ndarray, exclude: np.ndarray) -> np.ndarray:
    """P of the nearest valid pixel not in `exclude` (Euclidean, map pixels); keeps texture."""
    from scipy.ndimage import distance_transform_edt

    ok = (prob != NODATA) & ~exclude
    if not ok.any():
        return np.full(prob.shape, np.nan, np.float32)
    _, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
    return prob[iy, ix].astype(np.float32)


def binarise(prob: np.ndarray, t: float) -> np.ndarray:
    k = round(t * 100)
    out = (prob >= k).astype(np.uint8)
    out[prob == NODATA] = NODATA
    return out


def do_tile(
    tile: str,
    maps: str,
    out: str | None,
    thr: dict,
    r: int,
    band: int = 1,
    fill: str = "blend",
    alpha: float = 0.5,
) -> dict:
    import rasterio

    t0 = time.time()
    with rasterio.open(Path(maps) / f"prob_{tile}.tif") as src:
        prob = src.read(1)
        profile = src.profile.copy()
        seam, ctrl, MR, MC = masks(src.shape, src.transform, band)
    valid = prob != NODATA
    seam &= valid
    ctrl &= valid
    # diagnostics: fill excludes the line itself, so the gap is the line's jump
    fill_s = box_fill(prob, seam, r)
    fill_c = box_fill(prob, ctrl, r)
    ds = np.abs(prob[seam] - fill_s[seam])
    dc = np.abs(prob[ctrl] - fill_c[ctrl])
    ds, dc = ds[np.isfinite(ds)], dc[np.isfinite(dc)]
    fixed = prob.copy()
    if fill == "nearest":
        fill_s = nearest_fill(prob, seam)
    elif fill == "blend":  # keep alpha of the pixel's own value (texture), rest box mean
        fill_s = alpha * prob.astype(np.float32) + (1 - alpha) * fill_s
    f = seam & np.isfinite(fill_s)
    fixed[f] = np.clip(np.rint(fill_s[f]), 0, 100).astype(np.uint8)
    # placebo: the same fill on the step-free control lines
    if fill == "nearest":
        fill_p = nearest_fill(prob, ctrl)
    elif fill == "blend":
        fill_p = alpha * prob.astype(np.float32) + (1 - alpha) * fill_c
    else:
        fill_p = fill_c
    plac = prob.copy()
    fp = ctrl & np.isfinite(fill_p)
    plac[fp] = np.clip(np.rint(fill_p[fp]), 0, 100).astype(np.uint8)
    nv = int(valid.sum())
    st = {}
    for tag, arr in (("before", prob), ("after", fixed)):
        st[tag] = {
            "edge": straddle(arr, MR, MC, WIN - 1, 0),
            "control": straddle(arr, MR, MC, CONTROL[0], CONTROL[1]),
        }
    st["after"]["placebo"] = straddle(plac, MR, MC, CONTROL[0], CONTROL[1])
    res = {
        "tile": tile,
        "n_valid": nv,
        "n_seam": int(seam.sum()),
        "n_seam_filled": int(f.sum()),
        "n_control": int(ctrl.sum()),
        "seam_abs_gap_mean": float(ds.mean()) if ds.size else None,
        "control_abs_gap_mean": float(dc.mean()) if dc.size else None,
        "mean_abs_change_seam": float(np.abs(fixed[f].astype(int) - prob[f]).mean())
        if f.any()
        else 0.0,
        "straddle_abs_dp": {k: {kk: vv[0] for kk, vv in v.items()} for k, v in st.items()},
        "n_straddle_pairs": {
            "edge": st["before"]["edge"][1],
            "control": st["before"]["control"][1],
            "placebo": st["after"]["placebo"][1],
        },
        "share": {},
    }
    for name, t in thr.items():
        k = round(t * 100)
        res["share"][name] = {
            "before": float((prob[valid] >= k).mean()),
            "after": float((fixed[valid] >= k).mean()),
        }
    if out:
        od = Path(out)
        prof = profile | {
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "predictor": 2,
        }
        for name, arr in [("prob", fixed)] + [
            (f"bin_{n}", binarise(fixed, t)) for n, t in thr.items()
        ]:
            tmp = od / f".{name}_{tile}.tmp.tif"
            with rasterio.open(tmp, "w", **prof) as dst:
                dst.write(arr, 1)
            if name == "prob":
                import aef_predict_tile as apt

                apt.write_gdal_stats(tmp, nodata=NODATA)
            tmp.replace(od / f"{name}_{tile}.tif")
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--maps", type=Path, required=True, help="C2 map dir with prob_<tile>.tif and manifest.json"
    )
    p.add_argument("--t-op", type=Path, default=None, help="O2 t_op JSON (adds bin_op)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument(
        "--fill",
        choices=["blend", "mean", "nearest"],
        default="blend",
        help="seam value: alpha * own + (1 - alpha) * box mean (default), box mean, or nearest",
    )
    p.add_argument(
        "--band", type=int, default=1, help="zone pixels fixed on either side of a window edge"
    )
    p.add_argument("--alpha", type=float, default=0.5, help="blend: weight of the own value")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tiles", nargs="*", default=None)
    p.add_argument("--diagnose-only", action="store_true")
    p.add_argument(
        "--report", type=Path, default=None, help="JSON report (default <out>/o4_report.json)"
    )
    a = p.parse_args()

    man = json.loads((a.maps / "manifest.json").read_text())
    thr = {"tstar": man["t_star_on_map_grid"], "matched": man["t_matched"]}
    if a.t_op:
        thr["op"] = json.loads(a.t_op.read_text())["t_op"]["threshold"]
    tiles = a.tiles or sorted(f.name[5:-4] for f in a.maps.glob("prob_*.tif"))
    out = None if a.diagnose_only else a.out
    if out:
        if out.resolve() == a.maps.resolve():
            sys.exit("--out must differ from --maps (originals stay untouched)")
        out.mkdir(parents=True, exist_ok=True)
    report_path = a.report or ((a.out or a.maps) / "o4_report.json")
    if a.diagnose_only and a.report is None:
        sys.exit("--diagnose-only needs --report")
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [
            ex.submit(
                do_tile,
                t,
                str(a.maps),
                str(out) if out else None,
                thr,
                a.radius,
                a.band,
                a.fill,
                a.alpha,
            )
            for t in tiles
        ]
        for fu in futs:
            r = fu.result()
            rows.append(r)
            sd = r["straddle_abs_dp"]
            print(f"{r['tile']}: seam {r['n_seam']:,} px, edge pair |dP| {sd['before']['edge']:.2f} -> "
                  f"{sd['after']['edge']:.2f} (control {sd['before']['control']:.2f}, placebo "
                  f"{sd['after']['placebo']:.2f}), "
                  f"{r['elapsed_s']} s", flush=True)  # fmt: skip

    def wmean(key: str, w: str) -> float:
        num = sum(r[key] * r[w] for r in rows if r[key] is not None)
        den = sum(r[w] for r in rows if r[key] is not None)
        return num / den if den else float("nan")

    def pairs_mean(t: str, k: str) -> float:
        ok = [r for r in rows if r["n_straddle_pairs"][k] > 0]
        den = sum(r["n_straddle_pairs"][k] for r in ok)
        num = sum(r["straddle_abs_dp"][t][k] * r["n_straddle_pairs"][k] for r in ok)
        return num / den if den else float("nan")

    nv = sum(r["n_valid"] for r in rows)
    summary = {
        "n_tiles": len(rows),
        "n_valid": nv,
        "seam_px_share": sum(r["n_seam"] for r in rows) / nv,
        "seam_abs_gap_mean": wmean("seam_abs_gap_mean", "n_seam"),
        "control_abs_gap_mean": wmean("control_abs_gap_mean", "n_control"),
        "straddle_abs_dp": {
            t: {
                k: pairs_mean(t, k)
                for k in (("edge", "control") if t == "before" else ("edge", "control", "placebo"))
            }
            for t in ("before", "after")
        },
        "share": {
            n: {
                s: sum(r["share"][n][s] * r["n_valid"] for r in rows) / nv
                for s in ("before", "after")
            }
            for n in thr
        },
    }
    here = Path(__file__).resolve()
    git = subprocess.run(
        ["git", "-C", str(here.parent), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            [
                "git",
                "-C",
                str(here.parent),
                "status",
                "--porcelain",
                "--",
                str(here),
                str(here.parent / "aef_predict_tile.py"),
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    rep = {
        "script": "scripts/o4_seam_fix.py",
        "git_hash": git,
        "git_dirty": dirty,
        "maps": str(a.maps),
        "out": str(out) if out else None,
        "radius": a.radius,
        "band": a.band,
        "fill": a.fill,
        "alpha": a.alpha,
        "thresholds": thr,
        "units": "P in percent (uint8 P x 100); straddle_abs_dp = mean |dP| of map-neighbour "
        "pairs across a window edge (2047|0) vs control pairs (1151|1152); gap = |P - mean of "
        "valid non-line pixels in the box|",
        "summary": summary,
        "tiles": rows,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(rep, indent=1))
    if out:
        m2 = json.loads(json.dumps(man))
        after = {r["tile"]: r["share"] for r in rows}
        for t, info in m2.get("tiles", {}).items():
            if t in after:  # per-tile shares of the fixed P (all valid tile pixels)
                info["share_at_t_star"] = after[t]["tstar"]["after"]
                info["share_at_matched"] = after[t]["matched"]["after"]
        m2["files"] = "prob_<tile>.tif, bin_tstar_<tile>.tif, bin_matched_<tile>.tif" + (
            ", bin_op_<tile>.tif" if "op" in thr else ""
        )
        keys = ("script", "git_hash", "git_dirty", "maps", "radius", "band", "fill", "alpha")
        m2["o4_seam_fix"] = {k: rep[k] for k in keys} | {
            "thresholds": thr,
            "summary": summary,
            "note": "only this window is seam-fixed; window_2019-2021 needs no fix (all its "
            "OlmoEarth windows have the 48 px margin), use data/maps/olmo_gh/window_2019-2021",
        }
        (out / "manifest.json").write_text(json.dumps(m2, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
