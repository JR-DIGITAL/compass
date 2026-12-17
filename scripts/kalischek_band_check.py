"""What are the AOI pixels our xgb map calls cocoa that the Kalischek 2023 map does not?

Diagnostic for a sweep run (first written for the B1 AEF run). On the systematic AOI
sample (data/results/aoi_sample_aef_2019-2025.npz, 604,095 pixels) the Kalischek 2023
cocoa map calls about 23% cocoa at P >= 0.65 while the xgb 2019-2021 window map at its own
t* calls about 36%; the extra lies mostly in the Kalischek band 0.02 < P < 0.65. This
script describes those pixels with auxiliary layers and relates them to the held-out
field sets. Read-only on the run folder, the unit tables and the share.

Inputs (--run, --results, --sample are required; the old B1 paths are in the help texts)
------
* AOI sample .npz of the run's product (--sample; embeddings (M, 7, D), years, lon, lat,
  tile, row, col) and its side .json (per-tile shapes and country counts; a TESSERA or
  OlmoEarth sample takes them from the AEF sample it was read at, 'from_sample').
* Run folder (--run): the concat window models of --heads (default xgb) trained on the
  spec's training window; the joblib of --map-head (default xgb) predicts the AOI sample.
  Own t* (F1-max, out-of-fold) from <results>/<key>/window_2019-2021.json.
* Held-out unit tables <results>/units_<key>_window_{2019-2021,2023-2025}.parquet
  (one row per unit, mean_prob); --drop-classes (e.g. galamsey) must equal the --results
  output's list (checked) and leaves those classes out of table (a). Every decision here is mean_prob >= t for every unit,
  points and polygons alike; the rq1_eval primary row for polygons (majority vote) is
  only available at own t* and is reported next to it for COLD-CI.
* Kalischek 2023 tiles on the AEF grid: kalischek_prob_<tile>_uint8.tif (P x 100, 255
  nodata), indexed with the sample's [row, col].
* ESA WorldCover 2021 v200 (10 m, 3x3 degree tiles), Hansen GFC 2024 v1.12 treecover2000,
  lossyear and datamask (30 m, 10x10 degree tiles), read at the sample lon/lat by
  vectorised window reads (strips of rows, one dataset handle per thread).
* Country per pixel: the Natural Earth admin-0 layers used by aoi_sample.py
  (compass_common.load_country_geom), tested with shapely.contains_xy on the pixel centre
  for tiles that hold both countries; single-country tiles take the side file's country.

Outputs (--out, required: not into the staged rq1_eval output)
-------
field_sets.json        (a) Ghana per-class commission, farm detection, COLD-CI rates
strata.json            (b) ours/Kalischek strata with WorldCover, Hansen, country
threshold_curve.json   (c) xgb t sweep 0.30..0.90 on the AOI sample and the field sets
per_tile.json          (d) per-tile shares, xgb 2019-2021
aux_pixels.npz         per-pixel Kalischek P, <map-head>_window_<a>_<b> probabilities,
                       WorldCover, Hansen, country (read by E4 and young_farm_trajectory)
ours_only_map.png      (e) 0.05 degree grid: ours_only fraction, Kalischek share, our share
kalischek_band_tables.md  all tables (a) to (d) as Markdown

Usage
-----
    uv run python scripts/kalischek_band_check.py --run RUN --results GH_aef \
        --sample data/results/aoi_sample_aef_2019-2025.npz --drop-classes galamsey \
        --out DIR [--heads xgb,lr] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import rq1_eval as rq  # noqa: E402

# The old capped B1 inputs, named in the help texts only (--run/--results/--sample required)
RUN = REPO / "data/aef/yrwindow_20261011_091359"
B1 = REPO / "data/results/B1_aef"
NPZ = REPO / "data/results/aoi_sample_aef_2019-2025.npz"
# Kalischek et al. 2023 map on the AEF tile grids (kalischek_to_tiles.py), ESA WorldCover 2021
# (download_worldcover.py) and Hansen GFC v1.12 (download_hansen_gfc.py)
KDIR = cc.DATA_PATHS.get("kalischek_tiles_dir", REPO / "data/auxiliary/kalischek_tiles")
WCDIR = cc.WORLDCOVER_DIR
HDIR = cc.DATA_PATHS.get("hansen_dir", REPO / "data/auxiliary/hansen_gfc_v1.12")
HANSEN_TILES = ("10N_010W", "10N_000E")

WINDOWS = ("window_2019-2021", "window_2023-2025")
FIXED_T = (0.50, 0.65, 0.80)
K_T = 0.65
GHANA_OTHER_ALL = ("galamsey", "oil_palm", "open_degraded_forest", "rubber")
GHANA_OTHER = GHANA_OTHER_ALL  # main() removes the --drop-classes
WC_NAMES = {
    10: "tree",
    20: "shrub",
    30: "grass",
    40: "crop",
    50: "built",
    60: "bare",
    70: "snow",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss",
    0: "nodata",
}
TC_BINS = (("0-30", 0, 30), ("30-60", 30, 60), ("60-100", 60, 101))
LOSS_BINS = (
    ("no loss", 0, 0),
    ("2001-2012", 1, 12),
    ("2013-2018", 13, 18),
    ("2019-2021", 19, 21),
    ("2022-2024", 22, 24),
)
KP_BINS = (("0-0.02", 0, 2), ("0.02-0.2", 3, 19), ("0.2-0.4", 20, 39), ("0.4-0.65", 40, 64))

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# raster reads
# ---------------------------------------------------------------------------


def sample_raster(
    path: Path, lon: np.ndarray, lat: np.ndarray, fill: int, workers: int, strip: int = 1024
) -> np.ndarray:
    """Value of band 1 at each (lon, lat) inside the raster (EPSG:4326), else `fill`.

    Points are grouped into strips of `strip` rows; each strip is read once over the
    column span of its points. One dataset handle per thread."""
    out = np.full(len(lon), fill, dtype=np.int32)
    with rasterio.open(path) as src:
        inv = ~src.transform
        h, w = src.height, src.width
    c, r = inv * (lon, lat)
    r = np.floor(r).astype(np.int64)
    c = np.floor(c).astype(np.int64)
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    idx = np.flatnonzero(inside)
    if not len(idx):
        return out
    s_id = r[idx] // strip
    order = np.argsort(s_id, kind="stable")
    idx, s_id = idx[order], s_id[order]
    bounds = np.flatnonzero(np.diff(s_id)) + 1
    groups = np.split(idx, bounds)
    local = threading.local()

    def job(g: np.ndarray) -> None:
        if not hasattr(local, "src"):
            local.src = rasterio.open(path)
        r0 = int(r[g[0]] // strip) * strip
        r1 = min(r0 + strip, h)
        c0, c1 = int(c[g].min()), int(c[g].max()) + 1
        a = local.src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        out[g] = a[r[g] - r0, c[g] - c0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, groups))
    return out


def read_kalischek(tile: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    k = np.full(len(tile), 255, dtype=np.uint8)
    for t in np.unique(tile):
        idx = np.flatnonzero(tile == t)
        p = KDIR / f"kalischek_prob_{t}_uint8.tif"
        if not p.exists():
            log(f"  Kalischek {t}: MISSING {p.name}")
            continue
        with rasterio.open(p) as src:
            band = src.read(1)
        k[idx] = band[row[idx], col[idx]]
    return k


def read_worldcover(lon: np.ndarray, lat: np.ndarray, workers: int) -> np.ndarray:
    wc = np.zeros(len(lon), dtype=np.int32)
    for p in sorted(WCDIR.glob("ESA_WorldCover_10m_2021_v200_*_Map.tif")):
        with rasterio.open(p) as src:
            b = src.bounds
        m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top) & (wc == 0)
        if not m.any():
            continue
        wc[m] = sample_raster(p, lon[m], lat[m], 0, workers)
        log(f"  WorldCover {p.name}: {m.sum():,} px")
    return wc


def read_hansen(layer: str, lon: np.ndarray, lat: np.ndarray, workers: int) -> np.ndarray:
    v = np.full(len(lon), -1, dtype=np.int32)
    for t in HANSEN_TILES:
        p = HDIR / f"Hansen_GFC-2024-v1.12_{layer}_{t}.tif"
        with rasterio.open(p) as src:
            b = src.bounds
        m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top) & (v < 0)
        if not m.any():
            continue
        v[m] = sample_raster(p, lon[m], lat[m], -1, workers, strip=512)
        log(f"  Hansen {layer} {t}: {m.sum():,} px")
    return v


def sample_side(sample: Path) -> dict:
    """The AOI sample's side .json with its per-tile block ('tiles': shape, country
    counts). A TESSERA or OlmoEarth sample read at the pixels of the AEF sample has no
    'tiles' block of its own; it is taken from the side file of that AEF sample
    ('from_sample'), whose tile/row/col grid the derived sample shares."""
    side = json.loads(Path(sample).with_suffix(".json").read_text())
    if "tiles" not in side:
        src = side.get("from_sample")
        if not src:
            raise SystemExit(f"{sample}: side .json has no 'tiles' block and no 'from_sample'")
        src_side = json.loads(cc.remap_path(src).with_suffix(".json").read_text())
        if "tiles" not in src_side:
            raise SystemExit(f"{src}: side .json has no 'tiles' block")
        side = {**side, "tiles": src_side["tiles"], "tiles_from": str(src)}
        if "country_counts" in src_side and "country_counts" not in side:
            side["country_counts"] = src_side["country_counts"]
    return side


def country_per_pixel(tile: np.ndarray, lon: np.ndarray, lat: np.ndarray, side: dict) -> np.ndarray:
    """'civ' / 'gha' per pixel; '' when a mixed-tile pixel falls in neither geometry."""
    import shapely

    out = np.full(len(tile), "", dtype="<U3")
    geoms = {c: cc.load_country_geom(c) for c in ("civ", "gha")}
    for g in geoms.values():
        shapely.prepare(g)
    n_mixed = 0
    for t in np.unique(tile):
        idx = np.flatnonzero(tile == t)
        counts = side["tiles"].get(t, {}).get("country")
        if counts and sum(v > 0 for v in counts.values()) == 1:
            out[idx] = next(k for k, v in counts.items() if v > 0)
            continue
        n_mixed += 1
        for c, g in geoms.items():
            m = shapely.contains_xy(g, lon[idx], lat[idx]) & (out[idx] == "")
            out[idx[m]] = c
    log(f"  country: {n_mixed} mixed tiles tested against the geometry")
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def pct(x: float | None) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def own_t_star(results: Path, key: str) -> float:
    ev = json.loads((results / key / "window_2019-2021.json").read_text())
    return float(ev["thresholds"]["own_t_star"])


def load_units(results: Path, key: str, window: str, dropped: list[str]) -> pd.DataFrame:
    """rq1_eval's unit table; units of the dropped classes removed (a no-op on an output
    made with the same --drop-classes, which check_results_drop requires)."""
    u = pd.read_parquet(results / f"units_{key}_{window}.parquet")
    return u[~u["cls"].astype(str).isin(dropped)] if dropped else u


def unit_rates(u: pd.DataFrame, t: float) -> dict:
    """Shares of units with mean_prob >= t: Ghana farms, Ghana other classes, COLD-CI."""
    called = u["mean_prob"].to_numpy() >= t
    res: dict = {}
    gf = (u.source == "ghana_farm").to_numpy()
    res["ghana_farm_detection"] = float(called[gf].mean())
    gp = (u.source == "ghana_point").to_numpy()
    res["ghana_other_commission"] = float(called[gp].mean())
    for c in GHANA_OTHER:
        m = gp & (u.cls == c).to_numpy()
        res[f"ghana_{c}"] = float(called[m].mean())
    cb = ((u.source == "coldci") & (u.cls == "background")).to_numpy()
    cp = ((u.source == "coldci") & (u.cls == "cocoa")).to_numpy()
    res["coldci_background_commission"] = float(called[cb].mean())
    res["coldci_cocoa_detection"] = float(called[cp].mean())
    return res


def unit_counts(u: pd.DataFrame) -> dict:
    n = {"ghana_farm": int((u.source == "ghana_farm").sum())}
    n["ghana_other"] = int((u.source == "ghana_point").sum())
    for c in GHANA_OTHER:
        n[c] = int(((u.source == "ghana_point") & (u.cls == c)).sum())
    n["coldci_background"] = int(((u.source == "coldci") & (u.cls == "background")).sum())
    n["coldci_cocoa"] = int(((u.source == "coldci") & (u.cls == "cocoa")).sum())
    return n


def dist(values: np.ndarray, bins) -> dict:
    n = len(values)
    return {
        name: (float(((values >= lo) & (values <= hi)).sum() / n) if n else float("nan"))
        for name, lo, hi in bins
    }


def strata_summary(ours: np.ndarray, kal: np.ndarray, kraw: np.ndarray, aux: dict) -> dict:
    """ours, kal: bool called-cocoa arrays over the Kalischek-valid pixels."""
    M = len(ours)
    defs = {
        "ours_only": ours & ~kal,
        "both": ours & kal,
        "kalischek_only": ~ours & kal,
        "neither": ~ours & ~kal,
    }
    wc_classes = [c for c in (10, 20, 30, 40, 50, 60, 80, 90, 95) if (aux["wc"] == c).any()]
    out = {}
    for name, m in defs.items():
        n = int(m.sum())
        wc = aux["wc"][m]
        tc = aux["tc"][m]
        ly = aux["ly"][m]
        co = aux["country"][m]
        d = {
            "n": n,
            "share": n / M,
            "worldcover": {
                WC_NAMES[c]: float((wc == c).mean()) if n else float("nan") for c in wc_classes
            },
            "worldcover_other": float((~np.isin(wc, wc_classes)).mean()) if n else float("nan"),
            "treecover2000": dist(tc[tc >= 0], [(a, lo, hi - 1) for a, lo, hi in TC_BINS]),
            "treecover2000_mean": float(tc[tc >= 0].mean()) if n else float("nan"),
            "lossyear": dist(ly[ly >= 0], LOSS_BINS),
            "hansen_not_land": float((aux["dm"][m] != 1).mean()) if n else float("nan"),
            "country": {
                "CIV": float((co == "civ").mean()) if n else float("nan"),
                "Ghana": float((co == "gha").mean()) if n else float("nan"),
            },
            "kalischek_p_hist": dist(kraw[m].astype(np.int32), KP_BINS),
        }
        out[name] = d
    return out


def strata_md(title: str, s: dict) -> str:
    names = list(s)
    wc_keys = list(s[names[0]]["worldcover"])

    def line(label: str, get) -> list:
        return [label] + [get(s[k]) for k in names]

    rows = [
        line("n", lambda d: f"{d['n']:,}"),
        line("share of sample %", lambda d: pct(d["share"])),
    ]
    rows += [line(f"WorldCover {w} %", lambda d, w=w: pct(d["worldcover"][w])) for w in wc_keys]
    rows.append(line("WorldCover other %", lambda d: pct(d["worldcover_other"])))
    first = s[names[0]]
    rows += [
        line(f"treecover2000 {b} %", lambda d, b=b: pct(d["treecover2000"][b]))
        for b in first["treecover2000"]
    ]
    rows.append(line("treecover2000 mean", lambda d: f"{d['treecover2000_mean']:.1f}"))
    rows += [line(f"loss {b} %", lambda d, b=b: pct(d["lossyear"][b])) for b in first["lossyear"]]
    rows.append(line("Hansen not land %", lambda d: pct(d["hansen_not_land"])))
    rows += [line(f"country {c} %", lambda d, c=c: pct(d["country"][c])) for c in ("CIV", "Ghana")]
    rows += [
        line(f"Kalischek P {b} %", lambda d, b=b: pct(d["kalischek_p_hist"][b]))
        for b in first["kalischek_p_hist"]
    ]
    return f"### {title}\n\n" + md_table(["", *names], rows)


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------


def grid_mean(lon, lat, v, x0, y0, nx, ny, d, min_n=5):
    ix = np.clip(((lon - x0) / d).astype(int), 0, nx - 1)
    iy = np.clip(((lat - y0) / d).astype(int), 0, ny - 1)
    flat = iy * nx + ix
    n = np.bincount(flat, minlength=nx * ny)
    s = np.bincount(flat, weights=v.astype(float), minlength=nx * ny)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / n
    m[n < min_n] = np.nan
    return m.reshape(ny, nx)


def plot_map(path: Path, lon, lat, layers: list[tuple[str, np.ndarray]], d: float = 0.05) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, x1 = np.floor(lon.min() / d) * d, np.ceil(lon.max() / d) * d
    y0, y1 = np.floor(lat.min() / d) * d, np.ceil(lat.max() / d) * d
    nx, ny = round((x1 - x0) / d), round((y1 - y0) / d)
    geoms = [cc.load_country_geom(c) for c in ("civ", "gha")]
    fig, axes = plt.subplots(
        1, len(layers), figsize=(6.2 * len(layers), 4.4), constrained_layout=True
    )
    for ax, (title, v) in zip(axes, layers, strict=True):
        g = grid_mean(lon, lat, v, x0, y0, nx, ny, d)
        im = ax.imshow(
            g,
            origin="lower",
            extent=(x0, x1, y0, y1),
            cmap="viridis",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        for geom in geoms:
            polys = getattr(geom, "geoms", [geom])
            for p in polys:
                xs, ys = p.exterior.xy
                ax.plot(xs, ys, color="white", lw=0.6)
                ax.plot(xs, ys, color="black", lw=0.3)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        fig.colorbar(im, ax=ax, shrink=0.75, label="fraction of sample pixels")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help=f"sweep run folder (old B1: {RUN})")
    ap.add_argument(
        "--results",
        type=Path,
        required=True,
        help=f"the run's own-unit rq1_eval output (old B1: {B1})",
    )
    ap.add_argument(
        "--sample",
        type=Path,
        required=True,
        help=f"the product's AOI sample .npz, next to its side .json (AEF: {NPZ})",
    )
    ap.add_argument(
        "--heads", default="xgb", help="comma list of heads for the field-set table (a)"
    )
    ap.add_argument(
        "--map-head",
        default="xgb",
        help="head of the AOI predictions (b)-(e) and of aux_pixels.npz (default xgb)",
    )
    ap.add_argument(
        "--drop-classes",
        default=None,
        help="held-out classes left out of the unit tables, as rq1_eval --drop-classes; "
        "must equal the --results output's list (e.g. galamsey)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output folder (not the staged rq1_eval output; old B1: <B1>/kalischek_band)",
    )
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    args.heads = rq.parse_heads(args.heads)
    rq.parse_heads(args.map_head)
    if "," in args.map_head:
        raise SystemExit("--map-head: one head")
    args.drop_classes = rq.parse_drop_classes(args.drop_classes)
    return args


def main(argv: list[str] | None = None) -> None:
    global GHANA_OTHER
    args = parse_args(argv)
    rq.check_results_drop(args.results, args.drop_classes, run=args.run)
    GHANA_OTHER = tuple(c for c in GHANA_OTHER_ALL if c not in args.drop_classes)
    train = rq.training_years(rq.load_spec(rq.DEFAULT_SPEC))
    heads = list(dict.fromkeys([args.map_head, *args.heads]))
    keys = {}
    for h in heads:  # config keys; the joblib is needed for the map head only
        found = [
            m
            for m in rq.awe.discover_models(args.run, {h})
            if m["mode"] == "concat" and [int(y) for y in m["years"]] == train
        ]
        if len(found) != 1:
            raise SystemExit(f"{args.run}: expected one concat {h} model on {train}")
        keys[h] = found[0]["config_key"]
    map_model = rq.find_model(args.run, args.map_head, "concat", train)
    mh = args.map_head
    res_dir, dropped = args.results, args.drop_classes
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    sample = args.sample
    z = np.load(sample, allow_pickle=False)
    emb, years = z["embeddings"], [int(y) for y in z["years"]]
    tile, row, col = z["tile"].astype(str), z["row"], z["col"]
    lon, lat = z["lon"], z["lat"]
    side = sample_side(sample)
    M = len(tile)
    log(f"AOI sample {M:,} pixels, {len(np.unique(tile))} tiles")

    # -- our predictions (xgb, both windows) --------------------------------
    tstar = {h: own_t_star(res_dir, k) for h, k in keys.items()}
    log(f"own t*: {tstar}")
    pipe = joblib.load(map_model["path"])
    prob = {}
    for w in WINDOWS:
        y0 = int(w.split("_")[1].split("-")[0])
        inp = rq.window_input([y0, y0 + 1, y0 + 2])
        prob[w] = rq.predict(pipe, emb, years, inp, 100_000)
        log(f"  {mh} {w}: share >= t* {np.mean(prob[w] >= tstar[mh]):.4f}")
    del emb

    # -- auxiliary layers ---------------------------------------------------
    log("Kalischek tiles")
    k = read_kalischek(tile, row, col)
    log(f"  Kalischek nodata {(k == 255).sum():,}")
    log("country")
    country = country_per_pixel(tile, lon, lat, side)
    log("WorldCover")
    wc = read_worldcover(lon, lat, args.workers)
    log("Hansen")
    tc = read_hansen("treecover2000", lon, lat, args.workers)
    ly = read_hansen("lossyear", lon, lat, args.workers)
    dm = read_hansen("datamask", lon, lat, args.workers)
    np.savez_compressed(
        out / "aux_pixels.npz",
        tile=tile,
        row=row,
        col=col,
        lon=lon,
        lat=lat,
        kalischek_p100=k,
        **{
            f"{mh}_window_2019_2021": prob["window_2019-2021"].astype(np.float32),
            f"{mh}_window_2023_2025": prob["window_2023-2025"].astype(np.float32),
        },
        worldcover=wc.astype(np.uint8),
        treecover2000=tc.astype(np.int16),
        lossyear=ly.astype(np.int16),
        datamask=dm.astype(np.int16),
        country=country,
    )

    # country check against the side file
    country_check = {
        "civ": int((country == "civ").sum()),
        "gha": int((country == "gha").sum()),
        "none": int((country == "").sum()),
        "side_file": side.get("country_counts"),
    }
    log(f"  country check {country_check}")

    valid = k != 255
    kv = k[valid]
    kal = kv >= round(K_T * 100)
    aux = {
        "wc": wc[valid],
        "tc": tc[valid],
        "ly": ly[valid],
        "dm": dm[valid],
        "country": country[valid],
    }
    meta = {
        "n_sample": M,
        "kalischek_valid": int(valid.sum()),
        "kalischek_share_065": float(kal.mean()),
        "own_t_star": tstar,
        "country_check": country_check,
        "worldcover_unmatched": int((wc == 0).sum()),
        "hansen_unmatched": int((tc < 0).sum()),
        "decision_rule_units": "mean_prob >= t for every unit (points and polygons)",
        "run": str(args.run),
        "results": str(res_dir),
        "sample": str(sample),
        "map_head": mh,
        "heads": args.heads,
        "drop_classes": dropped or None,
    }

    md = [
        "# Kalischek band check: what are the pixels we call cocoa and Kalischek does not?",
        "",
        f"AOI sample {M:,} pixels, Kalischek valid {valid.sum():,}. Kalischek cocoa = P >= 0.65"
        f" ({pct(kal.mean())}% of valid pixels). Own t*: "
        + ", ".join(f"{h} {t:.4f}" for h, t in tstar.items())
        + ". Unit decisions: mean_prob >= t for every unit (points and polygons); the"
        " rq1_eval primary row for COLD-CI polygons is a majority vote and is shown only at"
        " own t* (column 'vote@t*').",
        "",
    ]

    # -- (a) field sets -----------------------------------------------------
    log("(a) field sets")
    field: dict = {}
    md += ["## (a) Field sets by class", ""]
    for w in WINDOWS:
        rows_g, rows_c = [], []
        for h in args.heads:
            key = keys[h]
            u = load_units(res_dir, key, w, dropped)
            cnt = unit_counts(u)
            for tname, t in [("t*", tstar[h])] + [(f"{t:.2f}", t) for t in FIXED_T]:
                r = unit_rates(u, t)
                field.setdefault(w, {}).setdefault(h, {})[tname] = {"t": t, **r}
                rows_g.append(
                    [
                        h,
                        f"{tname} ({t:.3f})",
                        pct(r["ghana_farm_detection"]),
                        pct(r["ghana_other_commission"]),
                    ]
                    + [pct(r[f"ghana_{c}"]) for c in GHANA_OTHER]
                )
                vote = ""
                if tname == "t*":
                    cb = (u.source == "coldci") & (u.cls == "background")
                    cp = (u.source == "coldci") & (u.cls == "cocoa")
                    vb = float(u.loc[cb, "primary_own_t_star"].mean())
                    vp = float(u.loc[cp, "primary_own_t_star"].mean())
                    field[w][h][tname]["coldci_vote_background_commission"] = vb
                    field[w][h][tname]["coldci_vote_cocoa_detection"] = vp
                    vote = f"{pct(vp)} / {pct(vb)}"
                rows_c.append(
                    [
                        h,
                        f"{tname} ({t:.3f})",
                        pct(r["coldci_cocoa_detection"]),
                        pct(r["coldci_background_commission"]),
                        vote,
                    ]
                )
            field[w][h]["counts"] = cnt
        md += [
            f"### Ghana field set, input {w} (% of units with mean_prob >= t)",
            "",
            f"n: farms {cnt['ghana_farm']}, other {cnt['ghana_other']} ("
            + ", ".join(f"{c} {cnt[c]}" for c in GHANA_OTHER)
            + ")",
            "",
            md_table(["head", "t", "farm detection", "other commission", *GHANA_OTHER], rows_g),
            "",
            f"### COLD-CI, input {w}",
            "",
            f"n: cocoa {cnt['coldci_cocoa']}, background {cnt['coldci_background']}",
            "",
            md_table(
                [
                    "head",
                    "t",
                    "cocoa detection",
                    "background commission",
                    "vote@t* detection / commission",
                ],
                rows_c,
            ),
            "",
        ]
    (out / "field_sets.json").write_text(json.dumps(field, indent=1) + "\n")

    # -- (b) strata ---------------------------------------------------------
    log("(b) strata")
    configs = [
        (f"{mh} window_2019-2021 at own t*", "window_2019-2021", tstar[mh]),
        (f"{mh} window_2019-2021 at 0.65", "window_2019-2021", 0.65),
        (f"{mh} window_2023-2025 at own t*", "window_2023-2025", tstar[mh]),
    ]
    strata: dict = {}
    md += ["## (b) AOI strata versus Kalischek P >= 0.65", ""]
    md += [
        "Columns: ours_only = we call cocoa, Kalischek does not; both; kalischek_only;"
        " neither. Percentages are within each stratum; Hansen bins use pixels with"
        " Hansen data; loss bins are the Hansen lossyear. Kalischek P bins are of P x 100"
        " (0-2, 3-19, 20-39, 40-64), so they only sum to 100 for strata with P < 0.65.",
        "",
    ]
    for title, w, t in configs:
        ours = prob[w][valid] >= t
        s = strata_summary(ours, kal, kv, aux)
        s_meta = {
            "window": w,
            "t": t,
            "our_share": float(ours.mean()),
            "kalischek_cocoa_called": float(ours[kal].mean()),
            "kalischek_noncocoa_called": float(ours[~kal].mean()),
            "band_002_065_share": float(((kv > 2) & (kv < 65)).mean()),
            "band_called": float(ours[(kv > 2) & (kv < 65)].mean()),
            "le002_called": float(ours[kv <= 2].mean()),
        }
        strata[title] = {"meta": s_meta, "strata": s}
        md += [
            strata_md(title, s),
            "",
            f"Our share {pct(s_meta['our_share'])}%; Kalischek cocoa called"
            f" {pct(s_meta['kalischek_cocoa_called'])}%; Kalischek non-cocoa called"
            f" {pct(s_meta['kalischek_noncocoa_called'])}%; band 0.02 < P < 0.65 is"
            f" {pct(s_meta['band_002_065_share'])}% of the sample and we call"
            f" {pct(s_meta['band_called'])}% of it; P <= 0.02 called"
            f" {pct(s_meta['le002_called'])}%.",
            "",
        ]
    # all-sample reference distribution
    allref = strata_summary(np.ones(valid.sum(), bool), np.zeros(valid.sum(), bool), kv, aux)[
        "ours_only"
    ]
    strata["all_valid_pixels"] = allref
    md += [strata_md("all Kalischek-valid sample pixels (reference)", {"all": allref}), ""]
    (out / "strata.json").write_text(json.dumps({"meta": meta, **strata}, indent=1) + "\n")

    # -- (c) threshold curve ------------------------------------------------
    log("(c) threshold curve")
    ts = np.round(np.arange(0.30, 0.9001, 0.05), 2)
    curve: dict = {}
    md += [f"## (c) {mh} threshold curve", ""]
    for w in WINDOWS:
        u = load_units(res_dir, keys[mh], w, dropped)
        pv = prob[w][valid]
        rows = []
        for t in ts:
            a = pv >= t
            r = unit_rates(u, float(t))
            rec = {
                "t": float(t),
                "aoi_share": float(a.mean()),
                "kalischek_cocoa_called": float(a[kal].mean()),
                "kalischek_noncocoa_called": float(a[~kal].mean()),
                **r,
            }
            curve.setdefault(w, []).append(rec)
            rows.append(
                [
                    f"{t:.2f}",
                    pct(rec["aoi_share"]),
                    pct(rec["kalischek_cocoa_called"]),
                    pct(rec["kalischek_noncocoa_called"]),
                    pct(r["ghana_farm_detection"]),
                    pct(r["ghana_other_commission"]),
                ]
                + [pct(r[f"ghana_{c}"]) for c in GHANA_OTHER]
                + [pct(r["coldci_background_commission"]), pct(r["coldci_cocoa_detection"])]
            )
        md += [
            f"### {mh}, input {w} (Kalischek share at 0.65 = {pct(kal.mean())}%)",
            "",
            md_table(
                [
                    "t",
                    "AOI share",
                    "Kal cocoa called",
                    "Kal non-cocoa called",
                    "GH farm det",
                    "GH other comm",
                    *GHANA_OTHER,
                    "COLD-CI bg comm",
                    "COLD-CI cocoa det",
                ],
                rows,
            ),
            "",
        ]
    (out / "threshold_curve.json").write_text(json.dumps(curve, indent=1) + "\n")

    # -- (d) per tile -------------------------------------------------------
    log("(d) per tile")
    pv = prob["window_2019-2021"]
    ours_all = pv >= tstar[mh]
    kal_all = k >= 65
    per_tile = []
    for t in np.unique(tile):
        m = (tile == t) & valid
        n = int(m.sum())
        cmix = side["tiles"].get(t, {}).get("country", {})
        per_tile.append(
            {
                "tile": str(t),
                "n": int((tile == t).sum()),
                "n_kalischek_valid": n,
                "country": "/".join(c for c, v in cmix.items() if v > 0),
                "kalischek_share_065": float(kal_all[m].mean()) if n else float("nan"),
                "our_share_t_star": float(ours_all[m].mean()) if n else float("nan"),
                "ours_only_share": float((ours_all & ~kal_all)[m].mean()) if n else float("nan"),
            }
        )
    per_tile.sort(key=lambda d: -d["ours_only_share"])
    (out / "per_tile.json").write_text(json.dumps(per_tile, indent=1) + "\n")
    md += [
        f"## (d) Per tile, {mh} window_2019-2021 at own t* (sorted by ours_only share)",
        "",
        md_table(
            ["tile", "country", "n", "Kalischek >= 0.65 %", "ours >= t* %", "ours_only %"],
            [
                [
                    d["tile"],
                    d["country"],
                    f"{d['n']:,}",
                    pct(d["kalischek_share_065"]),
                    pct(d["our_share_t_star"]),
                    pct(d["ours_only_share"]),
                ]
                for d in per_tile
            ],
        ),
        "",
    ]

    # -- (e) figure ---------------------------------------------------------
    log("(e) figure")
    lv, la = lon[valid], lat[valid]
    o = prob["window_2019-2021"][valid] >= tstar[mh]
    plot_map(
        out / "ours_only_map.png",
        lv,
        la,
        [
            (f"ours_only fraction ({mh} 2019-2021 t* vs Kalischek 0.65)", o & ~kal),
            ("Kalischek P >= 0.65 fraction", kal),
            (f"ours >= t* ({tstar[mh]:.3f}) fraction, {mh} 2019-2021", o),
        ],
    )
    md += [
        "## (e) Figure",
        "",
        "ours_only_map.png: 0.05 degree cells with at least 5 sample pixels.",
        "",
    ]

    meta["elapsed_s"] = time.time() - T0
    md += [f"Elapsed {meta['elapsed_s']:.0f} s.", ""]
    (out / "kalischek_band_tables.md").write_text("\n".join(md))
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
