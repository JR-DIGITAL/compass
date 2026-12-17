"""E7: example map figure (experiments.yaml rq2_errors.E7; figure fig:rq2-maps).

Top row: the full 2019-2021 window probability map of one Côte d'Ivoire tile and one Ghana
tile (XGBoost map head, data/maps/window_2019-2021/prob_<tile>.tif, read at a coarse
resolution), with the country border and the zoom boxes. Below: one row per zoom site, with
our 2019-2021 window map, our 2023-2025 window map and the Kalischek map on the same grid,
the reference units of the site drawn on top (Ghana other-land-use points by class, Ghana
farms and COLD-CI polygons as outlines) and the JRC GFC2020 forest mask as an outline. The
binary call at the threshold of each map (own t* for ours, 0.65 for Kalischek) is a thin
contour. Zoom sites are chosen by the data, not by hand: the densest window of oil palm,
rubber and galamsey points of the Ghana tile, and the window of the Côte d'Ivoire tile with
many COLD-CI cocoa polygons next to a forest edge (forest fraction between 0.25 and 0.75,
score = polygons x forest x (1 - forest)).

Per site and map, sites.json also records the share of valid window pixels at or above the
map's threshold ("window_called"), the share of the site's class points whose pixel is at
or above it ("points_called"), and the same for GFC2020 forest pixels and pixels inside
COLD-CI cocoa polygons; scripts/rq1_paper_tables.py turns them into the rqTwoMaps macros.
Markers are hollow so the map stays visible under the points.

Writes <out>/sites.json (the chosen windows with unit counts and shares) and the figure to
paper_srs/figures/rq2_maps.pdf (plus a png preview in <out>).

    uv run python scripts/e7_map_figure.py [--civ-tile 29NRG] [--ghana-tile 30NXM] [--zoom-km 3]

--tessera draws the appendix figure of the TESSERA comparison instead (fig:rq4-tessera-maps):
the zoom sites of <out>/sites.json, not selected again, one row each, with the AEF and the
TESSERA map of the 2019-2021 and the 2023-2025 window side by side and the Kalischek map,
the same overlays, and each map's threshold contour at its own training threshold on the
map grid (t_star_on_map_grid of the job manifest; 0.65 for Kalischek). TESSERA nodata is
grey like AEF nodata. Writes paper_srs/figures/rq4_tessera_maps.pdf, a png preview and
<out>/tessera_sites.json (per site and map: the share of the window with a value and the
share of valid pixels at or above the threshold); it leaves sites.json and rq2_maps.pdf
alone.

    uv run python scripts/e7_map_figure.py --tessera

--panel LABEL=MAPS_ROOT (repeatable) draws the same kind of figure for any products, e.g.
AEF, TESSERA and OlmoEarth: MAPS_ROOT holds the product's window_2019-2021/ and
window_2023-2025/ map jobs (prob_<tile>.tif and manifest.json, as c2_maps.py writes
them); --windows train,forward picks the windows (columns window by window, products in
--panel order, then Kalischek). Writes --fig (default paper_srs/figures/product_maps.pdf),
<out>/product_maps.png and <out>/product_sites.json (per site and map key
<label slug>_<window>: share with a value and share at or above the threshold). --tessera
is --panel AEF=<maps> --panel TESSERA=<tessera-maps> with the old file names and an
embedding check.

    uv run python scripts/e7_map_figure.py --panel AEF=data/maps_G \\
        --panel TESSERA=data/maps_tessera_G --panel OlmoEarth=data/maps_olmo_G

--maps (default data/maps) is the root of the main figure's own map jobs and of the AEF
panel of --tessera; --e4 (default data/results/E4_kalischek/e4_result.json) gives the
main figure's Kalischek operating points.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from rasterio.features import rasterize
from rasterio.transform import from_bounds as transform_from_bounds

if TYPE_CHECKING:
    from collections.abc import Callable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import t1_kalischek_tiles as t1  # noqa: E402
import x2_transfer as xt  # noqa: E402

MAPS = cc.MAPS_ROOT
MAPS_TRAIN = MAPS / "window_2019-2021"  # main() points both at --maps
MAPS_FWD = MAPS / "window_2023-2025"
WINDOW_DIRS = {"train": "window_2019-2021", "forward": "window_2023-2025"}
WINDOW_TITLES = {"train": "2019\u20132021", "forward": "2023\u20132025"}
KALISCHEK_T = 0.65  # the published threshold, drawn on the uint8 grid as 65
PRODUCTS_FIG = REPO / "paper_srs/figures/product_maps.pdf"
GFC = Path(cc.GFC_PATH) if cc.GFC_PATH else REPO / "data/auxiliary/JRC_GFC2020_V4_N10_W10.tif"
OUT = cc.RESULTS_ROOT / "E7_maps"
FIG = REPO / "paper_srs/figures/rq2_maps.pdf"
TESSERA_MAPS = REPO / "data/maps_tessera"
TESSERA_FIG = REPO / "paper_srs/figures/rq4_tessera_maps.pdf"
NODATA = 255
NODATA_COLOR = "#d9d9d9"
FOREST_COLOR = "#00e5ff"
THR_COLOR = "#ff2020"
MAP_KEYS = ("ours_train", "ours_forward", "kalischek")
CLASS_STYLE = {  # Ghana other-land-use classes: marker, colour
    "Oil Palm": ("o", "#ff7f00"),
    "Rubber": ("s", "#e7298a"),
    "Galamsey": ("^", "#000000"),
    "Open/Degraded Forest": ("D", "#a6cee3"),
}
CLASS_DISPLAY = {  # legend names (the keys above are the dataset's CLASS values)
    "Oil Palm": "Oil palm",
    "Rubber": "Rubber",
    "Galamsey": "Mining (galamsey)",
    "Open/Degraded Forest": "Open or degraded forest",
}
SITE_DISPLAY = {"galamsey": "mining"}  # figure labels of the zoom sites (sites.json keeps the key)
# type and marker sizes of the map panels (pt); --fig-size-cm sets the larger LANDSCAPE values
FS = {"title": 7, "label": 7, "scale": 5.5, "ms": 2.2, "legend": 5.5, "cbar": 6.5, "cbar_tick": 6}
LANDSCAPE = {"title": 8, "label": 8, "scale": 8, "ms": 2.8, "legend": 8, "cbar": 8, "cbar_tick": 8}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_window(
    path: Path,
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    nodata=NODATA,
    resampling=Resampling.nearest,
):
    """Read `bounds` (lon/lat) of a raster onto `shape` pixels; returns float array with NaN at nodata."""
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        arr = src.read(
            1,
            window=win,
            out_shape=shape,
            resampling=resampling,
            boundless=True,
            fill_value=nodata if nodata is not None else 0,
        )
        nd = src.nodata if src.nodata is not None else nodata
    out = arr.astype(np.float32)
    if nd is not None:
        out[arr == nd] = np.nan
    return out


def tile_bounds(tile: str) -> tuple[float, float, float, float]:
    with rasterio.open(MAPS_TRAIN / f"prob_{tile}.tif") as src:
        b = src.bounds
    return (b.left, b.bottom, b.right, b.top)


def densest_window(
    x: np.ndarray, y: np.ndarray, bounds, size_deg: float, weight: np.ndarray | None = None
):
    """Centre (lon, lat) of the size_deg x size_deg window with the most points, on a grid of size_deg / 5 steps."""
    step = size_deg / 5
    nx = int((bounds[2] - bounds[0]) / step) + 1
    ny = int((bounds[3] - bounds[1]) / step) + 1
    h, xe, ye = np.histogram2d(
        x,
        y,
        bins=[nx, ny],
        range=[[bounds[0], bounds[0] + nx * step], [bounds[1], bounds[1] + ny * step]],
        weights=weight,
    )
    k = 5
    s = np.lib.stride_tricks.sliding_window_view(h, (k, k)).sum(axis=(2, 3))
    i, j = np.unravel_index(int(np.argmax(s)), s.shape)
    return (xe[i] + k * step / 2, ye[j] + k * step / 2, float(s[i, j]))


def forest_edge_window(polys: gpd.GeoDataFrame, bounds, size_deg: float):
    """Window with many COLD-CI cocoa polygons on a forest edge (GFC forest fraction 0.25-0.75)."""
    step = size_deg / 5
    nx = int((bounds[2] - bounds[0]) / step) + 1
    ny = int((bounds[3] - bounds[1]) / step) + 1
    grid_bounds = (bounds[0], bounds[1], bounds[0] + nx * step, bounds[1] + ny * step)
    forest = read_window(
        GFC, grid_bounds, (ny * 4, nx * 4), nodata=None, resampling=Resampling.nearest
    )
    forest = (forest == cc.GFC_FOREST_CLASS).astype(np.float32)
    ff = forest.reshape(ny, 4, nx, 4).mean(axis=(1, 3)).T  # (nx, ny), row-0 = top -> flip below
    ff = ff[:, ::-1]  # histogram2d y ascends; raster rows descend
    c = polys.geometry.centroid
    h, xe, ye = np.histogram2d(
        c.x.to_numpy(),
        c.y.to_numpy(),
        bins=[nx, ny],
        range=[[grid_bounds[0], grid_bounds[2]], [grid_bounds[1], grid_bounds[3]]],
    )
    k = 5
    hs = np.lib.stride_tricks.sliding_window_view(h, (k, k)).sum(axis=(2, 3))
    fs = np.lib.stride_tricks.sliding_window_view(ff, (k, k)).mean(axis=(2, 3))
    score = hs * fs * (1 - fs)
    score[(fs < 0.25) | (fs > 0.75)] = 0
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return (xe[i] + k * step / 2, ye[j] + k * step / 2, float(hs[i, j]), float(fs[i, j]))


def basemap_image(bounds: tuple, url: str, cache: Path, zoom: int) -> tuple[np.ndarray, tuple]:
    """Web-Mercator XYZ tiles covering bounds (lon/lat), stitched; returns the RGB mosaic and its
    lon/lat extent (left, right, bottom, top). Tiles are cached under cache/."""
    import io
    import math
    import urllib.request

    from PIL import Image

    n = 2**zoom

    def tx(lon: float) -> int:
        return int((lon + 180) / 360 * n)

    def ty(lat: float) -> int:
        return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)

    def lat_of(y: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))

    x0, x1 = tx(bounds[0]), tx(bounds[2])
    y0, y1 = ty(bounds[3]), ty(bounds[1])
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for y in range(y0, y1 + 1):
        row = []
        for x in range(x0, x1 + 1):
            f = cache / f"{zoom}_{x}_{y}.jpg"
            if not f.exists():
                with urllib.request.urlopen(url.format(z=zoom, x=x, y=y), timeout=60) as r:
                    f.write_bytes(r.read())
            row.append(np.asarray(Image.open(io.BytesIO(f.read_bytes())).convert("RGB")))
        rows.append(np.concatenate(row, axis=1))
    img = np.concatenate(rows, axis=0)
    ext = (x0 / n * 360 - 180, (x1 + 1) / n * 360 - 180, lat_of(y1 + 1), lat_of(y0))
    return img, ext


def draw_map(ax, arr, bounds, thr: int | None, title: str, cmap):
    im = ax.imshow(
        arr,
        extent=[bounds[0], bounds[2], bounds[1], bounds[3]],
        cmap=cmap,
        vmin=0,
        vmax=100,
        interpolation="nearest",
    )
    if thr is not None and np.isfinite(arr).any():
        ax.contour(
            np.ma.masked_invalid(arr),  # masked, so no contour traces the nodata edges
            levels=[thr - 0.5],
            colors=THR_COLOR,
            linewidths=0.35,
            extent=[bounds[0], bounds[2], bounds[1], bounds[3]],
            origin="upper",
        )
    ax.set_title(title, fontsize=FS["title"], loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def draw_overlays(ax, b, forest, sub_farms, sub_cold, sub_pts, size_deg, scale_bar: bool):
    """The reference units of a zoom window on top of a map panel: GFC2020 forest outline,
    Ghana farms and COLD-CI polygons as outlines, the Ghana other-land-use points by class;
    then the window's extent and, on the first panel of a row, a 1 km scale bar."""
    if forest.any():
        ax.contour(
            forest,
            levels=[0.5],
            colors=FOREST_COLOR,
            linewidths=0.7,
            linestyles="--",
            extent=[b[0], b[2], b[1], b[3]],
            origin="upper",
        )
    if len(sub_farms):
        sub_farms.boundary.plot(ax=ax, color="white", linewidth=0.6, aspect=None)
    if len(sub_cold):
        is_cocoa = sub_cold["class"].astype(str).str.lower().str.contains("cocoa")
        if is_cocoa.any():
            sub_cold[is_cocoa].boundary.plot(ax=ax, color="white", linewidth=0.6, aspect=None)
        if (~is_cocoa).any():
            sub_cold[~is_cocoa].boundary.plot(ax=ax, color="black", linewidth=0.6, aspect=None)
    for cls, (m, c) in CLASS_STYLE.items():
        q = sub_pts[sub_pts["CLASS"] == cls]
        if len(q):
            ax.plot(
                q.geometry.x,
                q.geometry.y,
                marker=m,
                color=c,
                lw=0,
                ms=FS["ms"],
                mfc="none",
                mew=0.5,
            )
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    if scale_bar:
        ax.plot(
            [b[0] + 0.1 * size_deg, b[0] + 0.1 * size_deg + 1 / 111.0],
            [b[1] + 0.06 * size_deg] * 2,
            color="white",
            lw=1.5,
            path_effects=[pe.Stroke(linewidth=2.5, foreground="black"), pe.Normal()],
        )
        ax.text(
            b[0] + 0.1 * size_deg,
            b[1] + 0.09 * size_deg,
            "1 km",
            color="white",
            fontsize=FS["scale"],
            path_effects=[pe.Stroke(linewidth=1.5, foreground="black"), pe.Normal()],
        )


def legend_handles() -> list:
    handles = [
        plt.Line2D(
            [],
            [],
            marker=m,
            color=c,
            lw=0,
            ms=4,
            mfc="none",
            mew=0.8,
            label=CLASS_DISPLAY.get(k, k),
        )
        for k, (m, c) in CLASS_STYLE.items()
    ]
    return handles + [
        plt.Line2D([], [], color="white", lw=0.8, label="COLD-CI cocoa, Ghana farm"),
        plt.Line2D([], [], color="black", lw=0.8, label="COLD-CI non-cocoa"),
        plt.Line2D([], [], color=FOREST_COLOR, lw=0.8, ls="--", label="GFC2020 forest"),
        plt.Line2D([], [], color=THR_COLOR, lw=0.5, label="threshold contour"),
    ]


def panel_key(label: str, window: str) -> str:
    """'TESSERA', 'train' -> 'tessera_train' (the map keys of the per-site shares)."""
    slug = re.sub(r"[^0-9a-z]+", "_", label.lower()).strip("_")
    if not slug:
        raise SystemExit(f"--panel label {label!r} has no letters or digits")
    return f"{slug}_{window}"


def parse_panel(text: str) -> tuple[str, Path]:
    """'OlmoEarth=data/maps_olmo' -> ('OlmoEarth', Path('data/maps_olmo')): a product label
    and the root holding its window_2019-2021/ and window_2023-2025/ map jobs."""
    label, sep, root = text.partition("=")
    if not sep or not label.strip() or not root.strip():
        raise SystemExit(f"--panel {text!r}: want LABEL=MAPS_ROOT")
    return label.strip(), Path(root.strip())


def _box_layout(
    size_cm: tuple[float, float], nrow: int, ncol: int
) -> tuple[plt.Figure, Callable[[int, int], plt.Axes], plt.Axes, str]:
    """Square map panels as large as fit a box of size_cm (width, height, cm; e.g. 19.3 x 9 for
    a landscape page of main.tex), with room for the row labels, the column titles and the
    legend, which goes below the panels (a strip) or right of them (a column), whichever
    leaves the larger panels. Returns the figure (cut to the panels, so it can be narrower or
    lower than the box), a function (row, col) -> panel axes, the legend axes and the legend
    side ("bottom", "bottom3" for three legend rows, or "right")."""
    w_in, h_in = (x / 2.54 for x in size_cm)
    # inches; right: the two-line Kalischek title runs past its panel
    left, right, top, gap = 0.36, 0.16, 0.40, 0.05
    # legend strip below in two or three rows (strip height, and the width its colour bar and
    # legend rows need at 8 pt), or a legend column right of the panels (its width)
    strips = {"bottom": (0.62, 7.4), "bottom3": (0.8, 5.9)}
    leg_w = 1.95
    fits = {
        k: min(
            (w_in - left - right - gap * (ncol - 1)) / ncol,
            (h_in - top - h - gap * (nrow - 1)) / nrow,
        )
        for k, (h, _) in strips.items()
    }
    fits = {  # the panels must be at least as wide as the strip
        k: v for k, v in fits.items() if ncol * v + gap * (ncol - 1) + right >= strips[k][1]
    }
    fits["right"] = min(
        (w_in - left - right - leg_w - gap * (ncol - 1)) / ncol,
        (h_in - top - 0.05 - gap * (nrow - 1)) / nrow,
    )
    side = max(fits, key=fits.__getitem__)
    panel = fits[side]
    leg_h = strips[side][0] if side in strips else 0.05
    grid_w, grid_h = ncol * panel + gap * (ncol - 1), nrow * panel + gap * (nrow - 1)
    fw = left + grid_w + right + (leg_w if side == "right" else 0)
    fh = top + grid_h + leg_h
    fig = plt.figure(figsize=(fw, fh))

    def panel_ax(row: int, col: int) -> plt.Axes:
        x = left + col * (panel + gap)
        y = fh - top - (row + 1) * panel - row * gap
        return fig.add_axes((x / fw, y / fh, panel / fw, panel / fh))

    if side != "right":
        lax = fig.add_axes((left / fw, 0.0, grid_w / fw, (leg_h - 0.08) / fh))
    else:
        x0 = left + grid_w + right
        lax = fig.add_axes((x0 / fw, (fh - top - grid_h) / fh, (leg_w - 0.02) / fw, grid_h / fh))
    _log(
        f"box layout {size_cm} cm: legend {side}, panels {2.54 * panel:.2f} cm, "
        f"figure {2.54 * fw:.1f} x {2.54 * fh:.1f} cm"
    )
    return fig, panel_ax, lax, side


def products_figure(
    args,
    panels: list[tuple[str, Path]],
    fig_path: Path,
    png_name: str,
    json_name: str,
    expect_embedding: dict[str, str] | None = None,
) -> None:
    """Maps of several products for the chosen windows, and the Kalischek map, at the E7
    zoom sites of <out>/sites.json (not selected again): one row per site, columns window
    by window with the products in --panel order, then Kalischek; each map's threshold
    contour at its own training threshold on the map grid (t_star_on_map_grid of the job
    manifest; 0.65 for Kalischek)."""
    t0 = time.time()
    sites_doc = json.loads((args.out / "sites.json").read_text())
    sites = [x for x in sites_doc["sites"] if x["name"] not in args.drop_sites]
    if "galamsey" in args.drop_sites:  # mining sites are out of the study: no markers either
        CLASS_STYLE.pop("Galamsey", None)
    zoom_km = float(sites_doc["zoom_km"])
    size_deg = zoom_km / 111.0
    keys = [panel_key(label, w) for w in args.windows for label, _ in panels]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"--panel labels give repeated map keys: {keys}")
    maps: dict[str, Path] = {}
    titles: dict[str, str] = {}
    narrow = (
        len(keys) + 1 + bool(args.basemap) > 5
    )  # more than five columns: no room for "input" in the titles
    for w in args.windows:
        for label, root in panels:
            k = panel_key(label, w)
            maps[k] = root / WINDOW_DIRS[w]
            titles[k] = f"{label}\n{'' if narrow else 'input '}{WINDOW_TITLES[w]}"
    manifests = {k: json.loads((d / "manifest.json").read_text()) for k, d in maps.items()}
    embeddings = {k: m.get("embedding", "aef") for k, m in manifests.items()}
    for (label, _), w in ((p, w) for w in args.windows for p in panels):
        k = panel_key(label, w)
        want = (expect_embedding or {}).get(label)
        if want is not None and embeddings[k] != want:
            raise SystemExit(f"{maps[k]}: manifest holds {embeddings[k]} maps, not {want}")
    _log(f"map embeddings: {embeddings}")
    tkey = "t_matched" if args.contour == "matched" else "t_star_on_map_grid"
    thr = {k: round(m[tkey] * 100) for k, m in manifests.items()}
    thr["kalischek"] = round(KALISCHEK_T * 100)
    titles["kalischek"] = "Kalischek map\n(2018\u20132021 imagery)"  # not a 2023 map
    cols = [*keys, "kalischek"]
    if args.basemap:
        cols = ["basemap", *cols]
        titles["basemap"] = args.basemap_title.replace("\\n", "\n")
    _log(f"thresholds on the map grid: {thr}")

    pts = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="other_land_uses").to_crs(4326)
    farms = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="cocoa_farms").to_crs(4326)
    coldci = cc.load_coldci().to_crs(4326)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(NODATA_COLOR)
    ncol = len(cols)
    if args.fig_size_cm:
        FS.update(LANDSCAPE)
        fig, panel_ax, lax, side = _box_layout(args.fig_size_cm, len(sites), ncol)
    else:
        side = "portrait"
        row_h = 1.5 * 5 / max(ncol, 5)  # the five-column figure had 1.5 in rows at 7.2 in
        fig = plt.figure(figsize=(7.2, 0.9 + row_h * len(sites)))
        gs = fig.add_gridspec(
            len(sites) + 1,
            ncol,
            height_ratios=[1] * len(sites) + [0.675 / row_h],  # legend row 0.675 in high
            hspace=0.12,
            wspace=0.05,
        )

        def panel_ax(row: int, col: int) -> plt.Axes:
            return fig.add_subplot(gs[row, col])

        lax = fig.add_subplot(gs[len(sites), :])
    px = round(zoom_km * 1000 / 10)
    out_sites = []
    for row, s in enumerate(sites):
        b = tuple(s["bounds"])
        tile = s["tile"]
        forest = read_window(GFC, b, (px, px), nodata=None)
        forest = (forest == cc.GFC_FOREST_CLASS).astype(float)
        sub_pts = pts.cx[b[0] : b[2], b[1] : b[3]]
        sub_farms = farms.cx[b[0] : b[2], b[1] : b[3]]
        sub_cold = coldci.cx[b[0] : b[2], b[1] : b[3]]
        rec = {"name": s["name"], "tile": tile, "bounds": s["bounds"]}
        rec["window_valid"], rec["window_called"] = {}, {}
        for col, key in enumerate(cols):
            if key == "basemap":
                ax = panel_ax(row, col)
                img, ext = basemap_image(
                    b, args.basemap, args.out / "basemap_tiles", args.basemap_zoom
                )
                ax.imshow(img, extent=ext, interpolation="bilinear")
                ax.set_title(titles[key] if row == 0 else "", fontsize=FS["title"], loc="left")
                ax.set_xticks([])
                ax.set_yticks([])
                name = SITE_DISPLAY.get(s["name"], s["name"]).replace("_", " ")
                ax.set_ylabel(f"{name}\n{tile}", fontsize=FS["label"])
                draw_overlays(ax, b, forest, sub_farms, sub_cold, sub_pts, size_deg, True)
                continue
            path = (
                t1.KDIR / f"kalischek_prob_{tile}_uint8.tif"
                if key == "kalischek"
                else maps[key] / f"prob_{tile}.tif"
            )
            ax = panel_ax(row, col)
            arr = read_window(path, b, (px, px))
            valid = np.isfinite(arr)
            rec["window_valid"][key] = float(valid.mean())
            rec["window_called"][key] = (
                float((arr[valid] >= thr[key]).mean()) if valid.any() else None
            )
            draw_map(ax, arr, b, thr[key], titles[key] if row == 0 else "", cmap)
            if col == 0:
                name = SITE_DISPLAY.get(s["name"], s["name"]).replace("_", " ")
                ax.set_ylabel(f"{name}\n{tile}", fontsize=FS["label"])
            draw_overlays(ax, b, forest, sub_farms, sub_cold, sub_pts, size_deg, col == 0)
        out_sites.append(rec)
        _log(
            f"site {s['name']} ({tile}): valid {rec['window_valid']}, called {rec['window_called']}"
        )

    lax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 100))
    # --fig-size-cm: a strip below the panels (colour bar left, the legend in two rows beside
    # it) or a column right of them (colour bar on top, the legend in one column below)
    cbar_box = {
        "portrait": (0.0, 0.55, 0.22, 0.14),
        "bottom": (0.0, 0.62, 0.15, 0.2),
        "bottom3": (0.0, 0.62, 0.19, 0.16),
        "right": (0.04, 0.9, 0.85, 0.04),
    }[side]
    cbar_ax = lax.inset_axes(cbar_box)
    cb_ = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cb_.set_label("cocoa probability (%)", fontsize=FS["cbar"], labelpad=1)
    cb_.ax.tick_params(labelsize=FS["cbar_tick"], pad=1)
    handles = legend_handles() + [Patch(facecolor=NODATA_COLOR, edgecolor="none", label="no data")]
    lax.legend(
        handles=handles,
        loc="upper left" if side == "right" else "center left",
        bbox_to_anchor={
            "portrait": (0.27, 0.5),
            "bottom": (0.18, 0.5),
            "bottom3": (0.23, 0.5),
            "right": (0.0, 0.74),
        }[side],
        ncol={
            "portrait": 3,
            "bottom": -(-len(handles) // 2),
            "bottom3": -(-len(handles) // 3),
            "right": 1,
        }[side],
        fontsize=FS["legend"],
        frameon=True,
        facecolor=NODATA_COLOR,
        edgecolor="none",
        **({} if side == "portrait" else {"columnspacing": 0.9, "handlelength": 1.6}),
    )
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(args.out / png_name, bbox_inches="tight", dpi=150)
    plt.close(fig)
    (args.out / json_name).write_text(
        json.dumps(
            {
                "git_hash": xt._git_hash(),
                "sites_from": str(args.out / "sites.json"),
                "panels": [{"label": label, "maps_root": str(root)} for label, root in panels],
                "windows": list(args.windows),
                "map_keys": cols,
                "maps": {k: str(v) for k, v in maps.items()},
                "map_embedding": embeddings,
                "map_git_hash": {k: m.get("git_hash") for k, m in manifests.items()},
                "thresholds_on_grid": thr,
                "zoom_km": zoom_km,
                "sites": out_sites,
                "elapsed_s": time.time() - t0,
            },
            indent=1,
        )
    )
    _log(f"wrote {fig_path} and {args.out / json_name} ({time.time() - t0:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--civ-tile", default="29NRG")
    ap.add_argument("--ghana-tile", default="30NXM")
    ap.add_argument("--zoom-km", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fig", type=Path, default=None, help=f"default {FIG} ({TESSERA_FIG})")
    ap.add_argument(
        "--tessera",
        action="store_true",
        help="the AEF vs TESSERA appendix figure at the sites of <out>/sites.json",
    )
    ap.add_argument("--tessera-maps", type=Path, default=TESSERA_MAPS)
    ap.add_argument(
        "--panel",
        action="append",
        default=[],
        metavar="LABEL=MAPS_ROOT",
        help="one product per use (e.g. OlmoEarth=data/maps_olmo): the multi-product figure "
        "at the sites of <out>/sites.json",
    )
    ap.add_argument(
        "--windows",
        default="train,forward",
        help="windows of the --panel / --tessera figure: train (2019-2021), forward (2023-2025)",
    )
    ap.add_argument(
        "--maps", type=Path, default=MAPS, help="root of the main figure's and AEF's map jobs"
    )
    ap.add_argument("--e4", type=Path, default=t1.E4, help="e4_result.json (main figure)")
    ap.add_argument(
        "--drop-sites",
        default="",
        help="comma list of zoom sites of sites.json to leave out of the --panel figure "
        "(e.g. galamsey; dropping it also drops the mining markers)",
    )
    ap.add_argument(
        "--basemap",
        default=None,
        metavar="XYZ_URL",
        help="--panel figure: a first column with an XYZ image basemap, e.g. EOxCloudless "
        "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg",
    )
    ap.add_argument("--basemap-title", default="EOxCloudless\\n2021")
    ap.add_argument(
        "--fig-size-cm",
        default=None,
        metavar="W,H",
        help="--panel figure: square panels as large as fit W x H cm (e.g. 19.3,9 for a "
        "landscape page of main.tex), 8 pt type; default the 7.2 in wide portrait layout",
    )
    ap.add_argument("--basemap-zoom", type=int, default=15)
    ap.add_argument(
        "--contour",
        choices=("tstar", "matched"),
        default="tstar",
        help="--panel threshold contour: training threshold on the map grid (tstar) or the "
        "published area-matched threshold of the map job (matched, manifest t_matched)",
    )
    args = ap.parse_args()
    global MAPS_TRAIN, MAPS_FWD
    MAPS_TRAIN, MAPS_FWD = args.maps / WINDOW_DIRS["train"], args.maps / WINDOW_DIRS["forward"]
    args.windows = [w.strip() for w in args.windows.split(",") if w.strip()]
    args.drop_sites = {w.strip() for w in args.drop_sites.split(",") if w.strip()}
    if args.fig_size_cm:
        args.fig_size_cm = tuple(float(x) for x in args.fig_size_cm.split(","))
        if len(args.fig_size_cm) != 2:
            raise SystemExit("--fig-size-cm: W,H in cm")
    if (
        not args.windows
        or not set(args.windows) <= set(WINDOW_DIRS)
        or len(set(args.windows)) != len(args.windows)
    ):
        raise SystemExit(f"--windows: a comma subset of {list(WINDOW_DIRS)}")
    if args.tessera and args.panel:
        raise SystemExit("--tessera is a fixed pair of panels; give --panel or --tessera")
    if args.tessera:
        products_figure(
            args,
            [("AEF", args.maps), ("TESSERA", args.tessera_maps)],
            args.fig or TESSERA_FIG,
            "rq4_tessera_maps.png",
            "tessera_sites.json",
            expect_embedding={"AEF": "aef", "TESSERA": "tessera"},
        )
        return
    if args.panel:
        products_figure(
            args,
            [parse_panel(t) for t in args.panel],
            args.fig or PRODUCTS_FIG,
            "product_maps.png",
            "product_sites.json",
        )
        return
    if args.fig is None:
        args.fig = FIG
    t0 = time.time()
    size_deg = args.zoom_km / 111.0
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((MAPS_TRAIN / "manifest.json").read_text())
    manifest_fwd = json.loads((MAPS_FWD / "manifest.json").read_text())
    e4 = json.loads(args.e4.read_text())
    thr = t1.thresholds_on_grid(manifest, e4)
    thr_fwd = round(manifest_fwd["t_star_on_map_grid"] * 100)
    _log(f"thresholds on the map grid: {thr}, forward t* {thr_fwd}")

    pts = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="other_land_uses").to_crs(4326)
    farms = gpd.read_file(cc.GHANA_COCOA_GPKG, layer="cocoa_farms").to_crs(4326)
    coldci = cc.load_coldci().to_crs(4326)
    cocoa_polys = coldci[coldci["class"].astype(str).str.lower().str.contains("cocoa")]
    _log(
        f"{len(pts):,} Ghana points, {len(farms):,} farms, {len(coldci):,} COLD-CI polygons ({len(cocoa_polys):,} cocoa)"
    )

    sites = []

    def inset(b: tuple, d: float) -> tuple:  # windows must lie inside the tile
        return (b[0] + d, b[1] + d, b[2] - d, b[3] - d)

    gb = inset(tile_bounds(args.ghana_tile), size_deg / 2)
    inb = pts.cx[gb[0] : gb[2], gb[1] : gb[3]]
    for cls in ("Oil Palm", "Rubber", "Galamsey"):
        sel = inb[inb["CLASS"] == cls]
        cx, cy, n = densest_window(
            sel.geometry.x.to_numpy(), sel.geometry.y.to_numpy(), gb, size_deg
        )
        sites.append(
            {
                "name": cls.lower().replace(" ", "_"),
                "tile": args.ghana_tile,
                "centre": [cx, cy],
                "n_class_points": int(n),
                "class": cls,
            }
        )
    cb = inset(tile_bounds(args.civ_tile), size_deg / 2)
    cp = cocoa_polys.cx[cb[0] : cb[2], cb[1] : cb[3]]
    cx, cy, n, ff = forest_edge_window(cp, cb, size_deg)
    sites.append(
        {
            "name": "forest_edge",
            "tile": args.civ_tile,
            "centre": [cx, cy],
            "n_cocoa_polygons": int(n),
            "forest_fraction": ff,
        }
    )
    for s in sites:
        cx, cy = s["centre"]
        s["bounds"] = [cx - size_deg / 2, cy - size_deg / 2, cx + size_deg / 2, cy + size_deg / 2]
        b = s["bounds"]
        s["n_points_by_class"] = pts.cx[b[0] : b[2], b[1] : b[3]]["CLASS"].value_counts().to_dict()
        s["n_farms"] = len(farms.cx[b[0] : b[2], b[1] : b[3]])
        s["n_coldci"] = len(coldci.cx[b[0] : b[2], b[1] : b[3]])
        _log(
            f"site {s['name']} ({s['tile']}): centre {cx:.4f}, {cy:.4f}; {s['n_points_by_class']}, farms {s['n_farms']}, COLD-CI {s['n_coldci']}"
        )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(NODATA_COLOR)
    nrow = 1 + len(sites)
    fig = plt.figure(figsize=(7.2, 1.0 + 2.25 * nrow))
    gs = fig.add_gridspec(
        nrow, 3, height_ratios=[1.35] + [1] * len(sites), hspace=0.25, wspace=0.08
    )

    # overview row: the two tiles (coarse read) with the country border and the zoom boxes
    civ_geom = cc.load_country_geom("civ")
    gha_geom = cc.load_country_geom("gha")
    for col, (tile, label) in enumerate(
        ((args.civ_tile, "Côte d'Ivoire"), (args.ghana_tile, "Ghana"))
    ):
        ax = fig.add_subplot(gs[0, col])
        b = tile_bounds(tile)
        arr = read_window(
            MAPS_TRAIN / f"prob_{tile}.tif", b, (900, 900), resampling=Resampling.average
        )
        draw_map(ax, arr, b, None, f"{tile}, {label}", cmap)
        for geom, lc in ((civ_geom, "white"), (gha_geom, "white")):
            border = gpd.GeoSeries([geom.boundary], crs=4326).clip(box(*b))
            if len(border) and not border.is_empty.all():
                border.plot(ax=ax, color=lc, linewidth=0.5, aspect=None)
        for s in sites:
            if s["tile"] == tile:
                sb = s["bounds"]
                ax.add_patch(
                    Rectangle(
                        (sb[0], sb[1]),
                        sb[2] - sb[0],
                        sb[3] - sb[1],
                        fill=False,
                        edgecolor="red",
                        linewidth=0.8,
                    )
                )
                near_right = sb[2] > b[2] - 0.2 * (b[2] - b[0])
                ax.annotate(
                    SITE_DISPLAY.get(s["name"], s["name"]).replace("_", " "),
                    (sb[0], sb[3]) if near_right else (sb[2], sb[3]),
                    fontsize=6,
                    color="red",
                    xytext=(-2 if near_right else 2, 2),
                    textcoords="offset points",
                    ha="right" if near_right else "left",
                )
        ax.set_xlim(b[0], b[2])
        ax.set_ylim(b[1], b[3])
    cax = fig.add_subplot(gs[0, 2])
    cax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 100))
    cbar_ax = cax.inset_axes((0.78, 0.1, 0.07, 0.8))
    cb_ = fig.colorbar(sm, cax=cbar_ax)
    cb_.set_label("cocoa probability (%)", fontsize=7)
    cb_.ax.tick_params(labelsize=6)
    handles = legend_handles() + [
        plt.Line2D([], [], color="red", lw=0.8, label="zoom window"),
        Patch(facecolor=NODATA_COLOR, edgecolor="none", label="no data"),
    ]
    cax.legend(
        handles=handles,
        loc="center left",
        fontsize=5.5,
        frameon=True,
        facecolor="#d9d9d9",
        edgecolor="none",
        bbox_to_anchor=(0.0, 0.5),
    )

    # zoom rows
    px = round(args.zoom_km * 1000 / 10)
    for row, s in enumerate(sites, start=1):
        b = tuple(s["bounds"])
        tile = s["tile"]
        panels = (
            (MAPS_TRAIN / f"prob_{tile}.tif", thr["ours_t_star"], "ours, input 2019\u20132021"),
            (MAPS_FWD / f"prob_{tile}.tif", thr_fwd, "ours, input 2023\u20132025"),
            (
                t1.KDIR / f"kalischek_prob_{tile}_uint8.tif",
                thr["kalischek_065"],
                "Kalischek map (2018\u20132021 imagery)",
            ),
        )
        forest = read_window(GFC, b, (px, px), nodata=None)
        forest = (forest == cc.GFC_FOREST_CLASS).astype(float)
        sub_pts = pts.cx[b[0] : b[2], b[1] : b[3]]
        sub_farms = farms.cx[b[0] : b[2], b[1] : b[3]]
        sub_cold = coldci.cx[b[0] : b[2], b[1] : b[3]]
        cocoa_mask = None
        if len(sub_cold):
            cocoa_geoms = sub_cold[
                sub_cold["class"].astype(str).str.lower().str.contains("cocoa")
            ].geometry
            if len(cocoa_geoms):
                cocoa_mask = rasterize(
                    [(g, 1) for g in cocoa_geoms],
                    out_shape=(px, px),
                    transform=transform_from_bounds(*b, px, px),
                    fill=0,
                    dtype="uint8",
                ).astype(bool)
        class_pts = sub_pts[sub_pts["CLASS"] == s["class"]] if "class" in s else None
        s["window_called"] = {}
        s["forest_px_called"] = {}
        for col, (path, t, title) in enumerate(panels):
            ax = fig.add_subplot(gs[row, col])
            arr = read_window(path, b, (px, px))
            key = MAP_KEYS[col]
            called = arr >= t  # NaN compares False
            valid = np.isfinite(arr)
            s["window_called"][key] = float(called[valid].mean()) if valid.any() else None
            fm = (forest > 0.5) & valid
            s["forest_px_called"][key] = float(called[fm].mean()) if fm.any() else None
            if cocoa_mask is not None:
                cm = cocoa_mask & valid
                s.setdefault("cocoa_polygon_px_called", {})[key] = (
                    float(called[cm].mean()) if cm.any() else None
                )
            if class_pts is not None and len(class_pts):
                with rasterio.open(path) as src:  # exact native-grid values at the points
                    v = np.array(
                        [
                            float(val[0])
                            for val in src.sample(
                                zip(class_pts.geometry.x, class_pts.geometry.y, strict=True)
                            )
                        ]
                    )
                    nd = src.nodata if src.nodata is not None else NODATA
                v[v == nd] = np.nan
                ok = np.isfinite(v)
                s.setdefault("points_called", {})[key] = (
                    float((v[ok] >= t).mean()) if ok.any() else None
                )
                s["n_points_sampled"] = int(ok.sum())
            name = SITE_DISPLAY.get(s["name"], s["name"]).replace("_", " ")
            draw_map(ax, arr, b, t, title if row == 1 else "", cmap)
            if col == 0:
                ax.set_ylabel(f"{name}\n{tile}", fontsize=7)
            draw_overlays(ax, b, forest, sub_farms, sub_cold, sub_pts, size_deg, col == 0)

    args.fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, bbox_inches="tight", dpi=300)
    fig.savefig(args.out / "rq2_maps.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    (args.out / "sites.json").write_text(
        json.dumps(
            {
                "git_hash": xt._git_hash(),
                "map_keys": list(MAP_KEYS),
                "tiles": {"civ": args.civ_tile, "ghana": args.ghana_tile},
                "zoom_km": args.zoom_km,
                "thresholds_on_grid": {**thr, "ours_t_star_forward": thr_fwd},
                "gfc": str(GFC),
                "sites": sites,
                "elapsed_s": time.time() - t0,
            },
            indent=1,
        )
    )
    _log(f"wrote {args.fig} and {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
