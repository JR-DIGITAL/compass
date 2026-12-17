"""Overview figures of the SRS paper (v2): the study area and the full-area cocoa maps.

study-area  paper_srs/figures_v2/study_area.pdf: Côte d'Ivoire and Ghana with their first-level
            regions (geoBoundaries ADM1), the 44 MGRS tiles of the AEF manifest, the held-out
            blocks (H3 cells of holdout_cells.json, hash-checked against the runs) and the labelled
            sites by source (COLD-CI polygons, Ghana farms, surveyed non-cocoa sites of Ghana,
            CSSVD plots) as small dots; mining sites are left out like in the paper. An inset
            locates the study area in West Africa.
maps        paper_srs/figures_v2/maps_overview.pdf: the TESSERA and OlmoEarth maps (and with --aef
            the AEF maps; then one column per product, one row per window) of 2019--2021
            and 2023--2025 at their area-matched thresholds, as the share of 10 m
            pixels mapped as cocoa per ~500 m cell (average of bin_matched_<tile>.tif, nodata 255
            ignored), with the country borders. Outside the study area (sea, neighbouring
            countries, land without tiles) is white; the colour scale starts at a pale green, so
            0% cocoa inside the study area stays apart from white. --cache <file.npz> keeps the
            cell shares of a first run for later layout changes (checked against the inputs).

blocks-zoom paper_srs/figures_v2/blocks_zoom.pdf: a zoom on a few H3 blocks in Ghana around one
            held-out block, with the Ghana farms and the surveyed non-cocoa sites (mining left
            out). The window is centred on the held-out block whose six neighbours all carry
            labels (Ghana or COLD-CI) and which, with them, holds the most of both Ghana sources
            (each counted up to 50, so cocoa and non-cocoa both show). No COLD-CI polygon falls
            in the chosen window. An inset locates it.

Inputs come from data_paths.yaml (results_root, maps_root, ghana_cocoa_gpkg, coldci_full,
cssvd_gpkg, holdout_cells, country_boundary_gpkg, boundaries_dir). The CSSVD plots are not
shared: without them the study-area figure is drawn without their dots.

    uv run python scripts/fig_overview_v2.py study-area
    uv run python scripts/fig_overview_v2.py blocks-zoom
    uv run python scripts/fig_overview_v2.py maps --olmo-forward data/maps/olmo_gh_o4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import h3
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import rasterio.warp
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

matplotlib.use("Agg")
import compass_common as cc
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]
FIGS = REPO / "paper_srs" / "figures_v2"
# geoBoundaries ADM1 names without their accents, and official spellings
ADM1_NAMES = {
    "Comoe": "Comoé",
    "Denguele": "Denguélé",
    "Goh-Djiboua": "Gôh-Djiboua",
    "Sassandra-Marahoue": "Sassandra-Marahoué",
    "Valle Du Bandama": "Vallée du Bandama",
}
# label offsets in degrees (dx, dy) where a label would collide with a neighbour's
ADM1_OFFSET = {"Comoé": (-0.25, 0.15)}
MANIFEST = REPO / "data/results/aef_manifest.json"
BORDERS = cc.COUNTRY_BOUNDARY_GPKG
# geoBoundaries gbOpen ADM1 (CIV, GHA) and ADM0 (neighbours, simplified) as GeoJSON
BOUNDARIES = cc.DATA_PATHS.get("boundaries_dir", REPO / "data" / "auxiliary" / "boundaries")
ADM1 = {c: BOUNDARIES / f"{c}_ADM1.geojson" for c in ("CIV", "GHA")}
# neighbouring countries as grey context
NEIGHBOURS = {
    "LBR": "LIBERIA",
    "GIN": "GUINEA",
    "MLI": "MALI",
    "BFA": "BURKINA FASO",
    "TGO": "TOGO",
}
ADM0 = {c: BOUNDARIES / f"{c}_ADM0.geojson" for c in NEIGHBOURS}
NEIGHBOUR_LABEL_AT: dict[str, tuple[float, float]] = {
    "GIN": (-8.55, 8.75)
}  # (lon, lat) where the default is poor
HOLDOUT = cc.HOLDOUT_CELLS_JSON
RUN_CONFIG = (
    cc.RESULTS_ROOT / "h200_gh/runs/tessera/yrwindow_20261101_054822_drop-galamsey/run_config.json"
)
GHANA = cc.GHANA_COCOA_GPKG
CSSVD = None if cc.CSSVD_PATH is None else Path(cc.CSSVD_PATH)  # not shared; may be unset


def coldci_path() -> Path:
    return cc.require_path("coldci_full", "COLD-CI with its cocoa polygons (WRI agreement)")


WINDOWS = ("window_2019-2021", "window_2023-2025")
NODATA = 255
WTITLE = {"window_2019-2021": "2019--2021", "window_2023-2025": "2023--2025"}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
    }
)


def tiles() -> gpd.GeoDataFrame:
    files = json.loads(MANIFEST.read_text())["files"]
    seen: dict[str, Polygon] = {}
    for f in files:
        if f["tile"] in seen:
            continue
        x0, y0 = f["origin"]
        dx, dy = f["pixel_size"]
        seen[f["tile"]] = box(x0, y0 - f["height"] * dy, x0 + f["width"] * dx, y0)
    return gpd.GeoDataFrame({"tile": list(seen)}, geometry=list(seen.values()), crs=4326)


def holdout_blocks() -> gpd.GeoDataFrame:
    want = json.loads(RUN_CONFIG.read_text())["holdout_cells_sha256"]
    got = hashlib.sha256(HOLDOUT.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"{HOLDOUT}: sha256 {got[:12]} is not the runs' {want[:12]}")
    cells = json.loads(HOLDOUT.read_text())["cells"]
    polys = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    return gpd.GeoDataFrame({"cell": cells}, geometry=polys, crs=4326)


def borders() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        [
            *gpd.read_file(BORDERS, layer="civ").geometry,
            *gpd.read_file(BORDERS, layer="gha").geometry,
        ],
        columns=["geometry"],
        crs=4326,
    )


def points(path: Path, layer: str, where: str | None = None) -> np.ndarray:
    df = pyogrio.read_dataframe(path, layer=layer, columns=[], where=where)
    p = df.geometry.representative_point() if df.geom_type.iloc[0] != "Point" else df.geometry
    return np.c_[p.x.to_numpy(), p.y.to_numpy()]


def study_area(args: argparse.Namespace) -> None:
    tl = tiles()
    hb = holdout_blocks()
    bd = borders()
    adm = gpd.GeoDataFrame(pd.concat([gpd.read_file(f) for f in ADM1.values()]), crs=4326)
    # Okabe-Ito colours (colour-blind safe) for the label sources
    src = {
        "COLD-CI polygons": (points(coldci_path(), "COLD-CI"), "#009E73"),
        "Ghana farms": (points(GHANA, "cocoa_farms"), "#E69F00"),
        "Surveyed non-cocoa sites, Ghana": (
            points(GHANA, "other_land_uses", "CLASS <> 'Galamsey'"),
            "#0072B2",
        ),
    }
    if CSSVD is not None and CSSVD.exists():
        src["CSSVD plots"] = (points(CSSVD, "plots"), "#CC79A7")
    else:
        print(f"CSSVD plots not available (data_paths key cssvd_gpkg: {CSSVD}); drawn without them")
    held, tilec, land, sea = "#9b1c31", "#4d4d4d", "#f4f1e8", "#dbe9f4"
    xmin, ymin, xmax, ymax = tl.total_bounds
    pad = 0.15
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.set_facecolor(sea)
    nb_fill, nb_edge = "#e3e3e3", "#9a9a9a"  # neighbouring countries: land, but not ours
    view = box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)
    for iso, f in ADM0.items():
        nb = gpd.read_file(f).to_crs(4326)
        nb.plot(ax=ax, color=nb_fill, lw=0, zorder=0)
        nb.boundary.plot(ax=ax, color=nb_edge, lw=0.6, zorder=0.2)
        vis = nb.geometry.union_all().intersection(view)
        if vis.is_empty or vis.area < 0.15:  # label only countries with room in the frame
            continue
        c = NEIGHBOUR_LABEL_AT.get(iso) or (
            vis.representative_point().x,
            vis.representative_point().y,
        )
        ax.text(
            c[0], c[1], NEIGHBOURS[iso], fontsize=7.5, color="#7a7a7a", ha="center",
            va="center", zorder=6, path_effects=[pe.withStroke(linewidth=1.6, foreground=nb_fill)],
        )  # fmt: skip
    adm.plot(ax=ax, color="#e9e6dc", lw=0, zorder=0)  # neighbouring regions of both countries
    bd.plot(ax=ax, color=land, lw=0, zorder=0.5)
    adm.boundary.plot(ax=ax, color="#b9b3a3", lw=0.35, zorder=1)
    bd.boundary.plot(ax=ax, color="#262626", lw=0.9, zorder=2)
    for xy, c in src.values():
        ax.scatter(xy[:, 0], xy[:, 1], s=0.8, c=c, lw=0, alpha=0.75, zorder=3, rasterized=True)
    tl.boundary.plot(ax=ax, color=tilec, lw=0.45, linestyle="--", zorder=4)
    hb.plot(ax=ax, facecolor=held, edgecolor=held, alpha=0.25, lw=0.3, zorder=5)
    hb.plot(ax=ax, facecolor="none", edgecolor=held, lw=0.5, zorder=5)
    for _, r in adm.iterrows():
        c = r.geometry.representative_point()
        if xmin < c.x < xmax and ymin < c.y < ymax:
            name = (
                r["shapeName"]
                .removesuffix(" Region")
                .replace("District Autonome D'", "")
                .replace("District Autonome De ", "")
            )
            name = ADM1_NAMES.get(name, name)
            dx, dy = ADM1_OFFSET.get(name, (0.0, 0.0))
            ax.text(
                c.x + dx,
                c.y + dy,
                name,
                fontsize=6.5,
                color="#6b6355",
                style="italic",
                ha="center",
                zorder=6,
                path_effects=[pe.withStroke(linewidth=1.6, foreground=land)],
            )
    for cname, x, y in (("CÔTE D'IVOIRE", -6.9, 8.65), ("GHANA", -1.2, 8.75)):
        ax.text(
            x,
            y,
            cname,
            fontsize=10,
            fontweight="bold",
            color="#262626",
            ha="center",
            zorder=6,
            path_effects=[pe.withStroke(linewidth=2, foreground=land)],
        )
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect(1 / np.cos(np.deg2rad((ymin + ymax) / 2)))
    ax.set_xlabel("Longitude (°)", fontsize=8)
    ax.set_ylabel("Latitude (°)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.text(-2.4, 4.55, "Gulf of Guinea", fontsize=8, style="italic", color="#4a6f8a", ha="center")
    # scale bar, 100 km at the mean latitude
    lat0 = ymin + 0.25
    km = 100 / (111.32 * np.cos(np.deg2rad(lat0)))
    x0 = xmax - km - 0.3
    ax.plot([x0, x0 + km], [lat0, lat0], color="#262626", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + km / 2, lat0 + 0.09, "100 km", ha="center", fontsize=7.5)
    # north arrow above the scale bar (the map is in geographic coordinates: north is up)
    xn = x0 + km / 2
    ax.annotate(
        "", xy=(xn, lat0 + 0.78), xytext=(xn, lat0 + 0.36),
        arrowprops={"arrowstyle": "-|>,head_width=0.25,head_length=0.5", "color": "#262626",
                    "lw": 1.2},
        zorder=7,
    )  # fmt: skip
    ax.text(xn, lat0 + 0.8, "N", ha="center", va="bottom", fontsize=8, fontweight="bold", zorder=7)
    handles = [
        Line2D([], [], marker="o", lw=0, ms=5, color=c, label=n) for n, (_, c) in src.items()
    ] + [
        Patch(facecolor=held, alpha=0.6, edgecolor=held, label=f"Held-out blocks ({len(hb)})"),
        Line2D([], [], color=tilec, lw=0.9, ls="--", label=f"MGRS tiles ({len(tl)})"),
        Line2D([], [], color="#b9b3a3", lw=1, label="Regions"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        fontsize=7.5,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "study_area.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(args.png or out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(
        f"wrote {out}: {len(tl)} tiles, {len(hb)} held-out blocks, "
        + ", ".join(f"{k} {len(v[0]):,}" for k, v in src.items())
    )


def cocoa_share(window_dir: Path, tl: gpd.GeoDataFrame, res_deg: float) -> tuple[np.ndarray, float]:
    """Share of pixels mapped as cocoa per block of k x k map pixels (k = res_deg / pixel size),
    on the common pixel grid of the tiles (all tiles share the mosaic grid), from the
    bin_matched tiles. Counts are summed over overlapping tiles, so each block is the share of
    its valid pixels. Returns the mosaic and the block size in degrees."""
    xmin, ymin, xmax, ymax = tl.total_bounds
    with rasterio.open(window_dir / f"bin_matched_{tl['tile'].iloc[0]}.tif") as r:
        pix = r.res[0]
    k = max(1, round(res_deg / pix))
    res = k * pix
    nx, ny = int(np.ceil((xmax - xmin) / res)) + 1, int(np.ceil((ymax - ymin) / res)) + 1
    hits = np.zeros((ny, nx))
    valid = np.zeros((ny, nx))
    for t in tl["tile"]:
        f = window_dir / f"bin_matched_{t}.tif"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        with rasterio.open(f) as r:
            if abs(r.res[0] - pix) > 1e-9:  # tiles differ at the 1e-11 degree level
                raise SystemExit(f"{f}: pixel size {r.res[0]} differs from {pix}")
            c0 = round((r.bounds.left - xmin) / pix)  # global pixel offsets on the common grid
            r0 = round((ymax - r.bounds.top) / pix)
            full = r.read(1)
        # pad so the tile starts on a block boundary, then reshape into k x k blocks
        pr, pc = r0 % k, c0 % k
        h, w = full.shape
        H, W = -(-(h + pr) // k) * k, -(-(w + pc) // k) * k
        a = np.full((H, W), NODATA, dtype=np.uint8)
        a[pr : pr + h, pc : pc + w] = full
        del full
        a = a.reshape(H // k, k, W // k, k)
        ok = a != NODATA
        hit = (a == 1) & ok
        bh = hit.sum(axis=(1, 3))
        bv = ok.sum(axis=(1, 3))
        del a, ok, hit
        R0, C0 = (r0 - pr) // k, (c0 - pc) // k
        hh, ww = min(bh.shape[0], ny - R0), min(bh.shape[1], nx - C0)
        hits[R0 : R0 + hh, C0 : C0 + ww] += bh[:hh, :ww]
        valid[R0 : R0 + hh, C0 : C0 + ww] += bv[:hh, :ww]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid > 0, hits / valid, np.nan), res


def maps(args: argparse.Namespace) -> None:
    tl = tiles()
    bd = borders()
    roots = {}
    if args.aef is not None:  # AEF maps (2026-12-16): one column per product, one row per window
        roots["AEF"] = {w: args.aef / w for w in WINDOWS}
    roots |= {
        "TESSERA": {w: args.tessera / w for w in WINDOWS},
        "OlmoEarth": {
            WINDOWS[0]: args.olmo / WINDOWS[0],
            WINDOWS[1]: (args.olmo_forward or args.olmo) / WINDOWS[1],
        },
    }
    land = bd.union_all()
    # default: text width (390 pt); --fig-size-cm W,H for a landscape page (sidewaysfigure)
    size = (390 / 72.27, 3.0)
    if args.fig_size_cm:
        w_cm, h_cm = (float(v) for v in args.fig_size_cm.split(","))
        size = (w_cm / 2.54, h_cm / 2.54)
        plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9})
    small = 8 if args.fig_size_cm else 7
    cols = len(roots) == 3  # three products: windows in rows, products in columns
    fig, axes = plt.subplots(2, len(roots) if cols else 2, figsize=size, constrained_layout=True)
    # YlGn from 15% of its range: its own lowest colour (#ffffe5) is too close to the white
    # outside the study area for 0% cocoa to stand apart
    cmap = LinearSegmentedColormap.from_list(
        "YlGn_from15", plt.get_cmap("YlGn")(np.linspace(0.15, 1.0, 256))
    )
    cmap.set_bad("white")  # outside the study area (and cells without a valid pixel)
    xmin, ymin, xmax, ymax = tl.total_bounds
    im = None
    stats = {}
    cache: dict[str, np.ndarray] = {}
    key_of = {
        f"{prod} {w}": str(wins[w].resolve()) for prod, wins in roots.items() for w in WINDOWS
    }
    if args.cache and args.cache.exists():
        z = np.load(args.cache, allow_pickle=False)
        if json.loads(str(z["meta"])) == {"inputs": key_of, "res": args.res}:
            cache = {k: z[k] for k in z.files if k != "meta"}
            print(f"cell shares from {args.cache}")
    for i, (prod, wins) in enumerate(roots.items()):
        for j, w in enumerate(WINDOWS):
            ck = f"{prod} {w}"
            if ck in cache:
                arr, res = cache[ck], float(cache[ck + " res"])
            else:
                arr, res = cocoa_share(wins[w], tl, args.res)
                cache[ck], cache[ck + " res"] = arr, np.array(res)
            ny, nx = arr.shape
            inside = geometry_mask(
                [land], out_shape=(ny, nx), transform=from_origin(xmin, ymax, res, res), invert=True
            )
            arr = np.where(inside, arr, np.nan)  # the study area: land of both countries
            man = json.loads((wins[w] / "manifest.json").read_text())
            stats[f"{prod} {w}"] = {
                "t_matched": man.get("t_matched"),
                "mean_share": float(np.nanmean(arr)),
            }
            ax = axes[j, i] if cols else axes[i, j]
            im = ax.imshow(
                100 * arr,
                extent=(xmin, xmin + nx * res, ymax - ny * res, ymax),
                cmap=cmap,
                vmin=0,
                vmax=100,
                interpolation="nearest",
            )
            bd.boundary.plot(ax=ax, color="black", lw=0.5)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect(1 / np.cos(np.deg2rad((ymin + ymax) / 2)))
            # threshold in the title: inside the panel it overlapped the map
            ax.set_title(
                f"{prod}, {WTITLE[w].replace('--', chr(8211))}\nthreshold {man.get('t_matched')}",
                linespacing=1.15,
            )
            ax.tick_params(labelsize=small)
            if cols and args.fig_size_cm:  # degrees on the outer panels only
                ax.tick_params(labelleft=i == 0, labelbottom=j == len(WINDOWS) - 1)
    if args.fig_size_cm:  # landscape: room between the rows (tick labels vs the next titles)
        fig.get_layout_engine().set(h_pad=0.08, hspace=0.06, w_pad=0.02, wspace=0.01)
    if args.fig_size_cm:  # landscape: a horizontal bar below gives the maps the full width
        cb = fig.colorbar(
            im, ax=axes, orientation="horizontal", shrink=0.4, aspect=40, pad=0.02,
            label="pixels mapped as cocoa (%)",
        )  # fmt: skip
    else:
        cb = fig.colorbar(im, ax=axes, shrink=0.6, label="pixels mapped as cocoa (%)")
    cb.ax.tick_params(labelsize=small)
    if args.cache:
        meta = json.dumps({"inputs": key_of, "res": args.res})
        np.savez_compressed(args.cache, meta=np.array(meta), **cache)
    out = FIGS / "maps_overview.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01, dpi=300, metadata={"CreationDate": None})
    fig.savefig(args.png or out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"wrote {out}: {json.dumps(stats)}")


UTM30 = 32630  # the zoom window lies in UTM zone 30N
# EOxCloudless 2021 (EOX IT Services GmbH, CC BY-NC-SA 4.0), the basemap of the maps_zoom figure
BASEMAP_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg"
BASEMAP_CACHE = cc.RESULTS_ROOT / "BLOCKS_zoom/basemap_tiles"


def blocks_zoom(args: argparse.Namespace) -> None:
    import e7_map_figure as e7  # basemap tiles (EOxCloudless), as for the maps_zoom figure

    hb = holdout_blocks()
    held = set(hb["cell"])
    res = h3.get_resolution(next(iter(held)))
    farms = pyogrio.read_dataframe(GHANA, layer="cocoa_farms", columns=[])
    pts = pyogrio.read_dataframe(
        GHANA, layer="other_land_uses", columns=[], where="CLASS <> 'Galamsey'"
    )
    cold = pyogrio.read_dataframe(coldci_path(), columns=["class"])
    cold = cold.set_geometry(cold.geometry.force_2d())

    def cells(g: gpd.GeoSeries) -> np.ndarray:
        c = g.centroid if g.geom_type.iloc[0] != "Point" else g  # the pipeline's block rule
        return np.array([h3.latlng_to_cell(y, x, res) for x, y in zip(c.x, c.y, strict=True)])

    farms["cell"], pts["cell"], cold["cell"] = (
        cells(farms.geometry),
        cells(pts.geometry),
        cells(cold.geometry),
    )
    labelled = set(farms["cell"]) | set(pts["cell"]) | set(cold["cell"])
    nfarm, npt = farms["cell"].value_counts(), pts["cell"].value_counts()
    # window: a held-out block whose six neighbours all carry labels, with the most Ghana farms
    # and surveyed sites around it (each capped at 50, so both classes show)
    best, centre = -1, None
    for c in sorted(held):
        ring = h3.grid_ring(c, 1)
        if not all(r in labelled for r in ring) or all(r in held for r in ring):
            continue
        d = [c, *ring]
        n = min(sum(int(nfarm.get(r, 0)) for r in d), 50) + min(
            sum(int(npt.get(r, 0)) for r in d), 50
        )
        if n > best:
            best, centre = n, c
    if centre is None:
        raise SystemExit("no held-out block with six labelled neighbours")
    disk = h3.grid_disk(centre, 2)
    hexes = gpd.GeoDataFrame(
        {"cell": disk},
        geometry=[Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in disk],
        crs=4326,
    ).to_crs(UTM30)
    hexes["kind"] = [
        "held" if c in held else ("cv" if c in labelled else "none") for c in hexes["cell"]
    ]
    inner = hexes[hexes["cell"].isin(h3.grid_disk(centre, 1))]
    x0, y0, x1, y1 = inner.total_bounds
    pad = 1500.0
    view = box(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    sel = lambda g: g.to_crs(UTM30).loc[lambda d: d.intersects(view)]  # noqa: E731
    f_, p_, c_ = sel(farms), sel(pts), sel(cold)
    if len(c_):
        raise SystemExit(f"{len(c_)} COLD-CI polygons in the window; the figure does not draw them")

    held_c, cv_c, farm_c, pt_c = "#e8384f", "white", "#E69F00", "#2fb8ff"
    halo = [pe.withStroke(linewidth=2.6, foreground="#1a1a1a")]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    # background: EOxCloudless 2021 (web-Mercator tiles, cached), warped to UTM 30N
    ll = gpd.GeoSeries([view], crs=UTM30).to_crs(4326).total_bounds
    img, ext = e7.basemap_image(tuple(ll), BASEMAP_URL, BASEMAP_CACHE, args.basemap_zoom)
    src_tf = rasterio.transform.from_bounds(
        *rasterio.warp.transform_bounds(4326, 3857, ext[0], ext[2], ext[1], ext[3]),
        img.shape[1], img.shape[0],
    )  # fmt: skip
    px = 10.0
    w, h_ = int(view.bounds[2] - view.bounds[0]) // 10, int(view.bounds[3] - view.bounds[1]) // 10
    dst_tf = from_origin(view.bounds[0], view.bounds[3], px, px)
    rgb = np.zeros((3, h_, w), dtype=np.uint8)
    for b in range(3):
        rasterio.warp.reproject(
            img[:, :, b], rgb[b], src_transform=src_tf, src_crs=3857, dst_transform=dst_tf,
            dst_crs=UTM30, resampling=rasterio.warp.Resampling.bilinear,
        )  # fmt: skip
    vb = view.bounds
    ax.imshow(rgb.transpose(1, 2, 0), extent=(vb[0], vb[0] + w * px, vb[3] - h_ * px, vb[3]),
              zorder=0, interpolation="bilinear")  # fmt: skip
    h = hexes[hexes["kind"] == "held"]
    h.plot(ax=ax, facecolor=held_c, alpha=0.2, lw=0, zorder=1)
    hexes[hexes["kind"] == "none"].boundary.plot(ax=ax, color="white", lw=0.8, ls=":", zorder=2)
    hexes[hexes["kind"] == "cv"].boundary.plot(
        ax=ax, color=cv_c, lw=1.0, zorder=2, path_effects=halo
    )
    h.boundary.plot(ax=ax, color=held_c, lw=1.8, zorder=2.5, path_effects=halo)
    f_.plot(ax=ax, facecolor=farm_c, edgecolor=farm_c, lw=1.1, zorder=4)
    ax.scatter(p_.geometry.x, p_.geometry.y, s=9, c=pt_c, edgecolors="black", lw=0.3, zorder=5)
    ax.set_xlim(view.bounds[0], view.bounds[2])
    ax.set_ylim(view.bounds[1], view.bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # scale bar 5 km and north arrow (UTM grid north, within 1 degree of true north here)
    _, vy0, vx1, _ = view.bounds
    sx, sy = vx1 - 5000 - 900, vy0 + 900
    ax.plot([sx, sx + 5000], [sy, sy], color="white", lw=2.5, solid_capstyle="butt", zorder=7,
            path_effects=[pe.withStroke(linewidth=3.6, foreground="#1a1a1a")])  # fmt: skip
    ax.text(sx + 2500, sy + 350, "5 km", ha="center", fontsize=7.5, zorder=7, color="white",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="#1a1a1a")])  # fmt: skip
    nx = sx + 2500
    ax.annotate(
        "", xy=(nx, sy + 3600), xytext=(nx, sy + 1300),
        arrowprops={"arrowstyle": "-|>,head_width=0.25,head_length=0.5", "color": "white",
                    "lw": 1.2, "path_effects": [pe.withStroke(linewidth=2.6,
                                                               foreground="#1a1a1a")]},
        zorder=7,
    )  # fmt: skip
    ax.text(
        nx,
        sy + 3700,
        "N",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        zorder=7,
        color="white",
        path_effects=[pe.withStroke(linewidth=1.8, foreground="#1a1a1a")],
    )
    # inset: where the window lies
    ins = ax.inset_axes([0.0, 0.70, 0.30, 0.30])
    bd = borders()
    bd.plot(ax=ins, color="#f4f1e8", edgecolor="#262626", lw=0.4)
    cx, cy = h3.cell_to_latlng(centre)[::-1]
    ins.plot(cx, cy, marker="s", ms=4, mfc="none", mec=held_c, mew=1.2)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_facecolor("#dbe9f4")
    ins.set_aspect(1 / np.cos(np.deg2rad(7.5)))
    n_held = int((hexes["kind"] == "held").sum())
    handles = [
        Patch(facecolor=held_c, alpha=0.35, edgecolor=held_c, lw=1.4, label="Held-out block"),
        Line2D([], [], color=cv_c, lw=1.0, label="Cross-validation block", path_effects=halo),
        Line2D(
            [],
            [],
            color="white",
            lw=0.8,
            ls=":",
            label="Block without field or COLD-CI labels",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="#9a9a9a")],
        ),
        Patch(facecolor=farm_c, edgecolor=farm_c, lw=0.5, label="Ghana farms (cocoa)"),
        Line2D(
            [],
            [],
            marker="o",
            lw=0,
            ms=4,
            color=pt_c,
            mec="black",
            mew=0.3,
            label="Surveyed non-cocoa sites, Ghana",
        ),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
              fontsize=7.5, frameon=False, columnspacing=1.2, handletextpad=0.4)  # fmt: skip
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "blocks_zoom.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300, metadata={"CreationDate": None})
    fig.savefig(args.png or out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(
        f"wrote {out}: centre {centre} ({cy:.3f} N, {cx:.3f} E), res {res}, {n_held} held-out "
        f"blocks drawn, {len(f_)} farms, {len(p_)} Ghana points"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("study-area")
    a.add_argument("--png", type=Path, default=None)
    z = sub.add_parser("blocks-zoom")
    z.add_argument("--png", type=Path, default=None)
    z.add_argument("--basemap-zoom", type=int, default=13, help="EOxCloudless tile zoom level")
    m = sub.add_parser("maps")
    m.add_argument("--aef", type=Path, default=None, help="AEF maps (adds a product column)")
    m.add_argument("--tessera", type=Path, default=cc.MAPS_ROOT / "tessera_gh")
    m.add_argument("--olmo", type=Path, default=cc.MAPS_ROOT / "olmo_gh")
    m.add_argument(
        "--olmo-forward", type=Path, default=None, help="2023-2025 OlmoEarth maps (seam fix)"
    )
    m.add_argument("--res", type=float, default=0.0045, help="cell size in degrees (~500 m)")
    m.add_argument("--cache", type=Path, default=None, help="npz of the cell shares (reused)")
    m.add_argument("--png", type=Path, default=None)
    m.add_argument(
        "--fig-size-cm", default=None, help="W,H in cm (e.g. 19.3,11 for a landscape page)"
    )
    args = ap.parse_args()
    {"study-area": study_area, "blocks-zoom": blocks_zoom, "maps": maps}[args.cmd](args)


if __name__ == "__main__":
    main()
