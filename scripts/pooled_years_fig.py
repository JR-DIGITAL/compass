"""Supplement figure figures_v2/pooled_years_zoom.pdf: one zoom window, stacked against pooled-year maps.

Pooled-year check of 2026-12-09. One 3 km zoom
window of the maps_zoom figure (E7 sites.json, default the rubber window of tile 30NXM).
First column: the EOxCloudless 2021 true-colour mosaic (Sentinel-2 cloudless, web tiles
cached by scripts/e7_map_figure.py for maps_zoom; never fetched here: a missing tile stops
the figure), below it the legend. Then one row per product (AEF, TESSERA, OlmoEarth): the
stacked 2019-2021 map and the pooled-year model applied to 2019, 2020 and 2021 alone.
Each map shows the cocoa probability (viridis, 0-100) with a red contour at its own
area-matched threshold (t_matched of the map job's manifest, set for each year so that the
map's cocoa area on the study-area sample equals the product's own target share). Reference
sites on top as open outlines: Ghana farms (white outlines), COLD-CI polygons (white cocoa,
black non-cocoa) and the surveyed non-cocoa points (hollow markers by class); mining points
are not drawn (mining sites are out of the study).

Maps (below --maps-root): pooled_check_20261209/<p>/year_<y> (scripts/pooled_years_maps.py),
the stacked AEF map pooled_check_20261209/aef/window_2019-2021 (no AEF paper maps exist),
the stacked TESSERA and OlmoEarth maps are the paper maps tessera_gh/window_2019-2021 and
olmo_gh/window_2019-2021.

Drawn by scripts/paper_tables_v2.py (pooled_years_section, sources key pooled_years.figure)
with plot(); the generator records the PDF's SHA256 in results_v2_provenance.json. Standalone
(preview, other windows):
    uv run python scripts/pooled_years_fig.py --window rubber --out <dir>
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

REPO = Path(__file__).resolve().parents[1]
NODATA = 255
NODATA_COLOR = "#d9d9d9"
THR_COLOR = "#ff2020"
PNAME = {"aef": "AEF", "tessera": "TESSERA", "olmo": "OlmoEarth"}
YEARS = (2019, 2020, 2021)
POINT_STYLE = {  # Ghana other-land-use classes (CLASS values): marker, colour, legend name
    "Oil Palm": ("o", "#ff7f00", "Oil palm"),
    "Rubber": ("s", "#e7298a", "Rubber"),
    "Open/Degraded Forest": ("D", "#a6cee3", "Open or degraded\nforest"),
}
BASEMAP_TITLE = "EOxCloudless 2021\n(Sentinel-2, true colour)"
DEFAULT_MAPS = {
    "aef": ("pooled_check_20261209/aef/window_2019-2021", "pooled_check_20261209/aef"),
    "tessera": ("tessera_gh/window_2019-2021", "pooled_check_20261209/tessera"),
    "olmo": ("olmo_gh/window_2019-2021", "pooled_check_20261209/olmo"),
}


def read_window(path: Path, bounds: tuple, shape: tuple[int, int]) -> np.ndarray:
    """bounds (lon/lat) of a uint8 probability raster on shape pixels; NaN at nodata."""
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        arr = src.read(
            1,
            window=win,
            out_shape=shape,
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=NODATA,
        )
        nd = src.nodata if src.nodata is not None else NODATA
    out = arr.astype(np.float32)
    out[arr == nd] = np.nan
    return out


def basemap(bounds: tuple, tiles: Path, zoom: int) -> tuple[np.ndarray, tuple]:
    """Web-Mercator tiles <zoom>_<x>_<y>.jpg from the cache covering bounds, stitched; the
    RGB mosaic and its lon/lat extent (left, right, bottom, top). No download."""
    from PIL import Image

    n = 2**zoom

    def tx(lon: float) -> int:
        return int((lon + 180) / 360 * n)

    def ty(lat: float) -> int:
        return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)

    def lat_of(y: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))

    x0, x1, y0, y1 = tx(bounds[0]), tx(bounds[2]), ty(bounds[3]), ty(bounds[1])
    rows = []
    for y in range(y0, y1 + 1):
        row = []
        for x in range(x0, x1 + 1):
            f = tiles / f"{zoom}_{x}_{y}.jpg"
            if not f.is_file():
                raise SystemExit(f"basemap tile {f} is not in the cache (no download here)")
            row.append(np.asarray(Image.open(io.BytesIO(f.read_bytes())).convert("RGB")))
        rows.append(np.concatenate(row, axis=1))
    ext = (x0 / n * 360 - 180, (x1 + 1) / n * 360 - 180, lat_of(y1 + 1), lat_of(y0))
    return np.concatenate(rows, axis=0), ext


def load_overlays(bounds: tuple) -> dict[str, Any]:
    """Reference sites inside bounds (EPSG:4326): Ghana points and farms, COLD-CI polygons."""
    import geopandas as gpd
    from shapely.geometry import box

    sys.path.insert(0, str(REPO / "scripts"))
    import compass_common as cc

    bb = gpd.GeoSeries([box(*bounds)], crs=4326)
    out = {}
    for key, path, layer in (
        ("points", cc.GHANA_COCOA_GPKG, "other_land_uses"),
        ("farms", cc.GHANA_COCOA_GPKG, "cocoa_farms"),
        ("coldci", cc.COLDCI_FULL_GPKG, None),
    ):
        g = gpd.read_file(path, layer=layer, bbox=bb) if layer else gpd.read_file(path, bbox=bb)
        out[key] = g.to_crs(4326).cx[bounds[0] : bounds[2], bounds[1] : bounds[3]]
    return out


def _overlays(ax, b: tuple, ov: dict[str, Any] | None, ms: float = 1.0) -> None:
    if ov:
        if len(ov.get("farms", [])):
            ov["farms"].boundary.plot(ax=ax, color="white", linewidth=0.35, aspect=None)
        cold = ov.get("coldci")
        if cold is not None and len(cold):
            cocoa = cold["class"].astype(str).str.lower().str.contains("cocoa")
            for m, c in ((cocoa, "white"), (~cocoa, "black")):
                if m.any():
                    cold[m].boundary.plot(ax=ax, color=c, linewidth=0.35, aspect=None)
        pts = ov.get("points")
        if pts is not None and len(pts):
            for cls, (mk, c, _) in POINT_STYLE.items():
                q = pts[pts["CLASS"] == cls]
                if len(q):
                    ax.plot(
                        q.geometry.x, q.geometry.y, marker=mk, color=c, lw=0, ms=ms,
                        mfc="none", mew=0.25,
                    )  # fmt: skip
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    ax.set_xticks([])
    ax.set_yticks([])


def _scale_bar(ax, b: tuple) -> None:
    size = b[2] - b[0]
    x0, y0 = b[0] + 0.08 * size, b[1] + 0.07 * size
    effects = [pe.Stroke(linewidth=2.2, foreground="black"), pe.Normal()]
    ax.plot([x0, x0 + 1 / 111.0], [y0, y0], color="white", lw=1.3, path_effects=effects)
    ax.text(x0, y0 + 0.04 * size, "1 km", color="white", fontsize=5.5,
            path_effects=[pe.Stroke(linewidth=1.3, foreground="black"), pe.Normal()])  # fmt: skip


def manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text())


def plot(
    panels: dict[str, dict],
    bounds: tuple,
    tile: str,
    tiles: Path,
    dest: Path,
    overlays: dict[str, Any] | None = None,
    zoom: int = 15,
    png: bool = False,
) -> dict:
    """panels: product -> {"stacked": map dir, "years": {year: map dir}} (dirs hold
    prob_<tile>.tif and manifest.json). Returns per map the threshold, the share of the
    window with a value and the share of valid pixels at or above the threshold."""
    b = tuple(bounds)
    px = round((b[3] - b[1]) * 111_000 / 10)  # 10 m pixels
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(NODATA_COLOR)
    cols = ["stacked", *YEARS]
    fig = plt.figure(figsize=(7.2, 4.75))
    # column 1 is a narrow spacer that holds the product names (y labels of column 2)
    gs = fig.add_gridspec(
        len(panels), 2 + len(cols), hspace=0.22, wspace=0.05, width_ratios=[1, 0.16, 1, 1, 1, 1]
    )
    stats: dict[str, dict] = {}
    for r, (p, spec) in enumerate(panels.items()):
        for c, col in enumerate(cols):
            d = Path(spec["stacked"] if col == "stacked" else spec["years"][col])
            t = round(manifest(d)["t_matched"] * 100)
            arr = read_window(d / f"prob_{tile}.tif", b, (px, px))
            ax = fig.add_subplot(gs[r, 2 + c])
            ext = [b[0], b[2], b[1], b[3]]
            ax.imshow(arr, extent=ext, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
            valid = np.isfinite(arr)
            if valid.any():
                ax.contour(np.ma.masked_invalid(arr), levels=[t - 0.5], colors=THR_COLOR,
                           linewidths=0.35, extent=ext, origin="upper")  # fmt: skip
            _overlays(ax, b, overlays)
            head = "Stacked 2019\u20132021" if col == "stacked" else f"Pooled-year, {col}"
            ax.set_title(f"{head}\nthreshold {t / 100:.2f}", fontsize=6.5, loc="left", pad=2)
            if c == 0:
                ax.set_ylabel(PNAME.get(p, p), fontsize=7.5)
            stats[f"{p}/{col}"] = {
                "map": str(d),
                "t_matched": t / 100,
                "valid_share": float(valid.mean()),
                "called_share": float((arr[valid] >= t).mean()) if valid.any() else None,
            }
    ax = fig.add_subplot(gs[0, 0])
    img, ext = basemap(b, tiles, zoom)
    ax.imshow(img, extent=ext, interpolation="bilinear")
    _overlays(ax, b, overlays, ms=1.6)
    _scale_bar(ax, b)
    ax.set_title(BASEMAP_TITLE, fontsize=6.5, loc="left", pad=2)
    lax = fig.add_subplot(gs[1:, 0])
    lax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 100))
    cax = lax.inset_axes((0.06, 0.86, 0.8, 0.05))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("cocoa probability (%)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    handles = [
        plt.Line2D([], [], marker=mk, color=c, lw=0, ms=3.5, mfc="none", mew=0.7, label=name)
        for mk, c, name in POINT_STYLE.values()
    ]
    handles += [
        plt.Line2D([], [], color="white", lw=0.8, label="Ghana farm,\nCOLD-CI cocoa"),
        plt.Line2D([], [], color="black", lw=0.8, label="COLD-CI non-cocoa"),
        plt.Line2D([], [], color=THR_COLOR, lw=0.6, label="area-matched\nthreshold"),
        Patch(facecolor=NODATA_COLOR, edgecolor="none", label="no data"),
    ]
    lax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.72), fontsize=5.2,
               frameon=True, facecolor=NODATA_COLOR, edgecolor="none", borderpad=0.4,
               handlelength=1.4, handletextpad=0.5)  # fmt: skip
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight", dpi=300, metadata={"CreationDate": None})
    if png:
        fig.savefig(dest.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    return stats


def main() -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import compass_common as cc

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--window", default="rubber", help="site name in sites.json")
    ap.add_argument("--sites", type=Path, default=cc.RESULTS_ROOT / "E7_v2_kaltitle/sites.json")
    ap.add_argument("--tiles", type=Path, default=cc.RESULTS_ROOT / "E7_v2_kaltitle/basemap_tiles")
    ap.add_argument("--maps-root", type=Path, default=cc.MAPS_ROOT)
    ap.add_argument("--out", type=Path, required=True, help="folder for the preview PDF/PNG")
    a = ap.parse_args()
    site = next(s for s in json.loads(a.sites.read_text())["sites"] if s["name"] == a.window)
    panels = {
        p: {
            "stacked": a.maps_root / st,
            "years": {y: a.maps_root / yr / f"year_{y}" for y in YEARS},
        }
        for p, (st, yr) in DEFAULT_MAPS.items()
    }
    ov = load_overlays(tuple(site["bounds"]))
    dest = a.out / f"pooled_years_zoom_{a.window}.pdf"
    stats = plot(panels, site["bounds"], site["tile"], a.tiles, dest, ov, png=True)
    print(json.dumps(stats, indent=1))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
