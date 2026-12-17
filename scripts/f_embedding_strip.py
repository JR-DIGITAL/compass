"""Embedding strip for the SRS paper (fig:embedding-strip): one 5 x 5 km window, 2020, seen as
Sentinel-2 true colour and as the AEF, TESSERA and OlmoEarth v1.3 embeddings, each reduced to
three colours by a PCA fitted on the window's own pixels (2-98 % stretch per component).

Window: the forest-edge zoom site of fig:maps-zoom (<results_root>/E7_v2/sites.json,
site 'forest_edge', tile 29NRG; the site is chosen there by data, not by hand), enlarged from
3 km to WINDOW_KM and moved, if needed, so that it lies inside one 20.48 km OlmoEarth inference
window (no seam inside the figure). Grid: UTM zone 30N, 10 m, aligned to the OlmoEarth pixel
grid; every product is read at the grid's pixel centres (AEF: the containing pixel of its
EPSG:4326 tile; TESSERA v1.1 dClimate mirror and OlmoEarth v1.3 mirror: their dense readers, as
c2_maps.py reads them for the maps). No drone-survey or field-plot outlines are drawn; the JRC
GFC2020 forest mask is outlined.

Sentinel-2: per-pixel median of the clear pixels (SCL classes 4, 5, 6) of the up to 12
2020 acquisitions (one per date) with the lowest scene-level eo:cloud_cover of the window in Earth Search sentinel-2-c1-l2a (eo:cloud_cover < 60,
scenes with less than 30 % clear pixels in the window skipped), bands B04/B03/B02.

Writes data/results/F_embedding_strip/{embeddings_2020.npz, s2_rgb_2020.tif, strip.json} and
paper_srs/figures_v2/embedding_strip.pdf (png preview in the results folder).

    uv run python scripts/f_embedding_strip.py            # read data (cached) and draw
    uv run python scripts/f_embedding_strip.py --redraw   # draw from the cached files only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

SITES = cc.RESULTS_ROOT / "E7_v2/sites.json"  # zoom sites of the maps_zoom figure
OUT = cc.RESULTS_ROOT / "F_embedding_strip"
FIG = REPO / "paper_srs/figures_v2/embedding_strip.pdf"
AEF_DIR = cc.AEF_DIR
GFC = Path(cc.GFC_PATH) if cc.GFC_PATH else REPO / "data/auxiliary/JRC_GFC2020_V4_N10_W10.tif"
STAC = "https://earth-search.aws.element84.com/v1/search"
YEAR = 2020  # TESSERA covers 53 % of the window in 2021, 91 % in 2020; GFC2020 is 2020
MAX_SCENES = 12
WINDOW_KM = 5.0
RES = 10.0
OLMO_Y0 = 9502720.0  # OlmoEarth pixel-edge origin (olmo_store module docstring)
OLMO_SHARD_M = 20480.0  # one shard = one 20.48 km inference window
CRS = "EPSG:32630"
CLEAR_SCL = (4, 5, 6)


def git_hash() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def window_grid() -> dict:
    """UTM 30N bounds of the window, snapped to the 10 m OlmoEarth grid and moved inside one shard."""
    from pyproj import Transformer

    site = next(s for s in json.loads(SITES.read_text())["sites"] if s["name"] == "forest_edge")
    lon, lat = site["centre"]
    x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon, lat)
    half = WINDOW_KM * 1000 / 2
    x0, y1 = (
        np.floor((x - half) / RES) * RES,
        OLMO_Y0 - np.floor((OLMO_Y0 - (y + half)) / RES) * RES,
    )
    n = round(WINDOW_KM * 1000 / RES)
    x1, y0 = x0 + n * RES, y1 - n * RES
    shift = [0.0, 0.0]
    sx0, sx1 = np.floor(x0 / OLMO_SHARD_M), np.floor((x1 - RES) / OLMO_SHARD_M)
    if sx0 != sx1:  # move left or right, whichever is shorter
        right = sx1 * OLMO_SHARD_M - x0
        left = x1 - sx1 * OLMO_SHARD_M
        dx = right if right < left else -left
        x0, x1, shift[0] = x0 + dx, x1 + dx, dx
    r0, r1 = np.floor((OLMO_Y0 - y1) / OLMO_SHARD_M), np.floor((OLMO_Y0 - y0 - RES) / OLMO_SHARD_M)
    if r0 != r1:
        down = r1 * OLMO_SHARD_M - (OLMO_Y0 - y1)
        up = (OLMO_Y0 - y0) - r1 * OLMO_SHARD_M
        dy = -down if down < up else up
        y0, y1, shift[1] = y0 + dy, y1 + dy, dy
    return {
        "site_centre_lonlat": [lon, lat],
        "bounds_utm30n": [x0, y0, x1, y1],
        "n": n,
        "shift_m": shift,
        "site_tile": site["tile"],
    }


def pixel_centres(g: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from pyproj import Transformer

    x0, _, _, y1 = g["bounds_utm30n"]
    n = g["n"]
    xs = x0 + RES * (np.arange(n) + 0.5)
    ys = y1 - RES * (np.arange(n) + 0.5)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(
        X.ravel(), Y.ravel()
    )
    return X, Y, np.asarray(lon), np.asarray(lat)


def read_aef(lon: np.ndarray, lat: np.ndarray, tile: str) -> np.ndarray:
    import rasterio

    with rasterio.open(AEF_DIR / f"aef_{tile}_{YEAR}.tif") as src:
        rows, cols = rasterio.transform.rowcol(src.transform, lon, lat)
        rows, cols = np.asarray(rows), np.asarray(cols)
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        q = src.read(window=((r0, r1), (c0, c1)))  # (64, h, w) int8
    q = q[:, rows - r0, cols - c0].T.astype(np.float32)  # (N, 64)
    valid = np.any(q != 0, axis=1)
    e = (
        np.sign(q) * (q / 127.5) ** 2
    )  # AEF dequantisation (paper Section 3.2, compass_embeddings.py)
    e[~valid] = 0
    return e


def read_tessera(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from compass_embeddings import tessera_store_path
    from tessera_dclimate import DclimateReader

    rd = DclimateReader([YEAR], store=str(tessera_store_path()), procs=1)
    return rd.extract_coords_dense(lon, lat)[:, 0, :]


def read_olmo(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from compass_embeddings import olmo_store_path
    from olmo_store import OlmoStore

    st = OlmoStore([YEAR], olmo_store_path(), dims=128)
    try:
        return st.extract_coords_dense(lon, lat)[:, 0, :]
    finally:
        st.close()


def read_s2(g: dict) -> dict:
    """Median of the clear pixels (SCL 4, 5, 6) of up to MAX_SCENES acquisitions of YEAR (one per date),
    clearest first, read through a WarpedVRT on the window grid (bilinear; SCL nearest)."""
    import rasterio
    import requests
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
    x0, y0, x1, y1 = g["bounds_utm30n"]
    n = g["n"]
    T = rasterio.transform.from_bounds(x0, y0, x1, y1, n, n)
    bb = transform_bounds(CRS, "EPSG:4326", x0, y0, x1, y1)
    body = {
        "collections": ["sentinel-2-c1-l2a"],
        "bbox": list(bb),
        "datetime": f"{YEAR}-01-01T00:00:00Z/{YEAR}-12-31T23:59:59Z",
        "limit": 200,
        "query": {"eo:cloud_cover": {"lt": 60}},
    }
    items = requests.post(STAC, json=body, timeout=60).json()["features"]
    items = sorted(items, key=lambda i: i["properties"]["eo:cloud_cover"])
    print(f"S2: {len(items)} scenes with cloud < 60 %")

    def warp(href: str, resampling) -> np.ndarray:
        with (
            rasterio.open(href) as src,
            WarpedVRT(src, crs=CRS, transform=T, width=n, height=n, resampling=resampling) as vrt,
        ):
            return vrt.read(1).astype(np.float32)

    stack, used, seen = [], [], set()
    for it in items:
        if len(used) >= MAX_SCENES:
            break
        when = it["properties"]["datetime"][:10]  # one acquisition sits in two MGRS tiles here
        if when in seen:
            continue
        clear = np.isin(warp(it["assets"]["scl"]["href"], Resampling.nearest), CLEAR_SCL)
        if clear.mean() < 0.3:
            continue
        rgb = np.stack(
            [warp(it["assets"][b]["href"], Resampling.bilinear) for b in ("red", "green", "blue")]
        )
        rgb[:, ~clear] = np.nan
        stack.append(rgb)
        seen.add(when)
        used.append({"scene": it["id"], "clear_share": float(clear.mean())})
        print(f"  {it['id']}: clear {clear.mean():.3f}")
    stack = np.stack(stack)
    n_clear = np.isfinite(stack[:, 0]).sum(axis=0)
    med = np.nanmedian(stack, axis=0)
    with rasterio.open(
        OUT / f"s2_rgb_{YEAR}.tif",
        "w",
        driver="GTiff",
        height=n,
        width=n,
        count=3,
        dtype="float32",
        crs=CRS,
        transform=T,
    ) as dst:
        dst.write(med.astype(np.float32))
    return {
        "scenes": used,
        "pixels_without_clear_obs": int((n_clear == 0).sum()),
        "min_clear_obs": int(n_clear.min()),
        "median_clear_obs": float(np.median(n_clear)),
        "values": "L2A DN (reflectance = DN / 10000 - 0.1)",
    }


def forest_mask(g: dict) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    x0, y0, x1, y1 = g["bounds_utm30n"]
    n = g["n"]
    T = rasterio.transform.from_bounds(x0, y0, x1, y1, n, n)
    m = np.zeros((n, n), np.uint8)
    with rasterio.open(GFC) as src:
        reproject(
            rasterio.band(src, 1), m, dst_transform=T, dst_crs=CRS, resampling=Resampling.nearest
        )
    return m == 1


def pca_rgb(e: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, list[float]]:
    from sklearn.decomposition import PCA

    p = PCA(n_components=3, random_state=0).fit(e[valid])
    y = p.transform(e[valid])
    lo, hi = np.percentile(y, [2, 98], axis=0)
    y = np.clip((y - lo) / (hi - lo), 0, 1)
    out = np.full((len(e), 3), np.nan, np.float32)
    out[valid] = y
    return out, [float(v) for v in p.explained_variance_ratio_]


def read_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = window_grid()
    print(json.dumps(g))
    _, _, lon, lat = pixel_centres(g)
    emb = {"aef": read_aef(lon, lat, g["site_tile"])}
    emb["tessera"] = read_tessera(lon, lat)
    emb["olmo"] = read_olmo(lon, lat)
    s2 = read_s2(g)
    forest = forest_mask(g)
    np.savez_compressed(
        OUT / f"embeddings_{YEAR}.npz",
        **{k: v.astype(np.float32) for k, v in emb.items()},
        forest=forest,
    )
    meta = {
        "git_hash": git_hash(),
        "year": YEAR,
        "window_km": WINDOW_KM,
        "grid": g,
        "s2": s2,
        "valid_share": {k: float(np.any(v != 0, axis=1).mean()) for k, v in emb.items()},
        "forest_share": float(forest.mean()),
        "sources": {"sites": str(SITES), "aef": str(AEF_DIR), "gfc2020": str(GFC)},
    }
    (OUT / "strip.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def draw() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio

    meta = json.loads((OUT / "strip.json").read_text())
    z = np.load(OUT / f"embeddings_{YEAR}.npz")
    n = meta["grid"]["n"]
    with rasterio.open(OUT / f"s2_rgb_{YEAR}.tif") as src:
        rgb = src.read().astype(np.float32)
    # Earth Search c1 L2A: reflectance = DN / 10000 - 0.1 (BOA_ADD_OFFSET -1000 since baseline 04.00;
    # collection 1 reprocessed 2020 to baseline 05.00, so the offset applies to these scenes)
    rgb = np.moveaxis(rgb, 0, -1) / 10000.0 - 0.1
    true = np.clip(rgb / 0.16, 0, 1) ** (1 / 1.4)
    panels = [("(a) Sentinel-2, true colour", true)]
    ev = {}
    for key, name, dims in (
        ("aef", "AEF", 64),
        ("tessera", "TESSERA", 128),
        ("olmo", "OlmoEarth", 128),
    ):
        e = z[key]
        valid = np.any(e != 0, axis=1)
        img, ev[key] = pca_rgb(e, valid)
        img = np.where(np.isnan(img), 0.85, img).reshape(n, n, 3)
        panels.append((f"({'bcd'[len(panels) - 1]}) {name} ({dims} dimensions)", img))
    meta["pca_explained_variance"] = ev
    (OUT / "strip.json").write_text(json.dumps(meta, indent=1))

    forest = z["forest"].reshape(n, n)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "hatch.linewidth": 0.5})
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 5.45))  # text width of the manuscript, about 5 in
    axes = axes.ravel()
    for ax, (title, img) in zip(axes, panels, strict=True):
        ax.imshow(img, interpolation="nearest", extent=(0, n, n, 0))
        c = np.arange(n) + 0.5  # row i spans y in [i, i + 1], as in the imshow extent
        # GFC2020 forest hatched (an outline alone was hard to read)
        cs = ax.contourf(
            c, c, forest.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"]
        )
        cs.set_edgecolor("white")
        cs.set_linewidth(0)
        ax.contour(c, c, forest.astype(float), levels=[0.5], colors="black", linewidths=0.5)
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8, pad=3)
    ax = axes[0]  # 1 km scale bar
    px = 1000 / RES
    ax.plot(
        [n * 0.06, n * 0.06 + px],
        [n * 0.93, n * 0.93],
        color="white",
        lw=2.5,
        solid_capstyle="butt",
    )
    ax.text(
        n * 0.06 + px / 2, n * 0.89, "1 km", color="white", ha="center", va="bottom", fontsize=7
    )
    from matplotlib.patches import Patch

    outline = Patch(facecolor="0.45", edgecolor="white", hatch="////", lw=0, label="GFC2020 forest")
    fig.legend(
        handles=[outline, Patch(facecolor="0.85", edgecolor="0.5", lw=0.4, label="no embedding")],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
        frameon=False,
        fontsize=7,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.05, wspace=0.04, hspace=0.09)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=300)
    fig.savefig(OUT / "embedding_strip.png", dpi=200)
    print(f"wrote {FIG}; explained variance {ev}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--redraw", action="store_true")
    a = ap.parse_args()
    if not a.redraw:
        read_all()
    draw()


if __name__ == "__main__":
    main()
