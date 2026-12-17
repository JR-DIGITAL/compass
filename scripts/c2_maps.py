"""C2: full-AOI cocoa maps from the B1 map head (experiments.yaml C2 and R1).

One job is one model input:

    window_2019-2021   the 2019-2021 window model applied to its training window
                       (the matched-area and Kalischek reference map)
    window_2023-2025   the same model applied to 2023-2025
    year_2024          the single-year model applied to 2024
    year_2025          the single-year model applied to 2025

Per AEF tile the job writes, under <out>/<job>/:

    prob_<tile>.tif         uint8 P x 100, floor, nodata 255. floor keeps the eval's
                            convention: value >= 100 t  <=>  p >= t for a threshold t on the
                            0.01 grid (rq1_eval --map-dtype uint8, compass_eval.mapped_share).
                            nodata where any input year is all-zero (the eval's per-input rule;
                            training and the AOI sample keep pixels embedded in all 2019-2025).
    bin_tstar_<tile>.tif    0/1 at own t* on the map grid (nodata 255)
    bin_matched_<tile>.tif  0/1 at the matched-area threshold of this input

The thresholds come from the B1 results of the same input (<results>/<config_key>/<input>.json,
"thresholds"), never from the command line. manifest.json (spec version, git hash, model,
thresholds, per-tile coverage and wall-clock) and cost_log.json (I8, one stage per tile) are
rewritten after every tile, so a stopped job resumes with the tiles it has (a tile's files
are written under a temporary name and renamed when complete).

    uv run python scripts/c2_maps.py --job window_2019-2021
    uv run python scripts/c2_maps.py --job year_2024 --tiles 30NVN,30NVM
    uv run python scripts/c2_maps.py --job window_2019-2021 --tiles 30NVN --max-chunks 6 \
        --out /tmp/bench   # timing only

--embedding tessera maps the TESSERA B1 model (defaults: run data/tessera/yrwindow_20261010_001411,
results data/results/B1_tessera, out data/maps_tessera) on the same AEF tile grids, so the
two products compare pixel by pixel. Each map pixel centre (lon, lat from the AEF tile's
transform, as aoi_sample.py computes them) takes the TESSERA v1.1 dClimate pixel that the
sweep's point reader gives it (nearest native 10 m pixel of its UTM zone, the zone-seam
retry, no neighbour substitution; DclimateReader.extract_coords_dense, equal to
extract_coords_multiyear value for value) and is nodata where any input year is
unembedded (the eval's per-input rule; training and the AOI sample keep pixels
embedded in all of 2019-2025). The tile's AEF file of one year only supplies the grid.
Reads are chunk-run reads from the local mirror (--read-threads, default 8; the share is
on 1 GbE), the next window read while the current one is predicted. The manifest also
records the per-year embedded share and the bytes read per tile.

    uv run python scripts/c2_maps.py --embedding tessera --job window_2019-2021

--embedding olmo (OlmoEarth v1.3, 128 dims) and olmo64 (its first 64 bands) map an
OlmoEarth model the same way, on the same AEF tile grids. There is no default model for
them: --run and --results are required (the run folder holding model_<cfg>.joblib and the
rq1_eval results folder with map_head_rule.json), so a map never comes from a stale run.
Each map pixel centre takes the value OlmoStore.extract_coords_multiyear (the sweep's point
reader) gives it: the pixel of its zone's 10 m grid that contains it, the zone-seam retry,
a pixel-year with any -128 all zero (olmo_store.OlmoStore.extract_coords_dense, equal value
for value). Nodata where any input year is unembedded, as for TESSERA. The store is the
mirror of olmo_store_path() and must be complete for the input years (its fingerprint
goes into the manifest). Reads: chunk runs on --read-threads threads, the next window read
while the current one is predicted, and a cache of the decoded chunks in each window's last
chunk row and column (--chunk-cache-gb; default per tile, olmo_cache_bytes: enough for one
row of windows) so a chunk shared by neighbouring windows is read once.

olmo64 nodata: a 64-dim run whose dataset cache was sliced from the 128-dim one
(aef_yearwindow_sweep.derive_olmo64_cache; run_config.json build_info.derived_from) had
its nodata decided on all 128 bands (and the seam retry too), so its maps read 128 bands
and keep the first 64 (PrefixReader): a pixel-year with -128 in any of the 128 bands is
unembedded, as in training and eval. A run whose cache was extracted at 64 dims reads 64
bands and decides on them. A run_config without build_info is refused.

    uv run python scripts/c2_maps.py --embedding olmo --job window_2019-2021 \
        --run data/olmo/<run> --results data/results/<B1_olmo>
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import aef_predict_tile as apt  # noqa: E402
import compass_common as cc  # noqa: E402
import compass_eval as ce  # noqa: E402
from compass_cost import CostLog  # noqa: E402
from compass_models import load_model  # noqa: E402

RUN = REPO / "data/aef/yrwindow_20261011_091359"
RESULTS = REPO / "data/results/B1_aef"
OUT = REPO / "data/maps"
DEFAULTS = {
    "aef": {"run": RUN, "results": RESULTS, "out": OUT},
    "tessera": {
        "run": REPO / "data/tessera/yrwindow_20261010_001411",
        "results": REPO / "data/results/B1_tessera",
        "out": REPO / "data/maps_tessera",
    },
    # No default run or results: the OlmoEarth model is chosen on the command line.
    "olmo": {"run": None, "results": None, "out": REPO / "data/maps_olmo"},
    "olmo64": {"run": None, "results": None, "out": REPO / "data/maps_olmo64"},
}
N_DIMS = {"aef": 64, "tessera": 128, "olmo": 128, "olmo64": 64}
DENSE = ("tessera", "olmo", "olmo64")  # products read point-wise on the AEF tile grid
TESSERA_READ_THREADS = 8
OLMO_CHUNK_SIDE = 256  # OlmoEarth inner chunk (px)
OLMO_CHUNK_BYTES = 64 * OLMO_CHUNK_SIDE * OLMO_CHUNK_SIDE  # one decoded int8 chunk


def olmo_cache_bytes(chunk: int, width: int, n_years: int, read_dims: int) -> int:
    """Chunk-cache size for one tile: a window's last chunk row and column (the chunks it
    puts) times the windows of one row plus one, so the bottom row of a window is still
    there when the window below it is read. A window of `chunk` AEF pixels (~10 m) spans
    at most ceil(1.05 chunk / 256) + 1 OlmoEarth chunks per side (5 % for scale and grid
    rotation); 25 % slack on top. About 3.9 GiB for 1024 px windows, 11,071 px tiles,
    3 years and 128 dims."""
    side = -(-int(chunk * 1.05) // OLMO_CHUNK_SIDE) + 1
    per_row = -(-width // chunk) + 1
    n = per_row * (2 * side - 1) * (read_dims // 64) * n_years
    return int(1.25 * n * OLMO_CHUNK_BYTES)


def olmo_nodata_dims(embedding: str, run: Path) -> int:
    """Bands the map's nodata is decided on: 128 for 'olmo'; for 'olmo64' 128 when the
    run's dataset cache was derived from the 128-dim cache (build_info.derived_from in
    run_config.json), 64 when it was extracted at 64 dims. Refuses a run_config without
    build_info (the training nodata rule cannot be told)."""
    if embedding == "olmo":
        return 128
    path = run / "run_config.json"
    try:
        info = json.loads(path.read_text()).get("build_info")
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path}: cannot read ({e}); the olmo64 nodata rule is unknown") from e
    if not isinstance(info, dict):
        raise SystemExit(f"{path} has no build_info; the olmo64 nodata rule is unknown")
    derived = info.get("derived_from")
    if derived:
        if list(derived.get("dims") or []) != [0, 64]:
            raise SystemExit(f"{path}: derived_from dims {derived.get('dims')}, expected [0, 64]")
        return 128
    return 64


class PrefixReader:
    """An OlmoStore read at 128 dims whose dense reads keep the first `dims` bands: the
    olmo64 map reader of a run whose cache was derived from the 128-dim one (nodata and
    seam retry decided on all 128 bands, then the prefix, as derive_olmo64_cache)."""

    def __init__(self, store, dims: int) -> None:
        if store.dims <= dims:
            raise ValueError(f"store reads {store.dims} dims, not more than {dims}")
        self._store = store
        self.dims = dims

    def extract_coords_dense(self, xs, ys, workers=None) -> np.ndarray:
        out = self._store.extract_coords_dense(xs, ys, workers=workers)
        return np.ascontiguousarray(out[:, :, : self.dims])

    def __getattr__(self, name: str) -> object:
        return getattr(self._store, name)


NODATA = 255
JOBS = ("window_2019-2021", "window_2023-2025", "year_2024", "year_2025")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_hash() -> tuple[str | None, bool | None]:
    try:
        h = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return h, dirty


def spec_version() -> int | None:
    """`version` of experiments.yaml (the frozen spec), None when it cannot be read."""
    try:
        import yaml

        return yaml.safe_load((REPO / "experiments.yaml").read_text()).get("version")
    except Exception:
        return None


def job_spec(job: str, head: str, run: Path, results: Path) -> dict:
    """Model, meta, input years and thresholds of one job."""
    summary = json.loads((results / "rq1_eval_summary.json").read_text())
    train_models = [k for k, m in summary["models"].items() if m["head"] == head]
    concat = [k for k in train_models if summary["models"][k]["mode"] == "concat"]
    pooled = [k for k in train_models if summary["models"][k]["mode"] == "pooled"]
    if len(concat) != 1 or len(pooled) != 1:
        raise SystemExit(f"{results}: expected one concat and one pooled {head} model")
    kind, arg = job.split("_", 1)
    if kind == "window":
        cfg = concat[0]
        a, b = (int(x) for x in arg.split("-"))
        years = list(range(a, b + 1))
        inp = f"window_{a}-{b}"
    else:
        cfg = pooled[0]
        years = [int(arg)]
        inp = f"pooled_{arg}"
    meta = json.loads((run / f"model_{cfg}.meta.json").read_text())
    if meta["head" if "head" in meta else "model"] != head or meta["config_key"] != cfg:
        raise SystemExit(f"{run}/model_{cfg}.meta.json does not describe {cfg}")
    if kind == "window" and len(years) != len(meta["years"]):
        raise SystemExit(f"{job}: window length differs from the model's {meta['years']}")
    res = json.loads((results / cfg / f"{inp}.json").read_text())
    thr = res["thresholds"]
    t_star = float(thr["own_t_star"])
    t_star_grid = ce.quantise_threshold(t_star)
    t_matched = thr.get("matched_area")
    if t_matched is None:
        raise SystemExit(f"{results}/{cfg}/{inp}.json has no matched-area threshold")
    return {
        "job": job,
        "head": head,
        "config_key": cfg,
        "input": inp,
        "model_path": str(run / f"model_{cfg}.joblib"),
        "mode": meta["mode"],
        "train_years": meta["years"],
        "apply_years": years,
        "n_features_in": meta["n_features_in"],
        "t_star": t_star,
        "t_star_on_map_grid": t_star_grid,
        "t_matched": float(t_matched),
        "matched_area_reference": res.get("matched_area", {}).get("reference"),
        "thresholds_from": str(results / cfg / f"{inp}.json"),
        "aef_manifest_hash": summary.get("aef_manifest_hash"),
        "aoi_sample_sha256": summary.get("aoi_sample_sha256"),
        "run_git_hash": summary.get("git_hash"),
    }


def write_tif(path: Path, arr: np.ndarray, profile: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def map_profile(ref: rasterio.DatasetReader) -> dict:
    """GeoTIFF profile of the uint8 maps on the grid of one AEF tile file."""
    return {
        "driver": "GTiff",
        "width": ref.width,
        "height": ref.height,
        "count": 1,
        "dtype": "uint8",
        "crs": ref.crs,
        "transform": ref.transform,
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }


def write_maps(
    tile: str,
    prob: np.ndarray,
    profile: dict,
    spec: dict,
    out_dir: Path,
    cost: CostLog,
    n_valid: int,
) -> tuple[float, float]:
    """Write prob_, bin_tstar_ and bin_matched_ of one tile (each under a temporary name,
    renamed when complete); returns the mapped share at t* and at the matched threshold."""
    with cost.stage(f"write:{tile}", n_pixels=n_valid, tile=tile):
        tmp = out_dir / f"prob_{tile}.tmp.tif"
        write_tif(tmp, prob, profile)
        apt.write_gdal_stats(tmp, nodata=NODATA)
        tmp.rename(out_dir / f"prob_{tile}.tif")
        valid = prob != NODATA
        for name, t in (("tstar", spec["t_star_on_map_grid"]), ("matched", spec["t_matched"])):
            v = round(t * 100)
            b = np.full(prob.shape, NODATA, dtype=np.uint8)
            b[valid] = (prob[valid] >= v).astype(np.uint8)
            tmp = out_dir / f"bin_{name}_{tile}.tmp.tif"
            write_tif(tmp, b, profile)
            tmp.rename(out_dir / f"bin_{name}_{tile}.tif")
    share_t = float((prob[valid] >= round(spec["t_star_on_map_grid"] * 100)).mean())
    share_m = float((prob[valid] >= round(spec["t_matched"] * 100)).mean())
    return share_t, share_m


def read_stack(
    srcs: dict[int, rasterio.DatasetReader], years: list[int], win: Window, bad: list[dict]
) -> np.ndarray:
    """(T, bands, h, w) int8 stack of one window. A window whose read fails (a corrupt
    compressed block in the file on the share, seen in aef_31NAJ_2023.tif on 2026-10-12)
    is re-read block by block; a block that still fails is left all-zero, which the
    nodata rule turns into nodata, and is appended to `bad` (file, x, y, w, h, n_pixels)."""
    out = []
    for yr in years:
        s = srcs[yr]
        try:
            out.append(s.read(window=win))
            continue
        except RasterioIOError:
            pass
        arr = np.zeros((s.count, int(win.height), int(win.width)), dtype=s.dtypes[0])
        bs = s.profile.get("blockxsize") or 256
        x0, y0 = int(win.col_off), int(win.row_off)
        for y in range(y0, y0 + int(win.height), bs):
            for x in range(x0, x0 + int(win.width), bs):
                w = min(bs, x0 + int(win.width) - x)
                h = min(bs, y0 + int(win.height) - y)
                try:
                    arr[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w] = s.read(
                        window=Window(x, y, w, h)
                    )
                except RasterioIOError:
                    bad.append(
                        {
                            "file": Path(s.name).name,
                            "x": x,
                            "y": y,
                            "w": w,
                            "h": h,
                            "n_pixels": w * h,
                        }
                    )
        out.append(arr)
    return np.stack(out, axis=0)


def predict_tile(
    tile: str,
    spec: dict,
    pipe,
    out_dir: Path,
    chunk: int,
    max_chunks: int | None,
    cost: CostLog,
) -> dict | None:
    """Probability map of one tile; None when a required AEF year is missing."""
    years = spec["apply_years"]
    paths = {yr: cc.aef_tile_year_path(tile, yr) for yr in years}
    missing = [yr for yr, p in paths.items() if p is None]
    if missing:
        log(f"  {tile}: SKIPPED, no AEF file for {missing}")
        return None
    srcs = {yr: rasterio.open(p) for yr, p in paths.items()}
    try:
        ref = srcs[years[0]]
        h_total, w_total, n_bands = ref.height, ref.width, ref.count
        for yr, s in srcs.items():
            if (s.height, s.width, s.count) != (h_total, w_total, n_bands):
                raise SystemExit(f"{tile}: AEF {yr} grid differs from {years[0]}")
        if n_bands * len(years) != spec["n_features_in"]:
            raise SystemExit(
                f"{tile}: {n_bands} bands x {len(years)} years != {spec['n_features_in']} features"
            )
        profile = map_profile(ref)
        prob = np.full((h_total, w_total), NODATA, dtype=np.uint8)
        offsets = [(r, c) for r in range(0, h_total, chunk) for c in range(0, w_total, chunk)]
        if max_chunks is not None:
            offsets = offsets[:max_chunks]
        n_valid = 0
        bad_blocks: list[dict] = []
        t0 = time.time()
        read_s = pred_s = 0.0
        with cost.stage(
            f"predict:{tile}",
            n_dims=spec["n_features_in"],
            head=spec["head"],
            config_key=spec["config_key"],
            input=spec["input"],
            tile=tile,
        ) as st:
            for i, (r, c) in enumerate(offsets, 1):
                h = min(chunk, h_total - r)
                w = min(chunk, w_total - c)
                win = Window(c, r, w, h)
                tr = time.perf_counter()
                stack = read_stack(srcs, years, win, bad_blocks)
                read_s += time.perf_counter() - tr
                # (T, 64, h, w) -> (h*w, T, 64), the (N, T, D) layout of the dataset cache
                px = stack.reshape(len(years), n_bands, h * w).transpose(2, 0, 1)
                nodata = np.all(px == 0, axis=2).any(axis=1)
                keep = ~nodata
                if keep.any():
                    feats = np.ascontiguousarray(px[keep]).reshape(int(keep.sum()), -1)
                    feats = np.asarray(feats, dtype=np.float32)  # rq1_eval.features
                    tp = time.perf_counter()
                    p = pipe.predict_proba(feats)[:, 1].astype(np.float64)
                    pred_s += time.perf_counter() - tp
                    vals = np.full(h * w, NODATA, dtype=np.uint8)
                    vals[keep] = np.floor(p * 100.0).clip(0, 100).astype(np.uint8)
                    prob[r : r + h, c : c + w] = vals.reshape(h, w)
                    n_valid += int(keep.sum())
                if i % 20 == 0 or i == len(offsets):
                    el = time.time() - t0
                    log(
                        f"  {tile}: {i}/{len(offsets)} chunks, {el:.0f}s "
                        f"(read {read_s:.0f}s, predict {pred_s:.0f}s), valid {n_valid:,}"
                    )
            if bad_blocks:
                log(
                    f"  {tile}: {len(bad_blocks)} unreadable block(s) in the AEF files, "
                    f"{sum(b['n_pixels'] for b in bad_blocks):,} px set to nodata: "
                    + ", ".join(f"{b['file']} ({b['x']},{b['y']})" for b in bad_blocks[:8])
                )
            st.count("n_valid", n_valid)
            st.count("n_bad_blocks", len(bad_blocks))
            st.count("n_total", h_total * w_total)
            st.count("read_s", read_s)
            st.count("predict_s", pred_s)
            st.record["n_pixels"] = n_valid
    finally:
        for s in srcs.values():
            s.close()

    share_t, share_m = write_maps(tile, prob, profile, spec, out_dir, cost, n_valid)
    return {
        "n_valid": n_valid,
        "n_total": int(h_total * w_total),
        "coverage": n_valid / (h_total * w_total),
        "share_at_t_star": share_t,
        "share_at_matched": share_m,
        "wall_s": time.time() - t0,
        "read_s": read_s,
        "predict_s": pred_s,
        "chunks": len(offsets),
        "partial": max_chunks is not None,
        "unreadable_blocks": bad_blocks,
        "n_pixels_unreadable": int(sum(b["n_pixels"] for b in bad_blocks)),
    }


def aef_grid_path(tile: str, years: list[int]) -> Path | None:
    """An AEF file of the tile, for its grid only (the apply years first, then any year)."""
    for yr in [*years, *range(2025, 2016, -1)]:
        if (p := cc.aef_tile_year_path(tile, yr)) is not None:
            return p
    return None


def grid_centres(transform, r: int, c: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """lon, lat of the pixel centres of window (r, c, h, w), row-major: aoi_sample.py's
    formula (tr.c + (col + 0.5) tr.a, tr.f + (row + 0.5) tr.e), so a map pixel and the
    AOI sample pixel at the same row and col get the same coordinates to the bit."""
    if transform.b != 0 or transform.d != 0:
        raise SystemExit(f"rotated grid {transform}")
    lon = transform.c + (np.arange(c, c + w) + 0.5) * transform.a
    lat = transform.f + (np.arange(r, r + h) + 0.5) * transform.e
    return np.tile(lon, h), np.repeat(lat, w)


def predict_window(pipe, stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values uint8 (N,), embedded (N, T) bool, p float64 of the kept rows) of one window
    of TESSERA or OlmoEarth vectors (N, T, D), the layout of the dataset cache with zeros
    where unembedded: rows embedded in every year are predicted on their float32 concat
    features (rq1_eval.features), value floor(100 p); the rest are nodata."""
    embedded = ~np.all(stack == 0, axis=2)
    keep = embedded.all(axis=1)
    vals = np.full(len(stack), NODATA, dtype=np.uint8)
    p = np.zeros(0, dtype=np.float64)
    if keep.any():
        feats = np.asarray(stack[keep].reshape(int(keep.sum()), -1), dtype=np.float32)
        p = pipe.predict_proba(feats)[:, 1].astype(np.float64)
        vals[keep] = np.floor(p * 100.0).clip(0, 100).astype(np.uint8)
    return vals, embedded, p


def predict_tile_dense(
    tile: str,
    spec: dict,
    pipe,
    out_dir: Path,
    chunk: int,
    max_chunks: int | None,
    cost: CostLog,
    dc,
    read_threads: int,
    n_dims: int = 128,
    cache_auto: bool = False,
) -> dict | None:
    """Probability map of one tile from TESSERA or OlmoEarth (n_dims per year) on the
    tile's AEF grid; None when the tile has no AEF file to take the grid from. One
    background thread reads the next window (dc.extract_coords_dense: DclimateReader or
    OlmoStore) while this one predicts the current."""
    years = spec["apply_years"]
    grid = aef_grid_path(tile, years)
    if grid is None:
        log(f"  {tile}: SKIPPED, no AEF file for the grid")
        return None
    with rasterio.open(grid) as ref:
        if ref.crs is None or ref.crs.to_epsg() != 4326:
            raise SystemExit(f"{grid}: grid is {ref.crs}, expected EPSG:4326")
        h_total, w_total = ref.height, ref.width
        transform = ref.transform
        profile = map_profile(ref)
    if n_dims * len(years) != spec["n_features_in"]:
        raise SystemExit(
            f"{tile}: {n_dims} dims x {len(years)} years != {spec['n_features_in']} features"
        )
    prob = np.full((h_total, w_total), NODATA, dtype=np.uint8)
    offsets = [(r, c) for r in range(0, h_total, chunk) for c in range(0, w_total, chunk)]
    if max_chunks is not None:
        offsets = offsets[:max_chunks]
    windows = [(r, c, min(chunk, h_total - r), min(chunk, w_total - c)) for r, c in offsets]
    cache_bytes = None
    if cache_auto:  # OlmoEarth: size the chunk cache for one row of this tile's windows
        cache_bytes = olmo_cache_bytes(chunk, w_total, len(years), dc.read_dims)
        dc.set_chunk_cache(cache_bytes)
    n_valid = 0
    n_px = 0
    embedded_per_year = np.zeros(len(years), dtype=np.int64)
    io0 = dc.io_stats()
    t0 = time.time()
    read_s = pred_s = wait_s = 0.0

    def load(win: tuple[int, int, int, int]) -> tuple[np.ndarray, float]:
        tr = time.perf_counter()
        stack = dc.extract_coords_dense(*grid_centres(transform, *win), workers=read_threads)
        return stack, time.perf_counter() - tr

    with (
        cost.stage(
            f"predict:{tile}",
            n_dims=spec["n_features_in"],
            head=spec["head"],
            config_key=spec["config_key"],
            input=spec["input"],
            tile=tile,
        ) as st,
        ThreadPoolExecutor(max_workers=1) as reader,
    ):
        nxt = reader.submit(load, windows[0]) if windows else None
        for i, (r, c, h, w) in enumerate(windows, 1):
            tw = time.perf_counter()
            stack, dt = nxt.result()
            wait_s += time.perf_counter() - tw
            read_s += dt
            nxt = reader.submit(load, windows[i]) if i < len(windows) else None
            tp = time.perf_counter()
            vals, embedded, _ = predict_window(pipe, stack)
            pred_s += time.perf_counter() - tp
            embedded_per_year += embedded.sum(axis=0)
            n_px += len(stack)
            prob[r : r + h, c : c + w] = vals.reshape(h, w)
            n_valid += int((vals != NODATA).sum())
            del stack, embedded
            if i % 10 == 0 or i == len(windows):
                el = time.time() - t0
                mb = (dc.io_stats()["bytes_read"] - io0["bytes_read"]) / 1e6
                log(
                    f"  {tile}: {i}/{len(windows)} chunks, {el:.0f}s (read {read_s:.0f}s, "
                    f"waited {wait_s:.0f}s, predict {pred_s:.0f}s), {mb:,.0f} MB at "
                    f"{mb / max(el, 1e-9):.0f} MB/s, valid {n_valid:,} of {n_px:,}"
                )
        io = dc.io_stats()
        bytes_read = io["bytes_read"] - io0["bytes_read"]
        n_preads = io["n_preads"] - io0["n_preads"]
        cache_hits = io.get("cache_hits", 0) - io0.get("cache_hits", 0)
        cache_misses = io.get("cache_misses", 0) - io0.get("cache_misses", 0)
        st.count("n_valid", n_valid)
        st.count("n_total", h_total * w_total)
        st.count("read_s", read_s)
        st.count("wait_s", wait_s)
        st.count("predict_s", pred_s)
        st.count("bytes_read", bytes_read)
        st.count("n_preads", n_preads)
        st.record["n_pixels"] = n_valid
    dc.close_files()
    wall_read = time.time() - t0
    coverage_per_year = {
        str(y): (int(n) / n_px if n_px else None)
        for y, n in zip(years, embedded_per_year, strict=True)
    }
    log(
        f"  {tile}: embedded per year "
        + ", ".join(f"{y} {v:.3f}" for y, v in coverage_per_year.items() if v is not None)
        + f"; in every year {n_valid / max(n_px, 1):.3f} of {n_px:,} px read"
    )
    share_t, share_m = write_maps(tile, prob, profile, spec, out_dir, cost, n_valid)
    return {
        "n_valid": n_valid,
        "n_total": int(h_total * w_total),
        "coverage": n_valid / (h_total * w_total),
        "n_px_read": n_px,
        "embedded_share_per_year": coverage_per_year,
        "share_at_t_star": share_t,
        "share_at_matched": share_m,
        "wall_s": time.time() - t0,
        "read_s": read_s,
        "wait_s": wait_s,
        "predict_s": pred_s,
        "bytes_read": int(bytes_read),
        "n_preads": int(n_preads),
        "chunk_cache_hits": int(cache_hits),
        "chunk_cache_misses": int(cache_misses),
        "chunk_cache_bytes": cache_bytes,
        "read_mb_per_s": bytes_read / 1e6 / wall_read if wall_read > 0 else None,
        "chunks": len(windows),
        "partial": max_chunks is not None,
        "grid_from": Path(grid).name,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--job", required=True, choices=JOBS)
    ap.add_argument("--embedding", choices=tuple(DEFAULTS), default="aef")
    ap.add_argument(
        "--run", type=Path, default=None, help="default per --embedding; required for olmo*"
    )
    ap.add_argument(
        "--results", type=Path, default=None, help="default per --embedding; required for olmo*"
    )
    ap.add_argument("--out", type=Path, default=None, help="default per --embedding")
    ap.add_argument("--tiles", default=None, help="comma list (default: all AEF_TILES)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--max-chunks", type=int, default=None, help="timing runs only")
    ap.add_argument("--overwrite", action="store_true", help="redo tiles that have a map")
    ap.add_argument("--n-jobs", type=int, default=None, help="threads for the head (default: all)")
    ap.add_argument(
        "--read-threads",
        type=int,
        default=TESSERA_READ_THREADS,
        help=f"TESSERA and OlmoEarth: threads reading the share (default {TESSERA_READ_THREADS})",
    )
    ap.add_argument(
        "--chunk-cache-gb",
        type=float,
        default=None,
        help="OlmoEarth only: decoded-chunk cache across windows in GiB (default: per tile, "
        "olmo_cache_bytes; 0 off)",
    )
    args = ap.parse_args()
    for k, v in DEFAULTS[args.embedding].items():
        if getattr(args, k) is None:
            if v is None:
                ap.error(f"--embedding {args.embedding} needs --{k} (no default model)")
            setattr(args, k, v)
    tessera = args.embedding == "tessera"
    olmo = args.embedding in ("olmo", "olmo64")
    dense = args.embedding in DENSE

    mh = json.loads((args.results / "map_head_rule.json").read_text())
    head = mh.get("chosen_head")
    if not head:
        raise SystemExit(f"{args.results}/map_head_rule.json has no chosen head")
    spec = job_spec(args.job, head, args.run, args.results)
    for what, emb in (
        (f"{args.run}/model_{spec['config_key']}.meta.json", "meta"),
        (f"{args.results}/rq1_eval_summary.json", "summary"),
    ):
        got = json.loads(Path(what).read_text()).get("embedding", "aef")
        if got != args.embedding:
            raise SystemExit(f"{what} ({emb}) is {got}, not --embedding {args.embedding}")
    out_dir = args.out / args.job
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = args.tiles.split(",") if args.tiles else list(cc.AEF_TILES)
    bad = [t for t in tiles if t not in cc.AEF_TILES]
    if bad:
        raise SystemExit(f"not in AEF_TILES: {bad}")

    pipe = load_model(spec["model_path"])
    est = pipe.steps[-1][1] if hasattr(pipe, "steps") else pipe
    n_jobs = args.n_jobs or os.cpu_count()
    if hasattr(est, "n_jobs"):
        # A model pickled before an init parameter was added to its class (XGBClassifierSafe
        # device, 9623f0b) lacks that attribute, and get_params inside set_params fails. Give
        # it the parameter's default (device "cpu": prediction unchanged).
        for k, par in inspect.signature(type(est).__init__).parameters.items():
            if k != "self" and par.default is not inspect.Parameter.empty and not hasattr(est, k):
                setattr(est, k, par.default)
        est.set_params(n_jobs=n_jobs)
        if getattr(est, "_xgb_", None) is not None:
            # XGBClassifierSafe predicts with the pickled inner model, which set_params does
            # not reach: without this the inner model keeps n_jobs -1, i.e. every core unless
            # OMP_NUM_THREADS caps it (the paper's map jobs and samples set OMP_NUM_THREADS=8)
            est._xgb_.set_params(n_jobs=n_jobs)
    spec["n_jobs"] = n_jobs
    h, dirty = git_hash()
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest and manifest.get("embedding", "aef") != args.embedding:
        raise SystemExit(f"{manifest_path} holds {manifest.get('embedding', 'aef')} maps")
    if manifest.get("tiles"):  # resume: the kept tiles must come from the same model
        for key in ("model_path", "config_key", "t_star", "t_matched", "apply_years"):
            if key in manifest and key in spec and manifest[key] != spec[key]:
                raise SystemExit(
                    f"{manifest_path}: {key} {manifest[key]!r} differs from this job's "
                    f"{spec[key]!r}; use a new --out or --overwrite"
                )
    manifest.update(
        {
            "spec_version": spec_version(),
            "git_hash": h,
            "git_dirty": dirty,
            "host": os.uname().nodename,
            "cpu_count": os.cpu_count(),
            **spec,
            "chunk": args.chunk,
            "nodata": NODATA,
            "value": "floor(100 p), threshold t on the 0.01 grid: value >= 100 t <=> p >= t",
            "files": "prob_<tile>.tif, bin_tstar_<tile>.tif, bin_matched_<tile>.tif",
        }
    )
    dc = None
    if tessera:
        from compass_embeddings import tessera_store_path
        from tessera_dclimate import DclimateReader

        dc = DclimateReader(spec["apply_years"], store=str(tessera_store_path()), procs=1)
        manifest.update(
            {
                "embedding": "tessera",
                "tessera_store": dc.source,
                "read_threads": args.read_threads,
                "grid": "the AEF tile grids (EPSG:4326); a pixel centre takes the TESSERA "
                "pixel of DclimateReader.extract_coords_multiyear (nearest native 10 m "
                "pixel, zone-seam retry, no neighbour substitution)",
                "nodata_rule": "nodata where any input year is unembedded (all zero)",
            }
        )
    elif olmo:
        from compass_embeddings import olmo_store_path
        from olmo_store import OlmoStore

        nodata_dims = olmo_nodata_dims(args.embedding, args.run)
        fixed_cache = args.chunk_cache_gb is not None
        dc = OlmoStore(
            spec["apply_years"],
            olmo_store_path(),
            dims=nodata_dims,
            workers=args.read_threads,
            chunk_cache_bytes=int(args.chunk_cache_gb * (1 << 30)) if fixed_cache else 0,
        )
        if nodata_dims != N_DIMS[args.embedding]:
            dc = PrefixReader(dc, N_DIMS[args.embedding])
        if not dc.complete:  # only with COMPASS_OLMO_ALLOW_INCOMPLETE=1
            log(f"WARNING: incomplete OlmoEarth mirror: {dc.mirror_problems[:3]}")
        old_fp = manifest.get("olmo_mirror_fingerprint")
        if manifest.get("tiles") and old_fp not in (None, dc.fingerprint):
            raise SystemExit(
                f"{manifest_path}: tiles from mirror state {old_fp}, the mirror is now "
                f"{dc.fingerprint}; use a new --out or --overwrite"
            )
        manifest.update(
            {
                "embedding": args.embedding,
                "olmo_store": dc.source,
                "olmo_dims": dc.dims,
                "olmo_nodata_dims": nodata_dims,
                "olmo_mirror_fingerprint": dc.fingerprint,
                "olmo_mirror_complete": dc.complete,
                "read_threads": args.read_threads,
                "chunk_cache_gb": args.chunk_cache_gb,
                "grid": "the AEF tile grids (EPSG:4326); a pixel centre takes the OlmoEarth "
                "pixel of OlmoStore.extract_coords_multiyear (the zone-grid pixel that "
                "contains it, zone-seam retry, no neighbour substitution)",
                "nodata_rule": "nodata where any input year is unembedded (all zero: -128 in "
                "its olmo_nodata_dims bands, or no shard on disk)",
            }
        )
    manifest.setdefault("tiles", {})
    manifest.setdefault("skipped", {})
    cost_meta = {"embedding": args.embedding} if dense else {}
    cost = CostLog(
        job=args.job, head=head, config_key=spec["config_key"], input=spec["input"], **cost_meta
    )
    cost_path = out_dir / "cost_log.json"
    if cost_path.exists():
        cost.stages = json.loads(cost_path.read_text()).get("stages", [])
    log(
        f"job {args.job}: {spec['config_key']} on {spec['apply_years']}, t* {spec['t_star']:.3f} "
        f"(grid {spec['t_star_on_map_grid']:.2f}), matched {spec['t_matched']:.2f}, "
        f"{len(tiles)} tiles, n_jobs {n_jobs}"
    )
    t_job = time.time()
    done = 0
    for tile in tiles:
        if (
            not args.overwrite
            and (out_dir / f"prob_{tile}.tif").exists()
            and tile in manifest["tiles"]
            and not manifest["tiles"][tile].get("partial")
        ):
            log(f"  {tile}: present, skipped (--overwrite to redo)")
            continue
        log(f"{tile} ...")
        if dense:
            info = predict_tile_dense(
                tile,
                spec,
                pipe,
                out_dir,
                args.chunk,
                args.max_chunks,
                cost,
                dc,
                args.read_threads,
                N_DIMS[args.embedding],
                cache_auto=olmo and args.chunk_cache_gb is None,
            )
        else:
            info = predict_tile(tile, spec, pipe, out_dir, args.chunk, args.max_chunks, cost)
        if info is None:
            manifest["skipped"][tile] = "no AEF file for the grid" if dense else "missing AEF year"
        else:
            manifest["tiles"][tile] = info
            done += 1
            log(
                f"  {tile}: done in {info['wall_s']:.0f}s, coverage {info['coverage']:.3f}, "
                f"share at t* {info['share_at_t_star']:.3f}, at matched {info['share_at_matched']:.3f}"
            )
        manifest["last_update"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifest["wall_s_this_invocation"] = time.time() - t_job
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        cost.write(cost_path)
    log(
        f"job {args.job}: {done} tiles this invocation in {time.time() - t_job:.0f}s; "
        f"{len(manifest['tiles'])} tiles in the manifest, {len(manifest['skipped'])} skipped"
    )
    print(cost.summary(), flush=True)
    if dc is not None:
        dc.close()


if __name__ == "__main__":
    main()
