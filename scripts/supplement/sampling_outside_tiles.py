"""R14: ForTy forest and WorldCover training rows outside the AEF map tiles, per product.

The ForTy forest and WorldCover candidates are drawn in the study bounding box inside the two
countries. AEF reads them from its tile files only, so points outside the 44 AEF tiles get no
embedding and drop out; the TESSERA and OlmoEarth readers are not limited to the AEF tiles
(compass_embeddings.PixelStoreReader.points, paper Table E "No tile routing for points"). This
script counts, for the GH base runs (XGBoost 2019-2021, galamsey dropped), the training rows of
the two sources whose 2 km square (unit id 'source:blk_i_j', centre ((i + 0.5) BLOCK_DEG,
(j + 0.5) BLOCK_DEG), as x5_distance.block_centres) is centred outside every AEF tile box
(compass_common.aef_tile_bounds, the boxes the readers route on).

Rows: the training rows of the run's dataset cache (`units.npy`, `sources.npy`; the cache is
stored uncompressed, only these two members are read). The cache rows are those after the
build's cross-source buffer; the run's class drop (galamsey) touches no forest or WorldCover
row, so these are the rows the base model was fitted on. Checked: per source, the cache row
count equals build_info.cross_source_buffer px_before - px_dropped of the run config.

A square straddling a tile edge counts by its centre, so AEF shows a small share "outside".

    uv run python scripts/supplement/sampling_outside_tiles.py [--out DIR]

Writes <out>/outside_tiles.json (default <results_root>/R14_outside_tiles). The dataset
caches are found under --cache-dir/<product>/<cache name> (default: data_paths key
dataset_cache_dir), else at the path the run config records (through cc.remap_path).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402

RESULTS = cc.RESULTS_ROOT
RUNS = {  # results_v2_sources.yaml run_configs (the GH base runs behind GS)
    "aef": "h200_gh/runs/aef/yrwindow_20261101_054601_drop-galamsey",
    "tessera": "h200_gh/runs/tessera/yrwindow_20261101_054822_drop-galamsey",
    "olmo": "h200_gh/runs/olmo/yrwindow_20261101_070058_drop-galamsey",
}
# The run configs name the cache path on the machine that built it; the same file (same
# name) is looked up under CACHE_DIR/<product>/ when CACHE_DIR is set.
CACHE_DIR = cc.DATASET_CACHE_ROOT
SOURCES = ("forest", "worldcover")
RSS_LIMIT_GIB = 24.0


def rss_guard(limit_gib: float) -> None:
    """Exit the process when VmRSS passes limit_gib (a systemd MemoryMax was not enforced on
    the machine that ran this)."""

    def watch() -> None:
        while True:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        gib = int(line.split()[1]) / 2**20
                        if gib > limit_gib:
                            print(f"RSS {gib:.1f} GiB > {limit_gib} GiB, abort", flush=True)
                            os._exit(3)
            time.sleep(1.0)

    threading.Thread(target=watch, daemon=True).start()


def peak_rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_describe() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def block_centres(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """lon, lat of 'source:blk_i_j' keys (x5_distance.block_centres)."""
    lon = np.empty(len(ids))
    lat = np.empty(len(ids))
    for n, k in enumerate(ids.tolist()):
        _, i, j = k.split(":")[1].rsplit("_", 2)
        lon[n] = (int(i) + 0.5) * cc.BLOCK_DEG
        lat[n] = (int(j) + 0.5) * cc.BLOCK_DEG
    return lon, lat


def inside_any(lon: np.ndarray, lat: np.ndarray, boxes: dict) -> np.ndarray:
    inside = np.zeros(len(lon), dtype=bool)
    for left, bottom, right, top in boxes.values():
        inside |= (lon >= left) & (lon <= right) & (lat >= bottom) & (lat <= top)
    return inside


def sha256sums_entry(cache: Path) -> str | None:
    p = cache.parent / "SHA256SUMS"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == cache.name:
            return parts[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=RESULTS / "R14_outside_tiles")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="<dir>/<product>/<cache>")
    args = ap.parse_args()
    rss_guard(RSS_LIMIT_GIB)
    t0 = time.time()

    boxes = cc.aef_tile_bounds()
    if len(boxes) != len(cc.AEF_TILES):
        raise SystemExit(f"{len(boxes)} tile boxes for {len(cc.AEF_TILES)} AEF_TILES")
    out: dict = {
        "what": "ForTy forest and WorldCover training rows of the GH base runs in 2 km squares "
        "centred outside every AEF tile box",
        "products": {},
    }
    prov_runs, prov_caches = {}, {}
    for prod, run_rel in RUNS.items():
        tp = time.time()
        rc_path = RESULTS / run_rel / "run_config.json"
        rc = json.loads(rc_path.read_text())
        cache = (
            args.cache_dir / prod / Path(rc["dataset_cache"]).name
            if args.cache_dir is not None
            else cc.remap_path(rc["dataset_cache"])
        )
        if not cache.exists():
            raise SystemExit(f"{cache} missing (run config names {rc['dataset_cache']})")
        st = cache.stat()
        prov_runs[prod] = str(rc_path)
        prov_caches[prod] = {
            "path": str(cache),
            "run_config_dataset_cache": rc["dataset_cache"],
            "size_bytes": st.st_size,
            "mtime": dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "sha256_from_SHA256SUMS": sha256sums_entry(cache),
        }
        with zipfile.ZipFile(cache) as z:
            units = np.load(io.BytesIO(z.read("units.npy")), allow_pickle=True)
            sources = np.load(io.BytesIO(z.read("sources.npy")), allow_pickle=True)
        if len(units) != len(sources):
            raise SystemExit(f"{cache}: units and sources differ in length")
        buf = rc["build_info"]["cross_source_buffer"]["per_source"]
        res = {"n_rows_cache": len(units)}
        for src in SOURCES:
            m = sources == src
            n_rows = int(m.sum())
            expect = buf[src]["px_before"] - buf[src]["px_dropped"]
            if n_rows != expect:
                raise SystemExit(f"{prod} {src}: {n_rows} cache rows, run config says {expect}")
            uniq, cnt = np.unique(units[m].astype(str), return_counts=True)
            lon, lat = block_centres(uniq)
            outside = ~inside_any(lon, lat, boxes)
            n_out = int(cnt[outside].sum())
            res[src] = {
                "rows": n_rows,
                "rows_outside": n_out,
                "share_rows_outside": n_out / n_rows,
                "squares": len(uniq),
                "squares_outside": int(outside.sum()),
                "share_squares_outside": float(outside.mean()),
            }
        res["seconds"] = round(time.time() - tp, 1)
        out["products"][prod] = res
        del units, sources
        print(prod, json.dumps(res), flush=True)

    out["provenance"] = {
        "script": "scripts/supplement/sampling_outside_tiles.py",
        "script_sha256": sha256_file(Path(__file__)),
        "git_describe": git_describe(),
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "host": os.uname().nodename,
        "run_configs": prov_runs,
        "caches": prov_caches,
        "tile_list": {
            "source": "compass_common.AEF_TILES; boxes from compass_common.aef_tile_bounds() "
            "(bounds of each tile's first available AEF GeoTIFF)",
            "n_tiles": len(boxes),
            "tiles": list(boxes),
            "aef_dirs": [str(d) for d in cc.AEF_DIRS],
        },
        "block_deg": cc.BLOCK_DEG,
        "seconds": round(time.time() - t0, 1),
        "peak_rss_gib": round(peak_rss_gib(), 2),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out / "outside_tiles.json"
    f.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
