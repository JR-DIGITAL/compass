"""O4 margin counts: OlmoEarth v1.3 inference windows in the map AOI with and without the
48 px inference margin, per year.

Ai2 records per window whether it was run with a context margin in the provenance table
provenance/windows/<year>.parquet (column context_pixels, 0 or 48) of the public Source
Cooperative bucket s3://olmoearth/olmoearth-v1-3-embeddings/ (endpoint
https://data.source.coop, anonymous; read with obstore as in mirror_olmo.py). Windows
without the margin leave a faint seam on the 20.48 km window grid (o4_seam_fix.py,
OlmoEarth v1.3 technical report section 4.3).

Window selection, primary ("years", the paper macros rqMapOlmoMargin*): the windows of UTM
zones 29-31 (mirror_olmo.ZONES) whose footprint intersects the union of the AEF map tile boxes
(compass_common.aef_tile_bounds(), 44 entries, 43 distinct tiles; the map tiles of MapAoi_G),
i.e. the windows that cover the map tiles; 1,014 windows, the same set as the mirror's
(AOI polygons union tile boxes; the AOI lies inside the tiles).
Secondary ("years_bbox_secondary", no macro): the windows that intersect the bounding box of
those tiles, which also covers the corners outside any tile; 1,498 windows. This is the set
behind the 1,498-window counts of the O4 notes of 2026-11-07 (o4_seam_fix.py docstring).

Each parquet is downloaded once to --cache-dir (local disk) and its sha256, size, etag
and last-modified time are recorded; with --offline the cached copies are read and
the remote metadata is not refreshed. Output JSON: per-year window counts by
context_pixels, the selection box, and provenance (source, fetch date, script sha256,
git commit and dirty flag).

    uv run python scripts/o4_margin_counts.py \
        --out data/results/O4_margin/o4_margin_counts.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import compass_common as cc
import geopandas as gpd
from mirror_olmo import ENDPOINT, SOURCE, ZONES
from shapely.geometry import box

ROOT = Path(__file__).resolve().parent.parent
YEARS = tuple(range(2019, 2026))
MARGIN_PX = 48


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=20
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(years: tuple[int, ...], cache: Path, offline: bool) -> dict[int, dict]:
    """Download provenance/windows/<year>.parquet to `cache`; return per-year metadata."""
    cache.mkdir(parents=True, exist_ok=True)
    meta: dict[int, dict] = {}
    store = None
    if not offline:
        import obstore
        from obstore.store import S3Store

        store = S3Store.from_url(SOURCE, endpoint=ENDPOINT, skip_signature=True)
    for y in years:
        key = f"provenance/windows/{y}.parquet"
        path = cache / f"{y}.parquet"
        info: dict = {"key": key, "local_path": str(path)}
        if store is not None:
            res = obstore.get(store, key)
            m = res.meta
            path.write_bytes(bytes(res.bytes()))
            info.update(
                etag=m.get("e_tag"),
                last_modified=m["last_modified"].isoformat() if m.get("last_modified") else None,
                fetched=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        elif not path.exists():
            raise FileNotFoundError(f"--offline but {path} is missing")
        info.update(size=path.stat().st_size, sha256=_sha256(path))
        meta[y] = info
    return meta


def count(win: gpd.GeoDataFrame, area, y: int) -> dict:
    """Windows of `win` that intersect `area`, by context_pixels."""
    s = win[win.intersects(area)]
    if s["window_id"].duplicated().any():
        raise SystemExit(f"{y}: duplicate window_id in the selection")
    cp = s["context_pixels"].value_counts().to_dict()
    unexpected = set(cp) - {0, MARGIN_PX}
    if unexpected:
        raise SystemExit(f"{y}: unexpected context_pixels values {sorted(unexpected)}")
    n = len(s)
    n_none = int(cp.get(0, 0))
    return {
        "n_windows": n,
        "n_without_margin": n_none,
        "n_with_margin": int(cp.get(MARGIN_PX, 0)),
        "share_without_margin": round(n_none / n, 6) if n else None,
        "n_not_written": int((~s["written"]).sum()),
        "per_zone": {
            str(z): {
                "n": int((s["zone"] == z).sum()),
                "without": int(((s["zone"] == z) & (s["context_pixels"] == 0)).sum()),
            }
            for z in ZONES
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "data" / "olmo_provenance",
        help="local copies of the provenance parquets (default data/olmo_provenance)",
    )
    ap.add_argument("--offline", action="store_true", help="read the cached parquets only")
    args = ap.parse_args()

    started = datetime.now(UTC).isoformat(timespec="seconds")
    tiles = cc.aef_tile_bounds()
    bounds = gpd.GeoSeries([box(*b) for b in tiles.values()], crs=4326).total_bounds
    sel = box(*bounds)
    tile_union = gpd.GeoSeries([box(*b) for b in tiles.values()], crs=4326).union_all()
    meta = fetch(YEARS, args.cache_dir, args.offline)

    years: dict[str, dict] = {}  # tile union (primary)
    years_bbox: dict[str, dict] = {}  # bounding box (secondary)
    for y in YEARS:
        win = gpd.read_parquet(meta[y]["local_path"])
        win = win[win["zone"].isin(ZONES)]
        if win.crs is not None and win.crs.to_epsg() not in (None, 4326):
            win = win.to_crs(4326)  # OGC:CRS84 has no EPSG code and is lon/lat already
        years[str(y)] = u = count(win, tile_union, y)
        years_bbox[str(y)] = b = count(win, sel, y)
        n, n_none, n_with = u["n_windows"], u["n_without_margin"], u["n_with_margin"]
        print(
            f"{y}: {n} windows, {n_none} without margin, {n_with} with (bbox, secondary: "
            f"{b['n_windows']}, {b['n_without_margin']} without)",
            flush=True,
        )

    out = {
        "what": (
            "OlmoEarth v1.3 inference windows (UTM zones 29-31) that cover the AEF map tiles "
            "(intersect the union of the tile boxes), counted by context_pixels (0 = no "
            "inference margin, 48 = 48 px margin), per year; years_bbox_secondary: the same "
            "for the windows that intersect the bounding box of the tiles (no paper macro)"
        ),
        "source": SOURCE,
        "endpoint": ENDPOINT,
        "zones": list(ZONES),
        "selection": {
            "set": "tile_union",
            "rule": "window footprint intersects the union of compass_common.aef_tile_bounds()",
            "rule_bbox_secondary": "window footprint intersects the bbox of those tile boxes",
            "n_tile_entries": len(tiles),
            "n_tiles_distinct": len({tuple(b) for b in tiles.values()}),
            "bbox_wgs84": [float(v) for v in bounds],
        },
        "years": years,
        "years_bbox_secondary": years_bbox,
        "provenance": {
            "script": "scripts/o4_margin_counts.py",
            "script_sha256": _sha256(Path(__file__)),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--", "scripts/o4_margin_counts.py")),
            "started": started,
            "offline": bool(args.offline),
            "parquets": {str(y): meta[y] for y in YEARS},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
