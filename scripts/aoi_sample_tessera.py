"""TESSERA (or OlmoEarth v1.3) AOI sample at exactly the pixels of the AEF AOI sample (spec
`protocol.matched_area.sample`), so matched-area evaluation of TESSERA models
(rq1_eval.py --aoi-sample) uses the same AOI pixels as AEF.

--embedding olmo / olmo64 reads OlmoEarth v1.3 (128 dims / the 64-dim prefix) through
compass_embeddings.OlmoReader.points (the pixel containing each lon/lat on the native UTM
grid, int8 dequantised, zeros for nodata) with the same rows, keys and side JSON; default
output data/results/aoi_sample_<embedding>_2019-2025.npz. The side JSON adds, for
OlmoEarth, the point-years in shards not on disk, the seam-retry counts per year, the
mirror fingerprint, and `hi_band_nodata_px_per_year`: pixel-years whose bands 0-63 are
valid but bands 64-127 hold -128. olmo64 decides nodata on bands 0-63 only, olmo on all
128, so this count is exactly where the two unit sets differ ('olmo64_unit_set_equals_olmo'
is true when it is zero everywhere); for olmo64 the store reads all 128 bands to count it
(twice the bytes) and returns the prefix, bit-identical to a 64-band read.

The AEF sample (scripts/aoi_sample.py) holds AEF pixel centres (lon, lat), with tile, row
and col on the AEF tile grids. This script reads TESSERA v1.1 dClimate for every year at
those lon/lat through the reader the sweep uses (compass_embeddings.TesseraReader.points,
DclimateReader.extract_coords_multiyear: nearest native 10 m pixel, search_px=0, NaN to
0), keeping the row order and copying lon, lat, tile, row, col and years unchanged.

Output (`--out`, default data/results/aoi_sample_tessera_2019-2025.npz), no pickles:
    embeddings (M, n_years, 128) float32: the de-quantised values, exactly what the
        TESSERA dataset cache holds and the models were trained on (rq1_eval's AoiSample
        and predict() cast to float32, so no other dtype reproduces training inputs);
        zeros where dClimate left the pixel unembedded
    years, lon, lat, tile, row, col: copied from the AEF sample (rows selected by
        --limit only); source_index (M,) int64: the row in the AEF sample
and `<out stem>.json` with per-year embedded counts, the count embedded in every year,
per-tile shares, the AEF sample's sha256, the store, git hash and elapsed time.
rq1_eval's AoiSample keeps a pixel only when no year is all zero, i.e. pixels embedded in
every year (for TESSERA, the dClimate gaps drop out of the matched-area sample).

Usage
    uv run python scripts/aoi_sample_tessera.py --limit 5000 --out <scratch>/aoi_t.npz
    uv run python scripts/aoi_sample_tessera.py   # the full sample
    uv run python scripts/aoi_sample_tessera.py --embedding olmo \
        --from-sample <main checkout>/data/results/aoi_sample_aef_2019-2025.npz
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import compass_common as cc
import compass_embeddings as ce
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FROM = ROOT / "data" / "results" / "aoi_sample_aef_2019-2025.npz"
DEFAULT_OUT = ROOT / "data" / "results" / "aoi_sample_tessera_2019-2025.npz"


def default_out(embedding: str) -> Path:
    return ROOT / "data" / "results" / f"aoi_sample_{embedding}_2019-2025.npz"


COPY_KEYS = ("lon", "lat", "tile", "row", "col")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_hash() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def subset_rows(n: int, limit: int | None) -> np.ndarray:
    """All rows, or `limit` rows evenly spaced over the sample (row order kept, so every
    tile is represented and the timing reflects scattered reads)."""
    if limit is None or limit >= n:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, limit).round().astype(np.int64))


def build(reader, src: dict, rows: np.ndarray, batch: int) -> tuple[np.ndarray, dict]:
    """(embeddings (M, T, D) float32, per-batch timing) read at src lon/lat[rows]."""
    lon, lat = src["lon"][rows], src["lat"][rows]
    emb = np.zeros((len(rows), len(reader.years), reader.n_dims), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        emb[s:e] = reader.points(lon[s:e], lat[s:e])
        dt = time.time() - t0
        _log(f"  {e:,}/{len(rows):,} px, {dt:.0f} s, {e * len(reader.years) / dt:.0f} px-years/s")
    return emb, {"read_seconds": round(time.time() - t0, 1)}


def summarise(emb: np.ndarray, years: list[int], tiles: np.ndarray) -> dict:
    embedded = ~np.all(emb == 0, axis=2)  # (M, T)
    all_years = embedded.all(axis=1)
    per_tile = {}
    for t in sorted(set(tiles.tolist())):
        m = tiles == t
        per_tile[t] = {
            "n": int(m.sum()),
            "share_all_years": float(all_years[m].mean()),
            "share_per_year": {str(y): float(embedded[m, i].mean()) for i, y in enumerate(years)},
        }
    return {
        "n_samples": len(emb),
        "embedded_per_year": {str(y): int(embedded[:, i].sum()) for i, y in enumerate(years)},
        "embedded_all_years": int(all_years.sum()),
        "share_all_years": float(all_years.mean()) if len(emb) else None,
        "share_per_year": {
            str(y): float(embedded[:, i].mean()) if len(emb) else None for i, y in enumerate(years)
        },
        "per_tile": per_tile,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--embedding", choices=["tessera", "olmo", "olmo64"], default="tessera")
    p.add_argument("--from-sample", type=Path, default=DEFAULT_FROM)
    p.add_argument(
        "--out", type=Path, default=None, help="default data/results/aoi_sample_<emb>_2019-2025.npz"
    )
    p.add_argument("--years", type=int, nargs="*", default=None, help="default: the sample's")
    p.add_argument("--limit", type=int, default=None, help="evenly spaced subset of rows")
    p.add_argument("--batch", type=int, default=50_000, help="points per read call")
    args = p.parse_args(argv)
    out = args.out or default_out(args.embedding)
    if args.limit is not None and args.out is None:
        raise SystemExit("--limit writes a partial sample: give --out explicitly")

    t_start = time.time()
    with np.load(args.from_sample, allow_pickle=False) as z:
        src = {k: z[k] for k in (*COPY_KEYS, "years")}
    years = list(args.years) if args.years else [int(y) for y in src["years"]]
    if args.years and not set(years) <= {int(y) for y in src["years"]}:
        raise SystemExit(f"--years {years} not all in the source sample {src['years']}")
    rows = subset_rows(len(src["lon"]), args.limit)
    _log(f"source {args.from_sample} ({len(src['lon']):,} px), reading {len(rows):,} for {years}")
    if args.embedding == "tessera":
        reader = ce.TesseraReader(years)
    elif args.embedding == "olmo64":
        from olmo_store import OlmoStore

        backend = OlmoStore(sorted(years), ce.olmo_store_path(), dims=64, count_hi_nodata=True)
        reader = ce.OlmoReader(years, dims=64, backend=backend)
    else:
        reader = ce.open_reader(args.embedding, years)
    emb, timing = build(reader, src, rows, args.batch)
    elapsed = time.time() - t_start
    extra = {}
    if args.embedding == "tessera":
        extra["fast_point_reads"] = bool(getattr(reader._dc, "fast", False))
    else:
        store = reader._dc
        extra["absent_shard_px_per_year"] = {str(y): n for y, n in store.absent_px.items()}
        extra["seam_fallback_px_per_year"] = {str(y): n for y, n in store.seam_fallback_px.items()}
        extra["shard_files_per_year_zone"] = {
            str(y): {str(z): n for z, n in per.items()} for y, per in store.inventory.items()
        }
        extra["mirror_fingerprint"] = store.fingerprint
        extra["mirror_complete"] = store.complete
        hi = {str(y): n for y, n in store.hi_nodata_px.items()}
        extra["hi_band_nodata_px_per_year"] = hi
        extra["olmo64_unit_set_equals_olmo"] = not any(hi.values())
        if any(hi.values()):
            _log(f"  WARNING: bands 0-63 valid but 64-127 nodata in {hi} pixel-years")
        reader.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: src[k][rows] for k in COPY_KEYS}
    np.savez(
        out,
        embeddings=emb,
        years=np.asarray(years, dtype=np.int32),
        source_index=rows,
        **arrays,
    )
    meta = {
        "embedding": args.embedding,
        "n_dims": reader.n_dims,
        "dtype": "float32 de-quantised, zeros = unembedded",
        "years": years,
        "store": str(reader.source),
        **extra,
        "from_sample": str(args.from_sample),
        "from_sample_sha256": cc.file_sha256(args.from_sample),
        "limit": args.limit,
        "n_source": len(src["lon"]),
        "git_hash": _git_hash(),
        "elapsed_seconds": round(elapsed, 1),
        **timing,
        **summarise(emb, years, arrays["tile"]),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    _log(
        f"wrote {out} ({len(rows):,} px, {meta['share_all_years']:.1%} embedded in every year) "
        f"in {elapsed:.0f} s"
    )


if __name__ == "__main__":
    main()
