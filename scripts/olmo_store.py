"""OlmoEarth v1.3 annual embeddings from the local mirror of the Source Cooperative store.

The store (scripts/mirror_olmo.py copies it byte for byte) is one Zarr v3 group per UTM
zone, embeddings.zarr/utmNN/embeddings, axes (time, band, y, x): time 2017..2025 (the
zone's `time` array), 128 int8 bands, the zone's northern UTM CRS (EPSG:326NN) at 10 m.
Georeferencing, read from each zone's attributes and checked on open: spatial:transform
(10, 0, 0, 0, -10, 9502720) is the pixel-EDGE affine (spatial:registration "pixel"); the
`x`/`y` coordinate arrays hold pixel CENTRES (x[0] = 5, y[0] = 9502715, y descending).
A point (x, y) lies in col = floor(x / 10), row = floor((9502720 - y) / 10); a pixel's
centre is (10 col + 5, 9502720 - 10 row - 5). Shards are 1 x 128 x 2048 x 2048 (one
year, one 20.48 km window; the provenance window (row, col) is the shard index), inner
chunks 1 x 64 x 256 x 256 under zstd, so the 64-dim prefix (Matryoshka) is one chunk
and the full 128 dims two.

Values: q = -128 is nodata, otherwise x = sign(q) (|q| / 127.5)^2 (the store's
geoemb:quantization), computed in float32 exactly as the dataset README does. The store
writes nodata for a whole pixel-year (all bands); the reader zeroes the whole vector if
any of the bands it read is -128, so compass_embeddings.embedded_mask sees an unembedded
pixel-year as all zeros. A shard file absent from the mirror (a window Ai2 has not
published, or with allow_incomplete a shard not mirrored yet) reads as nodata and is
counted in `absent_px`; so is a point whose zone directory is not in the mirror.

Mirror completeness: on open, the shard files on disk are compared, per requested year
and zone, against the shard list of <store>/mirror_manifest.json (scripts/mirror_olmo.py;
the union over its runs of years[year].expected, or of the etags keys in manifests
written before 'expected' existed; dry runs ignored). A year missing from the manifest,
a missing manifest, or any expected shard missing (or of the wrong size) is an error
unless allow_incomplete=True or env COMPASS_OLMO_ALLOW_INCOMPLETE=1 (smoke tests). Windows
Ai2 has not published (manifest 'absent') are not expected. `fingerprint` (also
mirror_fingerprint()) hashes the sorted shard keys and sizes on disk for the requested
years and zones; the sweep puts it into the dataset cache key, so a cache built on a
different mirror state is never reused.

Zones: a point goes to the zone of its longitude (int((lon + 180) // 6) + 1, the
README's rule). Ai2 computes every 2048 px window that touches a zone's wedge in full, so
the windows across a seam exist in both zones (checked at -6 and 0 deg near 6.5 N: both
zones hold values for 400 m either side of the seam). A point within SEAM_DEGREES of a
seam whose home-zone vector is nodata in a year is retried in the neighbour zone (the
TESSERA reader's seam rule); such values are counted in `seam_fallback_px`. The retry
needs the home-zone shard on disk: a point whose home shard is absent stays nodata and
counts in `absent_px` (the neighbour zone must not hide a missing shard).

When 128 bands are read (dims=128, or dims=64 with count_hi_nodata=True, which reads both
band chunks but returns and decides nodata on the prefix only), `hi_nodata_px` counts the
pixel-years whose bands 0-63 are valid but bands 64-127 hold -128: the pixel-years where
'olmo' (unembedded) and 'olmo64' (embedded) disagree on the unit set.

Reads (no zarr in the read path): the needed inner chunks of each (zone, year) are found
from the points' pixel indices, grouped into contiguous byte ranges of the shard files
(tessera_dclimate.ShardChunkReader.plan_runs: shard index once per shard, os.pread per
range) and decoded on a thread pool (COMPASS_OLMO_WORKERS, default 16); each chunk is
read once however many points fall in it. tests/test_olmo_reader.py checks the values
against zarr's own reads of a synthetic store.

Dense reads (c2_maps.py --embedding olmo / olmo64): extract_coords_dense takes the points
of one map window and returns what extract_coords_multiyear returns, through the same
read_int8, with each point projected once per zone for all years and, with
chunk_cache_bytes > 0, the decoded chunks of the window's last chunk column and last chunk
row kept in a first-in first-out cache (ChunkCache) for the window to its right and the
window below. io_stats and close_files serve the map loop as
DclimateReader's do.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import compass_common as cc
import numpy as np
import pyproj
import rasterio.transform
import rasterio.windows
import shapely.ops
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds
from tessera_dclimate import MAX_GAP, MAX_RUN, ShardChunkReader

_log = cc._log

NODATA = -128
BAND_CHUNK = 64  # bands per inner chunk; also the Matryoshka prefix width
SEAM_DEGREES = 0.05  # neighbour-zone retry band either side of a zone seam (~5.5 km)
WORKERS = int(os.environ.get("COMPASS_OLMO_WORKERS", "16"))
ALLOW_INCOMPLETE_ENV = "COMPASS_OLMO_ALLOW_INCOMPLETE"
MANIFEST_NAME = "mirror_manifest.json"
FIRST_YEAR = 2017  # time index 0 of the published store (manifest keys use the index)
# The published layout: shards (1, 128, 2048, 2048), inner chunks (1, 64, 256, 256).
# Checked loosely (one year per chunk, all 128 bands per shard, 64 per inner chunk) so the
# tests can use small shards.


def dequantize_lut() -> np.ndarray:
    """(256,) float32: the dequantised value of q at index q + 128 (index 0, q = -128, is 0).
    Same float32 operations as the README's dequantize(), so the values are bit-identical."""
    q = np.arange(-128, 128, dtype=np.int16).astype(np.float32)
    v = ((np.abs(q) / 127.5) ** 2.0 * np.sign(q)).astype(np.float32)
    v[0] = 0.0
    return v


_LUT = dequantize_lut()


def dequantize(q: np.ndarray) -> np.ndarray:
    """int8 (..., D) -> float32 (..., D); a vector with any -128 becomes all zeros."""
    q = np.asarray(q, dtype=np.int8)
    out = _LUT[q.astype(np.int16) + 128]
    out[(q == NODATA).any(axis=-1)] = 0.0
    return out


def zone_for_lon(lon: np.ndarray) -> np.ndarray:
    return np.clip(np.floor((np.asarray(lon, float) + 180) / 6).astype(np.int64) + 1, 1, 60)


def _store_root(store: str | Path) -> Path:
    root = Path(store)
    return root / "embeddings.zarr" if (root / "embeddings.zarr").is_dir() else root


def _zone_dirs(root: Path) -> dict[int, Path]:
    return {
        int(p.name[3:]): p
        for p in sorted(root.iterdir())
        if p.name.startswith("utm") and p.name[3:].isdigit() and (p / "zarr.json").is_file()
    }


def local_shards(
    root: Path, years: list[int], zones: tuple[int, ...] | None = None
) -> dict[str, int]:
    """{manifest-style key: size} of the shard files on disk for `years` (time index
    year - FIRST_YEAR), e.g. 'embeddings.zarr/utm30/embeddings/c/2/0/420/8'. Temp files
    (.part) are not shards."""
    out = {}
    for zone, zdir in _zone_dirs(root).items():
        if zones is not None and zone not in zones:
            continue
        for y in years:
            d = zdir / "embeddings" / "c" / str(y - FIRST_YEAR) / "0"
            if not d.is_dir():
                continue
            for r in d.iterdir():
                if not (r.is_dir() and r.name.isdigit()):
                    continue
                for c in r.iterdir():
                    if c.name.isdigit():
                        out[f"embeddings.zarr/{c.relative_to(root)}"] = c.stat().st_size
    return out


def mirror_fingerprint(
    store: str | Path, years: list[int], zones: tuple[int, ...] | None = None
) -> str:
    """12 hex chars of sha256 over the sorted 'key size' lines of local_shards: changes
    when a shard of these years is added, removed or rewritten with another size."""
    return _fingerprint(local_shards(_store_root(store), sorted(years), zones))


def _fingerprint(shards: dict[str, int]) -> str:
    text = "\n".join(f"{k} {v}" for k, v in sorted(shards.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def expected_shards(manifest: dict, year: int) -> dict[str, int | None] | None:
    """{key: size or None} of the shards the mirror runs listed for `year` (the union over
    the non-dry runs; 'expected' {key: size} since 2026-10-22, else the keys of 'etags',
    sizes unknown); None if no run lists the year."""
    out: dict[str, int | None] | None = None
    for run in manifest.get("runs", []):
        if run.get("dry_run"):
            continue
        entry = (run.get("years") or {}).get(str(year))
        if entry is None:
            continue
        out = {} if out is None else out
        exp = entry.get("expected")
        if exp is None:
            exp = dict.fromkeys(entry.get("etags") or {})
        for k, v in exp.items():
            if out.get(k) is None:
                out[k] = v
    return out


def _key_zone(key: str) -> int:
    return int(key.split("/")[1][3:])  # embeddings.zarr/utmNN/...


def check_mirror(
    root: Path,
    years: list[int],
    zones: tuple[int, ...] | None = None,
    have: dict[str, int] | None = None,
) -> list[str]:
    """Problems of the mirror against its manifest for `years` (and `zones`): one line per
    year missing from the manifest, per missing or wrong-size shard; [] when complete.
    have: local_shards(root, years, zones) when the caller has it already."""
    path = root.parent / MANIFEST_NAME
    if not path.is_file():
        return [f"no {MANIFEST_NAME} next to {root}"]
    manifest = json.loads(path.read_text())
    if have is None:
        have = local_shards(root, years, zones)
    problems = []
    for y in years:
        exp = expected_shards(manifest, y)
        if exp is None:
            problems.append(f"{y}: not in {path} (year not mirrored yet)")
            continue
        for key, size in sorted(exp.items()):
            if zones is not None and _key_zone(key) not in zones:
                continue
            if key not in have:
                problems.append(f"{y}: missing {key}")
            elif size is not None and have[key] != size:
                problems.append(f"{y}: {key} has {have[key]} bytes, manifest {size}")
    return problems


class ChunkCache:
    """Decoded inner chunks {(zone, t, band chunk, ky, kx): (1, 64, cy, cx) int8}, at most
    max_bytes, thread-safe, oldest put evicted first (a hit does not refresh an entry).
    Used by the dense reads only (extract_coords_dense): map windows go row by row, left
    to right, and a window shares its last chunk column with the window to its right and
    its last chunk row with the window below, so only those are put; they must survive
    one row of windows (see c2_maps.olmo_cache_bytes for the size)."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self._d: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.nbytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> np.ndarray | None:
        with self._lock:
            arr = self._d.get(key)
            if arr is None:
                self.misses += 1
                return None
            self.hits += 1
            return arr

    def put(self, key: tuple, arr: np.ndarray) -> None:
        if arr.nbytes > self.max_bytes:
            return
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self.nbytes -= old.nbytes
            self._d[key] = arr
            self.nbytes += arr.nbytes
            while self.nbytes > self.max_bytes:
                _, ev = self._d.popitem(last=False)
                self.nbytes -= ev.nbytes

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.nbytes = 0


class _Zone:
    """One zone group of the store: grid, CRS, time axis and the shard chunk reader."""

    def __init__(self, root: Path, zone: int) -> None:
        self.zone = zone
        self.dir = root / f"utm{zone:02d}"
        attrs = json.loads((self.dir / "zarr.json").read_text())["attributes"]
        a, b, c, d, e, f = attrs["spatial:transform"]
        if attrs.get("spatial:registration", "pixel") != "pixel" or b or d or a <= 0 or e >= 0:
            raise ValueError(f"{self.dir}: unexpected grid {attrs['spatial:transform']}")
        self.res, self.x0, self.y0 = float(a), float(c), float(f)
        if abs(e) != a:
            raise ValueError(f"{self.dir}: non-square pixels")
        self.crs = attrs["proj:code"]
        self.tf = rasterio.transform.Affine(a, 0.0, c, 0.0, e, f)  # pixel edges
        self.reader = ShardChunkReader(self.dir / "embeddings")
        r = self.reader
        ok = r.shard[:2] == (1, 128) and r.inner[:2] == (1, BAND_CHUNK) and r.fill == NODATA
        ok &= all(s % i == 0 for s, i in zip(r.shard, r.inner, strict=True))
        if not ok:
            raise ValueError(f"{self.dir}: unexpected layout {r.shard} / {r.inner} / {r.fill}")
        if r.dtype != np.dtype("int8"):
            raise ValueError(f"{self.dir}: dtype {r.dtype}")
        self.height, self.width = r.shape[2], r.shape[3]
        self.years = [int(t) for t in self._time()]
        self.n_cx = self.width // r.inner[3]
        self.to_utm = pyproj.Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self.to_wgs = pyproj.Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    def _time(self) -> np.ndarray:
        import zarr  # metadata only (9 values); the embeddings never go through zarr

        return np.asarray(zarr.open_array(self.dir / "time", mode="r")[:])

    def pixel_index(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) of the pixels containing the WGS84 points; -1 outside the array."""
        x, y = self.to_utm.transform(np.asarray(lon, float), np.asarray(lat, float))
        col = np.floor((np.asarray(x) - self.x0) / self.res)
        row = np.floor((self.y0 - np.asarray(y)) / self.res)
        ok = np.isfinite(col) & np.isfinite(row)
        ok &= (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        row = np.where(ok, row, -1).astype(np.int64)
        col = np.where(ok, col, -1).astype(np.int64)
        return row, col

    def shard_count(self, t: int) -> int:
        d = self.reader.dir / "c" / str(t) / "0"
        if not d.is_dir():
            return 0
        return sum(1 for r in d.iterdir() if r.is_dir() for c in r.iterdir() if c.name.isdigit())


class OlmoStore:
    """Backend of compass_embeddings.OlmoReader: extract_coords_multiyear (points ->
    (N, T, dims) float32, zeros = nodata) and _polygon_pixels (native pixel centres inside
    a polygon), the interface TesseraReader's batching, routing and cap machinery uses."""

    def __init__(
        self,
        years: list[int],
        store: str | Path,
        dims: int = 128,
        zones: tuple[int, ...] | None = None,
        workers: int | None = None,
        verbose: bool = True,
        allow_incomplete: bool | None = None,
        count_hi_nodata: bool = False,
        chunk_cache_bytes: int = 0,
    ) -> None:
        if dims not in (64, 128):
            raise ValueError(f"dims must be 64 or 128, got {dims}")
        self.root = _store_root(store)
        if not (self.root / "zarr.json").is_file():
            raise FileNotFoundError(f"{self.root}: no Zarr store (zarr.json missing)")
        self.years = list(years)
        self.dims = int(dims)
        # Bands read: the prefix only, or all 128 (dims=128, or the hi-band nodata count).
        self.read_dims = 128 if (count_hi_nodata or self.dims == 128) else self.dims
        self.n_band_chunks = self.read_dims // BAND_CHUNK
        if allow_incomplete is None:
            allow_incomplete = os.environ.get(ALLOW_INCOMPLETE_ENV, "") not in ("", "0")
        self.zone_ids = [z for z in _zone_dirs(self.root) if zones is None or z in zones]
        zsel = tuple(zones) if zones is not None else None
        have = local_shards(self.root, self.years, zsel)
        self.mirror_problems = check_mirror(self.root, self.years, zsel, have)
        self.complete = not self.mirror_problems
        if self.mirror_problems and not allow_incomplete:
            shown = "\n  ".join(self.mirror_problems[:20])
            more = len(self.mirror_problems) - 20
            raise RuntimeError(
                f"OlmoEarth mirror {self.root} is incomplete for {self.years}:\n  {shown}"
                + (f"\n  ... and {more} more" if more > 0 else "")
                + f"\nFinish scripts/mirror_olmo.py, or pass allow_incomplete=True / set "
                f"{ALLOW_INCOMPLETE_ENV}=1 to read absent shards as unembedded."
            )
        self.fingerprint = _fingerprint(have)
        self.shards = have  # {manifest-style key: size} on disk for these years and zones
        self._zones: dict[int, _Zone] = {z: _Zone(self.root, z) for z in self.zone_ids}
        for z in self._zones.values():
            missing = [y for y in self.years if y not in z.years]
            if missing:
                raise ValueError(f"utm{z.zone:02d} has no time step for {missing} ({z.years})")
        self.source = f"{self.root} (OlmoEarth v1.3, {self.dims} dims)"
        self._workers = int(workers or WORKERS)
        self._pool = ThreadPoolExecutor(max_workers=self._workers)
        # Decoded-chunk LRU of the dense reads (0: off, as for the sweep's point reads).
        self._cache = ChunkCache(chunk_cache_bytes) if chunk_cache_bytes > 0 else None
        self.absent_px = dict.fromkeys(self.years, 0)  # point-years in an absent shard
        self.seam_fallback_px = dict.fromkeys(self.years, 0)
        # point-years with bands 0-63 valid and -128 in 64-127 (only counted on 128 bands)
        self.hi_nodata_px = dict.fromkeys(self.years, 0) if self.read_dims == 128 else None
        self.inventory = {
            y: {z.zone: z.shard_count(z.years.index(y)) for z in self._zones.values()}
            for y in self.years
        }
        if verbose:
            _log(
                f"  OlmoStore: {self.source}, zones {self.zone_ids}, years {self.years}, "
                f"mirror fingerprint {self.fingerprint}"
            )
            if self.mirror_problems:
                _log(
                    f"    WARNING: incomplete mirror ({len(self.mirror_problems)} problems, "
                    f"first: {self.mirror_problems[0]}); absent shards read as unembedded"
                )
            for y, per in self.inventory.items():
                note = "" if sum(per.values()) else " (no shards: reads as unembedded)"
                _log(f"    {y}: shard files per zone {per}{note}")

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for z in self._zones.values():
            z.reader.close()

    # ------------------------------------------------------------------------------------
    # point reads
    # ------------------------------------------------------------------------------------

    def _read_zone_year(
        self, z: _Zone, t: int, row: np.ndarray, col: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """int8 (n, read_dims) at pixels (row, col) of time index t (all inside the array),
        and the (n,) bool mask of the pixels whose shard file is not on disk. With the
        chunk cache on, chunks found there are not read again, and the chunks read in the
        last chunk row or the last chunk column of this call's chunk block are kept."""
        out = np.full((len(row), self.read_dims), NODATA, dtype=np.int8)
        absent = np.zeros(len(row), dtype=bool)
        if not len(row):
            return out, absent
        cy, cx = z.reader.inner[2:]
        key = (row // cy) * z.n_cx + (col // cx)
        order = np.argsort(key, kind="stable")
        sk = key[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        bounds = np.r_[starts, len(sk)]
        ky, kx = np.divmod(sk[starts], z.n_cx)
        n_u = len(starts)
        idx = np.concatenate(
            [
                np.stack([np.full(n_u, t), np.full(n_u, b), ky, kx], axis=1)
                for b in range(self.n_band_chunks)
            ]
        )

        def put(k: int, chunk: np.ndarray) -> None:
            b, j = divmod(k, n_u)
            rows = order[bounds[j] : bounds[j + 1]]
            ly, lx = row[rows] - ky[j] * cy, col[rows] - kx[j] * cx
            out[rows, b * BAND_CHUNK : (b + 1) * BAND_CHUNK] = chunk[0][:, ly, lx].T

        cache = self._cache
        need = np.arange(len(idx))  # rows of idx to read from disk
        if cache is not None:
            keys = [(z.zone, *(int(v) for v in r)) for r in idx]
            hit = np.zeros(len(idx), dtype=bool)
            for k, key in enumerate(keys):
                arr = cache.get(key)
                if arr is not None:
                    put(k, arr)
                    hit[k] = True
            need = np.flatnonzero(~hit)
            rim = (ky == ky.max()) | (kx == kx.max())  # bottom row, right column
        runs, fill = z.reader.plan_runs(idx[need], max_gap=MAX_GAP, max_run=MAX_RUN)
        fill = need[fill]

        def task(run) -> None:
            for kk, chunk in z.reader.read_run(run):
                k = int(need[kk])
                put(k, chunk)
                if cache is not None and rim[k % n_u]:
                    cache.put(keys[k], chunk)

        runs.sort(key=lambda r: -r[2])  # largest first, so the pool does not end on one
        for f in [self._pool.submit(task, run) for run in runs]:
            f.result()
        # Points whose shard file is absent (not mirrored / not published); a written shard
        # may also omit an all-nodata chunk, which is nodata but not "absent".
        per_y, per_x = z.reader.per_shard[2:]
        for j in fill.tolist():
            if (
                j < n_u
                and z.reader._shard_index((t, 0, int(ky[j]) // per_y, int(kx[j]) // per_x)) is None
            ):
                absent[order[bounds[j] : bounds[j + 1]]] = True
        return out, absent

    def _read_points_year(
        self,
        zone: int,
        lon: np.ndarray,
        lat: np.ndarray,
        year: int,
        pix: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """int8 (n, read_dims) for WGS84 points read in one zone (nodata outside its
        array) and the (n,) mask of points with no shard on disk (all of them when the
        zone directory is not in the mirror). pix: their (row, col) in this zone, when
        the caller has projected them already (z.pixel_index of the same points)."""
        z = self._zones.get(zone)
        out = np.full((len(lon), self.read_dims), NODATA, dtype=np.int8)
        if z is None:
            return out, np.ones(len(lon), dtype=bool)
        row, col = pix if pix is not None else z.pixel_index(lon, lat)
        ok = row >= 0
        absent = np.zeros(len(lon), dtype=bool)
        vals, absent[ok] = self._read_zone_year(z, z.years.index(year), row[ok], col[ok])
        out[ok] = vals
        return out, absent

    def _pix(
        self, zone: int, lon: np.ndarray, lat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """(row, col) of the points in this zone's grid; None when the zone is not in the mirror."""
        z = self._zones.get(zone)
        return None if z is None else z.pixel_index(lon, lat)

    def read_int8(
        self, lon: np.ndarray, lat: np.ndarray, year: int, memo: dict | None = None
    ) -> np.ndarray:
        """int8 (N, dims) for one year: home zone by longitude, then the seam retry (only
        where the home shard is on disk). Nodata is decided on the first `dims` bands.
        memo: a dict kept by the caller across the years of the same points, holding
        their pixel indices per zone (home zone, and the neighbour zone of every point in
        the seam band), so each point is projected once per zone, not once per year."""
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        d = self.dims
        out = np.full((len(lon), self.read_dims), NODATA, dtype=np.int8)
        absent = np.zeros(len(lon), dtype=bool)
        finite = np.isfinite(lon) & np.isfinite(lat)
        zones = np.full(len(lon), -1, dtype=np.int64)
        zones[finite] = zone_for_lon(lon[finite])
        for zn in np.unique(zones[finite]):
            idx = np.flatnonzero(zones == zn)
            pix = None
            if memo is not None:
                if ("home", zn) not in memo:
                    memo[("home", zn)] = self._pix(int(zn), lon[idx], lat[idx])
                pix = memo[("home", zn)]
            out[idx], absent[idx] = self._read_points_year(int(zn), lon[idx], lat[idx], year, pix)
        self.absent_px[year] += int(absent.sum())
        # Neighbour zone for nodata points near a seam (west edge of the home wedge -> zone
        # - 1, east edge -> zone + 1), never for a point whose home shard is absent.
        nod = finite & ~absent & (out[:, :d] == NODATA).any(axis=1)
        if nod.any():
            frac = np.where(finite, (lon + 180) - (zones - 1) * 6.0, np.nan)
            for side, step in ((frac <= SEAM_DEGREES, -1), (frac >= 6.0 - SEAM_DEGREES, 1)):
                cand = nod & side
                for zn in np.unique(zones[cand]):
                    idx = np.flatnonzero(cand & (zones == zn))
                    pix = None
                    if memo is not None:
                        key = ("seam", zn, step)
                        if key not in memo:  # every point of this zone in the seam band
                            band = np.flatnonzero(finite & side & (zones == zn))
                            memo[key] = (band, self._pix(int(zn) + step, lon[band], lat[band]))
                        band, bpix = memo[key]
                        if bpix is not None:
                            pos = np.searchsorted(band, idx)
                            pix = (bpix[0][pos], bpix[1][pos])
                    vals, _ = self._read_points_year(int(zn) + step, lon[idx], lat[idx], year, pix)
                    good = ~(vals[:, :d] == NODATA).any(axis=1)
                    out[idx[good]] = vals[good]
                    self.seam_fallback_px[year] += int(good.sum())
        if self.hi_nodata_px is not None:
            lo_ok = ~(out[:, :BAND_CHUNK] == NODATA).any(axis=1)
            hi_bad = (out[:, BAND_CHUNK:] == NODATA).any(axis=1)
            self.hi_nodata_px[year] += int((lo_ok & hi_bad).sum())
        return out[:, :d]

    def extract_coords_multiyear(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """(N, T, dims) float32 for WGS84 lon/lat; zeros where a pixel-year is nodata."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) != len(ys):
            raise ValueError(f"{len(xs)} longitudes but {len(ys)} latitudes")
        out = np.zeros((len(xs), len(self.years), self.dims), dtype=np.float32)
        for ti, year in enumerate(self.years):
            before = self.absent_px[year]
            out[:, ti, :] = dequantize(self.read_int8(xs, ys, year))
            if (n := self.absent_px[year] - before) and len(xs):
                _log(f"    OlmoStore {year}: {n:,} of {len(xs):,} px in shards not on disk")
        return out

    # ------------------------------------------------------------------------------------
    # dense reads (map windows, c2_maps.py --embedding olmo / olmo64)
    # ------------------------------------------------------------------------------------

    def extract_coords_dense(
        self, xs: np.ndarray, ys: np.ndarray, workers: int | None = None
    ) -> np.ndarray:
        """extract_coords_multiyear for many points close together (a window of a map
        grid): the same (N, T, dims) float32, value for value. The rules are those of
        the point reads, by the same code (read_int8): home zone by longitude, the
        pixel containing the point (floor on the pixel-edge grid), the seam retry only
        where the home shard is on disk, a pixel-year with any -128 in the first `dims`
        bands all zero. What changes is the work: each point is projected once per zone
        for all years (read_int8's memo), and with the chunk cache on, the chunks of the
        window's last chunk row and column are kept for the next windows, so a chunk
        shared by two windows is read from disk once (ChunkCache). Reads go to the pool
        of the constructor's `workers` threads; `workers`, if given, must be that number
        (the pool is fixed). tests/test_olmo_reader.py checks it against
        extract_coords_multiyear across shard edges and a zone seam."""
        if workers is not None and int(workers) != self._workers:
            raise ValueError(
                f"this OlmoStore reads on {self._workers} threads (set in the constructor), "
                f"not {workers}"
            )
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) != len(ys):
            raise ValueError(f"{len(xs)} longitudes but {len(ys)} latitudes")
        out = np.zeros((len(xs), len(self.years), self.dims), dtype=np.float32)
        memo: dict = {}
        for ti, year in enumerate(self.years):
            out[:, ti, :] = dequantize(self.read_int8(xs, ys, year, memo))
        return out

    def io_stats(self) -> dict:
        """Bytes and pread calls of the shard reads so far (all zones), and the chunk
        cache's hits and misses (0 when it is off)."""
        rs = [z.reader for z in self._zones.values()]
        c = self._cache
        return {
            "bytes_read": int(sum(r.bytes_read for r in rs)),
            "n_preads": int(sum(r.n_preads for r in rs)),
            "cache_hits": c.hits if c else 0,
            "cache_misses": c.misses if c else 0,
        }

    def set_chunk_cache(self, max_bytes: int) -> None:
        """Turn the dense reads' chunk cache on with max_bytes (emptied), or off (0)."""
        self._cache = ChunkCache(max_bytes) if max_bytes > 0 else None

    def close_files(self) -> None:
        """Close the shard files, drop their indices and empty the chunk cache (a map run
        calls this after every tile); io_stats keeps counting."""
        for z in self._zones.values():
            z.reader.close()
        if self._cache is not None:
            self._cache.clear()

    # ------------------------------------------------------------------------------------
    # polygons
    # ------------------------------------------------------------------------------------

    def _polygon_pixels(self, geom_wgs84) -> tuple[np.ndarray, np.ndarray] | None:
        """WGS84 (lon, lat) of the native pixel centres inside the polygon (centre in
        polygon), on the grid of the zone of the polygon's centroid; None if there is none.
        Same rule as tessera_dclimate.DclimateReader._polygon_pixels (8d0e08a): the window
        is rounded outwards plus one pixel of margin before rasterising."""
        zone = int(zone_for_lon(np.array([geom_wgs84.centroid.x]))[0])
        z = self._zones.get(zone)
        if z is None:
            return None
        geom = shapely.ops.transform(z.to_utm.transform, geom_wgs84)
        w = window_from_bounds(*geom.bounds, z.tf)
        col0, row0 = int(np.floor(w.col_off)) - 1, int(np.floor(w.row_off)) - 1
        col1 = int(np.ceil(w.col_off + w.width)) + 1
        row1 = int(np.ceil(w.row_off + w.height)) + 1
        win = Window(col0, row0, col1 - col0, row1 - row0)
        if win.width <= 0 or win.height <= 0:
            return None
        win_tf = rasterio.windows.transform(win, z.tf)
        mask = rio_rasterize(
            [(geom, 1)], out_shape=(win.height, win.width), transform=win_tf, fill=0, dtype=np.uint8
        )
        r, c = np.where(mask == 1)
        if len(r) == 0:
            return None
        ux, uy = rasterio.transform.xy(win_tf, r, c)  # centres
        lon, lat = z.to_wgs.transform(np.asarray(ux), np.asarray(uy))
        return np.asarray(lon), np.asarray(lat)
