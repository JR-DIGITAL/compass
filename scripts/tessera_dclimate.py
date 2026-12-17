"""TESSERA v1.1 dClimate embeddings via geotessera's GeoTesseraZarr (>= 0.11).

geotessera 0.11 defaults to the v1.1-dclimate store: one wall-to-wall Zarr mosaic per
UTM zone, read on demand (no tile download). It is a different inference run than the
v1.1 "cambridge" NPY tiles (different Sentinel-2 source), so the two must never be mixed
in one analysis.

`DclimateReader` exposes the extraction interface of tessera_classifier.TesseraReader
(extract_polygon_multiyear / extract_coords_multiyear), so the existing harnesses run on
dClimate data unchanged. All reads go through GeoTesseraZarr.sample_points semantics, one
bulk call per year: polygons are rasterised to the zone's native 10 m pixel centres first,
and `prefetch_polygons` batches many polygons into those same bulk calls.

Fast point path (default on a local mirror): geotessera's sample_points reads scattered
pixels through xarray/zarr vindex, about 14 px/s on the share. `sample_points_fast` keeps
geotessera's own pixel choice and nodata rules (it calls its _bulk_sample with a different
`read`, and repeats its zone-seam retry, sample_at's answer, as bulk reads in the
neighbour zones), but reads each needed 32 x 32 inner chunk of the sharded store once, on
a thread pool, straight from the shard file (ShardChunkReader: the shard index once per
shard, then os.pread of the chunk's bytes and a blosc decode; never the 750 MB shard).
Multi-year reads run one year per worker process (spawned once per reader and kept;
COMPASS_TESSERA_PROCS, 1 = all years in this process). The result equals
sample_points(search_px=0) exactly. COMPASS_TESSERA_FAST=0 (or fast=False) restores the
geotessera path.

Dense path (full-AOI maps, c2_maps.py --embedding tessera): extract_coords_dense gives the
same values for a window of map pixel centres, but projects each point once for all
years and reads the needed chunks through chunk_run_reader: the shards hold their chunks
in Morton order, so a compact window is a few contiguous byte ranges, each one pread.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import compass_common as cc
import numpy as np
import pyproj
import rasterio.transform
import shapely.ops
from rasterio.features import rasterize as rio_rasterize
from rasterio.windows import Window
from rasterio.windows import from_bounds as window_from_bounds

_log = cc._log

# Where the v1.1 dClimate run is published (identical values, verified point-by-point):
#   aws         Icechunk repository on AWS Open Data (s3://tessera-embeddings), dClimate's
#               primary copy; faster for region reads (wall-to-wall inference)
#   sourcecoop  Zarr copy on Source Cooperative, geotessera's streaming default; was faster
#               for scattered point sampling in one benchmark (2026-10-07)
# Any other value is a path to a local AOI mirror (scripts/mirror_tessera_dclimate.py).
STORES = ("aws", "sourcecoop")

# Threads reading inner chunks in the fast point path, per process (the store is a
# network share, so concurrency matters).
FAST_WORKERS = int(os.environ.get("COMPASS_TESSERA_WORKERS", "32"))


class ShardChunkReader:
    """Inner chunks of one sharded zarr v3 array in a local store, read directly: the
    shard index (at the shard's end, cached per shard) and then only the chunk's bytes
    (os.pread on a cached file descriptor), decoded with blosc or zstd. Unwritten chunks
    come back as the array's fill value. Supports the layout of the dClimate mirror
    (sharding_indexed with bytes + blosc inner codecs, index at the end) and of the
    OlmoEarth v1.3 mirror (bytes + zstd, index at the end; olmo_store.py)."""

    def __init__(self, array_dir: Path) -> None:
        from numcodecs import Blosc, Zstd

        self.dir = Path(array_dir)
        meta = json.loads((self.dir / "zarr.json").read_text())
        self.shape = tuple(meta["shape"])
        self.shard = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        (shard_codec,) = [c for c in meta["codecs"] if c["name"] == "sharding_indexed"]
        cfg = shard_codec["configuration"]
        if cfg.get("index_location", "end") != "end":
            raise ValueError(f"{self.dir}: shard index not at the end")
        names = [c["name"] for c in cfg["codecs"]]
        if names == ["bytes", "blosc"]:
            self._blosc = Blosc()
        elif names == ["bytes", "zstd"]:
            self._blosc = Zstd()  # same decode() contract; the attribute name is historical
        else:
            raise ValueError(f"{self.dir}: unsupported inner codecs {names}")
        endian = (cfg["codecs"][0].get("configuration") or {}).get("endian", "little")
        self.inner = tuple(cfg["chunk_shape"])
        self.dtype = np.dtype(meta["data_type"]).newbyteorder("<" if endian == "little" else ">")
        fill = meta.get("fill_value", 0)
        self.fill = np.nan if fill in ("NaN", None) else fill
        self.per_shard = tuple(s // i for s, i in zip(self.shard, self.inner, strict=True))
        self.n_inner = int(np.prod(self.per_shard))
        self.index_bytes = 16 * self.n_inner + 4  # (offset, nbytes) uint64 pairs + crc32c
        self.sep = meta.get("chunk_key_encoding", {}).get("configuration", {}).get("separator", "/")
        self._fds: dict[tuple, int | None] = {}
        self._index: dict[tuple, np.ndarray | None] = {}
        self._shard_locks: dict[tuple, threading.Lock] = {}
        self._lock = threading.Lock()
        # Bytes and pread calls of the coalesced reads (read_run), for throughput logs.
        self.bytes_read = 0
        self.n_preads = 0

    def _fd(self, shard_idx: tuple) -> int | None:
        self._shard_index(shard_idx)
        return self._fds[shard_idx]

    def _shard_index(self, shard_idx: tuple) -> np.ndarray | None:
        """The shard's (offset, nbytes) index, None when the shard file does not exist.
        The first thread to need a shard opens it and reads its index under a per-shard
        lock; the others wait for it instead of repeating the open and the read."""
        if shard_idx in self._index:
            return self._index[shard_idx]
        with self._lock:
            lock = self._shard_locks.setdefault(shard_idx, threading.Lock())
        with lock:
            if shard_idx not in self._index:
                path = self.dir / "c" / self.sep.join(str(i) for i in shard_idx)
                try:
                    fd = os.open(path, os.O_RDONLY)
                except FileNotFoundError:
                    fd = None
                idx = None
                if fd is not None:
                    size = os.fstat(fd).st_size
                    raw = os.pread(fd, self.index_bytes, size - self.index_bytes)
                    idx = np.frombuffer(raw[:-4], dtype="<u8").reshape(self.n_inner, 2)
                self._fds[shard_idx] = fd
                self._index[shard_idx] = idx  # set last: other threads test this key
        return self._index[shard_idx]

    def chunk(self, chunk_idx: tuple) -> np.ndarray:
        """The inner chunk at inner-chunk grid coordinates chunk_idx, shape self.inner."""
        shard_idx = tuple(c // p for c, p in zip(chunk_idx, self.per_shard, strict=True))
        local = tuple(c % p for c, p in zip(chunk_idx, self.per_shard, strict=True))
        index = self._shard_index(shard_idx)
        if index is not None:
            off, nbytes = index[int(np.ravel_multi_index(local, self.per_shard))]
            if off != np.iinfo(np.uint64).max:
                raw = os.pread(self._fds[shard_idx], int(nbytes), int(off))
                buf = self._blosc.decode(raw)
                return np.frombuffer(buf, dtype=self.dtype).reshape(self.inner)
        return np.full(self.inner, self.fill, dtype=self.dtype)

    def plan_runs(
        self, chunk_idxs: np.ndarray, max_gap: int = 0, max_run: int = 32 << 20
    ) -> tuple[list[tuple[int, int, int, list[tuple[int, int, int]]]], np.ndarray]:
        """Group inner chunks into contiguous byte ranges of their shard files.

        chunk_idxs: (K, ndim) inner-chunk grid coordinates. Returns (runs, fill): runs as
        (fd, start, length, [(k, offset_in_run, nbytes), ...]) with k the row of
        chunk_idxs, one os.pread each; fill the rows whose chunk is not written (no shard
        file or no entry in its index), which read as the fill value. Chunks are sorted by
        file offset; a run grows while the next chunk starts at most max_gap bytes after
        the run's end (the gap is read and discarded) and the run stays within max_run
        bytes. The dClimate shards store their 32 x 32 chunks in Morton order, so a
        compact window of chunks falls into a few long runs."""
        chunk_idxs = np.asarray(chunk_idxs, dtype=np.int64).reshape(-1, len(self.shape))
        per = np.asarray(self.per_shard, dtype=np.int64)
        shard = chunk_idxs // per
        local = np.ravel_multi_index(tuple((chunk_idxs % per).T), self.per_shard)
        runs: list[tuple[int, int, int, list[tuple[int, int, int]]]] = []
        fill: list[int] = []
        uniq, inv = np.unique(shard, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        empty = np.iinfo(np.uint64).max
        for s, shard_idx in enumerate(uniq):
            rows = np.flatnonzero(inv == s)
            key = tuple(int(v) for v in shard_idx)
            index = self._shard_index(key)
            if index is None:
                fill.extend(rows.tolist())
                continue
            off, nb = index[local[rows], 0], index[local[rows], 1]
            written = off != empty
            fill.extend(rows[~written].tolist())
            rows, off, nb = (
                rows[written],
                off[written].astype(np.int64),
                nb[written].astype(np.int64),
            )
            order = np.argsort(off, kind="stable")
            fd = self._fds[key]
            cur: list | None = None
            for k, o, n in zip(
                rows[order].tolist(), off[order].tolist(), nb[order].tolist(), strict=True
            ):
                if cur is not None and o - cur[2] <= max_gap and o + n - cur[1] <= max_run:
                    cur[3].append((k, o - cur[1], n))
                    cur[2] = max(cur[2], o + n)
                    continue
                if cur is not None:
                    runs.append((fd, cur[1], cur[2] - cur[1], cur[3]))
                cur = [fd, o, o + n, [(k, 0, n)]]
            if cur is not None:
                runs.append((fd, cur[1], cur[2] - cur[1], cur[3]))
        return runs, np.asarray(sorted(fill), dtype=np.int64)

    def read_run(self, run) -> list[tuple[int, np.ndarray]]:
        """One run of plan_runs: one os.pread, then [(k, decoded chunk), ...]."""
        fd, start, length, members = run
        raw = os.pread(fd, length, start)
        while len(raw) < length:  # a short read on the NFS share: read the rest
            more = os.pread(fd, length - len(raw), start + len(raw))
            if not more:
                raise OSError(f"{self.dir}: short read ({len(raw)} of {length} bytes at {start})")
            raw += more
        with self._lock:
            self.bytes_read += length
            self.n_preads += 1
        view = memoryview(raw)
        out = []
        for k, o, n in members:
            buf = self._blosc.decode(view[o : o + n])
            out.append((k, np.frombuffer(buf, dtype=self.dtype).reshape(self.inner)))
        return out

    def close(self) -> None:
        for fd in self._fds.values():
            if fd is not None:
                os.close(fd)
        self._fds.clear()
        self._index.clear()


def chunk_point_reader(
    emb: ShardChunkReader, scales: ShardChunkReader, ti: int, workers: int = FAST_WORKERS
):
    """read(xi, yi) -> (emb (N, B), scales (N,)) at pixel indices of time slice ti, the
    contract of geotessera's _point_reader. Points are grouped by inner chunk
    (row // cy, col // cx); each needed embeddings chunk and scales chunk is read once.
    `workers` threads take chunks off a shared counter, read them and copy their points
    into the outputs themselves (disjoint rows), so the calling thread only waits and no
    decoded chunk outlives its copy. Expects embeddings indexed (time, band, y, x) with
    all bands in one inner chunk, scales (time, y, x)."""
    import itertools

    if emb.inner[1] != emb.shape[1]:
        raise ValueError("embeddings inner chunk must hold every band")
    cy, cx = emb.inner[-2:]
    if tuple(scales.inner[-2:]) != (cy, cx):
        raise ValueError("embeddings and scales inner chunks differ in y/x")
    n_cx = -(-emb.shape[-1] // cx)

    def read(xi: np.ndarray, yi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi, yi = np.asarray(xi, np.int64), np.asarray(yi, np.int64)
        out_e = np.zeros((len(xi), emb.shape[1]), dtype=emb.dtype.newbyteorder("="))
        out_s = np.full(len(xi), np.nan, dtype=scales.dtype.newbyteorder("="))
        if not len(xi):
            return out_e, out_s
        key = (yi // cy) * n_cx + (xi // cx)
        order = np.argsort(key, kind="stable")
        sk = key[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        uniq = sk[starts].tolist()
        bounds = np.r_[starts, len(sk)].tolist()
        counter = itertools.count()  # next() is atomic under the GIL

        def work() -> None:
            for j in iter(counter.__next__, None):
                if j >= len(uniq):
                    return
                ky, kx = divmod(uniq[j], n_cx)
                e = emb.chunk((ti, 0, ky, kx))[0]  # (B, cy, cx)
                s_ = scales.chunk((ti, ky, kx))[0]  # (cy, cx)
                rows = order[bounds[j] : bounds[j + 1]]
                ly, lx = yi[rows] - ky * cy, xi[rows] - kx * cx
                out_e[rows] = e[:, ly, lx].T
                out_s[rows] = s_[ly, lx]

        n_threads = max(1, min(int(workers), len(uniq)))
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            for f in [pool.submit(work) for _ in range(n_threads)]:
                f.result()
        return out_e, out_s

    return read


# Coalesced reads (chunk_run_reader): a gap of unneeded chunks up to MAX_GAP bytes is read
# through rather than splitting the run; one pread is at most MAX_RUN bytes.
MAX_GAP = 256 << 10
MAX_RUN = 16 << 20


def chunk_run_reader(
    emb: ShardChunkReader,
    scales: ShardChunkReader,
    ti: int,
    pool: ThreadPoolExecutor,
    max_gap: int = MAX_GAP,
    max_run: int = MAX_RUN,
):
    """chunk_point_reader's contract (read(xi, yi) -> (emb (N, B), scales (N,)), same
    values) for dense points: the needed inner chunks of each array are grouped into
    contiguous byte ranges of their shard files (ShardChunkReader.plan_runs), and each
    range is one os.pread on `pool`, decoded and copied into the outputs by the worker
    that read it. A compact window of chunks costs a few large sequential reads instead
    of one small read per chunk, which keeps a 1 GbE link to the share busy."""
    if emb.inner[1] != emb.shape[1]:
        raise ValueError("embeddings inner chunk must hold every band")
    if emb.inner[0] != 1 or scales.inner[0] != 1:
        raise ValueError("chunk_run_reader needs one time step per inner chunk")
    cy, cx = emb.inner[-2:]
    if tuple(scales.inner[-2:]) != (cy, cx):
        raise ValueError("embeddings and scales inner chunks differ in y/x")
    n_cx = -(-emb.shape[-1] // cx)

    def read(xi: np.ndarray, yi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi, yi = np.asarray(xi, np.int64), np.asarray(yi, np.int64)
        out_e = np.zeros((len(xi), emb.shape[1]), dtype=emb.dtype.newbyteorder("="))
        out_s = np.full(len(xi), np.nan, dtype=scales.dtype.newbyteorder("="))
        if not len(xi):
            return out_e, out_s
        key = (yi // cy) * n_cx + (xi // cx)
        order = np.argsort(key, kind="stable")
        sk = key[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        bounds = np.r_[starts, len(sk)]
        ky, kx = np.divmod(sk[starts], n_cx)
        n_u = len(starts)

        def rows_of(j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            rows = order[bounds[j] : bounds[j + 1]]
            return rows, yi[rows] - ky[j] * cy, xi[rows] - kx[j] * cx

        def put_emb(j: int, e: np.ndarray) -> None:
            rows, ly, lx = rows_of(j)
            out_e[rows] = e[0][:, ly, lx].T  # (1, B, cy, cx)

        def put_scales(j: int, s_: np.ndarray) -> None:
            rows, ly, lx = rows_of(j)
            out_s[rows] = s_[0][ly, lx]  # (1, cy, cx)

        e_idx = np.stack([np.full(n_u, ti), np.zeros(n_u, np.int64), ky, kx], axis=1)
        s_idx = np.stack([np.full(n_u, ti), ky, kx], axis=1)
        jobs = []
        for reader, idx, put in ((emb, e_idx, put_emb), (scales, s_idx, put_scales)):
            runs, fill = reader.plan_runs(idx, max_gap=max_gap, max_run=max_run)
            if len(fill):
                blank = np.full(reader.inner, reader.fill, dtype=reader.dtype)
                for j in fill.tolist():
                    put(j, blank)

            def task(run, reader=reader, put=put) -> None:
                for j, chunk in reader.read_run(run):
                    put(j, chunk)

            jobs += [(task, run) for run in runs]
        # Largest runs first, so the pool does not end on one long read.
        jobs.sort(key=lambda t: -t[1][2])
        for f in [pool.submit(task, run) for task, run in jobs]:
            f.result()
        return out_e, out_s

    return read


def _zones_for_lons(lons: np.ndarray) -> np.ndarray:
    """geotessera.store._zone_for_lon for an array of finite longitudes."""
    return np.clip(np.floor((lons + 180) / 6).astype(np.int64) + 1, 1, 60)


def _seam_neighbour_zones(lons: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """geotessera.store._seam_neighbours for an array of finite longitudes: (N, 2) zones,
    west neighbour then east neighbour (its order), -1 where there is none."""
    from geotessera import store as gs

    frac = np.remainder(lons + 180.0, 6.0)  # Python's float % for these operands
    west = np.where(frac <= gs.SEAM_DEGREES, np.where(zones == 1, 60, zones - 1), -1)
    east = np.where(frac >= 6.0 - gs.SEAM_DEGREES, np.where(zones == 60, 1, zones + 1), -1)
    return np.stack([west, east], axis=1)


def tessera_procs(n_years: int) -> int:
    """Worker processes for multi-year reads: COMPASS_TESSERA_PROCS when set, else 1.

    Default 1 because the reads are bound by the 1 GbE link to the share, not by the
    interpreter (2026-10-09 benchmark: procs=4 902 px-years/s vs procs=1 965 on 7 years;
    each spawned worker costs ~290 MB and re-imports the caller). Set the variable above 1
    on a host with local data or a faster link. Never more than n_years, at least 1."""
    env = os.environ.get("COMPASS_TESSERA_PROCS", "").strip()
    procs = int(env) if env else 1
    return max(1, min(procs, max(1, int(n_years))))


# Per-process state of the year workers: one reader per store, opened lazily inside the
# worker (its shard file descriptors and index caches never cross a process boundary).
_WORKER_READERS: dict[str, DclimateReader] = {}


def _sample_year_task(
    store: str, year: int, yi: int, lons: np.ndarray, lats: np.ndarray, shm_name: str, shape
) -> None:
    """Worker body: sample one year and write it, NaN as 0, into out[:, yi, :] of the
    caller's shared-memory (N, T, B) float32 array."""
    from multiprocessing import shared_memory

    reader = _WORKER_READERS.get(store)
    if reader is None:
        reader = DclimateReader([], store=store, fast=True, procs=1, verbose=False)
        _WORKER_READERS[store] = reader
    v = reader.sample_points_fast(lons, lats, year)
    shm = shared_memory.SharedMemory(name=shm_name, track=False)
    try:
        out = np.ndarray(shape, dtype=np.float32, buffer=shm.buf)
        out[:, yi, :] = np.nan_to_num(v, nan=0.0)
        del out
    finally:
        shm.close()


class DclimateReader:
    """TesseraReader-compatible reader over the geotessera v1.1-dclimate Zarr store."""

    def __init__(
        self,
        years: list[int],
        store: str = "aws",
        fast: bool | None = None,
        procs: int | None = None,
        verbose: bool = True,
    ) -> None:
        from geotessera import GeoTesseraZarr
        from geotessera.registry import icechunk_dataset

        if store == "aws":
            self.gt = GeoTesseraZarr(icechunk_dataset("v1.1", "dclimate")[0])
        elif store == "sourcecoop":
            self.gt = GeoTesseraZarr()
        else:  # a local mirror (scripts/mirror_tessera_dclimate.py)
            self.gt = GeoTesseraZarr(store)
        self.years = list(years)
        missing = [y for y in self.years if y not in self.gt.years]
        if missing:
            raise SystemExit(f"dClimate store {self.gt.url} lacks years {missing}")
        self.source = (
            f"{self.gt.url} (model {self.gt.model_version}, build {self.gt.build_version})"
        )
        # Fast chunk reads on a local mirror unless switched off (fast=False or
        # COMPASS_TESSERA_FAST=0); the remote stores keep geotessera's own reader.
        if fast is None:
            fast = store not in STORES and os.environ.get("COMPASS_TESSERA_FAST", "1") != "0"
        self.fast = bool(fast)
        # Fast multi-year reads run one year per worker process (the per-year work holds
        # the GIL in parts); procs=1 reads the years one after the other in this process.
        self.procs = int(procs) if procs is not None else tessera_procs(len(self.years))
        self._pool = None
        self._io: tuple[int, ThreadPoolExecutor] | None = None
        self._coords: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # zone grid x, y
        self._io_done = [0, 0]  # bytes, preads of closed chunk readers
        self._cache_lock = threading.Lock()
        self._store = store
        self._chunk_cache: dict[int, tuple[ShardChunkReader, ShardChunkReader]] = {}
        self._grids: dict[int, tuple[str, rasterio.transform.Affine]] = {}
        self._prefetched: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # One pseudo-tile so callers that log len(reader._tile_meta) keep working
        self._tile_meta = {"dclimate": {}}
        # Pixels asked for, embedded per year and embedded in every year, over all
        # extract_coords_multiyear calls (I11 coverage logging; zeros = unembedded).
        self.coverage_stats = {
            "requested": 0,
            "embedded_per_year": dict.fromkeys(self.years, 0),
            "embedded_all_years": 0,
        }
        if verbose:
            _log(f"  DclimateReader: {self.source}, years {self.years}")
            if self.fast:
                _log(
                    f"  DclimateReader: {self.procs} read process(es) "
                    f"(COMPASS_TESSERA_PROCS), {FAST_WORKERS} chunk threads each (point path; "
                    "the map path uses --read-threads)"
                )

    # ------------------------------------------------------------------
    # Native grid
    # ------------------------------------------------------------------

    def _grid(self, lon: float) -> tuple[str, rasterio.transform.Affine]:
        """(crs, pixel-edge transform) of the UTM zone holding lon, from the store's coords."""
        zone = int((lon + 180) // 6) + 1
        if zone not in self._grids:
            ds = self.gt.open_zone(zone=zone)
            px = ds.tessera.pixel_size
            x0, y0 = float(ds["x"].values[0]), float(ds["y"].values[0])  # pixel centres
            tf = rasterio.transform.Affine(px, 0, x0 - px / 2, 0, -px, y0 + px / 2)
            self._grids[zone] = (ds.tessera.crs, tf)
        return self._grids[zone]

    def _polygon_pixels(self, geom_wgs84) -> tuple[np.ndarray, np.ndarray] | None:
        """WGS84 (lon, lat) of the native pixel centres inside the polygon, or None."""
        crs, tf = self._grid(geom_wgs84.centroid.x)
        to_utm = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        geom = shapely.ops.transform(to_utm.transform, geom_wgs84)
        # Window rounded outwards plus one pixel of margin, so no pixel centre inside the
        # polygon falls outside the rasterised window (round_lengths().round_offsets()
        # shrank it and lost edge pixels: a 10 m buffer gave 2.3 instead of 3.1 centres).
        # rasterio.mask pads the AEF read the same way.
        w = window_from_bounds(*geom.bounds, tf)
        col0, row0 = int(np.floor(w.col_off)) - 1, int(np.floor(w.row_off)) - 1
        col1 = int(np.ceil(w.col_off + w.width)) + 1
        row1 = int(np.ceil(w.row_off + w.height)) + 1
        win = Window(col0, row0, col1 - col0, row1 - row0)
        if win.width <= 0 or win.height <= 0:
            return None
        win_tf = rasterio.windows.transform(win, tf)
        mask = rio_rasterize(
            [(geom, 1)],
            out_shape=(win.height, win.width),
            transform=win_tf,
            fill=0,
            dtype=np.uint8,
        )
        r, c = np.where(mask == 1)
        if len(r) == 0:
            return None
        ux, uy = rasterio.transform.xy(win_tf, r, c)
        to_wgs = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = to_wgs.transform(np.asarray(ux), np.asarray(uy))
        return np.asarray(lon), np.asarray(lat)

    # ------------------------------------------------------------------
    # Extraction (TesseraReader contract)
    # ------------------------------------------------------------------

    def extract_coords_multiyear(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Return (N, T, 128) float32 for WGS84 coordinates; missing / unembedded = 0."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) != len(ys):
            raise ValueError(f"{len(xs)} longitudes but {len(ys)} latitudes")
        n = len(xs)
        if self.fast and self.procs > 1 and len(self.years) > 1 and n:
            out = self._extract_parallel(xs, ys)
        else:
            out = np.zeros((n, len(self.years), 128), dtype=np.float32)
            for yi, year in enumerate(self.years):
                _log(f"    dClimate sample_points: {n:,} px, {year}")
                # search_px=0: never substitute a neighbouring pixel for an unembedded one
                if self.fast:
                    v = self.sample_points_fast(xs, ys, year)
                else:
                    coords = list(zip(xs, ys, strict=True))
                    v = self.gt.sample_points(coords, year, search_px=0)
                out[:, yi, :] = np.nan_to_num(v, nan=0.0)
        self._count(out)
        return out

    def _count(self, out: np.ndarray) -> None:
        embedded = ~np.all(out == 0, axis=2)
        stats = self.coverage_stats
        stats["requested"] += len(out)
        for yi, year in enumerate(self.years):
            stats["embedded_per_year"][year] += int(embedded[:, yi].sum())
        stats["embedded_all_years"] += int(embedded.all(axis=1).sum())

    def extract_coords_dense(
        self, xs: np.ndarray, ys: np.ndarray, workers: int | None = None
    ) -> np.ndarray:
        """extract_coords_multiyear for many points close together (a window of a map
        grid): the same (N, T, 128) float32, value for value, at a fraction of the CPU
        and with large sequential reads. Needs a local mirror (fast reads).

        Same rules as sample_points_fast, restated for dense points: home zone
        _zone_for_lon, the projection of _bulk_zone, _bulk_sample's nearest pixel and
        its distance test (one pixel), a value int8 x scale (float32) only where the
        scale is finite (_bulk_sample's _OK; NaN and inf scales and points off the grid
        give 0, as NaN through nan_to_num does), and for points near a seam without a
        value the neighbour zones in _seam_neighbours order, first value kept. What
        changes is the work: each point is projected and snapped to its pixel once for
        all years, the values go straight into the output, and the chunks are read by
        chunk_run_reader (each needed chunk once, coalesced into contiguous byte ranges
        of the shard files) on a pool of `workers` threads kept by this reader (default
        FAST_WORKERS). tests/test_tessera_fast_read.py checks it against
        extract_coords_multiyear and geotessera's own sample_points."""
        if not self.fast:
            raise ValueError("extract_coords_dense needs the fast reads of a local mirror")
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) != len(ys):
            raise ValueError(f"{len(xs)} longitudes but {len(ys)} latitudes")
        n = len(xs)
        out = np.zeros((n, len(self.years), 128), dtype=np.float32)
        if n:
            pool = self._io_pool(workers)
            finite = np.isfinite(xs) & np.isfinite(ys)
            zones = np.full(n, -1, dtype=np.int64)
            zones[finite] = _zones_for_lons(xs[finite])
            home = []  # (zone, ds, rows, xi, yi): snapped once, read for every year
            for z in np.unique(zones):
                if z < 0:
                    continue
                snap = self._snap(int(z), xs, ys, np.flatnonzero(zones == z))
                if snap is not None:
                    home.append(snap)
            neigh = np.full((n, 2), -1, dtype=np.int64)
            neigh[finite] = _seam_neighbour_zones(xs[finite], zones[finite])
            seam = (neigh >= 0).any(axis=1)
            snaps: dict[tuple[int, int], tuple | None] = {}  # neighbour snaps, all years
            snap_lock = threading.Lock()

            def neighbour_snap(k: int, z: int) -> tuple | None:
                with snap_lock:  # one projection per neighbour, for every point it may serve
                    if (k, z) not in snaps:
                        pool_idx = np.flatnonzero((neigh[:, k] == z) & (zones != z))
                        snaps[(k, z)] = self._snap(z, xs, ys, pool_idx)
                    return snaps[(k, z)]

            def one_year(t: int, year: int) -> None:
                served = np.zeros(n, dtype=bool)
                for snap in home:
                    served[self._read_snap(snap, year, out, t, pool)] = True
                pending = seam & ~served
                for k in range(neigh.shape[1]):
                    cand = pending & (neigh[:, k] >= 0) & (neigh[:, k] != zones)
                    for z in np.unique(neigh[cand, k]):
                        snap = neighbour_snap(k, int(z))
                        if snap is None:
                            continue
                        z_, ds, rows, xi, yi = snap
                        sel = cand[rows]
                        if not sel.any():
                            continue
                        got = self._read_snap(
                            (z_, ds, rows[sel], xi[sel], yi[sel]), year, out, t, pool
                        )
                        pending[got] = False

            # The years are independent (each writes its own out[:, t, :]); running them
            # side by side keeps the read pool busy while one year does its arithmetic.
            with ThreadPoolExecutor(max_workers=len(self.years)) as years_pool:
                for f in [
                    years_pool.submit(one_year, t, year) for t, year in enumerate(self.years)
                ]:
                    f.result()
        self._count(out)
        return out

    def _snap(self, zone: int, xs: np.ndarray, ys: np.ndarray, idx: np.ndarray) -> tuple | None:
        """(zone, ds, rows, xi, yi) of the points idx in this zone: the rows of the points
        within one pixel of the zone's grid and their nearest pixel (_bulk_zone's
        projection, _bulk_sample's _nearest_indices and distance test); None when the
        store has no such zone."""
        from geotessera import store as gs

        try:
            ds = self.gt.open_zone(zone=zone)
        except KeyError:
            return None
        if zone not in self._coords:
            xname, yname = ("xc", "yc") if "xc" in ds.coords else ("x", "y")
            self._coords[zone] = (ds.coords[xname].values, ds.coords[yname].values)
        gx, gy = self._coords[zone]
        empty = np.zeros(0, dtype=np.int64)
        if not len(gx) or not len(gy) or not len(idx):
            return zone, ds, empty, empty, empty
        es, ns = gs._transformer("EPSG:4326", ds.tessera.crs).transform(xs[idx], ys[idx])
        es, ns = np.asarray(es, dtype=float), np.asarray(ns, dtype=float)
        fin = np.flatnonzero(np.isfinite(es) & np.isfinite(ns))
        xi = gs._nearest_indices(gx, es[fin])
        yi = gs._nearest_indices(gy, ns[fin])
        px = ds.tessera.pixel_size
        close = (np.abs(gx[xi] - es[fin]) <= px) & (np.abs(gy[yi] - ns[fin]) <= px)
        return zone, ds, idx[fin[close]], xi[close], yi[close]

    def _read_snap(self, snap, year: int, out: np.ndarray, t: int, pool) -> np.ndarray:
        """Read one year of a snap into out[:, t, :] where the scale is finite; returns
        those rows (the points this zone serves in this year)."""
        from geotessera import store as gs

        zone, ds, rows, xi, yi = snap
        if not len(rows):
            return rows
        read = chunk_run_reader(*self._chunk_readers(zone), gs._time_index(ds, year), pool)
        emb, scales = read(xi, yi)
        ok = np.isfinite(scales)
        # _bulk_sample's float32 product: int8 as float32 times the float32 scale
        out[rows[ok], t, :] = emb[ok].astype(np.float32) * scales[ok][:, None]
        return rows[ok]

    def _io_pool(self, workers: int | None) -> ThreadPoolExecutor:
        """The thread pool of the coalesced reads, kept across calls (rebuilt when a
        different worker count is asked for)."""
        workers = int(workers or FAST_WORKERS)
        if self._io is None or self._io[0] != workers:
            if self._io is not None:
                self._io[1].shutdown(wait=True)
            self._io = (workers, ThreadPoolExecutor(max_workers=workers))
        return self._io[1]

    def io_stats(self) -> dict:
        """Bytes and pread calls of the coalesced reads so far, over all zones."""
        b, p = self._io_done
        with self._cache_lock:
            readers = [r for rs in self._chunk_cache.values() for r in rs]
        for r in readers:
            b += r.bytes_read
            p += r.n_preads
        return {"bytes_read": b, "n_preads": p}

    def _extract_parallel(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """sample_points_fast for every year, one task per year on the process pool, each
        writing its year straight into a shared-memory output (no result pickling)."""
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context, shared_memory

        shape = (len(xs), len(self.years), 128)
        if self._pool is None:
            # spawn, not fork: the caller is a large multi-threaded process (zarr's event
            # loop thread, BLAS pools), which fork would copy mid-lock.
            self._pool = ProcessPoolExecutor(
                max_workers=self.procs, mp_context=get_context("spawn")
            )
        _log(
            f"    dClimate sample_points: {len(xs):,} px, years {self.years[0]}-"
            f"{self.years[-1]} on {self.procs} processes"
        )
        shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * 4, track=False)
        try:
            futs = [
                self._pool.submit(_sample_year_task, self._store, year, yi, xs, ys, shm.name, shape)
                for yi, year in enumerate(self.years)
            ]
            for f in futs:
                f.result()
            view = np.ndarray(shape, dtype=np.float32, buffer=shm.buf)
            out = view.copy()
            del view
        finally:
            shm.close()
            shm.unlink()
        return out

    def close(self) -> None:
        """Shut down the year workers and close cached shard files."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._io is not None:
            self._io[1].shutdown(wait=True, cancel_futures=True)
            self._io = None
        self.close_files()

    def close_files(self) -> None:
        """Close the cached shard files and drop their indices (a full-AOI map run calls
        this after every tile, so neither grows over the run); io_stats keeps counting."""
        for readers in self._chunk_cache.values():
            for r in readers:
                self._io_done[0] += r.bytes_read
                self._io_done[1] += r.n_preads
                r.close()
        self._chunk_cache.clear()

    def _chunk_readers(self, zone: int) -> tuple[ShardChunkReader, ShardChunkReader]:
        """(embeddings, scales) ShardChunkReader of one zone of the local mirror, cached
        (under a lock: extract_coords_dense asks for them from one thread per year)."""
        with self._cache_lock:
            if zone not in self._chunk_cache:
                base = Path(self._store) / f"utm{zone:02d}"
                self._chunk_cache[zone] = (
                    ShardChunkReader(base / "embeddings"),
                    ShardChunkReader(base / "scales"),
                )
            return self._chunk_cache[zone]

    def sample_points_fast(self, lons: np.ndarray, lats: np.ndarray, year: int) -> np.ndarray:
        """GeoTesseraZarr.sample_points(coords, year, search_px=0) with chunk reads: the same
        zone per point (_zone_for_lon), the same projection, nearest pixel and nodata
        causes (_bulk_sample, given chunk_point_reader as its reader), and the same
        cross-zone retry for points near a seam without a value. That retry is
        sample_at(cross_zone=True, search_px=0) done in bulk: sample_at tries the home
        zone again (whose answer the bulk read already has: probe with search_px=0 is
        valid exactly where _bulk_sample says _OK, with the same nearest pixel and the
        same float32 product) and then the neighbour zones in _seam_neighbours order,
        keeping the first valid value, else NaN."""
        from geotessera import store as gs

        gt = self.gt
        lons = np.asarray(lons, dtype=float)
        lats = np.asarray(lats, dtype=float)
        n_bands = gt.n_bands
        values = np.full((len(lons), n_bands), np.nan, np.float32)
        if not len(lons):
            return values
        cause = np.full(len(lons), gs._OUT, np.int8)
        finite = np.isfinite(lons) & np.isfinite(lats)
        zones = np.full(len(lons), -1, dtype=np.int64)
        zones[finite] = _zones_for_lons(lons[finite])
        for z in np.unique(zones):
            if z < 0:
                continue
            idx = np.flatnonzero(zones == z)
            hit = self._bulk_zone(int(z), lons[idx], lats[idx], year)
            if hit is not None:
                values[idx], cause[idx] = hit
        neigh = np.full((len(lons), 2), -1, dtype=np.int64)
        neigh[finite] = _seam_neighbour_zones(lons[finite], zones[finite])
        retry = (cause != gs._OK) & (neigh >= 0).any(axis=1)
        values[retry] = np.nan  # sample_at's answer when no zone holds a value
        pending = retry.copy()
        for k in range(neigh.shape[1]):
            cand = pending & (neigh[:, k] >= 0) & (neigh[:, k] != zones)
            for z in np.unique(neigh[cand, k]):
                idx = np.flatnonzero(cand & (neigh[:, k] == z))
                hit = self._bulk_zone(int(z), lons[idx], lats[idx], year)
                if hit is None:
                    continue
                v, c = hit
                ok = c == gs._OK
                values[idx[ok]] = v[ok][:, :n_bands]
                pending[idx[ok]] = False
        return values

    def _bulk_zone(
        self, zone: int, lons: np.ndarray, lats: np.ndarray, year: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """_bulk_sample of WGS84 points in one zone through the chunk reader:
        (values, cause), or None when the store has no such zone."""
        from geotessera import store as gs

        try:
            ds = self.gt.open_zone(zone=zone)
        except KeyError:
            return None
        es, ns = gs._transformer("EPSG:4326", ds.tessera.crs).transform(lons, lats)
        read = chunk_point_reader(*self._chunk_readers(zone), gs._time_index(ds, year))
        return gs._bulk_sample(ds, es, ns, year, read=read, array="embeddings")

    def prefetch_polygons(self, geoms) -> None:
        """Read the pixels of many polygons in one bulk call per year (cached by WKB)."""
        keys, pix = [], []
        for g in geoms:
            p = self._polygon_pixels(g)
            if p is not None:
                keys.append(g.wkb)
                pix.append(p)
        if not pix:
            return
        lon = np.concatenate([p[0] for p in pix])
        lat = np.concatenate([p[1] for p in pix])
        _log(f"  Prefetching {len(pix)} polygons ({len(lon):,} px) from dClimate …")
        stack = self.extract_coords_multiyear(lon, lat)
        bounds = np.cumsum([0] + [len(p[0]) for p in pix])
        for k, a, b in zip(keys, bounds[:-1], bounds[1:], strict=True):
            self._prefetched[k] = (stack[a:b], lon[a:b], lat[a:b])

    def extract_polygon_multiyear(
        self, geom_wgs84, return_coords: bool = False
    ) -> np.ndarray | None | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Same contract as TesseraReader.extract_polygon_multiyear: (N_valid, T, 128).

        Pixels with no data in any year are dropped (nodata)."""
        none = (None, None, None) if return_coords else None
        hit = self._prefetched.get(geom_wgs84.wkb)
        if hit is None:
            p = self._polygon_pixels(geom_wgs84)
            if p is None:
                return none
            hit = (self.extract_coords_multiyear(*p), *p)
        stack, lon, lat = hit
        valid = ~np.all(stack == 0, axis=(1, 2))
        if not valid.any():
            return none
        if return_coords:
            return stack[valid], lon[valid], lat[valid]
        return stack[valid]
