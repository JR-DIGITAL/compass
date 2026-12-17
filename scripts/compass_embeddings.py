"""Embedding readers for the RQ1 sweep (experiments.yaml infrastructure I11).

One interface over the embedding products of the paper, so the multiyear extractors of
aef_classifier.py and the year-window sweep run unchanged on either:

    reader.name       "aef" | "tessera" | "olmo" | "olmo64"
    reader.n_dims     64 | 128 (dims per year)
    reader.years      sorted years, the T axis of every returned stack
    reader.points(lon, lat)          -> (N, T, D) float32, all-zero rows/years = missing
    reader.polygon(geom_wgs84, at)   -> (pixels (n_px, T, D), lon, lat) or None
    reader.prefetch(geoms, ats=None) batch the reads of polygons about to be asked for
    reader.scope(source, split)      context that tags the coverage counters
    reader.coverage_stats            CoverageStats: requested, embedded per year, embedded
                                     in all years, per source and split

polygon() keeps only the pixels embedded in every reader year (the full-coverage rule of
the AEF extractors) and returns their centres in WGS84 lon/lat; None when no pixel
survives. AefReader is the AEF GeoTIFF path lifted out of aef_classifier.py (rio_mask per
year, equal crop shapes across years, all-zero band in any year dropped, crop_coords);
TesseraReader reads the local TESSERA v1.1 dClimate mirror through
tessera_dclimate.DclimateReader (native UTM 10 m grid, centre-in-polygon pixels, zeros
where dClimate left a pixel unembedded); OlmoReader reads the local OlmoEarth v1.3 mirror
through olmo_store.OlmoStore (int8 dequantised to float32, 128 dims or the 64-dim prefix,
zeros for nodata) with the same polygon machinery as TESSERA (PixelStoreReader). The
grids differ, so the same polygon gives a slightly different n_px per product; nothing
else is aligned.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self, runtime_checkable

import compass_common as cc
import numpy as np
import rasterio
import rasterio.transform
from rasterio.features import geometry_mask
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

_log = cc._log

EMBEDDINGS = ("aef", "tessera", "olmo", "olmo64")
# olmo: OlmoEarth v1.3 as delivered; olmo64: its first 64 bands (Matryoshka prefix).
N_DIMS = {"aef": 64, "tessera": 128, "olmo": 128, "olmo64": 64}
# AOI-wide unembedded share per year (scripts/tessera_dclimate_coverage.py).
TESSERA_COVERAGE_JSON = cc.TESSERA_OUT_ROOT / "dclimate_coverage_aoi.json"
TESSERA_STORE_NAME = "Tessera_v1.1-dclimate"
OLMO_STORE_NAME = "OlmoEarth_v1.3"


def tessera_store_path() -> Path:
    """The local TESSERA v1.1 dClimate mirror (experiments.yaml data.embeddings.tessera.store):
    data_paths 'tessera_dclimate_store' when set, else Tessera_v1.1-dclimate next to the
    AEF directory (both live under Embeddings/ on the share). Never the cambridge NPY tiles
    (cc.TESSERA_ROOT), a different inference run."""
    store = cc.DATA_PATHS.get("tessera_dclimate_store") or cc.AEF_DIR.parent / TESSERA_STORE_NAME
    store = Path(store)
    if "cambridge" in str(store).lower():
        raise SystemExit(f"{store} is the cambridge variant; the sweep reads dClimate only")
    return store


def olmo_store_path() -> Path:
    """The local OlmoEarth v1.3 mirror (scripts/mirror_olmo.py): env COMPASS_OLMO13_STORE,
    else data_paths 'olmo13_store', else OlmoEarth_v1.3 next to the AEF directory (both
    under Embeddings/ on the share). Either the mirror directory or its embeddings.zarr.
    Not 'olmo_root' (the 2026-09 release-candidate MGRS tiles, a different product)."""
    env = os.environ.get("COMPASS_OLMO13_STORE")
    return Path(env or cc.DATA_PATHS.get("olmo13_store") or cc.AEF_DIR.parent / OLMO_STORE_NAME)


def olmo_mirror_fingerprint(years: Iterable[int], store: str | Path | None = None) -> str:
    """olmo_store.mirror_fingerprint of the OlmoEarth mirror for `years` (the shard keys
    and sizes on disk), without opening the reader: the sweep's dataset cache key."""
    from olmo_store import mirror_fingerprint

    cc.guard_mirror_read("the OlmoEarth mirror (store fingerprint)")
    return mirror_fingerprint(store if store is not None else olmo_store_path(), sorted(years))


# ------------------------------------------------------------------------------------------
# Coverage counters
# ------------------------------------------------------------------------------------------


def _empty_entry(kind: str, n_years: int) -> dict:
    return {
        "kind": kind,
        "n_units": 0,
        "n_units_no_pixels": 0,
        "n_units_all_lost": 0,
        "n_px_requested": 0,
        "n_px_embedded_per_year": [0] * n_years,
        "n_px_embedded_all_years": 0,
        "patterns": {},
    }


class CoverageStats:
    """Per '<source>/<split>' key: units asked for, pixels requested (inside the polygon or
    the points themselves), pixels embedded per year and in all years, and a histogram of
    the per-pixel embedded-year bitmask (bit i = years[i]), from which the count embedded
    in any window of years follows. n_units_no_pixels: polygons with no pixel at all
    (read failure, unequal crops, no tile, no pixel centre inside); n_units_all_lost:
    polygons with pixels of which none is embedded in every year. Points carry no units."""

    def __init__(self, years: Iterable[int]) -> None:
        self.years = list(years)
        self.entries: dict[str, dict] = {}

    def _entry(self, key: str, kind: str) -> dict:
        if key not in self.entries:
            self.entries[key] = _empty_entry(kind, len(self.years))
        return self.entries[key]

    def add_pixels(self, key: str, embedded: np.ndarray, *, unit: bool) -> None:
        """embedded: (n_px, T) bool, True where the pixel holds a vector in that year."""
        e = self._entry(key, "polygon" if unit else "points")
        embedded = np.asarray(embedded, dtype=bool).reshape(-1, len(self.years))
        full = embedded.all(axis=1)
        e["n_px_requested"] += len(embedded)
        per_year = embedded.sum(axis=0)
        e["n_px_embedded_per_year"] = [
            a + int(b) for a, b in zip(e["n_px_embedded_per_year"], per_year, strict=True)
        ]
        e["n_px_embedded_all_years"] += int(full.sum())
        bits = (embedded * (1 << np.arange(len(self.years)))).sum(axis=1)
        for b, n in zip(*np.unique(bits, return_counts=True), strict=True):
            e["patterns"][str(int(b))] = e["patterns"].get(str(int(b)), 0) + int(n)
        if unit:
            e["n_units"] += 1
            if len(embedded) == 0:
                e["n_units_no_pixels"] += 1
            elif not full.any():
                e["n_units_all_lost"] += 1

    def add_failed_unit(self, key: str) -> None:
        self.add_pixels(key, np.zeros((0, len(self.years)), dtype=bool), unit=True)

    def drop(self, key: str) -> None:
        self.entries.pop(key, None)

    def to_dict(self) -> dict:
        return {"years": self.years, "entries": json.loads(json.dumps(self.entries))}

    @classmethod
    def from_dict(cls, d: dict) -> CoverageStats:
        out = cls(d["years"])
        out.entries = d["entries"]
        return out


def embedded_in_window(entry: dict, years: list[int], window: list[int]) -> int:
    """Pixels of one CoverageStats entry embedded in every year of `window`."""
    need = sum(1 << years.index(y) for y in window)
    return sum(n for b, n in entry["patterns"].items() if int(b) & need == need)


# ------------------------------------------------------------------------------------------
# Protocol and shared machinery
# ------------------------------------------------------------------------------------------


@runtime_checkable
class EmbeddingReader(Protocol):
    name: str
    n_dims: int
    years: list[int]
    coverage_stats: CoverageStats

    def points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray: ...

    def polygon(
        self, geom_wgs84, at: tuple[float, float] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None: ...

    def prefetch(self, geoms: Iterable, ats: Iterable | None = None) -> None: ...

    def scope(self, source: str, split: str) -> contextlib.AbstractContextManager: ...

    def close(self) -> None: ...


def embedded_mask(stack: np.ndarray) -> np.ndarray:
    """(n_px, T, D) stack -> (n_px, T) bool, False where a year's vector is all zero."""
    return ~np.all(stack == 0, axis=2)


class ReaderBase:
    """Scope handling, coverage counting and the context-manager protocol."""

    name = "base"
    n_dims = 0

    def __init__(self, years: Iterable[int]) -> None:
        self.years = sorted(years)
        self.coverage_stats = CoverageStats(self.years)
        self._scope = "unscoped"

    @contextlib.contextmanager
    def scope(self, source: str, split: str) -> Iterator[None]:
        prev, self._scope = self._scope, f"{source}/{split}"
        try:
            yield
        finally:
            self._scope = prev

    def prefetch(self, geoms: Iterable, ats: Iterable | None = None) -> None:
        """Hint: these polygons are asked for next, in this order (ats: the routing points
        polygon() will get). No-op by default."""

    def close(self) -> None:
        """Release open files. No-op by default."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _count_points(self, stack: np.ndarray) -> None:
        self.coverage_stats.add_pixels(self._scope, embedded_mask(stack), unit=False)


def crop_coords(
    transform, shape: tuple[int, int], keep_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat centres of the pixels retained by keep_mask in a rio_mask crop.

    keep_mask indexes the row-major (h*w,) flattening used to turn a (T, D, h, w) crop
    into (h*w, T, D), stack.reshape(t, b, h * w).transpose(2, 0, 1), so row = idx // w,
    col = idx % w reproduces that exact pixel-to-coordinate mapping."""
    _h, w = shape
    idx = np.flatnonzero(keep_mask)
    rows, cols = np.divmod(idx, w)
    xs, ys = rasterio.transform.xy(transform, rows, cols)
    return np.asarray(xs), np.asarray(ys)


# ------------------------------------------------------------------------------------------
# AEF
# ------------------------------------------------------------------------------------------


class AefReader(ReaderBase):
    """AEF annual GeoTIFFs (int8, 64 bands, EPSG:4326, per-MGRS-tile grid).

    points(): aef_classifier.lookup_all_years (tile-routed block reads).
    polygon(geom, at): at=None reads the per-year default file cc.aef_path(year) (the
    30NVN mosaic; the drone extractor's fields all lie in it); at=(lon, lat) routes the
    polygon to the AEF tile containing that point (aef_classifier._tile_for_points, each
    extractor passes its own centroid rule) and reads that tile's file per year. A reader
    built from the legacy srcs dict alone has no tile files and reads the default file
    for every routing point (the pre-2026-10-11 CSSVD behaviour). The crop
    is the extractors' former rio_mask block: one crop per year, None unless every year
    crops to the same shape, pixels with an all-zero band vector in any year dropped,
    centres from crop_coords. Bit-identical to the code it replaces, with one exception
    (C3 smoke, 2026-10-29): a polygon with more than max_polygon_px full-coverage pixels
    keeps a seeded draw of max_polygon_px of them (seed and WKB, as PixelStoreReader
    draws), so the largest COLD-CI background polygon (15.5 million pixel crop) no longer
    needs ~50 GB as float32. The crop is kept in its file dtype (int8) until the rows are
    chosen; the coverage counters still see every pixel. Because the extractor's per-polygon
    3000-px draw shares one generator across polygons, a capped polygon also changes the
    draws of the polygons after it in the same call (still seeded and reproducible; no
    earlier cache to match, the v4 rebuild is the first with the cap).

    prefetch(geoms, ats): with the routing points given and cc.READ_THREADS > 1, the
    crops of the queued polygons are read ahead on worker threads (own file handles per
    thread, at most `lookahead` polygons and lookahead_px crop pixels in flight) and
    handed out in queue order by
    polygon(); the result is the same as reading them one by one. A polygon() call that
    does not match the head of the queue drops the queue and reads directly."""

    name = "aef"
    n_dims = N_DIMS["aef"]

    def __init__(
        self,
        years: Iterable[int],
        *,
        srcs: dict | None = None,
        tile_srcs: dict | None = None,
        paths: dict | None = None,
        owns: bool = False,
        max_polygon_px: int | None = 200_000,
        seed: int = 0,
        lookahead: int | None = None,
    ) -> None:
        super().__init__(years)
        self._srcs = srcs
        self._tile_srcs = tile_srcs
        # lookup_all_years only reads the keys (years) of this dict.
        self._paths = paths if paths is not None else dict.fromkeys(self.years)
        self._owns = owns
        self.max_polygon_px = int(max_polygon_px) if max_polygon_px else None
        self.seed = int(seed)
        self.n_polygons_capped = 0
        self.lookahead = int(lookahead) if lookahead else 4 * cc.READ_THREADS
        self._queue: collections.deque | None = None
        self._futs: collections.deque = collections.deque()
        self._fut_px: collections.deque = collections.deque()
        # At most this many crop pixels (bounding boxes) queued or in flight: 20M is ~9 GB
        # of int8 crops for 7 years; a larger polygon still goes alone.
        self.lookahead_px = 20_000_000
        self._pool = None
        self._tl = threading.local()
        self._tl_lock = threading.Lock()
        self._tl_opened: list = []

    @classmethod
    def open(
        cls, years: Iterable[int], tiles: Iterable[str] | None = None, **kw: object
    ) -> AefReader:
        """Open the per-year default files and every tile's per-year file (tiles: default
        cc.AEF_TILES; tile-years not on disk are left out, so polygons routed there are
        skipped like before). The default files must share one transform. kw goes to the
        constructor (max_polygon_px, seed, lookahead)."""
        years = sorted(years)
        tiles = list(cc.AEF_TILES if tiles is None else tiles)
        paths = {yr: cc.aef_path(yr) for yr in years}
        srcs: dict = {}
        tile_srcs: dict = {yr: {} for yr in years}
        try:
            for yr, p in paths.items():
                srcs[yr] = rasterio.open(p)
            for yr in years:
                for t in tiles:
                    if (p := cc.aef_tile_year_path(t, yr)) is not None:
                        tile_srcs[yr][t] = rasterio.open(p)
            ref = srcs[years[0]].transform
            for yr, src in srcs.items():
                assert src.transform == ref, f"AEF {yr} has a different transform"
        except BaseException:
            cls(years, srcs=srcs, tile_srcs=tile_srcs, owns=True).close()
            raise
        return cls(years, srcs=srcs, tile_srcs=tile_srcs, paths=paths, owns=True, **kw)

    def close(self) -> None:
        self._drop_queue()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        with self._tl_lock:
            for s in self._tl_opened:
                s.close()
            self._tl_opened = []
        if not self._owns:
            return
        for s in (self._srcs or {}).values():
            s.close()
        for tile_map in (self._tile_srcs or {}).values():
            for s in tile_map.values():
                s.close()
        self._srcs, self._tile_srcs, self._owns = None, None, False

    def read_points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """points() without the coverage counters (PointBatcher reads with it)."""
        import aef_classifier as aef  # at call time: tests monkeypatch it

        return aef.lookup_all_years(lon, lat, self._paths)

    def points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        stack = self.read_points(lon, lat)
        self._count_points(stack)
        return stack

    def _sources_for(self, at: tuple[float, float] | None) -> list | None:
        if at is None:
            if self._srcs is None:
                raise ValueError("this AefReader has no per-year default files (srcs)")
            return [self._srcs[yr] for yr in self.years]
        if self._tile_srcs is None:
            if self._srcs is None:
                return None
            return [self._srcs[yr] for yr in self.years]  # legacy dict: default file
        import aef_classifier as aef

        tile_id = aef._tile_for_points(np.array([at[0]]), np.array([at[1]]))[0]
        if not tile_id:
            return None
        out = [self._tile_srcs[yr].get(tile_id) for yr in self.years]
        return None if any(s is None for s in out) else out

    def _crop(self, srcs: list, geom_wgs84) -> tuple | None:
        """The polygon read without the counters (thread-safe for per-thread srcs): None
        when the read fails or the years crop to different shapes, else
        (emb rows for the counters, (px float32, lon, lat) or None, capped?)."""
        per_year: list[np.ndarray] = []
        ref_shape = ref_transform = None
        for src in srcs:
            try:
                data, tr = rio_mask(
                    src, [mapping(geom_wgs84)], crop=True, nodata=0, all_touched=False
                )
            except Exception:
                return None
            if ref_shape is None:
                ref_shape, ref_transform = data.shape, tr
            elif data.shape != ref_shape:
                return None
            per_year.append(data.reshape(data.shape[0], -1))  # (D, h*w), file dtype
        _b, h, w = ref_shape
        emb = np.stack([d.any(axis=0) for d in per_year], axis=1)  # (h*w, T)
        full_coverage = emb.all(axis=1)
        # Pixels whose centre lies in the polygon (rio_mask's own all_touched=False rule);
        # only for the counters, the returned rows are exactly the full-coverage ones.
        inside = geometry_mask(
            [mapping(geom_wgs84)],
            out_shape=(h, w),
            transform=ref_transform,
            all_touched=False,
            invert=True,
        ).ravel()
        counted = emb[inside | full_coverage]
        sel = np.flatnonzero(full_coverage)
        if len(sel) == 0:
            return counted, None, False
        capped = self.max_polygon_px is not None and len(sel) > self.max_polygon_px
        if capped:
            digest = hashlib.blake2b(geom_wgs84.wkb, digest_size=8).digest()
            rng = np.random.default_rng([self.seed, int.from_bytes(digest, "little")])
            sel = sel[np.sort(rng.choice(len(sel), self.max_polygon_px, replace=False))]
        px = np.stack([d[:, sel].T for d in per_year], axis=1).astype(np.float32)
        keep = np.zeros(h * w, dtype=bool)
        keep[sel] = True
        xs, ys = crop_coords(ref_transform, (h, w), keep)
        return counted, (px, xs, ys), capped

    def _thread_srcs(self, paths: list[str]) -> list:
        """This worker thread's own open handles for `paths`."""
        cache = getattr(self._tl, "srcs", None)
        if cache is None:
            cache = self._tl.srcs = {}
        out = []
        for p in paths:
            if p not in cache:
                cache[p] = rasterio.open(p)
                with self._tl_lock:
                    self._tl_opened.append(cache[p])
            out.append(cache[p])
        return out

    def _crop_in_thread(self, paths: list[str], geom_wgs84) -> tuple | None:
        # The threaded tests show a NotGeoreferencedWarning from a rasterize call (origin
        # not pinned down); results equal the sequential reads (tests/test_c3_read_speed.py
        # and a 300-polygon real-data check).
        return self._crop(self._thread_srcs(paths), geom_wgs84)

    def _drop_queue(self) -> None:
        futs = [f for _g, _at, f in self._futs if f is not None]
        for fut in futs:
            fut.cancel()
        for fut in futs:
            if not fut.cancelled():
                with contextlib.suppress(Exception):
                    fut.result()
        self._futs.clear()
        self._fut_px.clear()
        self._queue = None

    def _fill(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        if self._pool is None:
            self._pool = ThreadPoolExecutor(cc.READ_THREADS)
        while self._queue and len(self._futs) < self.lookahead:
            g, at = self._queue[0]
            srcs = self._sources_for(at)
            est = 0
            if srcs is not None:
                x0, y0, x1, y1 = g.bounds
                rx, ry = srcs[0].res
                est = int((x1 - x0) / rx + 1) * int((y1 - y0) / ry + 1)
                # Byte bound: crop pixels in flight (int8, T x 64 each), one polygon always.
                if self._futs and sum(self._fut_px) + est > self.lookahead_px:
                    break
            self._queue.popleft()
            if srcs is None:
                fut = None
            else:
                paths = [s.name for s in srcs]
                fut = self._pool.submit(self._crop_in_thread, paths, g)
            self._futs.append((g, at, fut))
            self._fut_px.append(est)

    def prefetch(self, geoms: Iterable, ats: Iterable | None = None) -> None:
        self._drop_queue()
        if ats is None or cc.READ_THREADS <= 1 or self._tile_srcs is None:
            return
        items = [(g, (float(a[0]), float(a[1]))) for g, a in zip(geoms, ats, strict=True)]
        self._queue = collections.deque(items)
        self._fill()

    def _next_prefetched(self, geom_wgs84, at) -> tuple:
        """(True, crop result, unrouted) from the queue head when it is this polygon, else
        (False, None, False)."""
        if not self._futs:
            return False, None, False
        g, qat, fut = self._futs[0]
        same_at = at is not None and (float(at[0]), float(at[1])) == qat
        if not (same_at and (g is geom_wgs84 or g.wkb == geom_wgs84.wkb)):
            _log("  AEF prefetch: polygon order differs from the queue; reading directly")
            self._drop_queue()
            return False, None, False
        self._futs.popleft()
        self._fut_px.popleft()
        self._fill()
        return True, (None if fut is None else fut.result()), fut is None

    def polygon(self, geom_wgs84, at: tuple[float, float] | None = None):
        hit = self._next_prefetched(geom_wgs84, at)
        if hit[0]:
            _ok, res, unrouted = hit
            if unrouted:
                self.coverage_stats.add_failed_unit(self._scope)
                return None
        else:
            srcs = self._sources_for(at)
            if srcs is None:
                self.coverage_stats.add_failed_unit(self._scope)
                return None
            res = self._crop(srcs, geom_wgs84)
        if res is None:
            self.coverage_stats.add_failed_unit(self._scope)
            return None
        counted, out, capped = res
        self.coverage_stats.add_pixels(self._scope, counted, unit=True)
        if capped:
            self.n_polygons_capped += 1
            _log(
                f"  AEF polygon capped after the read: {self.max_polygon_px:,} full-coverage "
                f"px kept (seed {self.seed})"
            )
        return out


class PointBatcher:
    """One read for several reader.points() calls whose coordinates are known in advance
    (C3, 2026-10-29): the forest and WorldCover negatives, 1M points each, touch nearly
    every block of the product, so reading them in one pass halves the reads.

    Wraps a reader (every other attribute and method goes to it). Use:

        pb = PointBatcher(reader)
        <run the draws with pb>     # record: points() notes the coordinates, returns ones
        pb.read(spill_path)         # one read_points() over all of them
        <run the same draws again>  # replay: each call gets its rows from that read

    In replay each points() call must ask for exactly the coordinates of the next recorded
    call (the draws are seeded and do not look at the values); the inner reader's coverage
    counters are fed as if it had been asked directly, under its current scope. Any other
    call (other coordinates, more calls than recorded, a reader without read_points)
    switches to direct reads for the rest, so the result never depends on the batching."""

    def __init__(self, reader: EmbeddingReader) -> None:
        self._r = reader
        self._calls: list[tuple[np.ndarray, np.ndarray]] = []
        self._offsets: list[int] = [0]
        self._table: np.ndarray | None = None
        self._next = 0
        self.mode = "record" if hasattr(reader, "read_points") else "direct"
        self.n_replayed = 0
        self.n_direct = 0

    def __getattr__(self, name: str):  # noqa: ANN204
        if name.startswith("__") or name == "_r":  # copy/pickle probe before __init__
            raise AttributeError(name)
        return getattr(self._r, name)

    # The EmbeddingReader protocol spelled out: isinstance() looks attributes up
    # statically and never reaches __getattr__.
    name = property(lambda self: self._r.name)
    n_dims = property(lambda self: self._r.n_dims)
    years = property(lambda self: self._r.years)
    coverage_stats = property(lambda self: self._r.coverage_stats)

    def polygon(self, geom_wgs84, at: tuple[float, float] | None = None):
        return self._r.polygon(geom_wgs84, at=at)

    def prefetch(self, geoms: Iterable, ats: Iterable | None = None) -> None:
        self._r.prefetch(geoms, ats=ats)

    def scope(self, source: str, split: str) -> contextlib.AbstractContextManager:
        return self._r.scope(source, split)

    def close(self) -> None:
        """The wrapped reader is closed by its owner."""

    def points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        if self.mode == "record":
            self._calls.append((lon.copy(), lat.copy()))
            self._offsets.append(self._offsets[-1] + len(lon))
            return np.ones((len(lon), len(self._r.years), self._r.n_dims), dtype=np.float32)
        if self.mode == "replay":
            i = self._next
            if (
                i < len(self._calls)
                and np.array_equal(self._calls[i][0], lon)
                and np.array_equal(self._calls[i][1], lat)
            ):
                self._next += 1
                stack = np.array(self._table[self._offsets[i] : self._offsets[i + 1]])
                self._r._count_points(stack)
                self.n_replayed += 1
                return stack
            _log(f"  point batch: call {i} differs from the recorded draws; reading directly")
            self.drop()
        self.n_direct += 1
        return self._r.points(lon, lat)

    def read(self, spill_path: str | Path | None = None) -> None:
        """Read every recorded point in one read_points() call (kept as a memmap at
        spill_path when given) and switch to replay."""
        if self.mode != "record":
            return
        n = self._offsets[-1]
        t0 = time.time()
        if n:
            lon = np.concatenate([c[0] for c in self._calls])
            lat = np.concatenate([c[1] for c in self._calls])
            table = self._r.read_points(lon, lat)
            self._table = cc.spill_array(table, spill_path) if spill_path is not None else table
            del table
        _log(
            f"  point batch: {len(self._calls)} draws, {n:,} points read in one pass "
            f"({time.time() - t0:.0f} s)"
        )
        self.mode = "replay"

    def drop(self) -> None:
        """Direct reads from now on; the table is let go and its spill file deleted (replay
        copies rows, so nothing still maps it)."""
        table, self.mode, self._table = self._table, "direct", None
        fname = getattr(table, "filename", None)
        del table
        if fname is not None:
            with contextlib.suppress(OSError):
                Path(fname).unlink()


# ------------------------------------------------------------------------------------------
# Native-grid pixel stores: TESSERA v1.1 dClimate, OlmoEarth v1.3
# ------------------------------------------------------------------------------------------


class PixelStoreReader(ReaderBase):
    """Reader over a native-grid pixel store (TESSERA dClimate, OlmoEarth v1.3): the
    polygon batching, the polygon cap and the AEF tile routing that TesseraReader brought
    in (I11), shared so every such product gets them. The backend (`self._dc`) provides
    extract_coords_multiyear(lon, lat) -> (N, T, D) float32 with zeros where a pixel-year
    is unembedded, _polygon_pixels(geom) -> (lon, lat) of its native pixel centres inside
    the polygon or None, and `source`. Subclasses set name, n_dims and `label` (logs).

    points(): backend.extract_coords_multiyear. polygon(): the native pixel centres inside
    the polygon (backend._polygon_pixels, rasterize with centre-in-polygon) read for every
    year, then the same full-coverage rule as AefReader. The UTM zone of the pixel grid
    follows the polygon centroid's longitude.

    prefetch(geoms) queues the polygons' pixel locations; the first polygon() call of a
    queued polygon reads it together with the queued polygons after it, up to batch_px
    pixels, in one sample_points call per year. Extractors ask in prefetch order, so each
    batch is used once and freed; memory stays at batch_px x T x 128 float32.

    A polygon with more than max_polygon_px pixel centres is subsampled to max_polygon_px
    before the read (seeded by `seed` and the polygon's WKB, so the draw does not depend
    on the order of the calls). The AEF reader caps after its read, at the same size, over
    the full-coverage pixels (AefReader doc); the extractors cap every polygon far below max_polygon_px afterwards
    (COLDCI_MAX_PX_PER_POLYGON), so the cap only changes which pool that final draw comes
    from. One 13.3 million pixel COLD-CI background polygon (47 GB as a float32 stack)
    killed the first B1 run on TESSERA.

    tile_routing (default on) applies AefReader's unit rule: a polygon whose routing point
    (`at`, the centroid every extractor passes; the centroid itself in prefetch) lies in
    no AEF tile box yields None, and the pixel centres of a routed polygon are clipped to
    that tile's box, as the AEF read of one tile file clips them. Without it the two
    products train on different unit sets: 880 COLD-CI polygons sit north of the AEF
    tiles and the dClimate mirror still holds pixels for 25 of them."""

    label = "store"

    def __init__(
        self,
        years: Iterable[int],
        backend,
        *,
        store: str | Path | None = None,
        batch_px: int = 200_000,
        max_polygon_px: int | None = 200_000,
        seed: int = 0,
        tile_routing: bool = True,
    ) -> None:
        super().__init__(years)
        self._dc = backend
        self.source = getattr(backend, "source", str(store))
        self.batch_px = int(batch_px)
        self.max_polygon_px = int(max_polygon_px) if max_polygon_px else None
        self.seed = int(seed)
        self.n_polygons_capped = 0
        self.tile_routing = bool(tile_routing)
        self.n_units_outside_tiles = 0
        self._order: list[bytes] = []
        self._pos: dict[bytes, int] = {}
        self._pix: dict[bytes, tuple[np.ndarray, np.ndarray] | None] = {}
        self._need: dict[bytes, int] = {}
        self._loaded: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.read_seconds = 0.0

    def _read(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        t0 = time.time()
        stack = self._dc.extract_coords_multiyear(lon, lat)
        self.read_seconds += time.time() - t0
        return stack

    def read_points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """points() without the coverage counters (PointBatcher reads with it). Under the
        sweep's --build-tiles (aef_classifier.BUILD_TILES, C1 timing builds only) points
        outside those AEF tiles are not read and come back unembedded, as the AEF point
        lookup leaves them."""
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        # Only a process that imported aef_classifier can have set BUILD_TILES.
        aef = sys.modules.get("aef_classifier")
        if aef is None or getattr(aef, "BUILD_TILES", None) is None:
            return self._read(lon, lat)
        inside = aef._tile_for_points(lon, lat) != ""
        out = np.zeros((len(lon), len(self.years), self.n_dims), dtype=np.float32)
        if inside.any():
            out[inside] = self._read(lon[inside], lat[inside])
        return out

    def points(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        stack = self.read_points(lon, lat)
        self._count_points(stack)
        return stack

    def _tile_box(self, geom, at) -> tuple[float, float, float, float] | None | bool:
        """AEF tile box of the routing point; None when no tile holds it; False = no routing."""
        if not self.tile_routing:
            return False
        import aef_classifier as aef  # at call time: tests monkeypatch it

        x, y = at if at is not None else (geom.centroid.x, geom.centroid.y)
        tile = aef._tile_for_points(np.array([x], float), np.array([y], float))[0]
        return aef.tile_bounds()[tile] if tile else None

    def _pixels(self, geom, at=None) -> tuple[np.ndarray, np.ndarray] | None:
        """Pixel centres inside the polygon: routed and clipped to its AEF tile box, then
        subsampled to max_polygon_px (see class doc)."""
        box = self._tile_box(geom, at)
        if box is None:
            self.n_units_outside_tiles += 1
            return None
        p = self._dc._polygon_pixels(geom)
        if p is not None and box:
            left, bottom, right, top = box
            keep = (p[0] >= left) & (p[0] <= right) & (p[1] >= bottom) & (p[1] <= top)
            if not keep.all():
                p = (p[0][keep], p[1][keep]) if keep.any() else None
        if p is None or self.max_polygon_px is None or len(p[0]) <= self.max_polygon_px:
            return p
        digest = hashlib.blake2b(geom.wkb, digest_size=8).digest()
        rng = np.random.default_rng([self.seed, int.from_bytes(digest, "little")])
        keep = np.sort(rng.choice(len(p[0]), self.max_polygon_px, replace=False))
        self.n_polygons_capped += 1
        _log(
            f"  {self.label} polygon capped before the read: {len(p[0]):,} -> "
            f"{self.max_polygon_px:,} px (seed {self.seed})"
        )
        return p[0][keep], p[1][keep]

    def prefetch(self, geoms: Iterable, ats: Iterable | None = None) -> None:
        # ats is not used: the queue routes on each polygon's centroid (see class doc).
        n_px = 0
        for g in geoms:
            key = g.wkb
            self._need[key] = self._need.get(key, 0) + 1
            if key in self._pix or key in self._loaded:
                continue
            p = self._pixels(g)
            self._pix[key] = p
            if p is not None:
                self._pos[key] = len(self._order)
                self._order.append(key)
                n_px += len(p[0])
        _log(f"  {self.label} prefetch: {len(self._pos):,} polygons queued, {n_px:,} px")

    def _load_batch(self, start: int) -> None:
        keys, lons, lats, total = [], [], [], 0
        for key in self._order[start:]:
            p = self._pix.get(key)
            if p is None or key in self._loaded:
                continue
            if keys and total + len(p[0]) > self.batch_px:
                break
            keys.append(key)
            lons.append(p[0])
            lats.append(p[1])
            total += len(p[0])
        lon, lat = np.concatenate(lons), np.concatenate(lats)
        _log(f"  {self.label} batch: {len(keys):,} polygons, {total:,} px")
        stack = self._read(lon, lat)
        bounds = np.cumsum([0] + [len(a) for a in lons])
        for key, a, b in zip(keys, bounds[:-1], bounds[1:], strict=True):
            self._loaded[key] = (stack[a:b], lon[a:b], lat[a:b])
            self._pix.pop(key, None)

    def _take(self, geom, at=None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        key = geom.wkb
        if key not in self._loaded and self._pix.get(key) is not None:
            self._load_batch(self._pos[key])
        if key in self._loaded:
            hit = self._loaded[key]
            self._need[key] -= 1
            if self._need[key] <= 0:
                del self._loaded[key], self._need[key]
            return hit
        if key in self._pix:  # queued but has no pixel centre inside
            self._need[key] -= 1
            if self._need[key] <= 0:
                del self._pix[key], self._need[key]
            return None
        p = self._pixels(geom, at)
        if p is None:
            return None
        return self._read(*p), p[0], p[1]

    def polygon(self, geom_wgs84, at: tuple[float, float] | None = None):
        hit = self._take(geom_wgs84, at)
        if hit is None:
            self.coverage_stats.add_failed_unit(self._scope)
            return None
        stack, lon, lat = hit
        emb = embedded_mask(stack)
        self.coverage_stats.add_pixels(self._scope, emb, unit=True)
        full = emb.all(axis=1)
        if not full.any():
            return None
        return stack[full], np.asarray(lon)[full], np.asarray(lat)[full]


class TesseraReader(PixelStoreReader):
    """TESSERA v1.1 dClimate (128 dims, native UTM 10 m grid per zone) from the local mirror,
    through tessera_dclimate.DclimateReader (points: sample_points with search_px=0, NaN
    to 0). Batching, cap and tile routing: PixelStoreReader."""

    name = "tessera"
    n_dims = N_DIMS["tessera"]
    label = "TESSERA"

    def __init__(
        self,
        years: Iterable[int],
        store: str | Path | None = None,
        batch_px: int = 200_000,
        dclimate=None,
        max_polygon_px: int | None = 200_000,
        seed: int = 0,
        tile_routing: bool = True,
    ) -> None:
        years = sorted(years)
        if dclimate is None:
            from tessera_dclimate import DclimateReader

            store = Path(store) if store is not None else tessera_store_path()
            if "cambridge" in str(store).lower():
                raise SystemExit(f"{store} is the cambridge variant; the sweep reads dClimate only")
            dclimate = DclimateReader(years, store=str(store))
        super().__init__(
            years,
            dclimate,
            store=store,
            batch_px=batch_px,
            max_polygon_px=max_polygon_px,
            seed=seed,
            tile_routing=tile_routing,
        )


# ------------------------------------------------------------------------------------------
# OlmoEarth v1.3
# ------------------------------------------------------------------------------------------


class OlmoReader(PixelStoreReader):
    """OlmoEarth v1.3 annual embeddings (int8 store, dequantised to float32; native UTM
    10 m grid per zone) from the local mirror, through olmo_store.OlmoStore. dims=128 is
    the product as delivered ('olmo'); dims=64 reads only the first 64 bands, the
    Matryoshka prefix ('olmo64'), and costs half the bytes. A pixel-year whose vector holds
    -128 (nodata) comes back all zero; a year whose shards are not on disk reads as
    unembedded everywhere (counted in the backend's absent_px, logged per call); the
    backend refuses to open a mirror that is incomplete against its manifest unless
    allowed (olmo_store.OlmoStore, env COMPASS_OLMO_ALLOW_INCOMPLETE=1).
    Batching, cap (max_polygon_px) and AEF tile routing: PixelStoreReader, as for TESSERA.
    Store: olmo_store_path() (data_paths 'olmo13_store', env COMPASS_OLMO13_STORE)."""

    label = "OlmoEarth"

    def __init__(
        self,
        years: Iterable[int],
        store: str | Path | None = None,
        dims: int = 128,
        batch_px: int = 200_000,
        backend=None,
        max_polygon_px: int | None = 200_000,
        seed: int = 0,
        tile_routing: bool = True,
    ) -> None:
        if dims not in (64, 128):
            raise ValueError(f"dims must be 64 or 128, got {dims}")
        self.name = "olmo" if dims == 128 else "olmo64"
        self.n_dims = N_DIMS[self.name]
        years = sorted(years)
        if backend is None:
            from olmo_store import OlmoStore

            store = Path(store) if store is not None else olmo_store_path()
            backend = OlmoStore(years, store, dims=dims)
        if getattr(backend, "dims", dims) != dims:
            raise ValueError(f"backend reads {backend.dims} dims, reader asked for {dims}")
        # Shard keys + sizes on disk (olmo_store.mirror_fingerprint); None for test fakes.
        self.store_fingerprint = getattr(backend, "fingerprint", None)
        super().__init__(
            years,
            backend,
            store=store,
            batch_px=batch_px,
            max_polygon_px=max_polygon_px,
            seed=seed,
            tile_routing=tile_routing,
        )

    def close(self) -> None:
        if self._dc is not None and hasattr(self._dc, "close"):
            self._dc.close()
        self._dc = None


# ------------------------------------------------------------------------------------------
# Factory, legacy adapter, coverage block
# ------------------------------------------------------------------------------------------


def open_reader(embedding: str, years: Iterable[int], tiles: Iterable[str] | None = None):
    """The reader of one product for `years` (tiles: AEF tiles to open, see AefReader.open)."""
    cc.guard_mirror_read(f"the {embedding} embeddings (open_reader)")
    if embedding == "aef":
        return AefReader.open(years, tiles=tiles)
    if embedding == "tessera":
        return TesseraReader(years)
    if embedding in ("olmo", "olmo64"):
        return OlmoReader(years, dims=N_DIMS[embedding])
    raise ValueError(f"embedding must be one of {EMBEDDINGS}, got {embedding!r}")


def as_reader(obj, kind: str) -> EmbeddingReader:
    """Accept a reader, or the dicts the extractors took before I11 (kind 'srcs': year ->
    open dataset; 'tile_srcs': year -> {tile: open dataset}; 'paths': year -> path), so
    callers outside the sweep keep working. The wrapped datasets are not closed here."""
    if isinstance(obj, EmbeddingReader):
        return obj
    if not isinstance(obj, dict):
        raise TypeError(f"expected an EmbeddingReader or a dict, got {type(obj).__name__}")
    years = sorted(obj)
    if kind == "srcs":
        return AefReader(years, srcs=obj)
    if kind == "tile_srcs":
        return AefReader(years, tile_srcs=obj)
    if kind == "paths":
        return AefReader(years, paths=obj)
    raise ValueError(f"unknown legacy kind {kind!r}")


def tessera_aoi_coverage(years: Iterable[int], path: Path | None = None) -> dict:
    """{year: {unembedded_land_pct, unembedded_tree_pct, by_zone: {zone: unembedded_pct}}}
    from dclimate_coverage_aoi.json (AOI-wide, 2000 random 64 x 64 windows); null for a
    year the file does not hold."""
    path = TESSERA_COVERAGE_JSON if path is None else path
    doc = json.loads(Path(path).read_text()) if Path(path).is_file() else {}
    per_year = doc.get("per_year", {})
    out: dict[str, dict | None] = {}
    for y in years:
        rec = per_year.get(str(y))
        out[str(y)] = (
            None
            if rec is None
            else {
                "unembedded_land_pct": rec.get("unembedded_land_pct"),
                "unembedded_tree_pct": rec.get("unembedded_tree_pct"),
                "by_zone": {
                    z: v.get("unembedded_pct") for z, v in (rec.get("by_zone") or {}).items()
                },
            }
        )
    return out


def extraction_summary(stats: dict, windows: list[list[int]]) -> dict:
    """CoverageStats.to_dict() -> per '<source>/<split>': the counters plus the shares
    (pixels embedded in all years, units that lost every pixel) and the pixels embedded in
    every year of each window. Pixel counts are before the per-polygon pixel cap and the
    [:n_target] trim of the bulk samplers."""
    years = stats["years"]
    out: dict[str, dict] = {}
    for key, e in sorted(stats["entries"].items()):
        req = e["n_px_requested"]
        rec = {k: v for k, v in e.items() if k != "patterns"}
        rec["share_px_embedded_all_years"] = e["n_px_embedded_all_years"] / req if req else None
        if e["kind"] == "polygon":
            lost = e["n_units_no_pixels"] + e["n_units_all_lost"]
            rec["share_units_lost_every_pixel"] = lost / e["n_units"] if e["n_units"] else None
        else:
            rec["n_units"] = None
        rec["n_px_embedded_window"] = {
            f"{w[0]}-{w[-1]}": embedded_in_window(e, years, w)
            for w in windows
            if set(w) <= set(years)
        }
        out[key] = rec
    return out


def coverage_block(
    embedding: str,
    n_dims: int,
    years: list[int],
    windows: list[list[int]],
    stats: dict | None,
    fallback: dict | None = None,
    per_year: dict | None = None,
) -> dict:
    """The 'coverage' block of run_config.json and metrics.json (I11, TESSERA
    path assessment, section 4). per_year: AOI-wide dClimate gaps for TESSERA
    (null for AEF, which has no such file and no gaps on the AOI). extraction: per source
    and split from the reader's counters; a dataset cache built before the counters existed
    gives null there and 'extraction_from_cache' (units and kept pixels only) instead.
    years_required: the extractors keep a pixel only when it is embedded in every one of
    these years, not only in the window's. per_year: the TESSERA AOI gaps as recorded
    at build time (the sweep's --fit-only passes the cache's copy instead of reading
    dclimate_coverage_aoi.json)."""
    if per_year is None and embedding == "tessera":
        per_year = tessera_aoi_coverage(years)
    return {
        "embedding": embedding,
        "n_dims": n_dims,
        "years_required": list(years),
        "per_year": per_year if embedding == "tessera" else None,
        "per_year_source": str(TESSERA_COVERAGE_JSON) if embedding == "tessera" else None,
        "extraction": extraction_summary(stats, windows) if stats else None,
        "extraction_from_cache": fallback if not stats else None,
    }
