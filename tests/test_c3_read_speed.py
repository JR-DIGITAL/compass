"""C3 smoke fixes (2026-10-29): spill release on an NFS mount, threaded AEF point
lookups, the AEF polygon prefetch on worker threads and the AEF polygon pixel cap."""

from __future__ import annotations

import json

import aef_classifier as aef
import compass_common as cc
import compass_embeddings as ce
import numpy as np
import pytest
from shapely.geometry import box
from test_sweep_spec_b1 import BOTTOM, LEFT, RES, YEARS, synthetic_aoi  # noqa: F401


def _polys() -> tuple[list, list]:
    """Squares inside the synthetic tile, one outside it (unrouted), one straddling its
    north edge, plus their centroids as routing points."""
    geoms = [box(LEFT + 0.01 * i, BOTTOM + 0.01 * i, LEFT + 0.01 * i + 0.004,
                 BOTTOM + 0.01 * i + 0.003) for i in range(1, 15)]  # fmt: skip
    geoms.append(box(5.0, 5.0, 5.01, 5.01))  # no tile
    geoms.append(box(LEFT + 0.05, BOTTOM + 0.195, LEFT + 0.06, BOTTOM + 0.21))
    ats = [(g.centroid.x, g.centroid.y) for g in geoms]
    return geoms, ats


def _read_all(reader, geoms, ats, prefetch: bool) -> list:
    if prefetch:
        reader.prefetch(geoms, ats=ats)
    out = []
    with reader.scope("coldci_cocoa", "train"):
        for g, a in zip(geoms, ats, strict=True):
            out.append(reader.polygon(g, at=a))
    return out


def _same(a: list, b: list) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert (x is None) == (y is None)
        if x is not None:
            for u, v in zip(x, y, strict=True):
                np.testing.assert_array_equal(u, v)


def test_prefetch_threads_give_the_sequential_result(synthetic_aoi, monkeypatch):  # noqa: F811
    geoms, ats = _polys()
    monkeypatch.setattr(cc, "READ_THREADS", 1)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as r1:
        seq = _read_all(r1, geoms, ats, prefetch=True)  # 1 thread: prefetch is a no-op
        cov1 = r1.coverage_stats.to_dict()
    monkeypatch.setattr(cc, "READ_THREADS", 3)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as r3:
        r3.lookahead = 2
        par = _read_all(r3, geoms, ats, prefetch=True)
        cov3 = r3.coverage_stats.to_dict()
        assert len(r3._tl_opened) > 0  # the worker threads read with their own handles
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as rb:
        rb.lookahead_px = 1  # the pixel bound: one polygon in flight at a time
        bounded = _read_all(rb, geoms, ats, prefetch=True)
    _same(seq, bounded)
    _same(seq, par)
    assert cov1 == cov3
    assert seq[-2] is None  # the polygon outside every tile
    assert sum(x is not None for x in seq) >= 14
    assert seq[0][0].dtype == np.float32
    assert seq[0][0].shape[1:] == (len(YEARS), 64)


def test_prefetch_out_of_order_falls_back_to_direct_reads(synthetic_aoi, monkeypatch):  # noqa: F811
    geoms, ats = _polys()
    monkeypatch.setattr(cc, "READ_THREADS", 1)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as r1:
        ref = _read_all(r1, geoms, ats, prefetch=False)
    monkeypatch.setattr(cc, "READ_THREADS", 3)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as r3:
        r3.prefetch(geoms[::-1], ats=ats[::-1])
        with r3.scope("coldci_cocoa", "train"):
            got = [r3.polygon(g, at=a) for g, a in zip(geoms, ats, strict=True)]
        assert r3._queue is None
        assert not r3._futs
    _same(ref, got)


def test_polygon_cap_keeps_a_seeded_subset(synthetic_aoi, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cc, "READ_THREADS", 1)
    g = box(LEFT + 0.02, BOTTOM + 0.02, LEFT + 0.02 + 20 * RES, BOTTOM + 0.02 + 10 * RES)
    at = (g.centroid.x, g.centroid.y)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES, max_polygon_px=None) as r:
        full_px, fx, fy = r.polygon(g, at=at)
        cov_full = r.coverage_stats.to_dict()
    assert len(full_px) == 200
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES, max_polygon_px=50) as r:
        px, xs, ys = r.polygon(g, at=at)
        again = r.polygon(g, at=at)
        assert r.n_polygons_capped == 2
        cov_cap = r.coverage_stats.to_dict()
    assert len(px) == 50
    # A subset of the full rows, in crop order, with matching centres.
    pos = {(round(x, 9), round(y, 9)): i for i, (x, y) in enumerate(zip(fx, fy, strict=True))}
    idx = np.array([pos[(round(x, 9), round(y, 9))] for x, y in zip(xs, ys, strict=True)])
    assert np.all(np.diff(idx) > 0)
    np.testing.assert_array_equal(px, full_px[idx])
    np.testing.assert_array_equal(again[0], px)  # seeded by the polygon, not the call
    # The counters see every pixel either way.
    e_full = cov_full["entries"]["unscoped"]
    e_cap = cov_cap["entries"]["unscoped"]
    assert e_cap["n_px_requested"] == 2 * e_full["n_px_requested"]


def test_threaded_point_lookup_matches_one_thread(synthetic_aoi, monkeypatch):  # noqa: F811
    rng = np.random.default_rng(1)
    xs = LEFT + rng.uniform(0, 0.2, 3000)
    ys = BOTTOM + rng.uniform(0, 0.2, 3000)
    xs[:5] = 9.0  # outside the tile: zero rows
    paths = dict.fromkeys(YEARS)
    monkeypatch.setattr(cc, "READ_THREADS", 1)
    one = aef.lookup_all_years(xs, ys, paths)
    monkeypatch.setattr(cc, "READ_THREADS", 4)
    four = aef.lookup_all_years(xs, ys, paths)
    np.testing.assert_array_equal(one, four)
    assert np.all(one[:5] == 0)
    assert np.all(one[5:].any(axis=2))


def test_spill_release_survives_a_refused_truncate(tmp_path, monkeypatch):
    spill = tmp_path / "x.spill-h-1"
    arr = cc.spill_array(np.ones((4, 2), dtype=np.float32), spill / "a.npy")

    def refuse(fd: int, n: int) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(cc.os, "ftruncate", refuse)
    assert cc.release_spill_file(arr, spill) is None
    assert (spill / "a.npy").exists()  # left for the rmtree after a good build
    monkeypatch.undo()
    assert cc.release_spill_file(arr, spill) == (spill / "a.npy").resolve()
    assert not (spill / "a.npy").exists()


def test_spill_release_uses_a_descriptor_not_the_path(tmp_path, monkeypatch):
    """The NFS share used for the runs refuses os.truncate(path) with EINVAL; ftruncate works there."""
    spill = tmp_path / "x.spill-h-1"
    arr = cc.spill_array(np.ones((4, 2), dtype=np.float32), spill / "a.npy")

    def no_path_truncate(*a: object, **k: object) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(cc.os, "truncate", no_path_truncate)
    assert cc.release_spill_file(arr, spill) is not None


def test_point_batcher_replays_and_falls_back(synthetic_aoi, monkeypatch):  # noqa: F811
    rng = np.random.default_rng(2)
    calls = [(LEFT + rng.uniform(0, 0.2, n), BOTTOM + rng.uniform(0, 0.2, n)) for n in (50, 70)]
    monkeypatch.setattr(cc, "READ_THREADS", 1)
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as ref:
        with ref.scope("forest", "train"):
            want = [ref.points(*c) for c in calls]
        cov_ref = ref.coverage_stats.to_dict()
    n_read = []
    with ce.AefReader.open(YEARS, tiles=aef.AEF_TILES) as r:
        real = r.read_points
        monkeypatch.setattr(r, "read_points", lambda x, y: n_read.append(len(x)) or real(x, y))
        pb = ce.PointBatcher(r)
        with pb.scope("forest", "train"):
            for c in calls:
                assert np.all(pb.points(*c) == 1)  # record: placeholder values
        assert r.coverage_stats.to_dict()["entries"] == {}
        pb.read()
        assert n_read == [120]  # one read for both draws
        with pb.scope("forest", "train"):
            got = [pb.points(*c) for c in calls]
        assert pb.n_replayed == 2
        assert r.coverage_stats.to_dict() == cov_ref
        # A draw that was not recorded: direct read, same values.
        extra = pb.points(*calls[0])
        assert pb.mode == "direct"
        assert pb.n_direct == 1
    for a, b in zip(want, got, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(extra, want[0])


def test_build_with_point_batch_equals_direct_reads(synthetic_aoi, tmp_path, monkeypatch):  # noqa: F811
    import aef_yearwindow_sweep as sweep
    from test_sweep_spec_b1 import _build

    kw = {"seed": 0, "h3_cv_groups": True, "cross_source_buffer_m": 100.0,
          "exclude_drone_pluto": True, "map_holdout": True,
          "holdout_cells": synthetic_aoi["cells"], "dedupe_tiles": True}  # fmt: skip
    out = {}
    for batch in (True, False):
        monkeypatch.setattr(sweep, "BATCH_MAP_POINTS", batch)
        monkeypatch.setattr(cc, "READ_THREADS", 3 if batch else 1)
        out[batch] = _build(cache_dir=tmp_path / f"c{batch}", **kw)
    info = json.loads(str(out[True]["build_info_json"].item()))
    pb = info["point_batch"]
    assert pb["draws_recorded"] == pb["draws_replayed"] == 4  # forest, WorldCover, 2 held out
    assert pb["direct_reads"] == 0
    info_off = json.loads(str(out[False]["build_info_json"].item()))
    assert info_off["point_batch"]["draws_recorded"] == 0
    keys = {k for k in out[True] if not k.startswith("_")} - {"build_info_json"}
    assert keys == {k for k in out[False] if not k.startswith("_")} - {"build_info_json"}
    for k in sorted(keys):
        a, b = out[True][k], out[False][k]
        if isinstance(a, cc.RowStack):
            a, b = a.to_array(), b.to_array()
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=k)
    for k in ("extract_seconds", "point_batch"):
        info.pop(k, None)
        info_off.pop(k, None)
    assert info.get("coverage") == info_off.get("coverage")


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
