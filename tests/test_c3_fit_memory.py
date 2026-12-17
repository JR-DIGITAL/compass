"""C3-s fix (2026-10-30): --fit-only and rq1_eval read the dataset cache through memory
maps and copy only the window years (the full load plus concatenation of a 46 GiB cache
peaked at 94 GB on h200)."""

from __future__ import annotations

import json

import aef_yearwindow_sweep as sweep
import compass_common as cc
import numpy as np
import pytest
import rq1_eval
from test_c2_dataset_build import _stamps
from test_sweep_spec_b1 import synthetic_aoi  # noqa: F401 (fixture)


def test_stacked_rows_matches_concatenate(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 4, 3)).astype(np.float32)
    b = rng.normal(size=(5, 4, 3)).astype(np.float32)
    np.savez(tmp_path / "c.npz", a=a, b=b)
    mm = [cc.npz_member_memmap(tmp_path / "c.npz", k) for k in ("a", "b")]
    assert all(isinstance(m, np.memmap) for m in mm)
    full = np.concatenate([a, b])
    for parts in ([a, b], mm):
        x = sweep.StackedRows(parts, chunk=2)
        assert x.shape == full.shape
        assert len(x) == len(full)
        years = [2019, 2020, 2021, 2022]
        for window in ([2020], [2019, 2020, 2021], [2022, 2019]):
            np.testing.assert_array_equal(
                sweep.slice_window(x, years, window), sweep.slice_window(full, years, window)
            )
            np.testing.assert_array_equal(
                sweep.pool_window(x, years, window), sweep.pool_window(full, years, window)
            )
        np.testing.assert_array_equal(x[:, 1, :], full[:, 1, :])
    np.savez_compressed(tmp_path / "z.npz", a=a)  # compressed: loaded, not mapped
    z = sweep.load_dataset_cache(tmp_path / "z.npz", mmap=True)["a"]
    assert not isinstance(z, np.memmap)
    np.testing.assert_array_equal(z, a)
    with pytest.raises(TypeError):
        sweep.StackedRows([a, b])[0]
    with pytest.raises(ValueError, match="differ"):
        sweep.StackedRows([a, b[:, :2]])


def test_fit_only_mmap_gives_the_in_ram_result(synthetic_aoi, tmp_path, monkeypatch, small_heads):  # noqa: F811
    _stamps(monkeypatch, "20261030")
    monkeypatch.setattr(cc, "MIRROR_GUARD", None)
    sweep.main(["--spec-b1", "--years", "2020,2021", "--windows", "2020-2020", "--models",
                "lr", "--build-only"])  # fmt: skip
    cache = json.loads(
        (tmp_path / "out" / "yrwindow_20261030_000000" / "run_config.json").read_text()
    )["dataset_cache"]
    loaded = sweep.load_dataset_cache(cache, mmap=True)
    assert isinstance(loaded["cocoa_stack"], np.memmap)
    assert isinstance(loaded["ghana_cocoa_holdout"], np.memmap)
    plain = sweep.load_dataset_cache(cache)
    assert set(plain) == set(loaded)
    for k in plain:
        if isinstance(plain[k], np.ndarray) and plain[k].dtype != object:
            np.testing.assert_array_equal(plain[k], loaded[k], err_msg=k)

    real = sweep.load_dataset_cache
    metrics = {}
    for mmap in (True, False):
        monkeypatch.setattr(
            sweep,
            "load_dataset_cache",
            lambda p, stacks=True, mmap=False, _m=mmap: real(p, stacks, _m),
        )
        sweep.main(["--fit-only", "--cache", cache, "--models", "lr,xgb", "--windows",
                    "2020-2020,2021-2021", "--pooled"])  # fmt: skip
        run = sorted((tmp_path / "out").glob("yrwindow_20261030_*"))[-1]
        metrics[mmap] = json.loads((run / "metrics.json").read_text())
    monkeypatch.setattr(sweep, "load_dataset_cache", real)

    def strip(d: object) -> object:
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if "time" not in k and "seconds" not in k}
        if isinstance(d, list):
            return [strip(v) for v in d]
        return d

    assert strip(metrics[True]) == strip(metrics[False])

    # rq1_eval's held-out arrays come as memory maps with the same values.
    hold = rq1_eval.load_holdout(sweep.Path(cache), [2020, 2021], chunk=3)
    assert hold.X
    for k, arr in hold.X.items():
        assert isinstance(arr, np.memmap), k
        np.testing.assert_array_equal(arr, plain[k])
