"""rq1_eval on a run folder copied from another host (2026-10-31): resolve_cache maps the
recorded dataset_cache through COMPASS_PATH_MAP instead of falling back to the local
cache folder."""

from __future__ import annotations

import json

import aef_window_eval as awe


def test_recorded_cache_goes_through_the_path_map(tmp_path, monkeypatch):
    here = tmp_path / "here"
    here.mkdir()
    cache = here / "c.npz"
    cache.write_bytes(b"")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps({"dataset_cache": "/otherhost/data/c.npz"}))
    monkeypatch.setenv("COMPASS_PATH_MAP", f"/otherhost/data={here}")
    assert awe.resolve_cache(run, "all", None) == cache
    explicit = tmp_path / "x.npz"
    assert awe.resolve_cache(run, "all", explicit) == explicit
