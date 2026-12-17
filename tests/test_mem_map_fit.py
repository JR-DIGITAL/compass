"""paper_tables_v2.mem_map_fit_section: macros and guards of the lean map-classifier refit, on
synthetic folders."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import paper_tables_v2 as P
import pytest
from rq1_paper_tables import ResultError

if TYPE_CHECKING:
    from pathlib import Path

T_MAP = {"aef": 0.3528, "tessera": 0.3546, "olmo": 0.3690}
T_REFIT = {"aef": 0.3528, "tessera": 0.3576, "olmo": 0.3690}  # TESSERA: same map grid only


class _Src:
    def __init__(self, root: Path) -> None:
        self.root = self.maps_root = root
        self.cfg = {"mem_map_fit": {p: f"MEM_both_{p}" for p in P.MAIN3}}

    def path_for(self, kind: str, rel: str | None, *a: object, **k: object) -> Path | None:
        return None if rel is None else self.root / rel

    def section(self, *key: str) -> dict:
        assert key == ("maps", "jobs")
        return {p: f"{p}_gh" for p in P.MAIN3}


def _setup(tmp_path: Path, peaks: dict | None = None, **meta_over: object) -> _Src:
    for p in P.MAIN3:
        w = tmp_path / f"{p}_gh" / "window_2019-2021"
        w.mkdir(parents=True)
        grid = round(-(-T_MAP[p] * 100 // 1)) / 100
        (w / "manifest.json").write_text(
            json.dumps({"t_star": T_MAP[p], "t_star_on_map_grid": grid})
        )
        d = tmp_path / f"MEM_both_{p}"
        d.mkdir()
        meta = {"lean_xgb": True, "config": "both", "head": "xgb", "scaler": False}
        meta |= {"head_seed": 0, "t_star": T_REFIT[p], **meta_over}
        (d / "model_both_xgb.meta.json").write_text(json.dumps(meta))
        cv, fit = (peaks or {}).get(p, (30720.0, 40960.0))
        stages = [
            {"name": "load_training", "peak_rss_mib": 20480.0},
            {"name": "cv:both:xgb", "peak_rss_mib": cv},
            {"name": "fit:both:xgb", "peak_rss_mib": fit},
        ]
        (d / "cost_log.json").write_text(json.dumps({"stages": stages}))
    return _Src(tmp_path)


def test_macros(tmp_path: Path) -> None:
    src = _setup(tmp_path, peaks={"olmo": (51200.0, 53760.0)})
    m, out = P.Macros(), {}
    P.mem_map_fit_section(m, src, out)
    text = m.render("")
    assert r"\newcommand{\rqCostMapFitRssAef}{40}" in text
    assert r"\newcommand{\rqCostMapFitRssMax}{53}" in text
    assert out["map_fit_rss"]["olmo"] == pytest.approx(52.5)


def test_peak_must_be_in_final_fit(tmp_path: Path) -> None:
    """A run that kept the cache pages peaks while loading: load = CV = fit (ru_maxrss)."""
    src = _setup(tmp_path, peaks={"tessera": (20480.0, 20480.0)})
    with pytest.raises(ResultError, match="not reached in the final fit"):
        P.mem_map_fit_section(P.Macros(), src, {})


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"lean_xgb": False}, "lean path"),
        ({"head_seed": 1}, "config/head/scaler/seed"),
        ({"scaler": True}, "config/head/scaler/seed"),
    ],
)
def test_meta_guards(tmp_path: Path, over: dict, match: str) -> None:
    src = _setup(tmp_path, **over)
    with pytest.raises(ResultError, match=match):
        P.mem_map_fit_section(P.Macros(), src, {})


def test_threshold_guard(tmp_path: Path) -> None:
    src = _setup(tmp_path)
    meta = tmp_path / "MEM_both_aef" / "model_both_xgb.meta.json"
    doc = json.loads(meta.read_text())
    meta.write_text(json.dumps({**doc, "t_star": 0.3531}))  # same grid, no longer exact
    with pytest.raises(ResultError, match="expects exact=True"):
        P.mem_map_fit_section(P.Macros(), src, {})
