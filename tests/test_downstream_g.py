"""Downstream scripts on the G set-up (synthetic data): the class drop (galamsey) applied
as rq1_eval --drop-classes does, the COLD-CI caps of the run reaching E4's re-extraction,
the --run/--results/--heads plumbing and the multi-product options of T7, E7 and C1."""

import json
from collections.abc import Callable
from pathlib import Path

import c1_cost_table as c1
import e2_shade_strata as e2
import e4_kalischek_units as e4
import e7_map_figure as e7
import kalischek_band_check as kb
import kalischek_share_check as ks
import numpy as np
import pandas as pd
import pytest
import rq1_eval
import t3_young_farm as t3
import t7_calibration as t7
import x5_distance as x5
import young_farm_trajectory as yf
from test_rq1_eval import POINT_CLASSES, fake  # noqa: F401  (module fixture, reused)


def _results(path: Path, drop=None, units_from=None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    dp = {"drop_classes": drop, "units_from": units_from}
    (path / "rq1_eval_summary.json").write_text(json.dumps({"data_paths": dp}))
    return path


def _model(run: Path, key: str, mode: str, head: str, years, joblib_file: bool = True) -> None:
    run.mkdir(parents=True, exist_ok=True)
    meta = {"config_key": key, "mode": mode, "model": head, "years": years}
    (run / f"model_{key}.meta.json").write_text(json.dumps(meta))
    if joblib_file:
        (run / f"model_{key}.joblib").write_bytes(b"x")


# --------------------------------------------------------------------------------------
# rq1_eval helpers shared by the downstream scripts
# --------------------------------------------------------------------------------------
def test_check_results_drop(tmp_path):
    res = _results(tmp_path / "gh", drop=["galamsey"])
    assert rq1_eval.check_results_drop(res, ["galamsey"])["drop_classes"] == ["galamsey"]
    with pytest.raises(SystemExit, match="pass --drop-classes galamsey"):
        rq1_eval.check_results_drop(res, [])
    old = _results(tmp_path / "b1")
    rq1_eval.check_results_drop(old, [])
    with pytest.raises(SystemExit, match="pass no --drop-classes"):
        rq1_eval.check_results_drop(old, ["galamsey"])
    gs = _results(tmp_path / "gs", drop=["galamsey"], units_from="R_tessera & R_olmo")
    with pytest.raises(SystemExit, match="GH_<product>"):
        rq1_eval.check_results_drop(gs, ["galamsey"])
    with pytest.raises(SystemExit, match="rq1_eval output folder"):
        rq1_eval.check_results_drop(tmp_path / "nothing", [])


def test_find_model_and_heads(tmp_path):
    run = tmp_path / "run"
    tr = [2019, 2020, 2021]
    _model(run, "2019-2021", "concat", "lr", tr)
    _model(run, "2019-2021_xgb", "concat", "xgb", tr)
    _model(run, "2019-2021_pooled_xgb", "pooled", "xgb", tr)
    _model(run, "2019-2021_rf", "concat", "rf", tr, joblib_file=False)  # merged run, no joblib
    assert rq1_eval.find_model(run, "xgb", "concat", tr)["config_key"] == "2019-2021_xgb"
    assert rq1_eval.find_model(run, "xgb", "pooled", tr)["config_key"] == "2019-2021_pooled_xgb"
    assert rq1_eval.find_model(run, "lr", "concat", tr)["config_key"] == "2019-2021"
    with pytest.raises(SystemExit, match="missing"):
        rq1_eval.find_model(run, "rf", "concat", tr)
    with pytest.raises(SystemExit, match="found 0"):
        rq1_eval.find_model(run, "lr", "pooled", tr)
    assert rq1_eval.parse_heads("xgb, lr,xgb") == ["xgb", "lr"]
    for bad in ("", "xgb,svm"):
        with pytest.raises(SystemExit, match="--heads"):
            rq1_eval.parse_heads(bad)


def _holdout(units_by_comp: dict, cls_by_comp: dict) -> rq1_eval.Holdout:
    X, meta = {}, {}
    for k, u in units_by_comp.items():
        u = np.asarray(u, dtype=object)
        X[k] = np.arange(len(u) * 3 * 2, dtype=np.float32).reshape(len(u), 3, 2)
        meta[k] = {
            "units": u,
            "sources": np.full(len(u), k, dtype=object),
            "cells": np.full(len(u), "c", dtype=object),
            "cls": np.asarray(cls_by_comp[k], dtype=object),
        }
    return rq1_eval.Holdout(
        X=X, meta=meta, years=[2019, 2020, 2021], nodata_rows={k: {} for k in X}
    )


def test_class_drop_masks_match_drop_classes():
    hold = _holdout(
        {"ghana_bg_holdout": ["p1", "p1", "p2", "p3"], "coldci_bg_holdout": ["b1"]},
        {
            "ghana_bg_holdout": ["galamsey", "galamsey", "rubber", "oil_palm"],
            "coldci_bg_holdout": ["background"],
        },
    )
    masks = rq1_eval.class_drop_masks(hold, ["galamsey"])
    assert masks["ghana_bg_holdout"].tolist() == [False, False, True, True]
    assert masks["coldci_bg_holdout"].tolist() == [True]
    rec = rq1_eval.drop_classes(hold, ["galamsey"], chunk=10)
    assert rec["units_dropped"] == {"galamsey": 1}
    assert hold.meta["ghana_bg_holdout"]["units"].tolist() == ["p2", "p3"]
    with pytest.raises(SystemExit, match="not among"):
        rq1_eval.class_drop_masks(hold, ["mining"])


# --------------------------------------------------------------------------------------
# E4: COLD-CI caps and the drop on the coordinate arrays
# --------------------------------------------------------------------------------------
def test_coldci_caps_from_run_config():
    assert e4.coldci_caps({}) == {}  # B1: built with the extractor defaults
    g = {"coldci_max_polygons": None, "coldci_max_px_per_polygon": 3000}
    assert e4.coldci_caps(g) == {"max_polygons": None, "max_px_per_polygon": 3000}


def test_extract_heldout_passes_the_run_caps(monkeypatch):
    import aef_classifier as aef
    import compass_common as cc

    calls = []

    class FakeReader:
        def __init__(self) -> None:
            self.hits: list = []

        @classmethod
        def open(cls, years: list[int], tiles: list | None = None) -> "FakeReader":
            return cls()

        def close(self) -> None:
            pass

    def extractor(name: str) -> Callable:
        def f(*a: object, meta_out: dict, **k: object) -> tuple:
            calls.append((name, k))
            meta_out["units"] = np.array([], dtype=object)
            empty = np.array([], dtype=object)
            return np.zeros((0, 3, 2)), empty, np.array([]), np.array([])

        return f

    monkeypatch.setattr(aef, "DEDUPE_TILES", aef.DEDUPE_TILES)  # restored after the test
    monkeypatch.setattr(e4, "_recording_reader_cls", lambda: FakeReader)
    monkeypatch.setattr(cc, "load_coldci", lambda: "coldci")
    monkeypatch.setattr(cc, "load_cssvd", lambda **k: "cssvd")
    monkeypatch.setattr(cc, "aef_path", lambda y: f"/x/aef_30NVN_{y}.tif")
    for n in (
        "extract_ghana_cocoa_multiyear",
        "extract_ghana_background_multiyear",
        "extract_cssvd_multiyear",
        "extract_coldci_multiyear",
    ):
        monkeypatch.setattr(aef, n, extractor(n))
    cfg = {"holdout_frac": 0.2, "score_cssvd_holdout": True, "seed": 0}
    g = {**cfg, "coldci_max_polygons": None, "coldci_max_px_per_polygon": 3000}
    keys = [k for k, _ in e4.extract_heldout(g, set(), [2019, 2020, 2021])]
    assert keys == list(e4.COMPONENTS)
    coldci = [k for n, k in calls if n == "extract_coldci_multiyear"]
    assert len(coldci) == 2
    for k in coldci:  # every polygon, 3,000-px outlier cap: no silent 5,000-polygon default
        assert k["max_polygons"] is None
        assert k["max_px_per_polygon"] == 3000
    calls.clear()
    list(e4.extract_heldout(cfg, set(), [2019, 2020, 2021]))  # old run: extractor defaults
    for _n, k in calls:
        assert "max_polygons" not in k
        assert "max_px_per_polygon" not in k


def test_coords_with_drop_keeps_rows_aligned(tmp_path):
    comps = {"ghana_bg_holdout": ["p1", "p1", "p2", "p3"], "ghana_cocoa_holdout": ["f1", "f2"]}
    cls = {
        "ghana_bg_holdout": ["galamsey", "galamsey", "rubber", "oil_palm"],
        "ghana_cocoa_holdout": ["cocoa", "cocoa"],
    }
    arrays = {}
    for k, u in comps.items():
        arrays[f"{k}_units"] = np.array(u)
        arrays[f"{k}_lon"] = np.arange(len(u), dtype=float)
        arrays[f"{k}_kalischek_p100"] = np.arange(len(u), dtype=np.uint8) + 10
    np.savez(tmp_path / "coords.npz", meta_json=np.array("{}"), **arrays)

    hold = _holdout(comps, cls)
    coords, rec = e4.coords_with_drop(tmp_path / "coords.npz", hold, list(comps), [], chunk=10)
    assert rec is None
    assert coords["ghana_bg_holdout_units"].tolist() == comps["ghana_bg_holdout"]

    coords, rec = e4.coords_with_drop(
        tmp_path / "coords.npz", hold, list(comps), ["galamsey"], chunk=10
    )
    assert rec["units_dropped"] == {"galamsey": 1}
    for k in comps:  # coordinates and Holdout stay row-aligned after the drop
        assert coords[f"{k}_units"].tolist() == hold.meta[k]["units"].tolist()
        assert len(coords[f"{k}_lon"]) == len(hold.X[k])
    assert coords["ghana_bg_holdout_lon"].tolist() == [2.0, 3.0]
    assert coords["ghana_bg_holdout_kalischek_p100"].tolist() == [12, 13]

    other = _holdout(
        {"ghana_bg_holdout": ["p2", "p1", "p1", "p3"]},
        {"ghana_bg_holdout": cls["ghana_bg_holdout"]},
    )
    with pytest.raises(SystemExit, match="out of step"):
        e4.coords_with_drop(tmp_path / "coords.npz", other, ["ghana_bg_holdout"], [], 10)


def test_e4_requires_run_and_results():
    with pytest.raises(SystemExit):
        e4.parse_args([])
    with pytest.raises(SystemExit):  # --aux-pixels required (not read from the GH folder)
        e4.parse_args(["--run", "r", "--results", "s", "--out", "o"])
    a = e4.parse_args(
        ["--run", "r", "--results", "s", "--out", "o", "--aux-pixels", "a.npz"]
        + ["--drop-classes", "galamsey", "--holdout-cells", "h.json"]
    )
    assert a.holdout_cells == Path("h.json")
    assert a.drop_classes == "galamsey"
    assert a.head == "xgb"


# --------------------------------------------------------------------------------------
# argument plumbing: required --run/--results, default head xgb
# --------------------------------------------------------------------------------------
def test_t3_args():
    with pytest.raises(SystemExit):
        t3.parse_args(["--run", "r", "--results", "s", "--out", "o"])  # --coords required
    a = t3.parse_args(["--run", "r", "--results", "s", "--coords", "c", "--out", "o"])
    assert a.heads == ["xgb", "lr"]  # the heads rq1_paper_tables reads
    assert a.drop_classes == []
    a = t3.parse_args(
        [
            "--run",
            "r",
            "--results",
            "s",
            "--coords",
            "c",
            "--out",
            "o",
            "--heads",
            "xgb,lr",
            "--drop-classes",
            "Galamsey",
        ]
    )
    assert a.heads == ["xgb", "lr"]
    assert a.drop_classes == ["galamsey"]


def test_e2_x5_band_share_trajectory_args(tmp_path):
    base = ["--run", "r", "--results", str(tmp_path)]
    with pytest.raises(SystemExit):
        e2.parse_args([*base, "--out", "o"])  # --coords required
    a = e2.parse_args([*base, "--coords", "c", "--out", "o"])
    assert a.heads == ["xgb", "lr"]
    assert a.drop_classes == []
    with pytest.raises(SystemExit):
        x5.parse_args(["--run", "r", "--out", "o"])
    a = x5.parse_args(["--run", "r", "--coords", "c", "--out", "o", "--drop-classes", "galamsey"])
    assert a.drop_classes == ["galamsey"]
    assert a.cache is None
    with pytest.raises(SystemExit):
        kb.parse_args([*base, "--out", "o"])  # --sample required
    with pytest.raises(SystemExit):  # --out required: never into the staged GH folder
        kb.parse_args([*base, "--sample", "s.npz"])
    a = kb.parse_args([*base, "--sample", "s.npz", "--out", "o", "--heads", "xgb,lr"])
    assert a.heads == ["xgb", "lr"]
    assert a.map_head == "xgb"
    with pytest.raises(SystemExit, match="one head"):
        kb.parse_args([*base, "--sample", "s.npz", "--out", "o", "--map-head", "xgb,lr"])
    with pytest.raises(SystemExit):
        ks.parse_args([*base, "--sample", "s.npz"])
    a = ks.parse_args([*base, "--sample", "s.npz", "--out", "o.json"])
    assert a.heads == ["xgb"]
    with pytest.raises(SystemExit):
        yf.parse_args([*base, "--sample", "s.npz", "--out", "o"])  # --aux required
    yarg = [*base, "--sample", "s.npz", "--aux", "a.npz", "--out", "o"]
    a = yf.parse_args(yarg)
    assert a.head == "xgb"
    with pytest.raises(SystemExit, match="one head"):
        yf.parse_args([*yarg, "--heads", "xgb,lr"])


def test_results_of_the_same_run_and_holdout_cells(tmp_path):
    import hashlib

    run = tmp_path / "yrwindow_g"
    run.mkdir()
    cells = tmp_path / "cells.json"
    cells.write_text('{"cells": []}')
    sha = hashlib.sha256(cells.read_bytes()).hexdigest()
    (run / "run_config.json").write_text(json.dumps({"holdout_cells_sha256": sha}))
    res = tmp_path / "gh"
    res.mkdir()
    doc = {
        "data_paths": {"run": "data/aef/yrwindow_g", "holdout_cells": str(cells)},
        "holdout_cells_hash": sha,
    }
    (res / "rq1_eval_summary.json").write_text(json.dumps(doc))
    assert rq1_eval.check_results_run(res, run)["run"] == "data/aef/yrwindow_g"
    with pytest.raises(SystemExit, match="not on --run"):
        rq1_eval.check_results_run(res, tmp_path / "yrwindow_other")
    with pytest.raises(SystemExit, match="not on --run"):
        rq1_eval.check_results_drop(res, [], run=tmp_path / "yrwindow_other")
    # no <run>/holdout_cells.json: the output's data_paths.holdout_cells, hash checked
    assert rq1_eval.resolve_holdout_cells(run, res) == cells
    other = tmp_path / "other.json"
    other.write_text('{"cells": ["x"]}')
    with pytest.raises(SystemExit, match="differs"):
        rq1_eval.resolve_holdout_cells(run, res, given=other)
    with pytest.raises(SystemExit, match="not found"):
        rq1_eval.resolve_holdout_cells(run, res, given=tmp_path / "absent.json")
    (run / "holdout_cells.json").write_text(cells.read_text())
    assert rq1_eval.resolve_holdout_cells(run, res) == run / "holdout_cells.json"


def test_band_check_units_and_side(tmp_path):
    ut = pd.DataFrame(
        {"unit_id": ["a", "b", "c"], "cls": ["galamsey", "rubber", "cocoa"], "mean_prob": [0.1] * 3}
    )
    ut.to_parquet(tmp_path / "units_k_window_2019-2021.parquet")
    assert kb.load_units(tmp_path, "k", "window_2019-2021", ["galamsey"])["unit_id"].tolist() == [
        "b",
        "c",
    ]
    assert len(kb.load_units(tmp_path, "k", "window_2019-2021", [])) == 3
    # a derived (TESSERA/OlmoEarth) sample takes the per-tile block of its AEF sample
    aef_side = {
        "tiles": {"30NVN": {"shape": [10, 10], "country": {"gha": 5}}},
        "country_counts": {"gha": 5},
    }
    (tmp_path / "aoi_aef.json").write_text(json.dumps(aef_side))
    (tmp_path / "aoi_olmo.json").write_text(
        json.dumps({"embedding": "olmo", "from_sample": str(tmp_path / "aoi_aef.npz")})
    )
    side = kb.sample_side(tmp_path / "aoi_olmo.npz")
    assert side["tiles"] == aef_side["tiles"]
    assert side["embedding"] == "olmo"
    assert kb.sample_side(tmp_path / "aoi_aef.npz")["tiles"] == aef_side["tiles"]
    (tmp_path / "bad.json").write_text(json.dumps({"embedding": "olmo"}))
    with pytest.raises(SystemExit, match="from_sample"):
        kb.sample_side(tmp_path / "bad.npz")


# --------------------------------------------------------------------------------------
# X5: training pool without the run's dropped classes, held-out drop
# --------------------------------------------------------------------------------------
def test_x5_training_rows_follow_the_run_drop(tmp_path):
    units = np.array(
        ["coldci:1", "coldci:1", "ghana_point:7", "ghana_point:8", "forest:blk_1_2"], dtype=object
    )
    sources = np.array(["coldci", "coldci", "ghana_point", "ghana_point", "forest"], dtype=object)
    attrs = [
        {"unit_id": "ghana_point:7", "CLASS": "Galamsey"},
        {"unit_id": "ghana_point:8", "CLASS": "Rubber"},
    ]
    np.savez(
        tmp_path / "cache.npz",
        cocoa_stack=np.zeros((2, 3, 2), np.int8),
        background_stack=np.zeros((3, 3, 2), np.int8),
        units=units,
        sources=sources,
        unit_attrs_json=np.array(json.dumps(attrs)),
    )
    u, _s, info = x5.training_rows(tmp_path / "cache.npz", {})
    assert info is None
    assert len(u) == 5
    u, _s, info = x5.training_rows(tmp_path / "cache.npz", {"drop_train_classes": ["galamsey"]})
    assert "ghana_point:7" not in set(u.tolist())
    assert len(u) == 4
    assert info["per_class"]["galamsey"] == {"rows": 1, "units": 1}


def test_x5_heldout_classes_and_drop():
    ho = pd.DataFrame(
        {
            "unit_id": [
                "ghana_farm:1",
                "ghana_point:7",
                "ghana_point:8",
                "coldci:3b",
                "forest:blk_0_0",
            ],
            "component": [
                "ghana_cocoa_holdout",
                "ghana_bg_holdout",
                "ghana_bg_holdout",
                "coldci_bg_holdout",
                "forest_bg_holdout",
            ],
        }
    )
    ho["source"] = ho["unit_id"].str.split(":").str[0]
    ho["cls"] = x5.heldout_classes(ho, {"ghana_point:7": "Galamsey", "ghana_point:8": "Oil Palm"})
    assert ho["cls"].tolist() == ["cocoa", "galamsey", "oil_palm", "background", "forest"]
    kept, counts = x5.drop_heldout(ho, ["galamsey"])
    assert counts == {"galamsey": 1}
    assert "ghana_point:7" not in set(kept["unit_id"])
    assert x5.drop_heldout(ho, [])[0] is ho
    with pytest.raises(SystemExit, match="not among"):
        x5.drop_heldout(ho, ["mining"])


# --------------------------------------------------------------------------------------
# T7: several products, drop, end to end on the rq1_eval fixture
# --------------------------------------------------------------------------------------
def test_t7_args():
    assert t7.parse_product("OlmoEarth=r,s") == ("OlmoEarth", Path("r"), Path("s"))
    for bad in ("r,s", "A=r", "A=r,"):
        with pytest.raises(SystemExit, match="NAME=RUN,RESULTS"):
            t7.parse_product(bad)
    with pytest.raises(SystemExit, match="--run and --results"):
        t7.parse_args(["--out", "o"])
    with pytest.raises(SystemExit, match="not both"):
        t7.parse_args(["--run", "r", "--results", "s", "--product", "A=r,s", "--out", "o"])
    with pytest.raises(SystemExit, match="repeat"):
        t7.parse_args(["--product", "A=r,s", "--product", "A=r2,s2", "--out", "o"])
    a = t7.parse_args(
        ["--product", "A=r,s", "--product", "B=r2,s2", "--kinds", "window", "--out", "o"]
    )
    assert [n for n, _, _ in a.products] == ["A", "B"]
    assert a.heads == ["xgb", "lr"]
    assert a.kinds == ["window"]


def test_t7_old_result_file_replots(tmp_path):
    blk = {"head": "lr", "mode": "concat", "inputs": {}, "t_star": 0.5}
    (tmp_path / "t7_result.json").write_text(json.dumps({"models": {"2019-2021": blk}}))
    res, cols = t7.load_result(tmp_path / "t7_result.json")
    assert list(res) == ["aef"]
    assert cols == [{"product": "aef", "head": "lr", "kind": "window", "config_key": "2019-2021"}]


def test_t7_two_products_with_drop(fake, tmp_path):  # noqa: F811
    tmp = fake["tmp"]
    run = tmp / "run_t7"
    if not run.exists():
        run.mkdir()
        for f in (tmp / "run").iterdir():
            (run / f.name).write_bytes(f.read_bytes())
        cfg = json.loads((run / "run_config.json").read_text())
        cfg["dataset_cache"] = str(fake["cache_path"])
        (run / "run_config.json").write_text(json.dumps(cfg))
    res_drop = tmp_path / "gh"
    base = ["--run", str(run), "--cache", str(fake["cache_path"]), "--bootstrap", "10"]
    base += ["--heads", "lr", "--spec", str(tmp / "spec.yaml"), "--no-unit-tables"]
    rq1_eval.main([*base, "--out", str(res_drop), "--drop-classes", "galamsey"])

    out = tmp_path / "t7"
    prod = ["--product", f"A={run},{res_drop}", "--product", f"B={run},{res_drop}"]
    with pytest.raises(SystemExit, match="pass --drop-classes galamsey"):
        t7.main([*prod, "--heads", "lr", "--out", str(out)])
    t7.main([*prod, "--heads", "lr", "--drop-classes", "galamsey", "--out", str(out)])
    doc = json.loads((out / "t7_result.json").read_text())
    assert list(doc["products"]) == ["A", "B"]
    assert [(c["product"], c["kind"]) for c in doc["columns"]] == [
        ("A", "window"),
        ("A", "pooled"),
        ("B", "window"),
        ("B", "pooled"),
    ]
    pts = sorted(set(fake["parts"]["ghana_bg_holdout"]["units"].tolist()))
    n_gal = sum(POINT_CLASSES[i % 3] == "Galamsey" for i, _ in enumerate(pts))
    assert doc["class_drop"]["A"]["units_dropped"] == {"galamsey": n_gal}
    fs = doc["products"]["A"]["2019-2021"]["inputs"]["window_2019-2021"]["sets"]["field_sets"]
    assert "galamsey" not in fs["composition"]["by_class"]
    assert doc["products"]["A"] == doc["products"]["B"]
    assert (out / "mean_prob_shift.pdf").stat().st_size > 0
    for p in ("a", "b"):  # one readable pair per product besides the combined figures
        assert (out / f"reliability_{p}.pdf").stat().st_size > 0
        assert (out / f"mean_prob_shift_{p}.pdf").stat().st_size > 0
    t7.main(["--replot", "--out", str(out)])


# --------------------------------------------------------------------------------------
# E7 panels, C1 several logs and hosts
# --------------------------------------------------------------------------------------
def test_e7_panels():
    assert e7.parse_panel("OlmoEarth=data/maps_olmo") == ("OlmoEarth", Path("data/maps_olmo"))
    with pytest.raises(SystemExit, match="LABEL=MAPS_ROOT"):
        e7.parse_panel("data/maps")
    assert e7.panel_key("AEF", "train") == "aef_train"  # the --tessera keys stay the same
    assert e7.panel_key("TESSERA", "forward") == "tessera_forward"
    assert e7.panel_key("OlmoEarth 128-d", "train") == "olmoearth_128_d_train"


SWEEP_BUILD = """[10:00:00] Building wide dataset for years=[2019] (no cache found) ...
[12:30:00]   Cached wide dataset to /x.npz (verified)
[12:30:05] --build-only: dataset cache verified; no fit.
"""
SWEEP_FIT = """[23:50:00] --fit-only: build options taken from x.npz
[23:55:00] Fitting
[23:55:10]     [2019-2021_xgb] fold 0: AUROC=0.98 F1=0.95 t=0.34 n=1,000 pos%=63.1%
[23:58:10]     [2019-2021_xgb] fold 1: AUROC=0.98 F1=0.95 t=0.34 n=1,500 pos%=63.1%
[00:10:00]   Model saved to /r/model_2019-2021_xgb.joblib (+ meta)
"""
SWEEP_FIT_LR = """[01:00:00] --fit-only
[01:00:05]     [2019-2021] fold 0: AUROC=0.9 F1=0.9 t=0.3 n=100 pos%=60%
[01:30:05]   Model saved to /r/model_2019-2021.joblib (+ meta)
"""


def test_c1_several_logs_and_hosts(tmp_path):
    for name, text in (("b.log", SWEEP_BUILD), ("f.log", SWEEP_FIT), ("lr.log", SWEEP_FIT_LR)):
        (tmp_path / name).write_text(text)
    fit = c1.parse_sweep(tmp_path / "f.log", require_build=False)
    assert fit["build_wall_s"] is None
    assert fit["fits"]["2019-2021_xgb"]["wall_s"] == 15 * 60  # across midnight
    with pytest.raises(SystemExit, match="build markers"):
        c1.parse_sweep(tmp_path / "f.log")

    assert c1.split_spec("aef:workstation:/a/b.log", 3) == ["aef", "workstation", "/a/b.log"]
    assert c1.split_spec("/a/b.log", 3) is None  # old bare path
    with pytest.raises(SystemExit, match="PRODUCT:HOST:PATH"):
        c1.split_spec("aef:/a/b.log", 3)
    assert c1.split_spec("olmo:/a/cost_log.json", 2) == ["olmo", "/a/cost_log.json"]

    cost = {
        "host": "server",
        "cpu_count": 32,
        "gpu": None,
        "totals": {"wall_s": 60.0, "cpu_s": 120.0, "peak_rss_mib": 1.0},
        "stages": [{"name": "predict_xgb", "wall_s": 60.0, "cpu_s": 120.0, "n_pixels": 5}],
    }
    (tmp_path / "cost_log.json").write_text(json.dumps(cost))
    args = c1.parse_args(
        [
            "--sweep-log",
            f"aef:workstation:{tmp_path / 'b.log'}",
            "--sweep-log",
            f"aef:server:{tmp_path / 'f.log'}",
            "--sweep-log",
            f"aef:server2:{tmp_path / 'lr.log'}",
            "--sweep-log",
            f"olmo:workstation:{tmp_path / 'b.log'}",
            "--eval-cost",
            f"aef:{tmp_path / 'cost_log.json'}",
        ]
    )
    args.maps = []
    prods = c1.collect(args)
    sw = prods["aef"]["sweep"]
    assert sw["build_wall_s"] == 2.5 * 3600
    assert sw["build_host"] == "workstation"
    assert {k: f["host"] for k, f in sw["fits"].items()} == {
        "2019-2021_xgb": "server",
        "2019-2021": "server2",
    }
    assert sw["fits"]["2019-2021"]["head"] == "lr"
    assert prods["olmo"]["sweep"]["fits"] == {}
    assert prods["aef"]["eval"]["host"] == "server"
    rows = c1.product_rows(prods)
    assert any(r.startswith("| aef | 2.50 h (workstation)") for r in rows)
    assert any(r.startswith("| olmo |") and "n/a (no fit log)" in r for r in rows)

    args.sweep_log = [f"aef:a:{tmp_path / 'f.log'}"]  # no build in any log
    with pytest.raises(SystemExit, match="exactly one log"):
        c1.collect(args)
    args.sweep_log = [f"aef:a:{tmp_path / 'b.log'}", f"aef:b:{tmp_path / 'b.log'}"]
    with pytest.raises(SystemExit, match="exactly one log"):
        c1.collect(args)
    args.sweep_log = [f"aef:a:{tmp_path / 'b.log'}", *[f"aef:b:{tmp_path / 'f.log'}"] * 2]
    with pytest.raises(SystemExit, match="fitted in"):
        c1.collect(args)
    # the old form: one bare log, host from the eval cost log
    args.sweep_log = [str(tmp_path / "b.log")]
    args.eval_cost = [str(tmp_path / "cost_log.json")]
    assert c1.collect(args)["aef"]["sweep"]["build_host"] == "server"
    # a bare --sweep-log alone fills the B1 --eval-cost and --maps as before
    old = c1.parse_args(["--sweep-log", str(tmp_path / "b.log")])
    c1.apply_old_defaults(old)
    assert old.eval_cost == [str(c1.EVAL_COST)]
    assert old.maps == [str(c1.MAPS)]
    new = c1.parse_args(["--sweep-log", f"aef:h:{tmp_path / 'b.log'}"])
    c1.apply_old_defaults(new)
    assert new.eval_cost == []
    assert new.maps == []
    # the main product needs every map job (rq1_paper_tables' cost table)
    job = tmp_path / "maps" / "window_2019-2021"
    job.mkdir(parents=True)
    (job / "cost_log.json").write_text(json.dumps({**cost, "stages": []}))
    man = {"head": "xgb", "input": "w", "tiles": {"t": {"read_s": 1, "predict_s": 1}}}
    man["tiles"]["t"] |= {"wall_s": 2, "n_valid": 3}
    (job / "manifest.json").write_text(json.dumps(man))
    argv = ["--sweep-log", f"aef:h:{tmp_path / 'b.log'}", "--eval-cost"]
    argv += [f"aef:{tmp_path / 'cost_log.json'}", "--maps", f"aef:{tmp_path / 'maps'}"]
    with pytest.raises(SystemExit, match="needs every job"):
        c1.main([*argv, "--out", str(tmp_path / "c1")])


GNU_TIME = """Done -- results in /r
\tCommand being timed: "uv run python -u scripts/aef_yearwindow_sweep.py --fit-only"
\tUser time (seconds): 3000.50
\tSystem time (seconds): 600.00
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:06:58
\tMaximum resident set size (kbytes): 188418728
\tExit status: 0
"""


def test_c1_gnu_time_block(tmp_path):
    (tmp_path / "f.log").write_text(SWEEP_FIT + GNU_TIME)
    d = c1.parse_sweep(tmp_path / "f.log", require_build=False)
    p = d["process"]
    assert p["wall_s"] == 3600 + 6 * 60 + 58
    assert p["cpu_s"] == pytest.approx(3600.5)
    assert p["max_rss_gib"] == pytest.approx(188418728 / 1024**2)  # 179.7 GiB
    assert p["exit_status"] == 0
    assert d["fits"]["2019-2021_xgb"]["wall_s"] == 15 * 60  # the fit timing is unchanged
    assert c1.parse_gnu_time(["\tElapsed (wall clock) time (h:mm:ss or m:ss): 2:05.5"])[
        "wall_s"
    ] == pytest.approx(125.5)
    (tmp_path / "plain.log").write_text(SWEEP_FIT)
    assert c1.parse_sweep(tmp_path / "plain.log", require_build=False)["process"] is None
    (tmp_path / "b.log").write_text(SWEEP_BUILD)
    args = c1.parse_args(
        [
            "--sweep-log",
            f"olmo:w:{tmp_path / 'b.log'}",
            "--sweep-log",
            f"olmo:h2:{tmp_path / 'f.log'}",
        ]
    )
    args.maps, args.eval_cost = [], []
    prods = c1.collect(args)
    rows = c1.product_rows(prods)
    assert "| olmo | f.log | 1.12 h | 1.0 | 179.7 GiB | h2 |" in rows
    assert not any("| b.log |" in r for r in rows)  # no time block, no row


def test_c1_no_main_maps_stage_cost_reported(tmp_path, monkeypatch):
    (tmp_path / "b.log").write_text(SWEEP_BUILD)
    cost = {
        "host": "server",
        "cpu_count": 32,
        "gpu": None,
        "totals": {"wall_s": 60.0, "cpu_s": 120.0, "peak_rss_mib": 2048.0},
        "stages": [{"name": "predict_xgb", "wall_s": 60.0, "cpu_s": 120.0, "n_pixels": 5}],
    }
    (tmp_path / "cost_log.json").write_text(json.dumps(cost))
    u1 = {**cost, "stages": [
        {"name": "load_training", "wall_s": 10.0, "cpu_s": 5.0, "peak_rss_mib": 100.0},
        {"name": "cv:update_1_s0:xgb", "wall_s": 20.0, "cpu_s": 40.0, "peak_rss_mib": 300.0},
        {"name": "cv:update_5_s0:xgb", "wall_s": 30.0, "cpu_s": 60.0, "peak_rss_mib": 200.0},
    ]}  # fmt: skip
    (tmp_path / "u1.json").write_text(json.dumps(u1))
    rep = [{"product": "aef", "host": "server", "what": "lr,rf fit", "wall_s": 3600,
            "peak_rss": 212, "source": "status line 470"},
           {"product": "aef", "host": "server", "what": "xgb fit", "wall_s": 1800,
            "peak_rss": 180, "peak_rss_unit": "GB", "source": "status line 459"}]  # fmt: skip
    (tmp_path / "rep.json").write_text(json.dumps(rep))
    monkeypatch.setattr(c1, "acquisition", lambda m, d: {"stub": True})
    monkeypatch.setattr(c1, "md", lambda res: "md\n")
    base = ["--sweep-log", f"aef:h:{tmp_path / 'b.log'}"]
    base += ["--eval-cost", f"aef:{tmp_path / 'cost_log.json'}"]
    extra = [
        "--stage-cost",
        f"aef:U1:{tmp_path / 'u1.json'}",
        "--reported",
        str(tmp_path / "rep.json"),
    ]
    out = tmp_path / "c1"
    olmo = ["--sweep-log", f"olmo:h:{tmp_path / 'b.log'}"]  # build only, nothing reported
    c1.main([*base, *olmo, *extra, "--no-main-maps", "--out", str(out)])
    res = json.loads((out / "cost.json").read_text())
    assert res["maps"] == {}
    assert res["main_maps_na"] is True
    pk = res["products"]["aef"]["stages"]["U1"]["per_kind"]
    assert pk["cv"] == {"n": 2, "wall_s": 50.0, "cpu_s": 100.0, "peak_rss_mib": 300.0}
    assert pk["load_training"]["n"] == 1
    assert res["products"]["aef"]["reported"][0]["what"] == "lr,rf fit"
    rows = c1.product_rows(res["products"])
    assert any("| aef | U1 |" in r and "cv 2x" in r for r in rows)
    want = "| aef | lr,rf fit | 1.00 h | 212 GiB | server | status line 470 |"
    assert want in rows
    assert "| aef | xgb fit | 0.50 h | 180 GB | server | status line 459 |" in rows
    # no parsed fits: n/a with a pointer to the Reported table, never "0.00 h, 0 fits"
    summary = [r for r in rows if r.startswith(("| aef | 2.50 h", "| olmo | 2.50 h"))]
    assert len(summary) == 2
    assert "| n/a (no log here; see the Reported table) |" in summary[0]
    assert summary[0].endswith("| n/a |")
    assert "| n/a (no fit log) |" in summary[1]
    assert not any("0 fits" in r for r in rows)
    # without the flag the missing maps still refuse; with it, --maps for the main product too
    with pytest.raises(SystemExit, match="give its --eval-cost and --maps"):
        c1.main([*base, "--out", str(out)])
    job = tmp_path / "maps" / "window_2019-2021"
    job.mkdir(parents=True)
    (job / "cost_log.json").write_text(json.dumps({**cost, "stages": []}))
    man = {"head": "xgb", "input": "w", "tiles": {"t": {"read_s": 1, "predict_s": 1}}}
    man["tiles"]["t"] |= {"wall_s": 2, "n_valid": 3}
    (job / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(SystemExit, match="--no-main-maps with --maps"):
        c1.main([*base, "--maps", f"aef:{tmp_path / 'maps'}", "--no-main-maps", "--out", str(out)])
    # malformed inputs
    with pytest.raises(SystemExit, match="PRODUCT:LABEL:PATH"):
        c1.main([*base, "--stage-cost", str(tmp_path / "u1.json"), "--no-main-maps"])
    with pytest.raises(SystemExit, match="two cost logs"):
        c1.main([*base, *extra[:2], *extra[:2], "--no-main-maps", "--out", str(out)])
    (tmp_path / "bad.json").write_text(json.dumps([{"product": "aef", "wall_s": 1}]))
    with pytest.raises(SystemExit, match="lacks"):
        c1.main([*base, "--reported", str(tmp_path / "bad.json"), "--no-main-maps"])
    (tmp_path / "bad.json").write_text(json.dumps([{**rep[0], "wall_s": 0}]))
    with pytest.raises(SystemExit, match="wall_s"):
        c1.main([*base, "--reported", str(tmp_path / "bad.json"), "--no-main-maps"])


# --------------------------------------------------------------------------------------
# T3: the "before" rows reproduce an rq1_eval output made with the same drop
# --------------------------------------------------------------------------------------
def test_t3_reproduces_results_under_the_drop(fake, tmp_path, monkeypatch):  # noqa: F811
    import geopandas as gpd
    from shapely.geometry import Point
    from test_rq1_eval import CACHE_NAME

    tmp = fake["tmp"]
    # the fixture cache plus training unit arrays (one training farm), under its own run
    with np.load(fake["cache_path"], allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["units"] = np.array(["ghana_farm:100", "coldci:900"], dtype=object)
    arrays["sources"] = np.array(["ghana_farm", "coldci"], dtype=object)
    (tmp_path / "c").mkdir()
    cache = tmp_path / "c" / CACHE_NAME
    np.savez(cache, **arrays)
    run = tmp_path / "run"
    run.mkdir()
    for f in (tmp / "run").iterdir():
        (run / f.name).write_bytes(f.read_bytes())
    cfg = json.loads((run / "run_config.json").read_text())
    (run / "run_config.json").write_text(json.dumps({**cfg, "dataset_cache": str(cache)}))
    res = tmp_path / "gh"
    rq1_eval.main(
        ["--run", str(run), "--cache", str(cache), "--bootstrap", "10", "--heads", "lr"]
        + ["--spec", str(tmp / "spec.yaml"), "--no-unit-tables", "--out", str(res)]
        + ["--drop-classes", "galamsey"]
    )
    # E4-style coordinates of every held-out pixel (full cache, row order)
    coords = {}
    for k in t3.COMPONENT_SHORT:
        u = arrays[f"{k}_units"].astype(str)
        coords[f"{k}_units"] = u
        coords[f"{k}_lon"] = np.linspace(-2, -1, len(u))
        coords[f"{k}_lat"] = np.linspace(6, 7, len(u))
    np.savez(tmp_path / "coords.npz", meta_json=np.array("{}"), **coords)

    def hansen(
        lon: np.ndarray, lat: np.ndarray, workers: int
    ) -> dict:  # loss in 2022 on every 4th pixel, tree cover 50
        ly = np.zeros(len(lon), dtype=np.int64)
        ly[::4] = 22
        return {"treecover2000": np.full(len(lon), 50), "lossyear": ly}

    def no_polygon_loss(geoms: list, ys: list) -> tuple:
        n = len(geoms)
        return np.ones(n, int), np.zeros((n, len(ys))), np.zeros(n, bool)

    farms = [*range(40), 100]
    monkeypatch.setattr(t3, "hansen_at_points", hansen)
    monkeypatch.setattr(t3, "polygon_loss_shares", no_polygon_loss)
    monkeypatch.setattr(
        gpd,
        "read_file",
        lambda *a, **k: gpd.GeoDataFrame(
            {"OBJECT_ID": farms}, geometry=[Point(-1.5, 6.5)] * len(farms), crs=4326
        ),
    )
    out = tmp_path / "t3"
    argv = ["--run", str(run), "--results", str(res), "--coords", str(tmp_path / "coords.npz")]
    argv += ["--heads", "lr", "--bootstrap", "10", "--out", str(out)]
    with pytest.raises(SystemExit, match="pass --drop-classes galamsey"):
        t3.main(argv)
    t3.main([*argv, "--drop-classes", "galamsey"])  # asserts "before" == the GH files
    doc = json.loads((out / "t3_result.json").read_text())
    assert doc["class_drop"]["classes"] == ["galamsey"]
    assert doc["data_paths"]["drop_classes"] == ["galamsey"]
    before = doc["results"]["2019-2021"]["window_2019-2021"]["ghana"]["before"]
    assert "galamsey" not in before["composition"]["by_class"]
    flags = pd.read_parquet(out / "young_farm_flags.parquet")
    pts = sorted(set(fake["parts"]["ghana_bg_holdout"]["units"].tolist()))
    gal = {u for i, u in enumerate(pts) if POINT_CLASSES[i % 3] == "Galamsey"}
    assert not set(flags["unit_id"]) & gal


def test_t1_kal_ops_masks_to_the_reference_pixels():
    import t1_kal_ops as ko

    emb = np.ones((6, 2, 3), dtype=np.float32)
    emb[1, 0] = 0  # one year unembedded -> not a reference pixel
    emb[4, 1] = 0
    mask = ko.all_years_embedded(emb, chunk=4)
    assert mask.tolist() == [True, False, True, True, False, True]
    kal = np.array([90, 10, 80, 20, 70, 255], dtype=np.uint8)
    out = ko.kal_ops(kal, mask, {"share": 0.5, "n_sample": 4})
    ma = out["matched_area"]
    assert ma["n_sample_kalischek_valid"] == 3  # Kalischek nodata dropped after the mask
    assert ma["kalischek_share_at_065"] == pytest.approx(2 / 3)
    # the masked length must equal the reference's n_sample (E4's check)
    with pytest.raises(SystemExit, match="n_sample 6"):
        ko.kal_ops(kal, mask, {"share": 0.5, "n_sample": 6})
    with pytest.raises(SystemExit, match="aux holds 6 rows"):
        ko.kal_ops(kal, mask[:5], {"share": 0.5, "n_sample": 4})
