"""rq1_eval.py: forest pixel FPR per ForTy 2020 class on the map-derived set (C2 review
item 12), on a synthetic run folder and dataset cache. A cache without
'forest_bg_holdout_forty_class' gives exactly the output it gave before."""

import json

import aef_yearwindow_sweep as sweep
import h3
import joblib
import numpy as np
import pytest
import rq1_eval
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

YEARS = [2019, 2020, 2021, 2022]
TRAIN = [2019, 2020, 2021]
CACHE_NAME = "bin_yrwindow_years2019-2020-2021-2022_hf0.2_forty2020_cwbalanced_regionall_test.npz"
VOLATILE = ("started", "elapsed_s", "cache_stat", "data_paths", "git_hash", "host")


def _part(rng, source, n_units, label, cells, max_px=6) -> dict:
    size = rng.integers(1, max_px + 1, n_units)
    uidx = np.repeat(np.arange(n_units), size)
    n = len(uidx)
    ucell = np.array(cells)[rng.integers(0, len(cells), n_units)]
    return {
        "X": rng.normal(0.8 * label - 0.4, 1.0, (n, len(YEARS), 8)).astype(np.float32),
        "groups": np.array([f"{source}_tile_{c}" for c in ucell[uidx]], dtype=object),
        "units": np.array([f"{source}:{label}:{i}" for i in uidx], dtype=object),
        "sources": np.full(n, source, dtype=object),
    }


def _run(tmp, with_forty: bool) -> tuple:
    rng = np.random.default_rng(1)
    cells = [h3.latlng_to_cell(6.0 + 0.1 * i, -1.5 + 0.1 * i, 6) for i in range(25)]
    parts = {
        "coldci_cocoa_holdout": _part(rng, "coldci", 30, 1, cells),
        "coldci_bg_holdout": _part(rng, "coldci", 30, 0, cells),
        "forest_bg_holdout": _part(rng, "forest", 30, 0, cells),
        "worldcover_bg_holdout": _part(rng, "worldcover", 30, 0, cells),
    }
    cache = {}
    for k, p in parts.items():
        cache[k] = p["X"]
        for f in ("groups", "units", "sources"):
            cache[f"{k}_{f}"] = p[f]
    n_forest = len(parts["forest_bg_holdout"]["X"])
    forty = rng.choice(np.array([0, 1, -1], dtype=np.int8), n_forest, p=[0.3, 0.6, 0.1])
    if with_forty:
        cache["forest_bg_holdout_forty_class"] = forty
    tmp.mkdir()
    cache_path = tmp / CACHE_NAME
    np.savez(cache_path, **cache)

    X = np.concatenate([p["X"] for p in parts.values()])
    y = np.concatenate([np.full(len(p["X"]), int("cocoa" in k)) for k, p in parts.items()])
    run = tmp / "run"
    run.mkdir()
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pipe.fit(sweep.slice_window(X, YEARS, TRAIN), y)
    joblib.dump(pipe, run / "model_2019-2021.joblib")
    meta = {"config_key": "2019-2021", "mode": "concat", "model": "lr", "years": TRAIN}
    meta |= {"n_features_in": 24, "region": "all"}
    (run / "model_2019-2021.meta.json").write_text(json.dumps(meta))
    (run / "run_config.json").write_text(json.dumps({"years": YEARS, "seed": 0}))
    metrics = {"windows": {"2019-2021": {"threshold": 0.5}}}
    (run / "metrics.json").write_text(json.dumps(metrics))
    spec = yaml.safe_load(rq1_eval.DEFAULT_SPEC.read_text())
    spec["protocol"]["ceiling_window"] = [2020, 2022]
    spec["protocol"]["forward_windows"] = [[2020, 2022]]
    (tmp / "spec.yaml").write_text(yaml.safe_dump(spec))
    out = tmp / "out"
    rq1_eval.main(
        [
            "--run", str(run), "--cache", str(cache_path), "--out", str(out),
            "--bootstrap", "40", "--holdout-cells", str(tmp / "absent.json"),
            "--spec", str(tmp / "spec.yaml"), "--no-unit-tables",
        ]
    )  # fmt: skip
    proba = pipe.predict_proba(sweep.slice_window(parts["forest_bg_holdout"]["X"], YEARS, TRAIN))[
        :, 1
    ]
    return out, forty, proba


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq1_forty")
    return {"with": _run(tmp / "with", True), "without": _run(tmp / "without", False)}


def _doc(out, rel="2019-2021/window_2019-2021.json") -> dict:
    doc = json.loads((out / rel).read_text())
    for k in VOLATILE:
        doc.pop(k, None)
    return doc


def test_forty_fpr_by_hand(runs):
    out, forty, proba = runs["with"]
    blk = _doc(out)["sets"]["map_derived"]["forest_forty_class"]
    assert blk["level"] == "pixel"
    assert blk["n_px"] == {
        "primary": int((forty == 0).sum()),
        "naturally_regenerating": int((forty == 1).sum()),
    }
    assert blk["n_px_without_class"] == int((forty == -1).sum())
    fpr = blk["operating_points"]["own_t_star"]["fpr"]
    assert blk["operating_points"]["own_t_star"]["threshold"] == 0.5
    for code, name in rq1_eval.FORTY_CLASS_NAMES.items():
        expect = float((proba[forty == code] >= 0.5).mean())
        assert fpr[name]["point"] == pytest.approx(expect, abs=1e-6)
        lo, hi = fpr[name]["ci95"]
        assert lo is not None
        assert lo <= hi
    summary = json.loads((out / "rq1_eval_summary.json").read_text())
    row = summary["sets"]["map_derived"]["rows"]["2019-2021"]["window_2019-2021"]
    assert row["forest_forty_class"] == blk
    assert "by ForTy 2020 class" in (out / "rq1_eval_summary.txt").read_text()


def test_output_unchanged_without_forty(runs):
    out_w, _, _ = runs["with"]
    out_n, _, _ = runs["without"]
    doc_n = _doc(out_n)
    assert "forest_forty_class" not in doc_n["sets"]["map_derived"]
    doc_w = _doc(out_w)
    doc_w["sets"]["map_derived"].pop("forest_forty_class")
    for d in (doc_w, doc_n):
        d.pop("cache_stat", None)
    assert doc_w["sets"] == doc_n["sets"]
    text_n = (out_n / "rq1_eval_summary.txt").read_text()
    assert "ForTy" not in text_n
    # the "with" text minus the ForTy block (a header plus one line per input) is the
    # "without" text
    lines_w = (out_w / "rq1_eval_summary.txt").read_text().splitlines()
    h = next(i for i, ln in enumerate(lines_w) if "by ForTy 2020 class" in ln)
    n_inputs = len(
        json.loads((out_w / "rq1_eval_summary.json").read_text())["sets"]["map_derived"]["rows"][
            "2019-2021"
        ]
    )
    assert lines_w[:h] + lines_w[h + 1 + n_inputs :] == text_n.splitlines()
