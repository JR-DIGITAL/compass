"""scripts/rq1_eval.py end to end on a fake sweep run folder and dataset cache (synthetic)."""

import copy
import json
from collections.abc import Iterator

import aef_yearwindow_sweep as sweep
import compass_eval as ce
import h3
import joblib
import numpy as np
import pandas as pd
import pytest
import rq1_eval
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

YEARS = [2019, 2020, 2021, 2022]
TRAIN = [2019, 2020, 2021]
T_STAR = 0.5
CACHE_NAME = "bin_yrwindow_years2019-2020-2021-2022_hf0.2_forty2020_cwbalanced_regionall_test.npz"
POINT_CLASSES = ["Oil Palm", "Rubber", "Galamsey"]
SPEC = yaml.safe_load(rq1_eval.DEFAULT_SPEC.read_text())
BUILD_INFO = {"seed": 0, "rule_counts": {"n_small_dropped": 3}}


def _cells(rng: np.random.Generator, n: int, lat0: float = 6.0) -> list[str]:
    return [h3.latlng_to_cell(lat0 + 0.1 * i, -1.5 + 0.1 * i, 6) for i in rng.permutation(n)]


def _units(rng, source, n_units, label, cells, prefix, max_px=6) -> dict:
    """Pixels of n_units units (1-max_px pixels each), one cell per unit."""
    size = rng.integers(1, max_px + 1, n_units)
    uidx = np.repeat(np.arange(n_units), size)
    n = len(uidx)
    drift = rng.normal(0, 0.3, (n, len(YEARS), 1)) * np.arange(len(YEARS))[None, :, None] / 3
    X = rng.normal(0.8 * label - 0.4, 1.0, (n, len(YEARS), 64)) + drift
    ucell = np.array(cells)[rng.integers(0, len(cells), n_units)]
    return {
        "X": X.astype(np.float32),
        "groups": np.array([f"{prefix}_tile_{c}" for c in ucell[uidx]], dtype=object),
        "units": np.array([f"{source}:{i}" for i in uidx], dtype=object),
        "sources": np.full(n, source, dtype=object),
        "uidx": uidx,
    }


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq1")
    rng = np.random.default_rng(0)
    cells = _cells(rng, 30)
    small_cells = _cells(rng, 5, lat0=9.0)  # the CSSVD set: under 20 cells
    parts = {
        "ghana_cocoa_holdout": _units(rng, "ghana_farm", 40, 1, cells, "ghana"),
        # point units: 1-3 pixels each (experiments.yaml point_units, review B7)
        "ghana_bg_holdout": _units(rng, "ghana_point", 40, 0, cells, "ghana_neg", max_px=3),
        "cssvd_cocoa_holdout": _units(rng, "cssvd", 12, 1, small_cells, "cssvd"),
        "coldci_cocoa_holdout": _units(rng, "coldci", 30, 1, cells, "coldci"),
        "coldci_bg_holdout": _units(rng, "coldci", 30, 0, cells, "coldci_neg"),
    }
    # COLD-CI background ids must not collide with its cocoa ids (one unit, one label)
    parts["coldci_bg_holdout"]["units"] = np.array(
        [u + "b" for u in parts["coldci_bg_holdout"]["units"]], dtype=object
    )
    cache = {}
    for k, p in parts.items():
        cache[k] = p["X"]
        for f in ("groups", "units", "sources"):
            cache[f"{k}_{f}"] = p[f]
    attrs = [
        {"unit_id": u, "CLASS": POINT_CLASSES[i % 3], "area_ha": None}
        for i, u in enumerate(sorted(set(parts["ghana_bg_holdout"]["units"].tolist())))
    ]
    attrs += [
        {"unit_id": u, "area_ha": 1.0 + i}
        for i, u in enumerate(sorted(set(parts["ghana_cocoa_holdout"]["units"].tolist())))
    ]
    cache["unit_attrs_json"] = np.array(json.dumps(attrs))
    cache_path = tmp / CACHE_NAME
    np.savez(cache_path, **cache)

    # models: a concat window model (192 dims) and a pooled single-year model (64 dims)
    Xtr = np.concatenate([p["X"] for p in parts.values()])
    ytr = np.concatenate([np.full(len(p["X"]), int("cocoa" in k)) for k, p in parts.items()])
    run = tmp / "run"
    run.mkdir()
    concat = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    concat.fit(sweep.slice_window(Xtr, YEARS, TRAIN), ytr)
    concat_rf = RandomForestClassifier(n_estimators=25, max_depth=4, random_state=0)
    concat_rf.fit(sweep.slice_window(Xtr, YEARS, TRAIN), ytr)
    pooled = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pooled.fit(sweep.pool_window(Xtr, YEARS, TRAIN), np.tile(ytr, len(TRAIN)))
    for key, mode, head, pipe, n_in in (
        ("2019-2021", "concat", "lr", concat, 192),
        ("2019-2021_rf", "concat", "rf", concat_rf, 192),
        ("2019-2021_pooled", "pooled", "lr", pooled, 64),
    ):
        joblib.dump(pipe, run / f"model_{key}.joblib")
        meta = {"config_key": key, "mode": mode, "model": head, "years": TRAIN}
        meta |= {"n_features_in": n_in, "region": "all"}
        (run / f"model_{key}.meta.json").write_text(json.dumps(meta))
    run_config = {"years": YEARS, "seed": 0, "build_info": BUILD_INFO}
    (run / "run_config.json").write_text(json.dumps(run_config))

    # metrics.json as the sweep writes it (stored scores from sweep.eval_holdout)
    def scores(win, model=concat) -> tuple:
        def s(c, b) -> dict | None:
            xc = sweep.slice_window(cache[c], YEARS, win)
            xb = sweep.slice_window(cache[b], YEARS, win)
            return sweep.eval_holdout(model, xc, xb, T_STAR, c)

        g = s("ghana_cocoa_holdout", "ghana_bg_holdout")
        c = s("coldci_cocoa_holdout", "coldci_bg_holdout")
        xc = np.concatenate([cache["ghana_cocoa_holdout"], cache["coldci_cocoa_holdout"]])
        xb = np.concatenate([cache["ghana_bg_holdout"], cache["coldci_bg_holdout"]])
        a = sweep.eval_holdout(
            model,
            sweep.slice_window(xc, YEARS, win),
            sweep.slice_window(xb, YEARS, win),
            T_STAR,
            "all",
        )
        return g, c, a

    windows = {}
    for key, model in (("2019-2021", concat), ("2019-2021_rf", concat_rf)):
        same, shifted = scores(TRAIN, model), scores([2020, 2021, 2022], model)
        block = {"threshold": T_STAR}
        for name, i in (("ghana", 0), ("coldci", 1), ("all", 2)):
            block[f"{name}_same_window"] = same[i]
            block[f"{name}_shifted_window"] = shifted[i]
        windows[key] = block
    metrics = {"windows": windows, "pooled": {"2019-2021_pooled": {"threshold": 0.45}}}
    (run / "metrics.json").write_text(json.dumps(metrics))

    aoi = rng.normal(0, 1.0, (400, len(YEARS), 64)).astype(np.float32)
    aoi[:5, 1, :] = 0  # nodata in 2020: dropped from the sample
    np.savez(tmp / "aoi.npz", embeddings=aoi, years=np.array(YEARS))
    (tmp / "manifest.json").write_text(json.dumps({"manifest_hash": "abc123", "files": []}))
    # the spec with the windows moved into the fixture's years: ceiling and the last
    # forward window (the map head rule's input) are 2020-2022
    spec = copy.deepcopy(SPEC)
    spec["protocol"]["ceiling_window"] = [2020, 2022]
    spec["protocol"]["forward_windows"] = [[2020, 2022]]
    (tmp / "spec.yaml").write_text(yaml.safe_dump(spec))

    out = tmp / "out"
    argv = [
        "--run",
        str(run),
        "--cache",
        str(cache_path),
        "--out",
        str(out),
        "--bootstrap",
        "50",
        "--aoi-sample",
        str(tmp / "aoi.npz"),
        "--aef-manifest",
        str(tmp / "manifest.json"),
        "--holdout-cells",
        str(tmp / "absent.json"),
        "--spec",
        str(tmp / "spec.yaml"),
        "--check",
    ]
    rq1_eval.main(argv)
    return {
        "tmp": tmp,
        "out": out,
        "cache": cache,
        "cache_path": cache_path,
        "parts": parts,
        "concat": concat,
        "Xtr": Xtr,
        "ytr": ytr,
    }


def _load(out, rel) -> dict:
    return json.loads((out / rel).read_text())


def test_output_files(fake):
    out = fake["out"]
    names = {p.relative_to(out).as_posix() for p in out.rglob("*.json")}
    expected = {
        "rq1_eval_summary.json",
        "2019-2021/window_2019-2021.json",
        "2019-2021/window_2020-2022.json",
        "2019-2021_pooled/pooled_2021.json",
        "2019-2021_pooled/pooled_2022.json",
    } | {f"2019-2021/single_year_x3_{y}.json" for y in YEARS}
    expected |= {"head_comparison.json", "map_head_rule.json", "2019-2021_rf/window_2020-2022.json"}
    assert expected <= names
    assert (out / "rq1_eval_summary.txt").read_text().strip()
    units = {p.name for p in out.glob("units_*.parquet")}
    assert {
        "units_2019-2021_window_2020-2022.parquet",
        "units_2019-2021_rf_window_2019-2021.parquet",
        "units_2019-2021_pooled_pooled_2022.parquet",
    } <= units


def test_composition_and_provenance(fake):
    doc = _load(fake["out"], "2019-2021/window_2020-2022.json")
    for k in ("git_hash", "spec_version", "data_paths", "seeds", "host", "started", "elapsed_s"):
        assert k in doc
    assert doc["spec_version"] == 2
    assert doc["seeds"] == {"bootstrap": 0, "n_draws": 50, "training": 0, "data": 0}
    # one manifest hash: the manifest's internal field (as aoi_sample.py and the spec)
    assert doc["aef_manifest_hash"] == "abc123"
    assert doc["holdout_cells_hash"] is None
    assert doc["training_seed"] == 0
    assert doc["build_info"] == BUILD_INFO
    assert doc["build_info_from"] == "run_config.json"
    assert doc["data_paths"]["run_config"].endswith("run_config.json")
    assert doc["cache_stat"]["size_bytes"] > 0
    assert set(doc["sets"]) == {"field_sets", "ghana", "cssvd", "coldci"}
    assert set(doc["skipped_sets"]) == {"map_derived"}
    assert doc["skipped_non_h3"] == []
    gh = doc["sets"]["ghana"]["composition"]
    assert set(gh["by_source"]) == {"ghana_farm", "ghana_point"}
    assert set(gh["by_class"]) == {"cocoa", "oil_palm", "rubber", "galamsey"}
    assert gh["by_class"]["cocoa"]["n_units"] == 40
    px = gh["n_pixels_per_unit"]["ghana_point"]
    assert 1 <= px["min"] <= px["median"] <= px["max"] <= 3
    assert doc["composition"]["ghana"] == gh
    assert doc["unseen_years"] == 1
    assert doc["experiment"] == ["T1", "T2"]
    summary = _load(fake["out"], "rq1_eval_summary.json")
    assert summary["check"]["passed"]
    assert summary["sets"]["coldci"]["composition"]["by_source"].keys() == {"coldci"}


def test_unit_vote_recall_by_hand(fake):
    p = fake["parts"]["ghana_cocoa_holdout"]
    proba = fake["concat"].predict_proba(sweep.slice_window(p["X"], YEARS, [2020, 2021, 2022]))[
        :, 1
    ]
    n = np.bincount(p["uidx"])
    above = np.bincount(p["uidx"], weights=proba >= T_STAR)
    want = float(np.mean(2 * above > n))
    doc = _load(fake["out"], "2019-2021/window_2020-2022.json")
    got = doc["sets"]["ghana"]["operating_points"]["own_t_star"]["unit_vote"]["point"]["recall"]
    assert got == pytest.approx(want, abs=1e-12)


def test_point_units_primary_is_unit_mean(fake):
    """Ghana set: farms by vote, points by mean (primary); unit_vote stays secondary."""
    win = [2020, 2021, 2022]
    doc = _load(fake["out"], "2019-2021/window_2020-2022.json")
    gh = doc["sets"]["ghana"]
    assert gh["primary_level"] == "unit_primary"
    assert "ghana_point" in gh["primary_rule"]
    op = gh["operating_points"]["own_t_star"]
    assert {"unit_vote", "unit_mean", "unit_primary"} <= set(op)
    pts = fake["parts"]["ghana_bg_holdout"]
    p = fake["concat"].predict_proba(sweep.slice_window(pts["X"], YEARS, win))[:, 1]
    mean = np.bincount(pts["uidx"], weights=p) / np.bincount(pts["uidx"])
    farms = fake["parts"]["ghana_cocoa_holdout"]
    pf = fake["concat"].predict_proba(sweep.slice_window(farms["X"], YEARS, win))[:, 1]
    vote = 2 * np.bincount(farms["uidx"], weights=pf >= T_STAR) > np.bincount(farms["uidx"])
    assert op["unit_primary"]["point"]["fpr"] == pytest.approx(np.mean(mean >= T_STAR))
    assert op["unit_primary"]["point"]["recall"] == pytest.approx(np.mean(vote))
    # COLD-CI has no point units: the primary row is the vote
    assert doc["sets"]["coldci"]["primary_level"] == "unit_vote"
    assert "unit_primary" not in doc["sets"]["coldci"]["operating_points"]["own_t_star"]
    row = _load(fake["out"], "rq1_eval_summary.json")["sets"]["ghana"]["rows"]["2019-2021"]
    assert row["window_2020-2022"]["primary_level"] == "unit_primary"
    txt = (fake["out"] / "rq1_eval_summary.txt").read_text()
    assert "n_pixels per unit, ghana_point (point units)" in txt
    assert "primary unit row: unit mean for units of ['ghana_point']" in txt


def test_small_set_flag_and_wilson(fake):
    doc = _load(fake["out"], "2019-2021/window_2020-2022.json")
    cs = doc["sets"]["cssvd"]
    assert cs["composition"]["n_cells"] < 20
    assert cs["small_set"] is True
    assert cs["note"] == "reported, not compared"
    assert doc["sets"]["field_sets"]["small_set"] is False
    assert (
        "wilson95" not in doc["sets"]["field_sets"]["operating_points"]["own_t_star"]["unit_vote"]
    )
    for lvl in ("unit_vote", "unit_mean", "unit_primary"):
        w = cs["operating_points"]["own_t_star"][lvl]["wilson95"]
        k, n = w["counts"]["recall"]["k"], w["counts"]["recall"]["n"]
        assert n == 12
        assert w["ci95"]["recall"] == pytest.approx(list(ce.wilson_interval(k, n)))
        assert k / n == pytest.approx(cs["operating_points"]["own_t_star"][lvl]["point"]["recall"])
    assert "wilson95" not in cs["operating_points"]["own_t_star"]["pixel"]
    summary = _load(fake["out"], "rq1_eval_summary.json")
    assert summary["sets"]["cssvd"]["small_set"] is True
    txt = (fake["out"] / "rq1_eval_summary.txt").read_text()
    head = next(line for line in txt.splitlines() if line.startswith("cssvd ("))
    assert "reported, not compared" in head
    assert "Wilson 95% CI" in txt


def test_head_versus_head_paired_deltas(fake):
    summary = _load(fake["out"], "rq1_eval_summary.json")
    rows = summary["sets"]["ghana"]["rows"]
    lr, rf = rows["2019-2021"]["window_2020-2022"], rows["2019-2021_rf"]["window_2020-2022"]
    d = lr["delta_vs_head"]["rf"]
    au = d["threshold_free"]["pixel"]["auroc"]
    want = (
        lr["threshold_free"]["pixel"]["point"]["auroc"]
        - rf["threshold_free"]["pixel"]["point"]["auroc"]
    )
    assert au["point"] == pytest.approx(want, abs=1e-9)
    assert au["ci95"][0] <= au["point"] <= au["ci95"][1]
    uv = d["operating_points"]["own_t_star"]["unit_vote"]
    assert {"recall", "f1", "fpr"} <= set(uv)
    back = rf["delta_vs_head"]["lr"]["threshold_free"]["pixel"]["auroc"]
    assert back["point"] == pytest.approx(-au["point"])
    assert back["ci95"] == pytest.approx([-au["ci95"][1], -au["ci95"][0]], abs=1e-6)
    # pooled models form their own group: no delta against the concat heads
    assert rows["2019-2021_pooled"]["pooled_2022"]["delta_vs_head"] == {}
    hc = _load(fake["out"], "head_comparison.json")
    g = hc["groups"]["concat_2019-2021"]
    assert g["heads"] == {"lr": "2019-2021", "rf": "2019-2021_rf"}
    pair = g["sets"]["ghana"]["inputs"]["window_2020-2022"]["lr_minus_rf"]
    assert pair["delta"]["threshold_free"]["pixel"]["auroc"] == au
    assert g["sets"]["cssvd"]["small_set"] is True
    assert "composition" in g["sets"]["ghana"]


def test_map_head_rule_written(fake):
    mh = _load(fake["out"], "map_head_rule.json")
    assert mh["input"] == "window_2020-2022"
    assert {r["head"] for r in mh["ranking"]} == {"lr", "rf"}
    assert mh["top_two"] == [r["head"] for r in mh["ranking"][:2]]
    assert "delta_top_minus_second" in mh["evidence"]
    assert mh["status"] in (
        "decided",
        "tie unresolved: no I8 predict cost for both heads "
        "(cost_log.json absent or without predict stages for them)",
    )
    res = rq1_eval.map_head_main(
        [
            "--summary",
            str(fake["out"] / "rq1_eval_summary.json"),
            "--spec",
            str(fake["tmp"] / "spec.yaml"),
        ]
    )
    assert res["ranking"] == mh["ranking"]


def _rule_summary(lr_auc, rf_auc, ci) -> dict:
    def row(auc, delta) -> dict:
        return {
            "threshold_free": {
                "pixel": {"point": {"auroc": auc}, "ci95": {"auroc": [auc - 0.01, auc + 0.01]}}
            },
            "delta_vs_head": delta,
        }

    d = {"threshold_free": {"pixel": {"auroc": {"point": lr_auc - rf_auc, "ci95": ci}}}}
    neg = {
        "threshold_free": {"pixel": {"auroc": {"point": rf_auc - lr_auc, "ci95": [-ci[1], -ci[0]]}}}
    }
    models = {
        "2019-2021": {"head": "lr", "mode": "concat", "train_window": [2019, 2020, 2021]},
        "2019-2021_rf": {"head": "rf", "mode": "concat", "train_window": [2019, 2020, 2021]},
        "2019-2021_mlp": {"head": "mlp", "mode": "concat", "train_window": [2019, 2020, 2021]},
    }
    rows = {
        "2019-2021": {"window_2023-2025": row(lr_auc, {"rf": d})},
        "2019-2021_rf": {"window_2023-2025": row(rf_auc, {"lr": neg})},
        "2019-2021_mlp": {"window_2023-2025": row(0.999, {})},  # never a map head
    }
    return {"models": models, "sets": {"ghana": {"composition": {}, "rows": rows}}}


def test_map_head_rule_decision_tie_and_cost():
    res = rq1_eval.map_head_rule(_rule_summary(0.95, 0.93, [0.01, 0.03]), SPEC)
    assert res["chosen_head"] == "lr"
    assert res["status"] == "decided"
    assert [r["head"] for r in res["ranking"]] == ["lr", "rf"]
    tie = _rule_summary(0.95, 0.94, [-0.005, 0.02])
    res = rq1_eval.map_head_rule(tie, SPEC)
    assert res["chosen_head"] is None
    assert res["status"].startswith("tie unresolved")
    cost = {
        "stages": [
            {"name": "predict_holdout", "counters": {"head": "lr"}, "cpu_s": 9.0, "wall_s": 3.0},
            {"name": "predict_rf", "counters": {}, "cpu_s": 4.0, "wall_s": 2.0},
            {"name": "fit", "counters": {"head": "rf"}, "cpu_s": 99.0, "wall_s": 9.0},
        ]
    }
    res = rq1_eval.map_head_rule(tie, SPEC, cost)
    assert res["chosen_head"] == "rf"
    assert res["predict_cost"]["rf"]["cpu_s"] == 4.0
    assert res["predict_cost"]["lr"]["cpu_s"] == 9.0


def _points(d) -> Iterator:
    if isinstance(d, dict):
        if "point" in d and "ci95" in d:
            yield d["point"], d["ci95"]
        else:
            for v in d.values():
                yield from _points(v)


def test_training_window_delta_is_zero(fake):
    doc = _load(fake["out"], "2019-2021/window_2019-2021.json")
    assert doc["unseen_years"] == 0
    for s in doc["sets"].values():
        vals = list(_points(s["delta_vs_reference"]["delta"]))
        assert vals
        for point, ci in vals:
            assert point in (0.0, None)
            assert ci[0] in (0.0, None)
            assert ci[1] in (0.0, None)


def test_matched_area(fake):
    doc = _load(fake["out"], "2019-2021/window_2019-2021.json")
    ma = doc["matched_area"]
    assert ma["n_sample"] == 395
    # the training window's matched-area share reproduces its own share at t*
    assert ma["achieved_share"] == pytest.approx(doc["mapped_share_at_t"]["own_t_star"])
    pooled = _load(fake["out"], "2019-2021_pooled/pooled_2022.json")
    assert pooled["matched_area"]["reference_share"] == ma["reference_share"]
    assert "matched_area" in pooled["thresholds"]
    # uint8 release maps (default --map-dtype): thresholds on the 0.01 grid
    for d in (doc, pooled, _load(fake["out"], "2019-2021/window_2020-2022.json")):
        m = d["matched_area"]
        assert m["threshold_quantised"] is True
        assert m["grid"] == 0.01
        assert round(m["threshold"] * 100) == pytest.approx(m["threshold"] * 100, abs=1e-9)
        assert "threshold_unquantised" in m
    assert ma["threshold"] == T_STAR  # t* is on the grid, so the reference reproduces it
    summary = _load(fake["out"], "rq1_eval_summary.json")
    ref = summary["reference_shares"]
    assert set(ref) == {"lr", "rf"}
    assert ref["lr"]["share"] == ma["reference_share"]
    assert ref["lr"]["aoi_sample_sha256"] == summary["aoi_sample_sha256"]


@pytest.fixture(scope="module")
def ceiling_run(fake):
    """A run whose only model is trained on the (fixture) ceiling window 2020-2022."""
    tmp = fake["tmp"]
    run = tmp / "run_ceiling"
    run.mkdir()
    win = [2020, 2021, 2022]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pipe.fit(sweep.slice_window(fake["Xtr"], YEARS, win), fake["ytr"])
    joblib.dump(pipe, run / "model_2020-2022.joblib")
    meta = {"config_key": "2020-2022", "mode": "concat", "model": "lr", "years": win}
    meta |= {"n_features_in": 192, "region": "all"}
    (run / "model_2020-2022.meta.json").write_text(json.dumps(meta))
    (run / "metrics.json").write_text(json.dumps({"windows": {"2020-2022": {"threshold": 0.5}}}))
    common = ["--run", str(run), "--cache", str(fake["cache_path"]), "--bootstrap", "20"]
    common += ["--aoi-sample", str(tmp / "aoi.npz"), "--spec", str(tmp / "spec.yaml")]
    common += ["--no-unit-tables"]
    rq1_eval.main([*common, "--out", str(tmp / "out_ceiling_auto")])
    ref = fake["out"] / "rq1_eval_summary.json"
    rq1_eval.main(
        [*common, "--out", str(tmp / "out_ceiling_ref"), "--reference-share-from", str(ref)]
    )
    return tmp


def test_ceiling_run_matched_to_training_window_share(fake, ceiling_run):
    auto = _load(ceiling_run / "out_ceiling_auto", "2020-2022/window_2020-2022.json")
    assert "skipped" in auto["matched_area"]
    assert auto["experiment"] == ["T4"]  # never T2 without the 2019-2021 reference
    got = _load(ceiling_run / "out_ceiling_ref", "2020-2022/window_2020-2022.json")
    b1 = _load(fake["out"], "2019-2021/window_2019-2021.json")["matched_area"]
    assert got["experiment"] == ["T4", "T2"]
    assert got["matched_area"]["reference_share"] == b1["reference_share"]
    assert got["matched_area"]["reference_from"].endswith("rq1_eval_summary.json")
    assert got["matched_area"]["reference_config_key"] == "2019-2021"
    assert not list((ceiling_run / "out_ceiling_ref").glob("units_*"))


def test_reference_share_from_refuses_other_grid(fake, tmp_path):
    with pytest.raises(SystemExit, match="grid"):
        rq1_eval.load_reference_shares(fake["out"] / "rq1_eval_summary.json", None, None)


def test_unit_table(fake):
    df = pd.read_parquet(fake["out"] / "units_2019-2021_window_2020-2022.parquet")
    n_units = sum(len(np.unique(p["units"])) for p in fake["parts"].values())
    assert len(df) == n_units
    assert set(df["component"]) == set(fake["parts"])
    for c in (
        "unit_id",
        "source",
        "cls",
        "cell",
        "n_pixels",
        "mean_prob",
        "vote_own_t_star",
        "n_above_own_t_star",
        "primary_own_t_star",
        "vote_matched_area",
        "area_ha",
    ):
        assert c in df.columns
    assert (df["config_key"] == "2019-2021").all()
    assert (df["input_key"] == "window_2020-2022").all()
    farms = df[df["source"] == "ghana_farm"]
    assert farms["area_ha"].notna().all()
    pts = df[df["source"] == "ghana_point"]
    assert pts["area_ha"].isna().all()
    assert (pts["primary_own_t_star"] == (pts["mean_prob"] >= T_STAR)).all()
    assert (farms["primary_own_t_star"] == farms["vote_own_t_star"]).all()
    # the vote and the unit mean reproduce the ghana farm recall by hand
    p = fake["parts"]["ghana_cocoa_holdout"]
    proba = fake["concat"].predict_proba(sweep.slice_window(p["X"], YEARS, [2020, 2021, 2022]))[
        :, 1
    ]
    mean = np.bincount(p["uidx"], weights=proba) / np.bincount(p["uidx"])
    got = farms.set_index("unit_id").loc[[f"ghana_farm:{i}" for i in range(len(mean))], "mean_prob"]
    assert got.to_numpy() == pytest.approx(mean)


def test_non_h3_sets_stop_the_run_unless_allowed(fake, tmp_path):
    cache = dict(fake["cache"])
    n = len(cache["cssvd_cocoa_holdout_groups"])
    cache["cssvd_cocoa_holdout_groups"] = np.array([f"plot_{i}" for i in range(n)], dtype=object)
    path = tmp_path / CACHE_NAME
    np.savez(path, **cache)
    run = fake["tmp"] / "run"
    base = ["--run", str(run), "--cache", str(path), "--bootstrap", "10", "--no-unit-tables"]
    base += ["--spec", str(fake["tmp"] / "spec.yaml")]
    with pytest.raises(SystemExit, match="non-H3"):
        rq1_eval.main([*base, "--out", str(tmp_path / "o1")])
    rq1_eval.main([*base, "--out", str(tmp_path / "o2"), "--allow-skipped-sets", "--heads", "lr"])
    summary = _load(tmp_path / "o2", "rq1_eval_summary.json")
    assert summary["skipped_non_h3"] == ["field_sets", "cssvd"]
    assert set(summary["sets"]) == {"ghana", "coldci"}


def test_missing_unit_keys(fake, tmp_path):
    cache = {k: v for k, v in fake["cache"].items() if not k.endswith("_units")}
    path = tmp_path / CACHE_NAME
    np.savez(path, **cache)
    run = fake["tmp"] / "run"
    with pytest.raises(SystemExit, match="unit keys"):
        rq1_eval.main(["--run", str(run), "--cache", str(path), "--out", str(tmp_path / "o")])


def test_own_cost_log_resolves_a_tie(fake):
    log = _load(fake["out"], "cost_log.json")
    stages = [st for st in log["stages"] if st["name"].startswith("predict_")]
    assert {st["counters"]["head"] for st in stages} == {"lr", "rf"}
    st = next(
        st
        for st in stages
        if st["counters"]["config_key"] == "2019-2021"
        and st["counters"]["input_key"] == "window_2020-2022"
    )
    assert st["name"] == "predict_lr"
    assert st["n_dims"] == 192
    assert st["n_pixels"] == sum(len(p["X"]) for p in fake["parts"].values())
    tie = _rule_summary(0.95, 0.94, [-0.005, 0.02])  # same config keys as the fixture run
    res = rq1_eval.map_head_rule(tie, SPEC, log)
    assert res["status"] == "decided"
    costs = res["predict_cost"]
    assert set(costs) == {"lr", "rf"}
    assert res["chosen_head"] == min(costs, key=lambda h: costs[h]["cpu_s"])
    # pooled lr stages are not added to the concat lr model's cost
    n_concat_lr = sum(st["counters"]["config_key"] == "2019-2021" for st in stages)
    assert costs["lr"]["n_stages"] == n_concat_lr


def test_units_from_restricts_every_component(fake, tmp_path):
    full = pd.read_parquet(fake["out"] / "units_2019-2021_window_2020-2022.parquet")
    # every other ghana farm, all COLD-CI and ghana points, no CSSVD plot
    farms = full[full["source"] == "ghana_farm"]["unit_id"].iloc[::2]
    rest = full[full["source"].isin(["coldci", "ghana_point"])]["unit_id"]
    keep = pd.concat([farms, rest])
    sub = tmp_path / "units"
    sub.mkdir()
    pd.DataFrame({"unit_id": keep.iloc[:50]}).to_parquet(sub / "units_a.parquet")
    pd.DataFrame({"unit_id": keep.iloc[40:]}).to_parquet(sub / "units_b.parquet")
    base = ["--run", str(fake["tmp"] / "run"), "--cache", str(fake["cache_path"])]
    base += ["--bootstrap", "10", "--heads", "lr", "--spec", str(fake["tmp"] / "spec.yaml")]
    base += ["--units-from", str(sub)]
    with pytest.raises(SystemExit, match="--check"):
        rq1_eval.main([*base, "--out", str(tmp_path / "o1"), "--check"])
    out = tmp_path / "o2"
    rq1_eval.main([*base, "--out", str(out)])

    summary = _load(out, "rq1_eval_summary.json")
    r = summary["units_restriction"]
    assert r["n_unit_ids"] == len(keep)
    assert len(r["files"]) == 2
    assert r["n_unit_ids_not_held"] == 0
    c = r["components"]
    assert c["ghana_cocoa_holdout"]["units_after"] == len(farms)
    assert c["ghana_bg_holdout"]["units_after"] == c["ghana_bg_holdout"]["units_before"]
    assert c["cssvd_cocoa_holdout"]["units_after"] == 0
    assert c["cssvd_cocoa_holdout"]["pixels_after"] == 0
    p = fake["parts"]["ghana_cocoa_holdout"]
    n_px = int(np.isin(p["units"].astype(str), farms.to_numpy()).sum())
    assert c["ghana_cocoa_holdout"]["pixels_after"] == n_px
    assert summary["data_paths"]["units_from"] == str(sub)
    assert "cssvd" in summary["skipped_sets"]
    assert "cssvd_cocoa_holdout" not in summary["nodata_rows"]
    gh = summary["sets"]["ghana"]["composition"]
    assert gh["by_class"]["cocoa"]["n_units"] == len(farms)
    assert gh["n_pixels"] == n_px + len(fake["parts"]["ghana_bg_holdout"]["units"])
    doc = _load(out, "2019-2021/window_2020-2022.json")
    assert doc["units_restriction"] == r
    df = pd.read_parquet(out / "units_2019-2021_window_2020-2022.parquet")
    assert set(df["unit_id"]) == set(keep)
    # the unrestricted run carries no restriction key
    assert "units_restriction" not in _load(fake["out"], "rq1_eval_summary.json")


def test_units_from_several_paths_intersect(fake, tmp_path):
    full = pd.read_parquet(fake["out"] / "units_2019-2021_window_2020-2022.parquet")
    ids = full["unit_id"].astype(str).drop_duplicates()
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pd.DataFrame({"unit_id": ids.iloc[: len(ids) * 2 // 3]}).to_parquet(a)
    pd.DataFrame({"unit_id": ids.iloc[len(ids) // 3 :]}).to_parquet(b)
    want = set(ids.iloc[len(ids) // 3 : len(ids) * 2 // 3])
    keep, files = rq1_eval.read_unit_ids_all([a, b])
    assert set(keep) == want
    assert files == [str(a), str(b)]
    out = tmp_path / "o"
    base = ["--run", str(fake["tmp"] / "run"), "--cache", str(fake["cache_path"])]
    base += ["--bootstrap", "10", "--heads", "lr", "--spec", str(fake["tmp"] / "spec.yaml")]
    rq1_eval.main([*base, "--out", str(out), "--units-from", str(a), str(b)])
    r = _load(out, "rq1_eval_summary.json")["units_restriction"]
    assert r["n_unit_ids"] == len(want)
    assert r["paths"] == [str(a), str(b)]
    df = pd.read_parquet(out / "units_2019-2021_window_2020-2022.parquet")
    assert set(df["unit_id"].astype(str)) == want


def test_fixed_reference_share(fake, tmp_path):
    assert rq1_eval.parse_reference_share("xgb=0.3, lr=0.25") == {"xgb": 0.3, "lr": 0.25}
    assert rq1_eval.parse_reference_share(None) == {}
    for bad in ("xgb", "xgb=1.5", "=0.3", "xgb=a"):
        with pytest.raises(SystemExit, match="--reference-share"):
            rq1_eval.parse_reference_share(bad)
    own = _load(fake["out"], "2019-2021/window_2019-2021.json")["matched_area"]
    share = 0.2 if abs(own["reference_share"] - 0.2) > 0.05 else 0.4
    out = tmp_path / "o"
    args = ["--run", str(fake["tmp"] / "run"), "--cache", str(fake["cache_path"])]
    args += ["--bootstrap", "10", "--spec", str(fake["tmp"] / "spec.yaml")]
    args += ["--aoi-sample", str(fake["tmp"] / "aoi.npz"), "--no-unit-tables"]
    args += ["--out", str(out), "--reference-share", f"lr={share}"]
    rq1_eval.main(args)
    summary = _load(out, "rq1_eval_summary.json")
    assert summary["reference_shares"]["lr"]["share"] == share
    assert summary["reference_shares"]["lr"]["from"] == "--reference-share"
    # this run's own share is still recorded, and rf (not listed) keeps its own
    assert summary["own_reference_shares"]["lr"]["share"] == pytest.approx(own["reference_share"])
    assert summary["reference_shares"]["rf"]["from"] == "this run"
    for name in ("2019-2021/window_2019-2021.json", "2019-2021_pooled/pooled_2022.json"):
        ma = _load(out, name)["matched_area"]
        assert ma["reference_share"] == share
        assert ma["reference_from"] == "--reference-share"
        assert abs(ma["achieved_share"] - share) < abs(
            ma["achieved_share"] - own["reference_share"]
        )
    assert summary["data_paths"]["reference_share"] == f"lr={share}"
    # the fixed entry carries this run's sample fields for the table readers
    fixed = summary["reference_shares"]["lr"]
    assert fixed["n_sample"] == own["n_sample"]
    assert fixed["aoi_sample_sha256"] == summary["aoi_sample_sha256"]
    assert "t_star_on_map_grid" in fixed
    # a head name with no model, and a fixed share without an AOI sample, are refused
    with pytest.raises(SystemExit, match="no \\['xbg'\\] model"):
        rq1_eval.main([*args[:-2], "--reference-share", "xbg=0.3", "--out", str(tmp_path / "x")])
    no_aoi = [a for a in args if a != str(fake["tmp"] / "aoi.npz") and a != "--aoi-sample"]
    with pytest.raises(SystemExit, match="needs --aoi-sample"):
        rq1_eval.main([*no_aoi[:-2], "--reference-share", "lr=0.3", "--out", str(tmp_path / "y")])


def test_paired_refuses_unequal_fixed_shares():
    import p_aef_tessera as pt

    def doc(share: float, frm: str) -> dict:
        return {"matched_area": {"reference_share": share, "reference_from": frm}}

    pt.check_same_share(doc(0.31, "this run"), doc(0.32, "this run"), "w")  # own shares: as before
    pt.check_same_share(doc(0.3, "--reference-share"), doc(0.3, "--reference-share"), "w")
    with pytest.raises(SystemExit, match="differ"):
        pt.check_same_share(doc(0.3, "--reference-share"), doc(0.31, "this run"), "w")
    with pytest.raises(SystemExit, match="differ"):
        pt.check_same_share(doc(0.3, "--reference-share"), doc(0.31, "--reference-share"), "w")


def test_drop_classes_removes_galamsey_from_every_set(fake, tmp_path):
    assert rq1_eval.parse_drop_classes(" Galamsey,oil palm ") == ["galamsey", "oil_palm"]
    assert rq1_eval.parse_drop_classes(None) == []
    for bad in (",", "cocoa"):
        with pytest.raises(SystemExit, match="--drop-classes"):
            rq1_eval.parse_drop_classes(bad)
    base = ["--run", str(fake["tmp"] / "run"), "--cache", str(fake["cache_path"])]
    base += ["--bootstrap", "10", "--heads", "lr", "--spec", str(fake["tmp"] / "spec.yaml")]
    with pytest.raises(SystemExit, match="--check"):
        rq1_eval.main(
            [*base, "--out", str(tmp_path / "o1"), "--check", "--drop-classes", "galamsey"]
        )
    with pytest.raises(SystemExit, match="not among the held-out classes"):
        rq1_eval.main([*base, "--out", str(tmp_path / "o2"), "--drop-classes", "mining"])
    out = tmp_path / "o3"
    rq1_eval.main([*base, "--out", str(out), "--drop-classes", "GALAMSEY"])

    # the fixture's points cycle Oil Palm, Rubber, Galamsey over the sorted unit ids
    pts = sorted(set(fake["parts"]["ghana_bg_holdout"]["units"].tolist()))
    gal = {u for i, u in enumerate(pts) if POINT_CLASSES[i % 3] == "Galamsey"}
    summary = _load(out, "rq1_eval_summary.json")
    assert summary["data_paths"]["drop_classes"] == ["galamsey"]
    d = summary["class_drop"]
    assert d["classes"] == ["galamsey"]
    assert d["units_dropped"] == {"galamsey": len(gal)}
    gb = d["components"]["ghana_bg_holdout"]
    assert gb["units_before"] - gb["units_after"] == len(gal)
    n_gal_px = int(np.isin(fake["parts"]["ghana_bg_holdout"]["units"], list(gal)).sum())
    assert gb["pixels_before"] - gb["pixels_after"] == n_gal_px
    cc_c = d["components"]["coldci_bg_holdout"]
    assert cc_c["pixels_after"] == cc_c["pixels_before"]
    for name in ("field_sets", "ghana"):
        comp = summary["sets"][name]["composition"]
        assert "galamsey" not in comp["by_class"]
        assert comp["by_class"]["oil_palm"]["n_units"] > 0
    df = pd.read_parquet(out / "units_2019-2021_window_2020-2022.parquet")
    assert not set(df["unit_id"]) & gal
    assert "galamsey" not in set(df["cls"])
    # the draws follow the reduced unit set: the fingerprint is the one of its cells
    doc = _load(out, "2019-2021/window_2020-2022.json")
    full = _load(fake["out"], "2019-2021/window_2020-2022.json")
    assert doc["data_paths"]["drop_classes"] == ["galamsey"]
    assert full["data_paths"]["drop_classes"] is None
    assert "class_drop" not in full
    # the fixture run kept every training row: train_class_drop None, eval drop differs
    assert doc["train_class_drop"] is None
    assert doc["train_eval_drop_mismatch"] is True
    assert full["train_class_drop"] is None
    assert full["train_eval_drop_mismatch"] is False
    gh = df[df["component"].isin(rq1_eval.SETS["ghana"][1])]
    draws = ce.make_draws(gh["cell"].astype(str), 10, 0)
    assert doc["sets"]["ghana"]["bootstrap"]["fingerprint"] == draws.fingerprint

    # composes with --units-from: the drop first, then the unit list (galamsey listed too)
    full_units = pd.read_parquet(fake["out"] / "units_2019-2021_window_2020-2022.parquet")
    sub = tmp_path / "u.parquet"
    pd.DataFrame({"unit_id": full_units["unit_id"].iloc[::2]}).to_parquet(sub)
    out4 = tmp_path / "o4"
    rq1_eval.main(
        [*base, "--out", str(out4), "--drop-classes", "galamsey", "--units-from", str(sub)]
    )
    df4 = pd.read_parquet(out4 / "units_2019-2021_window_2020-2022.parquet")
    want = set(full_units["unit_id"].iloc[::2]) - gal
    assert set(df4["unit_id"]) == want


def test_paired_refuses_unequal_drop_lists():
    import p_aef_tessera as pt

    def doc(drop: list | None) -> dict:
        return {"data_paths": {"drop_classes": drop}}

    pt.check_same_drop(doc(None), {"data_paths": {}}, "w")  # older outputs: nothing dropped
    pt.check_same_drop(doc(["galamsey"]), doc(["galamsey"]), "w")
    with pytest.raises(SystemExit, match="dropped held-out classes differ"):
        pt.check_same_drop(doc(["galamsey"]), doc(None), "w")
    with pytest.raises(SystemExit, match="dropped held-out classes differ"):
        pt.check_same_drop(doc(["galamsey"]), doc(["galamsey", "rubber"]), "w")
    # the training drop of the runs must agree too
    trained = doc(["galamsey"]) | {"train_class_drop": {"classes": ["galamsey"], "rows_after": 9}}
    pt.check_same_drop(
        trained, doc(["galamsey"]) | {"train_class_drop": {"classes": ["galamsey"]}}, "w"
    )
    with pytest.raises(SystemExit, match="dropped training classes differ"):
        pt.check_same_drop(trained, doc(["galamsey"]) | {"train_class_drop": None}, "w")
