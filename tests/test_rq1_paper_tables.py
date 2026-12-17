"""scripts/rq1_paper_tables.py on synthetic rq1_eval.py result files (minimal keys)."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import paper_tables_v2 as v2
import pytest
import rq1_paper_tables as rpt

if TYPE_CHECKING:
    from collections.abc import Callable

HEADS = ["lr", "rf", "xgb", "mlp"]
YEARS = list(range(2019, 2026))
TRAIN = [2019, 2020, 2021]
WINDOWS = [(2019, 2021), (2020, 2022), (2021, 2023), (2022, 2024), (2023, 2025)]
SETS = ["field_sets", "ghana", "cssvd", "coldci", "map_derived"]
# The numbers the assertions look for (xgb, window 2023-2025, field sets).
SPECIAL = {"auroc": 0.9123, "recall_ts": 0.8712, "fpr_ma": 0.2345, "share_ts": 0.3066}


def _ci(x: float) -> list[float]:
    return [x - 0.01, x + 0.01]


def _rates(recall: float, fpr: float, map_derived: bool = False) -> dict:
    pc = (
        {"forest": {"point": 0.06, "ci95": _ci(0.06)}}
        if map_derived
        else {
            "cocoa": {"point": recall, "ci95": _ci(recall)},
            "rubber": {"point": 0.11, "ci95": _ci(0.11)},
        }
    )
    return {
        "point": {"recall": recall, "fpr": fpr},
        "ci95": {"recall": _ci(recall), "fpr": _ci(fpr)},
        "per_class_called_cocoa": pc,
        "wilson95": {"ci95": {"recall": _ci(recall)}},
    }


def _set(auroc: float, recall: dict, fpr: dict, map_derived: bool = False) -> dict:
    d = {"point": -0.02, "ci95": [-0.03, -0.01]}
    return {
        "primary_level": "unit_primary",
        "composition": {"by_class": {"cocoa": {"n_units": 3492}, "rubber": {"n_units": 299}}},
        "threshold_free": {
            "pixel": {
                "point": {"auroc": auroc, "auprc": 0.95},
                "ci95": {"auroc": _ci(auroc), "auprc": _ci(0.95)},
            }
        },
        "operating_points": {
            op: {"unit_primary": _rates(recall[op], fpr[op], map_derived)} for op in recall
        },
        "delta_vs_reference": {
            "delta": {
                "threshold_free": {"pixel": {"auroc": d}},
                "operating_points": {
                    op: {"unit_primary": {"recall": d, "fpr": d}} for op in recall
                },
            }
        },
    }


def _result(input_key: str, unseen: int, special: bool, delta_ref: str) -> dict:
    auroc = SPECIAL["auroc"] if special else 0.8
    recall = {"own_t_star": SPECIAL["recall_ts"] if special else 0.9, "matched_area": 0.9}
    fpr = {"own_t_star": 0.2, "matched_area": SPECIAL["fpr_ma"] if special else 0.2}
    share = SPECIAL["share_ts"] if special else 0.36
    return {
        "input": {"key": input_key},
        "unseen_years": unseen,
        "delta_reference": delta_ref,
        "thresholds": {"own_t_star": 0.44, "matched_area": 0.27},
        "mapped_share_at_t": {"own_t_star": share, "matched_area": 0.36},
        "sets": {s: _set(auroc, recall, fpr, s == "map_derived") for s in SETS},
    }


def _composition() -> dict:
    c = {
        "n_units": 7228,
        "n_pixels": 141755,
        "n_cells": 125,
        "by_label": {
            "cocoa": {"n_units": 3492, "n_pixels": 129978},
            "background": {"n_units": 3736, "n_pixels": 11777},
        },
        "by_class": {"cocoa": {"n_units": 3492}, "rubber": {"n_units": 299}},
        "n_pixels_per_unit": {"ghana_farm": {"median": 23.0}},
    }
    return dict.fromkeys(SETS, c)


def _hc_group(inputs: list[str], strong: str | None) -> dict:
    pairs = {}
    for a in HEADS:
        for b in HEADS:
            if a != b:
                win = strong is not None and a == "xgb"
                ci = [0.01, 0.03] if win else [-0.01, 0.03]
                pairs[f"{a}_minus_{b}"] = {
                    "delta": {"threshold_free": {"pixel": {"auroc": {"point": 0.02, "ci95": ci}}}}
                }
    return {
        "sets": {
            s: {"inputs": {k: pairs if k == strong else _flip(pairs) for k in inputs}}
            for s in ("field_sets", "ghana", "coldci")
        }
    }


def _flip(pairs: dict) -> dict:
    out = json.loads(json.dumps(pairs))
    for v in out.values():
        v["delta"]["threshold_free"]["pixel"]["auroc"]["ci95"] = [-0.01, 0.03]
    return out


def write_run(root: Path, *, ceiling: bool = False) -> None:
    root.mkdir(parents=True)
    models = {}
    train = [2023, 2024, 2025] if ceiling else TRAIN
    tw = f"{train[0]}-{train[-1]}"
    for h in HEADS:
        suffix = "" if h == "lr" else f"_{h}"
        cfg = f"{tw}{suffix}"
        models[cfg] = {"mode": "concat", "head": h, "train_window": train, "t_star": 0.44}
        inputs = [f"window_{tw}"] if ceiling else [f"window_{a}-{b}" for a, b in WINDOWS]
        if not ceiling:
            inputs += [f"single_year_x3_{y}" for y in YEARS]
        for k in inputs:
            years = [int(x) for x in k.rsplit("_", 1)[1].split("-")]
            unseen = sum(1 for y in range(years[0], years[-1] + 1) if y not in train)
            special = h == "xgb" and k == "window_2023-2025" and not ceiling
            r = _result(k, unseen, special, f"window_{tw}")
            if h == "xgb" and k == "window_2021-2023":  # the head that wins in head_comparison
                for blk in r["sets"].values():
                    blk["threshold_free"]["pixel"]["point"]["auroc"] = 0.85
                    blk["threshold_free"]["pixel"]["ci95"]["auroc"] = _ci(0.85)
            (root / cfg).mkdir(exist_ok=True)
            (root / cfg / f"{k}.json").write_text(json.dumps(r))
        if ceiling:
            continue
        pcfg = f"{tw}_pooled{suffix}"
        models[pcfg] = {"mode": "pooled", "head": h, "train_window": train, "t_star": 0.43}
        (root / pcfg).mkdir()
        for y in YEARS:
            r = _result(f"pooled_{y}", int(y not in train), False, "pooled_2021")
            (root / pcfg / f"pooled_{y}.json").write_text(json.dumps(r))
    summary = {
        "models": models,
        "cached_years": YEARS,
        "composition": _composition(),
        "seeds": {"n_draws": 2000, "bootstrap": 0, "training": 0},
        "training_seed": 0,
        "reference_shares": {
            h: {"share": 0.3607, "n_sample": 604095, "t_star_on_map_grid": 0.45} for h in HEADS
        },
    }
    run_config = {
        "coldci_min_background_ha": 0.25,
        "build_info": {
            "holdout_params": {
                "diagnostics": {
                    "per_dataset": {
                        ds: {"n_points": 20681, "n_holdout": 3463, "achieved_holdout_frac": 0.1674}
                        for ds in rpt.LABEL_TOK
                    }
                }
            },
            "cross_source_buffer": {
                "buffer_m": 100.0,
                "per_source": {
                    "coldci": {
                        "units_dropped": 109,
                        "units_before": 9936,
                        "px_dropped": 50468,
                        "px_before": 2780330,
                    }
                },
            },
            "rule_counts": {
                "coldci_bg_train_small_dropped": 28792,
                "coldci_bg_holdout_small_dropped": 7383,
            },
            "exclusion_extra_positives": {"drone": 9, "pluto": 1670},
        },
    }
    (root / "run_config.json").write_text(json.dumps(run_config))
    summary["data_paths"] = {"run_config": str(root / "run_config.json")}
    (root / "rq1_eval_summary.json").write_text(json.dumps(summary))
    groups = {
        f"concat_{tw}": _hc_group(
            [f"window_{a}-{b}" for a, b in WINDOWS]
            + [f"window_{tw}"]
            + [f"single_year_x3_{y}" for y in YEARS],
            "window_2021-2023",
        ),
        f"pooled_{tw}": _hc_group([f"pooled_{y}" for y in YEARS], None),
    }
    (root / "head_comparison.json").write_text(json.dumps({"groups": groups}))
    if ceiling:
        return
    (root / "map_head_rule.json").write_text(
        json.dumps(
            {
                "chosen_head": "xgb",
                "top_two": ["xgb", "rf"],
                "evidence": {"delta_top_minus_second": {"point": 0.0076, "ci95": [-1e-5, 0.034]}},
                "ranking": [
                    {"head": "xgb", "auroc": 0.9468, "ci95": [0.90, 0.97]},
                    {"head": "rf", "auroc": 0.9392, "ci95": [0.88, 0.96]},
                ],
                "predict_cost": {"xgb": {"wall_s": 49.8, "cpu_s": 223.2}},
                "decided_by": "tie: paired interval includes zero",
            }
        )
    )
    (root / "holdout_cells.json").write_text(
        json.dumps({"n_cells": 3, "cells": ["a", "b", "c"], "h3_resolution": 6})
    )
    (root / "kalischek_share_check.json").write_text(
        json.dumps(
            {
                "n_sample": 604095,
                "kalischek_valid": 601465,
                "kalischek_share": {"0.65": 0.2311},
                "ours": {
                    "xgb_window_2019-2021": {
                        "t_star": 0.4409,
                        "share": {"t_star": 0.3641, "0.65": 0.3154},
                        "mean_p_by_kalischek_stratum": {"kal_ge065": 0.87, "n_kal_mid": 260859},
                        "vs_kalischek_065": {"t_star": {"ours_only": 0.15}},
                    }
                },
            }
        )
    )
    band = root / "kalischek_band"
    band.mkdir()
    stratum = {
        "n": 90203,
        "share": 0.15,
        "worldcover": {"tree": 0.8912},
        "treecover2000_mean": 46.55,
        "treecover2000": {"0-30": 0.14, "60-100": 0.11},
        "lossyear": {"no loss": 0.67, "2019-2021": 0.064},
        "country": {"CIV": 0.67},
        "kalischek_p_hist": {
            "0-0.02": 0.0528,
            "0.02-0.2": 0.2496,
            "0.2-0.4": 0.2973,
            "0.4-0.65": 0.4004,
        },
    }
    meta = dict.fromkeys(
        (
            "our_share",
            "kalischek_cocoa_called",
            "kalischek_noncocoa_called",
            "band_002_065_share",
            "band_called",
            "le002_called",
        ),
        0.3,
    )
    (band / "strata.json").write_text(
        json.dumps(
            {
                "meta": {},
                "all_valid_pixels": stratum,
                "xgb window_2019-2021 at own t*": {"meta": meta, "strata": {"ours_only": stratum}},
            }
        )
    )
    (band / "field_sets.json").write_text(
        json.dumps(
            {
                "window_2019-2021": {
                    "xgb": {
                        "t*": {"t": 0.44, "ghana_farm_detection": 0.9916},
                        "counts": {"ghana_farm": 3449},
                    }
                }
            }
        )
    )
    (band / "threshold_curve.json").write_text(
        json.dumps({"window_2019-2021": [{"t": 0.65, "aoi_share": 0.3154}]})
    )


@pytest.fixture(autouse=True)
def _v1_tessera_inputs(tmp_path_factory, monkeypatch) -> None:
    """The v1 tables read two TESSERA input-statistics files that the public repository does
    not ship (scripts/tessera_dclimate_coverage.py and tessera_variant_compare.py are not in
    it); without them every v1 generate() test uses the synthetic files of _coverage."""
    if rpt.TESSERA_COVERAGE.exists() and rpt.TESSERA_VARIANT_COMPARE.exists():
        return
    rel = rpt.rel
    _coverage(tmp_path_factory.mktemp("tessera_cov"), monkeypatch)
    monkeypatch.setattr(rpt, "rel", rel)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    write_run(tmp_path / "B1")
    return tmp_path / "B1"


def _macros(paper: Path) -> dict[str, str]:
    out = {}
    for line in (paper / "results.tex").read_text().splitlines():
        if line.startswith(r"\newcommand{"):
            name, value = line[len(r"\newcommand{\\") - 1 :].split("}{", 1)
            out[name.lstrip("\\")] = value[:-1]
    return out


def test_tables_and_macros(results: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    paper = tmp_path / "paper"
    out = rpt.generate(results, paper, tmp_path / "no_T4", tmp_path / "no_tessera")
    assert "WARNING: ceiling" in capsys.readouterr().err
    for name in (
        "tables/rq1_windows.tex",
        "tables/rq1_windows_heads.tex",
        "tables/rq1_windows_ghana.tex",
        "tables/rq1_windows_coldci.tex",
        "tables/rq1_years.tex",
        "tables/rq1_years_heads.tex",
        "tables/rq1_single_year.tex",
        "tables/rq1_windows_tessera.tex",
        "figures/rq1_windows.pdf",
        "figures/rq1_years.pdf",
        "results.tex",
    ):
        assert out[name].is_file(), name
    main = (paper / "tables/rq1_windows.tex").read_text()
    assert main.startswith("% Generated by scripts/rq1_paper_tables.py from ")
    assert "do not edit by hand" in main.splitlines()[0]
    assert r"\label{tab:rq1-windows}" in main
    row = next(ln for ln in main.splitlines() if ln.startswith("2023--2025 & 3"))
    assert "0.912" in row
    assert "87" in row
    assert "23" in row
    assert "31" in row
    assert r"\rqOnePending" in main  # ceiling row
    # bold only where every paired interval excludes zero (window 2021-2023 in the fixture)
    bold_rows = [ln for ln in main.splitlines() if r"\textbf{0." in ln]
    assert bold_rows
    assert all(ln.startswith("2021--2023") for ln in bold_rows)
    assert "2,000 draws" in main
    assert "3,492 cocoa" in main
    assert "\u2014" not in main
    assert "---" not in main
    probe = (paper / "tables/rq1_single_year.tex").read_text()
    assert "tab:rq1-single-year-probe" in probe
    assert "Out-of-distribution" in probe

    m = _macros(paper)
    assert m["rqOneAurocXgbWinTwentyThreeTwentyFive"] == "0.912"
    assert m["rqOneAurocXgbWinTwentyThreeTwentyFiveLo"] == "0.902"
    assert m["rqOneDetXgbWinTwentyThreeTwentyFiveTs"] == r"87\%"
    assert m["rqOneComXgbWinTwentyThreeTwentyFiveMa"] == r"23\%"
    assert m["rqOneShareXgbWinTwentyThreeTwentyFiveTs"] == r"31\%"
    assert m["rqOneComRubberXgbWinTwentyThreeTwentyFiveTs"] == r"11\%"
    assert m["rqOneDeltaAurocXgbWinTwentyThreeTwentyFive"] == r"\ensuremath{-0.020}"
    assert m["rqOneDeltaDetXgbWinTwentyThreeTwentyFiveMaOneDec"] == r"\ensuremath{-2.0}"
    assert m["rqOneDeltaDetXgbWinTwentyThreeTwentyFiveMa"] == r"\ensuremath{-2}"
    assert m["rqOneAurocXgbCeil"] == r"\rqOnePending"
    assert m["rqOneTesseraAurocXgbWinTwentyThreeTwentyFive"] == r"\rqOnePending"
    assert m["rqOneMapHead"] == "XGBoost"
    assert m["rqOneBootDraws"] == "2,000"
    assert m["rqOneHoldoutCells"] == "3"
    assert m["rqOneAoiSample"] == "604,095"
    assert m["rqOneNUnitsCocoaFieldSets"] == "3,492"
    assert m["rqOneTStarXgb"] == "0.440"
    assert m["rqOneKalShareSixtyFive"] == r"23\%"
    assert m["rqOneKalVsOursOnlyXgbWinNineteenTwentyOneTs"] == r"15\%"
    assert m["rqOneKalMeanPKalGeSixtyFiveXgbWinNineteenTwentyOne"] == "0.87"
    assert m["rqOneBandWorldcoverTreeOursOnlyXgbWinNineteenTwentyOneTs"] == r"89\%"
    assert m["rqOneBandFieldGhanaFarmDetectionXgbWinNineteenTwentyOneTs"] == r"99\%"
    assert m["rqOneCurveAoiShareWinNineteenTwentyOneAtSixtyFive"] == r"32\%"
    assert m["rqOneBandKalBinTwoTwentyOursOnlyXgbWinNineteenTwentyOneTs"] == r"25\%"
    assert m["rqOneLabelsGhanaOtherNHoldout"] == "3,463"
    assert m["rqOneLabelsCssvdHoldoutShareOneDec"] == r"16.7\%"
    assert m["rqOneRuleSmallDroppedTotal"] == "36,175"
    assert m["rqOneRuleBufferPxDroppedColdci"] == "50,468"
    assert m["rqOneRuleExclPluto"] == "1,670"
    assert m["rqOneCeilDiffAurocXgbPointOnly"] == r"\rqOnePending"
    assert m["rqOneAurocDiffXgbMinusLrWinTwentyOneTwentyThree"] == r"\ensuremath{+0.020}"


def test_ceiling_present(results: Path, tmp_path: Path) -> None:
    write_run(tmp_path / "T4", ceiling=True)
    paper = tmp_path / "paper"
    rpt.generate(results, paper, tmp_path / "T4", None)
    main = (paper / "tables/rq1_windows.tex").read_text()
    ceil = [ln for ln in main.splitlines() if ln.startswith("2023--2025 (ceiling)")]
    assert len(ceil) == 3
    assert all(r"\rqOnePending" not in ln for ln in ceil)
    m = _macros(paper)
    assert m["rqOneAurocXgbCeil"] == "0.800"
    assert m["rqOneCeilDiffAurocXgbPointOnly"] == r"\ensuremath{-0.112}"
    assert m["rqOneCeilDiffDetXgbTsPointOnlyOneDec"] == r"\ensuremath{+2.9}"


def test_missing_key_raises(results: Path, tmp_path: Path) -> None:
    path = results / "2019-2021_xgb" / "window_2022-2024.json"
    d = json.loads(path.read_text())
    del d["sets"]["coldci"]["threshold_free"]
    path.write_text(json.dumps(d))
    with pytest.raises(rpt.ResultError, match="threshold_free"):
        rpt.generate(results, tmp_path / "paper", None, None)


def test_null_value_raises(results: Path, tmp_path: Path) -> None:
    path = results / "2019-2021_pooled" / "pooled_2024.json"
    d = json.loads(path.read_text())
    d["mapped_share_at_t"]["own_t_star"] = None
    path.write_text(json.dumps(d))
    with pytest.raises(rpt.ResultError, match="null"):
        rpt.generate(results, tmp_path / "paper", None, None)


def test_format_rules() -> None:
    assert rpt.f_pct(0.004) == "0.4"
    assert rpt.f_pct(0.161) == "16"
    assert rpt.f_auc(0.94677) == "0.947"
    assert rpt.window_tok(2023, 2025) == "WinTwentyThreeTwentyFive"
    assert rpt.class_tok("open_degraded_forest") == "OpenDegradedForest"


def _pc(x: float) -> dict:
    return {"point": x, "ci95": _ci(x)}


def write_e4(path: Path) -> None:
    ops = {
        "kalischek": {"kalischek_065": 0.65, "matched_area": 0.33},
        "ours_2019-2021": {"own_t_star": 0.4409, "matched_area": 0.45},
    }

    def headline(bg: bool) -> dict:
        out = {}
        for product, pops in ops.items():
            out[product] = {}
            for op in pops:
                row = {
                    "detection": _pc(0.8675),
                    "commission": _pc(0.235) if bg else {"point": None, "ci95": [None, None]},
                    "per_class_called_cocoa": {"cocoa": _pc(0.8675), "galamsey": _pc(0.3135)},
                    "wilson95": {"ci95": {"recall": [0.50, 0.78]}},
                }
                out[product][op] = row
        return out

    sets = {}
    for s in ("field_sets", "ghana", "cssvd", "coldci"):
        bg = s != "cssvd"
        auc = {"point": {"auroc": 0.8551 if bg else None}, "ci95": {"auroc": _ci(0.8551)}}
        sets[s] = {
            "composition_full": {"by_label": {"background": {"n_units": 3736 if bg else 0}}},
            "matched_units": {
                "n_units": 7228,
                "n_units_dropped": 12,
                "n_units_partial": 11,
                "n_pixels_nodata": 55,
            },
            "bootstrap": {"n_cells": 125},
            "composition": {"n_cells": 124},
            "headline": headline(bg),
            "pixel_auroc": dict.fromkeys(ops, auc),
        }
    by_set = {
        s: {"detection": _pc(0.018), "commission": _pc(-0.184), "pixel_auroc": _pc(0.124)}
        for s in ("field_sets", "ghana", "cssvd", "coldci")
    }
    comp = {
        "detection_field_set_cocoa_units": _pc(0.018),
        "commission_ghana_other_land_use_units": _pc(-0.184),
        "verdict": "higher on these units",
        "by_set": by_set,
    }
    e4 = {
        "head": "xgb",
        "matched_area": {
            "n_sample": 604095,
            "n_sample_kalischek_valid": 601465,
            "kalischek_share_at_065": 0.2311,
            "kalischek_achieved_share": 0.3592,
            "reference_share": 0.3607,
            "ours_share_at_matched_threshold_on_kalischek_valid_pixels": 0.3622,
            "kalischek_threshold": 0.33,
        },
        "operating_points": ops,
        "sets": sets,
        "comparisons": {
            "w2019-2021_matched_vs_kal_matched": comp,
            "w2023-2025_tstar_vs_kal_065": {**comp, "verdict": "comparable"},
        },
    }
    path.write_text(json.dumps(e4))


def write_trajectory(path: Path) -> None:
    mean = {str(y): 0.5 + 0.01 * (y - 2019) for y in YEARS}
    entry = {"n": 100, "mean": mean}
    shape = {
        "n": 100,
        "d_2025_2019": -0.185,
        "d_2025_2021": -0.155,
        "rise_gt_0.2_2021_2025": 0.048,
        "fall_gt_0.2_2021_2025": 0.32,
        "sd_over_years": 0.133,
        "mean_abs_step": 0.129,
    }
    strata = ["ours_only", "both", "kalischek_only", "neither"]
    t = {
        "meta": {
            "n_sample": 604095,
            "n_valid": 400,
            "pooled_t_star": 0.4285,
            "window_t_star": 0.4409,
            "strata_share": dict.fromkeys(strata, 0.25),
        },
        "a_pooled_per_year": {s: {"all": entry, "2022-2024": entry} for s in strata},
        "b_shape": {s: {"2022-2024": shape} for s in strata},
        "b_single_loss_year": {s: {"2024": entry} for s in strata},
        "c_controls": {k: {**entry, **shape} for k in rpt.TRAJ_CONTROLS},
    }
    path.write_text(json.dumps(t))


def test_e4_and_trajectory_macros(results: Path, tmp_path: Path) -> None:
    write_e4(tmp_path / "e4.json")
    write_trajectory(tmp_path / "traj.json")
    paper = tmp_path / "paper"
    rpt.generate(
        results, paper, None, None, e4=tmp_path / "e4.json", trajectory=tmp_path / "traj.json"
    )
    m = _macros(paper)
    assert m["rqTwoKalDetSixtyFive"] == r"87\%"
    assert m["rqTwoKalComMa"] == r"24\%"
    assert m["rqTwoKalAuroc"] == "0.855"
    assert m["rqTwoKalThrMa"] == "0.33"
    assert m["rqTwoKalShareSixtyFive"] == r"23\%"
    assert m["rqTwoKalShareMaOneDec"] == r"35.9\%"
    assert m["rqTwoKalNUnitsFieldSets"] == "7,216"
    assert m["rqTwoKalNCellsFieldSets"] == "124"
    assert m["rqTwoKalNCellsBootFieldSets"] == "125"
    assert m["rqTwoKalDetCssvdSixtyFiveWilsonLo"] == r"50\%"
    assert "rqTwoKalComCssvdSixtyFive" not in m
    assert m["rqTwoKalComGalamseyGhanaSixtyFive"] == r"31\%"
    assert m["rqTwoKalDeltaDetMa"] == r"\ensuremath{+2}"
    assert m["rqTwoKalDeltaComMa"] == r"\ensuremath{-18}"
    assert m["rqTwoKalDeltaDetMaOneDec"] == r"\ensuremath{+1.8}"
    assert m["rqTwoKalDeltaDetMaOneDecLo"] == r"\ensuremath{+0.8}"
    assert m["rqTwoKalDeltaComGhanaMaOneDecHi"] == r"\ensuremath{-17.4}"
    assert m["rqTwoKalVerdictMa"] == "higher on these test sites"
    assert (
        m["rqTwoKalVerdictWinTwentyThreeTwentyFiveTs"] == "no clear difference on these test sites"
    )
    assert m["rqTwoKalDeltaAurocGhanaMa"] == r"\ensuremath{+0.124}"
    assert m["rqOneTrajMeanAoiTwentyFive"] == "0.560"
    assert m["rqOneTrajMeanMatureCocoaNineteen"] == "0.500"
    assert m["rqOneTrajDTwentyFiveTwentyOneForest"] == r"\ensuremath{-0.155}"
    assert m["rqOneTrajFallOursOnlyTwentyTwoTwentyFour"] == r"32\%"
    assert m["rqOneTrajStepBothLossTwentyFour"] == r"\ensuremath{+0.010}"


def test_e4_missing_key_raises(results: Path, tmp_path: Path) -> None:
    write_e4(tmp_path / "e4.json")
    d = json.loads((tmp_path / "e4.json").read_text())
    del d["comparisons"]["w2019-2021_matched_vs_kal_matched"]["verdict"]
    (tmp_path / "e4.json").write_text(json.dumps(d))
    with pytest.raises(rpt.ResultError, match="verdict"):
        rpt.generate(results, tmp_path / "paper", None, None, e4=tmp_path / "e4.json")


def write_t3_t7(results: Path, t3_dir: Path, t7_dir: Path) -> None:
    t3_dir.mkdir()
    t7_dir.mkdir()
    res, t7_models = {}, {}
    for h in ("lr", "xgb"):
        suffix = "" if h == "lr" else f"_{h}"
        cfg = f"2019-2021{suffix}"
        res[cfg] = {}
        for a, b in WINDOWS:
            k = f"window_{a}-{b}"
            r = json.loads((results / cfg / f"{k}.json").read_text())
            res[cfg][k] = {}
            for s in ("field_sets", "ghana", "coldci"):
                before = {**r["sets"][s], "composition": {"n_units": 7228}}
                after = json.loads(json.dumps(before))
                after["composition"]["n_units"] = 6779
                after["operating_points"]["own_t_star"]["unit_primary"]["point"]["fpr"] = 0.179
                res[cfg][k][s] = {
                    "before": before,
                    "after": after,
                    "removed": {"units": 449, "cocoa_units": 96, "background_units": 353},
                }
        for mode, inputs in (
            ("", [f"window_{a}-{b}" for a, b in WINDOWS]),
            ("_pooled", [f"pooled_{y}" for y in YEARS]),
        ):
            mcfg = f"2019-2021{mode}{suffix}"
            t7_models[mcfg] = {
                "inputs": {
                    k: {
                        "sets": {
                            s: {
                                "ece": 0.1575,
                                "brier": 0.1007,
                                "mean_prob": {"pixel": {"cocoa": 0.8127, "background": 0.1715}},
                            }
                            for s in ("field_sets", "coldci")
                        }
                    }
                    for k in inputs
                }
            }
    flag = {"n_flagged": 446, "n_farms": 16979, "share_flagged": 0.0263}
    t3 = {
        "results": res,
        "seeds": {"n_draws": 2000},
        "rule": {"windows_that_cannot_flag": ["window_2022-2024", "window_2023-2025"]},
        "training_flag_share_after_2021": flag,
        "training_ghana_farms_flagged": {f"window_{a}-{b}": flag for a, b in WINDOWS},
        "flagged_counts": {
            "ghana_bg": {
                f"window_{a}-{b}": {"n_flagged": 353, "n_units": 3736, "share_flagged": 0.0945}
                for a, b in WINDOWS
            }
        },
    }
    (t3_dir / "t3_result.json").write_text(json.dumps(t3))
    (t7_dir / "t7_result.json").write_text(
        json.dumps({"bins": {"n_bins": 10}, "models": t7_models})
    )
    for name in ("reliability.pdf", "mean_prob_shift.pdf"):
        (t7_dir / name).write_bytes(b"%PDF-1.4 test")


def test_t3_t7(results: Path, tmp_path: Path) -> None:
    write_t3_t7(results, tmp_path / "T3", tmp_path / "T7")
    paper = tmp_path / "paper"
    out = rpt.generate(results, paper, None, None, t3_dir=tmp_path / "T3", t7_dir=tmp_path / "T7")
    yf = (paper / "tables/rq1_young_farm.tex").read_text()
    assert r"\label{tab:rq1-young-farm}" in yf
    assert "96/353" in yf
    assert "6,779" in yf
    cal = (paper / "tables/rq1_calibration.tex").read_text()
    assert r"\label{tab:rq1-calibration}" in cal
    assert "0.158 & 0.813 & 0.172 & 0.101" in cal
    assert out["figures/rq1_reliability.pdf"].read_bytes() == b"%PDF-1.4 test"
    m = _macros(paper)
    assert m["rqOneYfTrainFlagShareOneDec"] == r"2.6\%"
    assert m["rqOneYfRemovedCocoaXgbWinNineteenTwentyOne"] == "96"
    assert m["rqOneYfComXgbWinNineteenTwentyOneTsAfter"] == r"18\%"
    assert m["rqOneYfDiffComXgbWinNineteenTwentyOneTsOneDec"] == r"\ensuremath{-2.1}"
    assert m["rqOneYfFlaggedNGhanaBgWinNineteenTwentyOne"] == "353"
    assert m["rqOneCalEceXgbWinTwentyThreeTwentyFive"] == "0.158"
    assert m["rqOneCalMeanPBackgroundLrColdciYearTwentyFive"] == "0.172"


def test_t3_before_must_match_b1(results: Path, tmp_path: Path) -> None:
    write_t3_t7(results, tmp_path / "T3", tmp_path / "T7")
    p = tmp_path / "T3" / "t3_result.json"
    d = json.loads(p.read_text())
    blk = d["results"]["2019-2021_xgb"]["window_2020-2022"]["ghana"]["before"]
    blk["threshold_free"]["pixel"]["point"]["auroc"] = 0.5
    p.write_text(json.dumps(d))
    with pytest.raises(rpt.ResultError, match="differs"):
        rpt.generate(results, tmp_path / "paper", None, None, t3_dir=tmp_path / "T3")


def _coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, radar_free: float = 0.0, last_year: int = 2025
) -> None:
    years = range(2020, last_year + 1)
    s1 = {2020: 55.4, 2021: 55.1, 2022: 33.3, 2023: 34.0, 2024: 33.2, 2025: 44.0}
    land = {2020: 3.0, 2021: 4.77, 2022: 3.0, 2023: 2.02, 2024: 4.1, 2025: 2.61}
    tree = {2020: 2.9, 2021: 5.21, 2022: 2.8, 2023: 1.78, 2024: 4.3, 2025: 2.35}
    cov = {
        "windows": 2000,
        "window_px": 64,
        "per_year": {
            str(y): {
                "mean_s1_obs": s1[y],
                "unembedded_land_pct": land[y],
                "unembedded_tree_pct": tree[y],
                "radarfree_of_embedded_pct": radar_free,
            }
            for y in years
        },
    }
    cmp_ = {"coverage_per_year": {"dclimate": {"neg": {"2025": 0.9042}}}}
    (tmp_path / "cov.json").write_text(json.dumps(cov))
    (tmp_path / "cmp.json").write_text(json.dumps(cmp_))
    monkeypatch.setattr(rpt, "TESSERA_COVERAGE", tmp_path / "cov.json")
    monkeypatch.setattr(rpt, "TESSERA_VARIANT_COMPARE", tmp_path / "cmp.json")
    monkeypatch.setattr(rpt, "rel", lambda p: str(p))


def test_tessera_coverage_macros(tmp_path, monkeypatch):
    _coverage(tmp_path, monkeypatch)
    m = rpt.Macros()
    rpt.tessera_coverage_macros(m)
    got = dict(m.groups[-1][1])
    assert got["tesseraCovWindows"] == "2,000"
    assert got["tesseraCovSOneObsTwentyTwentyOne"] == "55"
    assert (got["tesseraCovSOneObsSingleMin"], got["tesseraCovSOneObsSingleMax"]) == ("33", "34")
    assert got["tesseraCovSOneObsTwentyFive"] == "44"
    assert (got["tesseraCovUnembLandMin"], got["tesseraCovUnembLandMax"]) == (r"2.0\%", r"4.8\%")
    assert got["tesseraCovUnembLandTwentyFive"] == r"2.6\%"
    assert (got["tesseraCovUnembTreeMin"], got["tesseraCovUnembTreeMax"]) == (r"1.8\%", r"5.2\%")
    assert got["tesseraCovForestNegUnembTwentyFive"] == r"9.6\%"


def test_tessera_coverage_guards(tmp_path, monkeypatch):
    _coverage(tmp_path, monkeypatch, radar_free=0.1)
    with pytest.raises(rpt.ResultError, match="without radar"):
        rpt.tessera_coverage_macros(rpt.Macros())
    _coverage(tmp_path, monkeypatch, last_year=2024)
    with pytest.raises(rpt.ResultError, match="2020-2025"):
        rpt.tessera_coverage_macros(rpt.Macros())


# ---------------------------------------------------------------- AEF vs TESSERA maps (T1 --second-maps)


def _bins256(cells: list[tuple[int, int, int, int, int]]) -> "np.ndarray":
    """256-bin vector of t1_kalischek_tiles.tile_stats with --second-maps: cells of
    (aef, kalischek, tessera, country, count), each call the same at t* and matched area."""
    b = np.zeros(256, dtype=np.int64)
    for o, k, s, c, n in cells:
        b[o * 3 + k * 12 + s * 48 + 64 * c] += n
    return b


def _tm_docs(t_aef=(43, 43), t_tess=(42, 42), jobs=None, label="tessera", tiles=None) -> dict:
    import t1_kalischek_tiles as t1

    docs = {}
    for i, job in enumerate(jobs or rpt.TESSERA_MAP_WINDOWS):
        # 10 M px: AEF 4 M, TESSERA 3 M (2 M both), Kalischek 3 M
        big = _bins256(
            [
                (1, 1, 1, 1, 1_000_000),
                (1, 0, 1, 1, 1_000_000),
                (1, 1, 0, 2, 1_000_000),
                (1, 0, 0, 2, 1_000_000),
                (0, 1, 0, 1, 1_000_000),
                (0, 0, 1, 1, 1_000_000),
                (0, 0, 0, 2, 4_000_000),
            ]
        )
        small = _bins256([(1, 0, 0, 1, 1_000)])  # largest difference, but below the tile minimum
        aoi = t1.summarise(big + small)
        thr = {
            "ours_t_star": t_aef[i],
            "ours_matched": t_aef[i],
            "kalischek_065": 65,
            "kalischek_matched": 32,
            "second_t_star": t_tess[i],
            "second_matched": t_tess[i] - 20 * i,
        }
        summary = {
            "job": job,
            "tiles": (tiles or [["30NVN", "31NBJ"]] * 2)[i],
            "thresholds_on_map_grid": thr,
            "aoi": aoi,
            "aoi_by_country": t1.by_country(big + small),
            "second": {
                "label": label,
                "embedding": label,
                "job": job,
                "share_aoi_without_second": 0.0512,
            },
        }
        rows = [
            {"tile": "30NVN", "summary_aoi": t1.summarise(big)},
            {"tile": "31NBJ", "summary_aoi": t1.summarise(small)},
        ]
        docs[job] = (summary, rows, f"T1_tessera_tiles/{job}/summary.json")
    return docs


def test_tessera_maps_macros():
    sites = {
        "sites": [
            {
                "name": "forest_edge",
                "window_valid": {"tessera_train": 0.3014, "tessera_forward": 0.92},
            }
        ]
    }
    m = rpt.Macros()
    rpt.tessera_maps_macros(
        m, _tm_docs(), sites, "tessera_sites.json", {"thresholds_on_map_grid": {"ours_t_star": 43}}
    )
    got = dict(m.groups[-1][1])
    w = "WinNineteenTwentyOne"
    assert got["rqOneTessMapsTStarAef"] == "0.43"
    assert got["rqOneTessMapsTStarTess"] == "0.42"
    assert got[f"rqOneTessMapsNPixels{w}"] == "0.01"
    assert got[f"rqOneTessMapsExclShare{w}"] == r"5\%"
    assert got[f"rqOneTessMapsAefShare{w}"] == r"40\%"
    assert got[f"rqOneTessMapsTessShare{w}"] == r"30\%"
    assert got[f"rqOneTessMapsKalShare{w}"] == r"30\%"
    assert got[f"rqOneTessMapsBoth{w}"] == r"20\%"
    assert got[f"rqOneTessMapsAefOnly{w}"] == r"20\%"
    assert got[f"rqOneTessMapsTessOnly{w}"] == r"10\%"
    assert got[f"rqOneTessMapsAgree{w}"] == r"70\%"
    assert got[f"rqOneTessMapsAgreeKalAef{w}"] == r"70\%"  # 2 M both, 4 M neither of 10 M
    assert got[f"rqOneTessMapsAgreeKalTess{w}"] == r"60\%"
    # the small tile has the larger difference but is below TESSERA_MAP_MIN_TILE_PX
    assert got[f"rqOneTessMapsMaxDiffTile{w}"] == "30NVN"
    assert got["rqOneTessMapsTMaTessWinTwentyThreeTwentyFive"] == "0.22"
    assert got["rqOneTessMapsZoomForestEdgeValidTessTrain"] == r"30\%"
    assert got["rqOneTessMapsZoomForestEdgeValidTessFwd"] == r"92\%"


def test_tessera_maps_macros_guards():
    with pytest.raises(rpt.ResultError, match="expected"):
        rpt.tessera_maps_macros(rpt.Macros(), {k: v for k, v in _tm_docs().items() if "2019" in k})
    with pytest.raises(rpt.ResultError, match="not TESSERA"):
        rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(label="aef"))
    docs = _tm_docs()
    docs["window_2023-2025"][0]["second"]["job"] = "window_2019-2021"
    with pytest.raises(rpt.ResultError, match="expected window_2023-2025"):
        rpt.tessera_maps_macros(rpt.Macros(), docs)
    with pytest.raises(rpt.ResultError, match="second_t_star differs"):
        rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(t_tess=(42, 41)))
    with pytest.raises(rpt.ResultError, match="different tiles"):
        rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(tiles=[["30NVN"], ["30NVN", "31NBJ"]]))
    with pytest.raises(rpt.ResultError, match="T1 Kalischek"):
        rpt.tessera_maps_macros(
            rpt.Macros(), _tm_docs(), kt_summary={"thresholds_on_map_grid": {"ours_t_star": 44}}
        )
    with pytest.raises(rpt.ResultError, match="TESSERA run's training threshold"):
        rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(), tessera_t_star=0.4201)
    rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(), tessera_t_star=0.415)
    rpt.tessera_maps_macros(rpt.Macros(), _tm_docs(), tessera_t_star=0.4149)


def test_f_signed_pp_rounds_to_whole_from_one():
    assert rpt.f_signed_pp(-0.0097) == r"\ensuremath{-1}"
    assert rpt.f_signed_pp(-0.0094) == r"\ensuremath{-0.9}"
    assert rpt.f_signed_pp(0.123) == r"\ensuremath{+12}"


# ---------------------------------------------------------------- paired AEF - TESSERA, TESSERA single year and RQ2

DESIGN = rpt.Design(
    train=[2019, 2021],
    forward=[[a, b] for a, b in WINDOWS[1:]],
    ceiling=[2023, 2025],
    heads=HEADS,
    years=YEARS,
)


def _pv(a: float, t: float, ci: tuple[float, float]) -> dict:
    return {
        "aef": a,
        "tessera": t,
        "delta": a - t,
        "ci95": list(ci),
        "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
    }


def _pair_block(n_sites: int = 7172, small: bool = False) -> dict:
    return {
        "n_sites": n_sites,
        "n_sites_other_cell": 0,
        "n_cells": 125,
        "draws_fingerprint": "x",
        "small_set": small,
        "threshold_free_unit_mean": {"auroc": _pv(0.9401, 0.9443, (-0.036, 0.0136))},
        "own_t_star": {
            "recall": _pv(0.8853, 0.8302, (-0.0099, 0.1126)),
            "fpr": _pv(0.1652, 0.1021, (0.0321, 0.1250)),
        },
        "matched_area": {
            "recall": _pv(0.9272, 0.9348, (-0.0637, 0.0310)),
            "fpr": _pv(0.2361, 0.2083, (-0.0306, 0.0926)),
        },
    }


def _p(aef: Path, tess: Path, heads: tuple[str, ...] = ("xgb", "rf")) -> dict:
    res = {
        f"2019-2021_{h}": {
            f"window_{a}-{b}": {s: _pair_block() for s in rpt.PAIR_SETS} for a, b in WINDOWS
        }
        for h in heads
    }
    return {"aef_run": str(aef), "tessera_run": str(tess), "results": res}


def test_pair_macros(tmp_path: Path) -> None:
    aef, tess = tmp_path / "A", tmp_path / "T"
    m = rpt.Macros()
    rpt.pair_macros(m, _p(aef, tess), "p.json", aef, tess, DESIGN, "xgb")
    got = dict(m.groups[-1][1])
    w = "WinTwentyThreeTwentyFive"
    assert got[f"rqOnePairAefAurocXgbColdci{w}"] == "0.940"
    assert got[f"rqOnePairTessAurocXgbColdci{w}"] == "0.944"
    assert got[f"rqOnePairDeltaAurocXgbColdci{w}"] == r"\ensuremath{-0.004}"
    assert got[f"rqOnePairDeltaAurocXgbColdci{w}Lo"] == r"\ensuremath{-0.036}"
    assert got[f"rqOnePairAefComXgb{w}Ts"] == r"17\%"
    assert got[f"rqOnePairTessComXgb{w}Ts"] == r"10\%"
    assert got[f"rqOnePairDeltaComXgb{w}Ts"] == r"\ensuremath{+6}"
    assert got[f"rqOnePairDeltaComXgb{w}TsLo"] == r"\ensuremath{+3}"
    assert got[f"rqOnePairDeltaComXgb{w}TsHi"] == r"\ensuremath{+12}"
    assert got[f"rqOnePairDeltaComXgb{w}TsOneDec"] == r"\ensuremath{+6.3}"
    assert got[f"rqOnePairDetRfGhana{w}Ma".replace("Det", "AefDet")] == r"93\%"
    assert got["rqOnePairNSitesFieldSets"] == "7,172"
    assert got["rqOnePairNCellsColdci"] == "125"
    assert not any("Lr" in k or "Mlp" in k for k in got)  # heads absent from the file


def test_pair_macros_guards(tmp_path: Path) -> None:
    aef, tess = tmp_path / "A", tmp_path / "T"
    with pytest.raises(rpt.ResultError, match="expected the common-unit run"):
        rpt.pair_macros(rpt.Macros(), _p(tmp_path / "B1_aef", tess), "p", aef, tess, DESIGN, "xgb")
    with pytest.raises(rpt.ResultError, match="map head"):
        rpt.pair_macros(rpt.Macros(), _p(aef, tess, ("rf",)), "p", aef, tess, DESIGN, "xgb")
    p = _p(aef, tess)
    p["results"]["2019-2021_xgb"]["window_2020-2022"]["coldci"]["small_set"] = True
    with pytest.raises(rpt.ResultError, match="small set"):
        rpt.pair_macros(rpt.Macros(), p, "p", aef, tess, DESIGN, "xgb")
    p = _p(aef, tess)
    p["results"]["2019-2021_xgb"]["window_2020-2022"]["coldci"]["own_t_star"]["fpr"][
        "excludes_zero"
    ] = False
    with pytest.raises(rpt.ResultError, match="disagrees"):
        rpt.pair_macros(rpt.Macros(), p, "p", aef, tess, DESIGN, "xgb")
    p = _p(aef, tess)
    p["results"]["2019-2021_rf"]["window_2022-2024"]["ghana"]["n_sites"] = 7000
    with pytest.raises(rpt.ResultError, match="different site counts"):
        rpt.pair_macros(rpt.Macros(), p, "p", aef, tess, DESIGN, "xgb")
    p = _p(aef, tess)
    del p["results"]["2019-2021_xgb"]["window_2023-2025"]
    with pytest.raises(rpt.ResultError, match="missing key"):
        rpt.pair_macros(rpt.Macros(), p, "p", aef, tess, DESIGN, "xgb")


def test_tessera_years_rq2_and_pair(results: Path, tmp_path: Path) -> None:
    for name in ("T", "AC", "TC"):
        write_run(tmp_path / name)
    pdir = tmp_path / "P"
    pdir.mkdir()
    (pdir / "p_result.json").write_text(json.dumps(_p(tmp_path / "AC", tmp_path / "TC")))
    paper = tmp_path / "paper"
    out = rpt.generate(
        results,
        paper,
        None,
        tmp_path / "T",
        aef_common_dir=tmp_path / "AC",
        tessera_common_dir=tmp_path / "TC",
        p_dir=pdir,
    )
    years = out["tables/rq1_years_tessera.tex"].read_text()
    assert r"\label{tab:rq1-years-tessera}" in years
    assert r"\rqOnePending" not in years.split(r"\end{table}")[0].split(r"\begin{table}")[1]
    assert sum(ln.startswith("2025 & no") for ln in years.splitlines()) == 3
    rq2 = out["tables/rq2_commission.tex"].read_text()
    assert "TESSERA, Ghana field-survey sites" in rq2
    assert "not paired" in rq2
    m = _macros(paper)
    assert m["rqOneTesseraAurocXgbYearTwentyFive"] == "0.800"
    assert m["rqOneTesseraDeltaDetXgbYearTwentyFiveTs"] == r"\ensuremath{-2}"
    assert m["rqOneTesseraTStarXgbSingleYear"] == "0.430"
    assert m["rqOneTesseraTStarXgb"] == "0.440"
    assert m["rqOneTesseraRefShareXgb"] == r"36\%"
    assert m["rqTwoComTesseraRubberXgbWinNineteenTwentyOneTs"] == r"11\%"
    assert m["rqTwoComTesseraForestLrWinTwentyThreeTwentyFiveMa"] == r"6\%"
    assert m["rqOnePairDeltaComXgbWinNineteenTwentyOneTs"] == r"\ensuremath{+6}"
    pair = out["tables/rq1_pair.tex"].read_text()
    assert r"\label{tab:rq1-pair}" in pair
    assert "7,172 test sites, 125 held-out blocks" in pair
    fpr_ts = next(ln for ln in pair.splitlines() if ln.startswith(r"FPR $t^{*}$"))
    assert r"17 & 10 & \begin{tabular}[t]{@{}r@{}}\textbf{+6}\\[-2pt]{\tiny[+3, +12]}" in fpr_ts
    auc = next(ln for ln in pair.splitlines() if ln.startswith("Site AUROC"))
    assert r"0.940 & 0.944 & \begin{tabular}[t]{@{}r@{}}-0.004\\" in auc


def test_tessera_years_rq2_pending(results: Path, tmp_path: Path, capsys) -> None:
    paper = tmp_path / "paper"
    out = rpt.generate(results, paper, None, None, p_dir=tmp_path / "no_P")
    assert "rqOnePair macros skipped" in capsys.readouterr().out
    years = out["tables/rq1_years_tessera.tex"].read_text()
    assert years.count(r"\multicolumn{6}{c}{\rqOnePending}") == 3 * len(YEARS) * 2
    assert "TESSERA" not in out["tables/rq2_commission.tex"].read_text()
    m = _macros(paper)
    assert m["rqOneTesseraAurocXgbYearTwentyFive"] == r"\rqOnePending"
    assert m["rqOneTesseraTStarXgbSingleYear"] == r"\rqOnePending"
    assert not any(k.startswith(("rqTwoComTessera", "rqOnePair")) for k in m)
    with pytest.raises(ValueError, match="single-year"):
        rpt.year_rows(None, DESIGN, "concat")


# ---------------------------------------------------------------- TESSERA X2 and L results

X2_WINS = ["2019-2021", "2023-2025"]
TESS_RUN = "data/tessera/yrwindow_test"
TESS_CACHE = "data/tessera/_dataset_cache/test.npz"


def _ref(share: float) -> dict:
    return {"share": share, "window": "2019-2021", "from": "this run", "grid": 0.01}


def _summary(recall: float, fpr: float) -> dict:
    op = {
        "point": {"recall": recall, "fpr": fpr},
        "ci95": {"recall": _ci(recall), "fpr": _ci(fpr)},
        "per_class_called_cocoa": {
            c: _pc(0.2) for c in ("galamsey", "oil_palm", "rubber", "open_degraded_forest")
        },
    }
    return {
        "primary_level": "unit_primary",
        "threshold_free": {"pixel": {"point": {"auroc": 0.9}, "ci95": {"auroc": _ci(0.9)}}},
        "operating_points": {o: {"unit_primary": op} for o in ("own_t_star", "matched_area")},
    }


def _windows(recall: float, share: float) -> dict:
    d = {"point": -0.05, "ci95": [-0.08, -0.02]}
    ops = ("own_t_star", "matched_area")
    delta = {
        "delta": {"operating_points": {o: {"unit_primary": {"recall": d, "fpr": d}} for o in ops}}
    }
    return {
        w: {
            "thresholds": {"own_t_star": 0.44, "matched_area": 0.43},
            "mapped_share": {"own_t_star": share, "matched_area": share},
            "sets": {
                s: {"summary": _summary(recall, 0.1), "delta_vs_all": delta}
                for s in ("field_sets", "ghana", "coldci", "cssvd")
            },
        }
        for w in X2_WINS
    }


def _x2(run: str, cache: str, refs: dict, recall: float = 0.8) -> dict:
    configs = {}
    for h in ("xgb", "lr"):
        base = {"n_rows": 1000, "n_cells": 50, "t_star": 0.44, "pos_frac": 0.5}
        base["cv"] = {"auroc_oof": 0.95}
        for cfg, extra in (
            ("civ", {"subset": "civ"}),
            ("ghana", {"subset": "ghana"}),
            ("ladder_10_s0", {"subset": "ladder", "ghana_cell_fraction": 0.1, "cell_seed": 0}),
            ("ladder_10_s1", {"subset": "ladder", "ghana_cell_fraction": 0.1, "cell_seed": 1}),
            ("ladder_100_s0", {"subset": "ladder", "ghana_cell_fraction": 1.0, "cell_seed": 0}),
        ):
            if cfg.startswith("ladder"):
                extra = {**extra, "ghana_cells": 45, "ghana_cells_total": 453}
            configs[f"{cfg}:{h}"] = {**base, **extra, "windows": _windows(recall, 0.3)}
        configs[f"all:{h}"] = {
            "subset": "all",
            "n_rows": 2000,
            "t_star": 0.43,
            "cv": None,
            "windows": _windows(0.9, refs[h]["share"]),
        }
    return {
        "b1_run": run,
        "cache": cache,
        "training_window": [2019, 2020, 2021],
        "windows": X2_WINS,
        "bootstrap": {"n_draws": 2000, "seed": 0},
        "block_country_counts": {"blocks_civ": 10, "blocks_ghana": 20},
        "rows_by_country": {"civ": 600, "ghana": 400},
        "reference_shares": refs,
        "skipped_sets": {},
        "configs": configs,
    }


def _l(run: str, cache: str, refs: dict, sizes=(25, 500), recall: float = 0.8) -> dict:
    caps = {"coldci": 4914, "ghana_farm": 16979, "cssvd": 557}
    configs = {}
    for h in ("xgb", "lr"):
        base = {"t_star": 0.44, "pos_frac": 0.5, "cv": {"auroc_oof": 0.95}}
        for n in sizes:
            for s in (0, 1, 2):
                configs[f"l1_n{n}_s{s}:{h}"] = {
                    **base,
                    "part": "l1",
                    "n_polygons": n,
                    "seed": s,
                    "windows": _windows(recall + 0.01 * s, 0.2),
                }
        for src in caps:
            configs[f"l2_{src}:{h}"] = {
                **base,
                "part": "l2",
                "source": src,
                "n_polygons": caps[src],
                "windows": _windows(recall, 0.3),
            }
            for s in (0, 1, 2):
                configs[f"l3_{src}_s{s}:{h}"] = {
                    **base,
                    "part": "l3",
                    "source": src,
                    "seed": s,
                    "n_polygons": 500,
                    "windows": _windows(recall, 0.25),
                }
        configs[f"all:{h}"] = {
            "t_star": 0.43,
            "cv": None,
            "windows": _windows(0.9, refs[h]["share"]),
        }
    return {
        "b1_run": run,
        "cache": cache,
        "training_window": [2019, 2020, 2021],
        "windows": X2_WINS,
        "bootstrap": {"n_draws": 2000, "seed": 0},
        "cocoa_pool_caps": caps,
        "n_background_rows": 1800530,
        "sizes": list(sizes),
        "seeds": [0, 1, 2],
        "equal_n": 500,
        "reference_shares": refs,
        "skipped_sets": {},
        "configs": configs,
    }


def _tessera_inputs(tmp_path: Path) -> dict[str, Path]:
    """AEF X2/L results, a TESSERA run with run/cache/reference shares, TESSERA X2/L results."""
    write_run(tmp_path / "T")
    sp = tmp_path / "T" / "rq1_eval_summary.json"
    s = json.loads(sp.read_text())
    s["run"], s["cache"] = TESS_RUN, TESS_CACHE
    s["reference_shares"] = {h: _ref(0.3437) for h in HEADS}
    sp.write_text(json.dumps(s))
    aef_refs = {h: _ref(0.3656) for h in ("xgb", "lr")}
    tess_refs = {h: _ref(0.3437) for h in ("xgb", "lr")}
    dirs = {k: tmp_path / k for k in ("X2", "L", "X2T", "LT")}
    for d in dirs.values():
        d.mkdir()
    aef_run, aef_cache = "/abs/data/aef/yrwindow_x", "/abs/aef_cache.npz"
    (dirs["X2"] / "x2_result.json").write_text(json.dumps(_x2(aef_run, aef_cache, aef_refs)))
    (dirs["L"] / "l_result.json").write_text(json.dumps(_l(aef_run, aef_cache, aef_refs)))
    # an absolute run path for X2 and a relative one for L: both resolve to the same folder
    x2t = _x2(str(rpt.REPO / TESS_RUN), TESS_CACHE, tess_refs, recall=0.7123)
    (dirs["X2T"] / "x2_result.json").write_text(json.dumps(x2t))
    lt = _l(TESS_RUN, TESS_CACHE, tess_refs, sizes=(25, 500, 10000), recall=0.6789)
    (dirs["LT"] / "l_result.json").write_text(json.dumps(lt))
    return dirs


def _gen(results: Path, tmp_path: Path, dirs: dict, tess: bool) -> dict[str, Path]:
    return rpt.generate(
        results,
        tmp_path / "paper",
        None,
        tmp_path / "T",
        x2_dir=dirs["X2"],
        l_dir=dirs["L"],
        l_ext_dir=None,
        x2_tessera_dir=dirs["X2T"] if tess else tmp_path / "no_X2T",
        l_tessera_dir=dirs["LT"] if tess else tmp_path / "no_LT",
    )


def test_tessera_x2_l_skipped(results: Path, tmp_path: Path, capsys) -> None:
    out = _gen(results, tmp_path, _tessera_inputs(tmp_path), tess=False)
    printed = capsys.readouterr().out
    assert "TESSERA X2 result not found" in printed
    assert "TESSERA label result not found" in printed
    assert "tables/rq3_transfer_tessera.tex" not in out
    assert "tables/rq4_provenance_tessera.tex" not in out
    assert out["tables/rq3_transfer.tex"].is_file()
    assert out["tables/rq4_provenance.tex"].is_file()
    assert (tmp_path / "paper/figures/rq4_labels.pdf").is_file()
    m = _macros(tmp_path / "paper")
    assert not any(k.startswith(("rqThreeTess", "rqFourTess")) for k in m)
    assert m["rqThreeDetCivXgbWinNineteenTwentyOneGhanaTs"] == r"80\%"


def test_tessera_x2_l_tables_and_macros(results: Path, tmp_path: Path) -> None:
    out = _gen(results, tmp_path, _tessera_inputs(tmp_path), tess=True)
    rq3 = out["tables/rq3_transfer_tessera.tex"].read_text()
    assert r"\label{tab:rq3-transfer-tessera}" in rq3
    assert r"same protocol as Table~\ref{tab:rq3-transfer};" in rq3
    assert r"\ref{tab:rq1-windows-tessera}" in rq3
    civ = next(ln for ln in rq3.splitlines() if ln.startswith(r"C\^ote d'Ivoire"))
    assert civ.split(" & ")[2].startswith(r"\begin{tabular}[t]{@{}r@{}}71\\")
    aef = out["tables/rq3_transfer.tex"].read_text()
    assert r"\label{tab:rq3-transfer}" in aef
    assert "TESSERA" not in aef
    rq4 = out["tables/rq4_provenance_tessera.tex"].read_text()
    assert r"\label{tab:rq4-provenance-tessera}" in rq4
    assert r"same protocol as Table~\ref{tab:rq4-provenance};" in rq4
    assert "TESSERA" not in out["tables/rq4_provenance.tex"].read_text()
    for text in (rq3, rq4):
        assert "\u2014" not in text  # no em dash in the generated LaTeX
        assert "---" not in text
    m = _macros(tmp_path / "paper")
    w = "WinNineteenTwentyOne"
    assert m[f"rqThreeTessDetCivXgb{w}GhanaTs"] == r"71\%"
    assert m[f"rqThreeDetCivXgb{w}GhanaTs"] == r"80\%"
    assert m[f"rqThreeTessLadderMeanDetTenXgb{w}GhanaTs"] == r"71\%"
    assert m["rqThreeTessLadderCellsTen"] == "45"
    assert m[f"rqThreeTessDeltaDetCivXgb{w}GhanaTsOneDec"] == r"\ensuremath{-5.0}"
    # both classifiers and the single L1/L3 draws, as for AEF
    assert any(k.startswith("rqThreeTess") and "Lr" in k for k in m)
    assert m["rqFourTessCapTotal"] == "22,450"
    assert m[f"rqFourTessMeanLOneNTenThousandXgb{w}GhanaDetTs"] == r"69\%"
    assert m[f"rqFourTessMeanLOneNTwentyFiveXgb{w}GhanaDetTsMax"] == r"70\%"
    assert m[f"rqFourTessDetLTwoColdciXgb{w}GhanaTs"] == r"68\%"
    assert m["rqFourTessPoolPctNTenThousand"] == r"45\%"
    assert any(k.startswith("rqFourTess") and "SZero" in k for k in m)
    assert m[f"rqFourLDetLOneNTwentyFiveSZeroXgb{w}GhanaTs"] == r"80\%"
    for name in ("rq4_labels.pdf", "rq4_labels_matched.pdf"):
        assert (tmp_path / "paper/figures" / name).stat().st_size > 0


def test_tessera_x2_l_guards(results: Path, tmp_path: Path) -> None:
    dirs = _tessera_inputs(tmp_path)
    tess = rpt.Run(tmp_path / "T", "TESSERA")

    def load(k: str) -> dict:
        name = "x2_result.json" if k.startswith("X2") else "l_result.json"
        return json.loads((dirs[k] / name).read_text())

    rpt.check_x2_tessera(load("X2T"), "x2t", load("X2"), "x2", tess)
    rpt.check_l_tessera(load("LT"), "lt", load("L"), "l", tess)
    with pytest.raises(rpt.ResultError, match="needs the TESSERA run"):
        rpt.check_x2_tessera(load("X2T"), "x2t", load("X2"), "x2", None)
    with pytest.raises(rpt.ResultError, match="is not the TESSERA run"):
        rpt.check_x2_tessera(load("X2"), "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    x2t["cache"] = "data/aef/other.npz"
    with pytest.raises(rpt.ResultError, match="is not the cache"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    x2t["configs"]["all:lr"]["windows"]["2019-2021"]["mapped_share"]["matched_area"] = 0.36
    with pytest.raises(rpt.ResultError, match="another --aoi-sample"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    x2t["bootstrap"]["seed"] = 1
    with pytest.raises(rpt.ResultError, match="bootstrap differs from the AEF result"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    x2t["configs"]["ladder_10_s1:xgb"]["ghana_cell_fraction"] = 0.25
    with pytest.raises(rpt.ResultError, match="ghana_cell_fraction"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    del x2t["configs"]["ladder_10_s1:lr"]
    with pytest.raises(rpt.ResultError, match="configs differ"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    x2t = load("X2T")
    x2t["reference_shares"]["lr"]["grid"] = 0.02
    with pytest.raises(rpt.ResultError, match="reference share of lr differs"):
        rpt.check_x2_tessera(x2t, "x2t", load("X2"), "x2", tess)
    lt = load("LT")
    lt["seeds"] = [0, 1]
    with pytest.raises(rpt.ResultError, match="seeds differs"):
        rpt.check_l_tessera(lt, "lt", load("L"), "l", tess)
    lt = load("LT")
    lt["reference_shares"]["xgb"]["share"] = 0.40
    with pytest.raises(rpt.ResultError, match="reference share of xgb differs"):
        rpt.check_l_tessera(lt, "lt", load("L"), "l", tess)
    lt = load("LT")
    del lt["cocoa_pool_caps"]["cssvd"]
    with pytest.raises(rpt.ResultError, match="cocoa pool sources"):
        rpt.check_l_tessera(lt, "lt", load("L"), "l", tess)
    lt = load("LT")
    del lt["configs"]["l3_cssvd_s2:xgb"]
    with pytest.raises(rpt.ResultError, match="provenance configs differ"):
        rpt.check_l_tessera(lt, "lt", load("L"), "l", tess)
    # through generate: a TESSERA result without its AEF counterpart stops
    (dirs["X2"] / "x2_result.json").unlink()
    with pytest.raises(rpt.ResultError, match="needs the AEF X2 result"):
        _gen(results, tmp_path, dirs, tess=True)


def test_results_tex_keeps_used_macros(results: Path, tmp_path: Path) -> None:
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "main.tex").write_text(
        "\\input{results}\n"
        "AUROC \\rqOneAurocXgbWinNineteenTwentyOne{} [\\rqOneAurocXgbWinNineteenTwentyOneLo].\n"
        "% \\rqOneAurocLrWinNineteenTwentyOne{} is commented out\n"
        "50\\% of \\rqOneBootDraws{} draws.\n"
    )
    rpt.generate(results, paper, tmp_path / "no_T4", tmp_path / "no_tessera")
    kept = _macros(paper)
    assert set(kept) == {
        "rqOneAurocXgbWinNineteenTwentyOne",
        "rqOneAurocXgbWinNineteenTwentyOneLo",
        "rqOneBootDraws",
    }
    assert r"\providecommand{\rqOnePending}" in (paper / "results.tex").read_text()
    full = (paper / "results_all.tex").read_text()
    assert r"\newcommand{\rqOneAurocLrWinNineteenTwentyOne}" in full
    assert full.count(r"\newcommand{") > 10 * len(kept)


def test_results_tex_unknown_macro_raises(results: Path, tmp_path: Path) -> None:
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "main.tex").write_text("\\rqOneAurocXgbWinNineteenTwentyOne{} \\rqOneNoSuchNumber{}\n")
    with pytest.raises(rpt.ResultError, match="rqOneNoSuchNumber"):
        rpt.generate(results, paper, tmp_path / "no_T4", tmp_path / "no_tessera")


# ---------------------------------------------------------------- runs without the MLP (C2.7)


def drop_head(root: Path, head: str = "mlp") -> None:
    """Remove one head from a write_run folder, as a sweep with --models lr,rf,xgb leaves it."""
    sp = root / "rq1_eval_summary.json"
    s = json.loads(sp.read_text())
    for cfg in [k for k, m in s["models"].items() if m["head"] == head]:
        del s["models"][cfg]
        for f in (root / cfg).iterdir():
            f.unlink()
        (root / cfg).rmdir()
    del s["reference_shares"][head]
    sp.write_text(json.dumps(s))
    hp = root / "head_comparison.json"
    hc = json.loads(hp.read_text())
    for g in hc["groups"].values():
        for blk in g["sets"].values():
            for pairs in blk["inputs"].values():
                for k in [k for k in pairs if head in k.split("_minus_")]:
                    del pairs[k]
    hp.write_text(json.dumps(hc))


def _all_macros(paper: Path) -> dict[str, str]:
    out = {}
    for line in (paper / "results_all.tex").read_text().splitlines():
        if line.startswith(r"\newcommand{"):
            name, value = line[len(r"\newcommand{\\") - 1 :].split("}{", 1)
            out[name.lstrip("\\")] = value[:-1]
    return out


def test_without_mlp_pending(results: Path, tmp_path: Path, capsys) -> None:
    write_run(tmp_path / "T4", ceiling=True)
    full = tmp_path / "paper_full"
    rpt.generate(results, full, tmp_path / "T4", None)
    m_full = _all_macros(full)
    drop_head(results)
    drop_head(tmp_path / "T4")
    paper = tmp_path / "paper"
    rpt.generate(results, paper, tmp_path / "T4", None)
    assert "has no mlp models" in capsys.readouterr().err
    m = _all_macros(paper)
    # the same names (the paper's MLP macros stay defined), MLP ones pending
    assert set(m) == set(m_full)
    mlp = [n for n in m if "Mlp" in n and not n.startswith("rqFourCost")]
    assert mlp
    assert all(m[n] == r"\rqOnePending" for n in mlp)
    assert all(m[n] == m_full[n] for n in m if "Mlp" not in n)
    for n in (
        "rqOneAurocMlpWinTwentyThreeTwentyFive",
        "rqOneDeltaAurocMlpWinTwentyThreeTwentyFive",
        "rqOneDeltaDetMlpWinTwentyThreeTwentyFiveMaOneDec",
        "rqOneComRubberMlpWinTwentyThreeTwentyFiveTs",
        "rqOneAurocDiffMlpMinusXgbWinTwentyThreeTwentyFive",
        "rqOneTStarMlp",
        "rqOneRefShareMlp",
        "rqOneAurocMlpCeil",
        "rqOneCeilDiffAurocMlpPointOnly",
        "rqOneDetMlpProbeTwentyTs",
    ):
        assert m[n] == r"\rqOnePending", n
    assert m["rqOneAurocXgbWinTwentyThreeTwentyFive"] == "0.912"
    for name in ("rq1_windows_heads", "rq1_years_heads", "rq1_single_year"):
        tex = (paper / f"tables/{name}.tex").read_text()
        assert r"\textbf{MLP}" not in tex
        assert r"\textbf{XGBoost}" in tex
        assert "All three classifiers" in tex or "fed to the" in tex
        assert "MLP: pending." in tex
        assert r"\textbf{MLP}" in (full / f"tables/{name}.tex").read_text()
    main = (paper / "tables/rq1_windows.tex").read_text()
    assert "all three in Table" in main
    assert "MLP: pending." in main
    assert "all four in Table" in (full / "tables/rq1_windows.tex").read_text()
    assert "MLP: pending." not in (full / "tables/rq1_windows_heads.tex").read_text()


def test_without_rf_raises(results: Path, tmp_path: Path) -> None:
    drop_head(results, "rf")
    with pytest.raises(rpt.ResultError, match="no models for the head"):
        rpt.generate(results, tmp_path / "paper", tmp_path / "no_T4", None)


def _cost(heads: tuple[str, ...]) -> dict:
    fits = {}
    for h in heads:
        sfx = "" if h == "lr" else f"_{h}"
        fits[f"2019-2021{sfx}"] = {
            "head": h,
            "mode": "concat",
            "wall_s": 3600.0,
            "n_train_rows": 10,
        }
        fits[f"2019-2021_pooled{sfx}"] = {
            "head": h,
            "mode": "pooled",
            "wall_s": 7200.0,
            "n_train_rows": 30,
        }
    job = {
        "head": "xgb",
        "n_tiles": 44,
        "n_pixels_valid": 2e9,
        "wall_s": 3600.0,
        "cpu_s": 7200.0,
        "peak_rss_mib": 4096.0,
        "read_frac": 0.8,
        "predict_frac": 0.1,
    }
    return {
        "eval": {
            "host": "h",
            "cpu_count": 24,
            "gpu": "RTX" if "mlp" in heads else None,
            "per_head": {h: {"n_pixels": 3e6, "wall_s": 60.0, "cpu_s": 120.0} for h in heads},
        },
        "sweep": {"fits": fits, "build_wall_s": 3600.0, "sweep_wall_s": 7200.0},
        "maps": dict.fromkeys(
            ("window_2019-2021", "window_2023-2025", "year_2024", "year_2025"), job
        ),
        "acquisition": {
            "n_files": 308,
            "volume_bytes": 1.89e12,
            "download": {"n_files": 39, "bytes": 2.37e11, "wall_s": 9360.0, "bytes_per_s": 2.5e7},
            "download_full_set_extrapolated_s": 75600.0,
        },
        "comparators": {
            "kalischek2023cocoa": {"runs": 10, "days_per_run": 5, "train_hours_lower_bound": 1200},
            "orlowski2026submetre": {"models": 20, "max_epochs": 80},
        },
    }


def test_cost_without_mlp() -> None:
    full = rpt.cost_table(_cost(tuple(HEADS)), "c", "% h", "xgb", "2019--2021")
    assert "used by the MLP only" in full
    assert r"\rqOnePending" not in full
    part = rpt.cost_table(_cost(("lr", "rf", "xgb")), "c", "% h", "xgb", "2019--2021")
    assert "the MLP fits are pending" in part
    assert "three-year model, MLP (GPU) & \\rqOnePending" in part
    assert "single-year model, MLP (GPU) & \\rqOnePending" in part
    for heads, pending in ((tuple(HEADS), False), (("lr", "rf", "xgb"), True)):
        m = rpt.Macros()
        rpt.cost_macros(m, _cost(heads), "c")
        vals = dict(m.groups[0][1])
        assert (vals["rqFourCostFitMlpWinHours"] == r"\rqOnePending") is pending
        assert (vals["rqFourCostPredictMlpMin"] == r"\rqOnePending") is pending
        assert vals["rqFourCostFitNoMlpHours"] == "9.0"


# ---------------------------------------------------------------------------- v2 (three products)

V2_AUC = {"aef": 0.957, "tessera": 0.965, "olmo": 0.978, "olmo64": 0.970}
V2_P = {"aef-tessera": 0.092, "aef-olmo": 0.001, "tessera-olmo": 0.001}
V2_GHANA_CLS = {"oil_palm": 0.284, "rubber": 0.137, "open_degraded_forest": 0.304, "cocoa": 0.989}


def _v2_set(auc: float, n_units: int, forest: bool = False) -> dict:
    rates = {
        "point": {"recall": 0.9, "fpr": 0.2},
        "ci95": {"recall": _ci(0.9), "fpr": _ci(0.2)},
        "per_class_called_cocoa": {"forest": {"point": 0.32, "ci95": _ci(0.32)}} if forest else {},
    }
    lvl = "unit_vote" if forest else "unit_primary"
    return {
        "primary_level": lvl,
        "composition": {"n_units": n_units, "by_class": {"cocoa": {"n_units": n_units}}},
        "bootstrap": {"n_cells": 110},
        "threshold_free": {
            "pixel": {"point": {"auroc": auc - 0.004}, "ci95": {"auroc": _ci(auc - 0.004)}},
            "unit_mean": {"point": {"auroc": auc}, "ci95": {"auroc": _ci(auc)}},
        },
        "operating_points": {
            op: {lvl: rates, "unit_mean": {k: rates[k] for k in ("point", "ci95")}}
            for op in ("own_t_star", "matched_area")
        },
    }


def _v2_run(
    d: Path,
    prod: str,
    cfgs: dict[str, tuple[str, list[int]]],
    auc: "Callable[[str, list[int]], float]",
    windows: list[list[int]],
    *,
    drop: bool = True,
    units: int = 4713,
    **extra: object,
) -> Path:
    """A minimal rq1_eval output: cfg -> (head, train years); auc(cfg, window) per result."""
    summary = {
        "models": {
            c: {"mode": "concat", "head": h, "train_window": t} for c, (h, t) in cfgs.items()
        },
        "class_drop": {"classes": ["galamsey"]} if drop else None,
        "train_class_drop": {"classes": ["galamsey"]} if drop else None,
        "train_eval_drop_mismatch": False,
        "holdout_cells_hash": "h",
        "sets": {"field_sets": {"composition": {"by_class": {"cocoa": {}}}}},
        "run": f"data/{prod}/yrwindow_x",
        "reference_shares": {"xgb": {"from": "this run"}},
        **extra,
    }
    d.mkdir(parents=True)
    (d / "rq1_eval_summary.json").write_text(json.dumps(summary))
    for c in cfgs:
        (d / c).mkdir()
        for w in windows:
            a = auc(c, w)
            res = {
                "thresholds": {"own_t_star": 0.35, "matched_area": 0.42},
                "mapped_share_at_t": {"own_t_star": 0.30, "matched_area": 0.33},
                "sets": {
                    "field_sets": _v2_set(a, units),
                    "coldci": _v2_set(a + 0.01, 16204),
                    "map_derived": _v2_set(0.5, 1876, forest=True),
                },
            }
            (d / c / f"{rpt.win_key(w)}.json").write_text(json.dumps(res))
    return d


def write_gs(root: Path, prod: str, *, drop: bool = True, units: int = 4713) -> Path:
    def auc(_c: str, w: list[int]) -> float:
        return V2_AUC[prod] - (0.05 if w == v2.LAST else 0.0)

    paths = {
        "reference_share": "xgb=0.3164",
        "units_from": " & ".join(f"data/results/G_{p}" for p in v2.PRODUCTS),
    }
    d = _v2_run(
        root / "h200_g" / f"GS_{prod}",
        prod,
        {"2019-2021_xgb": ("xgb", TRAIN)},
        auc,
        list(v2.WINDOWS),
        drop=drop,
        units=units,
        data_paths=paths,
    )
    # the GS keys of the Ghana per-class rates (Q34), the WorldCover rate (R13) and the draws
    for f in (d / "2019-2021_xgb").glob("*.json"):
        res = json.loads(f.read_text())
        ghana = _v2_set(0.95, 1200)
        ghana["composition"]["by_class"] = {
            c: {"n_units": n} for c, n in zip(v2.GHANA_CLASSES, (300, 120, 80, 700), strict=True)
        }
        ghana["operating_points"]["matched_area"]["unit_primary"]["per_class_called_cocoa"] = {
            c: {"point": v, "ci95": _ci(v)} for c, v in V2_GHANA_CLS.items()
        }
        res["sets"]["ghana"] = ghana
        md = res["sets"]["map_derived"]["operating_points"]["matched_area"]["unit_vote"]
        md["per_class_called_cocoa"]["worldcover"] = {"point": 0.27, "ci95": _ci(0.27)}
        for s_ in res["sets"].values():
            s_["bootstrap"] |= {"fingerprint": "fp", "n_draws": 2000}
        f.write_text(json.dumps(res))
    return d


def _robust_pair(delta: float, p: float) -> dict:
    r = {
        "delta": delta,
        "pct95": [delta - 0.01, delta + 0.005],
        "p_boot": p,
        "n_sites": 4713,
        "n_cells": 110,
    }
    flip = r | {"delta": -delta, "pct95": [-delta - 0.01, -delta + 0.03]}
    bins = {k: r for k, _ in v2.ROBUST_VARIANTS if k.endswith("km")}
    blk = {
        "all": r,
        "cell_balanced": flip,  # sign changes in two variants
        "drop_top_cell": r,
        "no_galamsey": {"skipped": "x"},
        "distance_bins": bins | {"0-0.5 km": flip, "n_without_distance": 0},
    }
    return {"xgb": {rpt.win_key(w): {"field_sets": blk, "coldci": blk} for w in v2.WINS2}}


def write_pairs(root: Path, holm_override: float | None = None) -> None:
    def gs(p: str) -> str:
        return f"data/results/h200_g/GS_{p}"

    delta = {"aef-tessera": -0.007, "aef-olmo": -0.021, "tessera-olmo": -0.013}
    adj = v2.holm(V2_P)
    if holm_override is not None:
        adj["aef-olmo"] = holm_override
    doc = {
        "runs": {p: gs(p) for p in ("aef", "tessera", "olmo")},
        "primary": {
            "head": "xgb",
            "input": "window_2019-2021",
            "set": "field_sets",
            "variant": "all",
        },
        "holm_primary": {k: {"p_boot": V2_P[k], "p_holm": adj[k]} for k in V2_P},
        "pairs": {k: _robust_pair(delta[k], V2_P[k]) for k in V2_P},
    }
    (root / "PG_robust").mkdir()
    (root / "PG_robust" / "robust_result.json").write_text(json.dumps(doc))
    for a, b, name in (
        ("olmo", "aef", "PG_olmo_aef"),
        ("olmo", "tessera", "PG_olmo_tessera"),
        ("aef", "tessera", "PG_aef_tessera"),
    ):
        key = f"{b}-{a}" if f"{b}-{a}" in delta else f"{a}-{b}"
        sign = 1.0 if key == f"{a}-{b}" else -1.0
        blk = {
            "n_sites": 4713,
            "threshold_free_unit_mean": {"auroc": {"delta": sign * delta[key]}},
            "matched_area": {m: {"delta": 0.02, "ci95": [0.01, 0.03]} for m in ("recall", "fpr")},
        }
        res = {rpt.win_key(w): {"field_sets": blk, "coldci": blk} for w in v2.WINS2}
        pr = {f"{a}_run": gs(a), f"{b}_run": gs(b), "names": [a, b]}
        pr["results"] = {"2019-2021_xgb": res}
        (root / name).mkdir()
        (root / name / "p_result.json").write_text(json.dumps(pr))


def write_sources(root: Path, gs: dict, **extra: object) -> Path:
    pairs = {
        "primary": list(V2_P),
        "extra": [],
        "robust": ["PG_robust"],
        "pair_files": {
            "aef-tessera": "PG_aef_tessera",
            "aef-olmo": "PG_olmo_aef",
            "tessera-olmo": "PG_olmo_tessera",
        },
    }
    cfg = {
        "version": 2,
        "root": str(root),
        "maps_root": str(root),
        "drop_classes": ["galamsey"],
        "reference_share": 0.3164,
        "main": {"gs": gs, "pairs": pairs},
        **extra,
    }
    path = root / "sources.yaml"
    path.write_text(json.dumps(cfg))  # JSON is valid YAML
    return path


@pytest.fixture
def v2_root(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    for p in ("aef", "tessera", "olmo"):
        write_gs(root, p)
    write_pairs(root)
    return root


def _gs_cfg() -> dict:
    """Three products present, olmo64 marked as not available."""
    return {p: (f"h200_g/GS_{p}" if p != "olmo64" else None) for p in v2.PRODUCTS}


def _v2_main(root: Path, gs: dict | None = None) -> tuple:
    src = v2.Sources(write_sources(root, gs or _gs_cfg()), None, None)
    m, out = v2.Macros(), {"files": {}}
    runs = v2.main_section(m, src, out)
    return src, m, out, runs


def test_v2_holm() -> None:
    assert v2.holm({"a": 0.092, "b": 0.001, "c": 0.001}) == pytest.approx(
        {"a": 0.092, "b": 0.003, "c": 0.003}
    )
    # step-down: monotone and capped at 1
    assert v2.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}) == pytest.approx(
        {"a": 0.04, "b": 0.09, "c": 0.09, "d": 0.5}
    )
    assert v2.holm({"a": 0.6, "b": 0.7}) == pytest.approx({"a": 1.0, "b": 1.0})


def test_v2_main_pairs_and_missing_product(v2_root: Path) -> None:
    src, m, out, gs = _v2_main(v2_root)
    assert gs["olmo64"] is None
    v2.pair_section(m, src, {p: (r.root if r else None) for p, r in gs.items()}, out)
    vals = {n: v for _, items in m.groups for n, v in items}
    assert vals["rqOneMainOlmoSiteAurocFieldWinNineteenTwentyOne"] == "0.978"
    assert vals["rqOneMainAefSiteAurocFieldWinTwentyThreeTwentyFive"] == "0.907"
    assert vals["rqOneMainNUnitsField"] == "4,713"
    assert vals["rqOneMainAefForestMaWinNineteenTwentyOne"] == r"32\%"
    assert vals["rqOneMainAefClsOilPalmMaWinNineteenTwentyOne"] == r"28\%"
    assert vals["rqOneMainOlmoClsCocoaMaWinTwentyThreeTwentyFiveHi"] == r"100\%"
    assert vals["rqOneMainOlmoSixtyFourClsRubberMaWinNineteenTwentyOne"] == v2.NA
    # the product marked null: every macro is not available, its table row n/a
    for k in (
        "SiteAurocFieldWinNineteenTwentyOne",
        "SiteAurocFieldWinNineteenTwentyOneLo",
        "ForestMaWinTwentyThreeTwentyFive",
        "TStar",
    ):
        assert vals[f"rqOneMainOlmoSixtyFour{k}"] == v2.NA
    assert "OlmoEarth (64 components) & 2019--2021 & n/a & n/a & n/a" in v2.rq1_main_table(out, "%")
    # Holm over the three primary pairs (recomputed, equal to the file's)
    assert vals["rqOnePairAefMinusTessFieldWinNineteenTwentyOnePHolm"] == "0.092"
    assert vals["rqOnePairAefMinusOlmoFieldWinNineteenTwentyOnePHolm"] == "0.003"
    assert vals["rqOnePairTessMinusOlmoFieldWinNineteenTwentyOnePHolm"] == "0.003"
    assert "rqOnePairAefMinusOlmoFieldWinTwentyThreeTwentyFivePHolm" not in vals
    assert vals["rqOnePairAefMinusOlmoFieldWinNineteenTwentyOneDelta"] == r"\ensuremath{-0.021}"
    # PG_olmo_aef holds OLMO minus AEF: its rate deltas are flipped to AEF minus OLMO
    assert vals["rqOnePairAefMinusOlmoFieldWinNineteenTwentyOneDetMa"] == r"\ensuremath{-2}"
    assert vals["rqOnePairAefMinusOlmoFieldWinNineteenTwentyOneDetMaLo"] == r"\ensuremath{-3}"
    assert vals["rqOnePairAefMinusTessFieldWinNineteenTwentyOneDetMa"] == r"\ensuremath{+2}"
    assert vals["rqOneRobustAefMinusOlmoFieldWinNineteenTwentyOneSameSign"] == "4"
    table = v2.rq1_pairs_table(out, "%")
    assert r"\textbf{-0.021}" in table
    assert r"\textbf{-0.007}" not in table  # Holm 0.092
    # provenance: every macro of a present product names its source
    assert all(m.src_of[n] for n in m.names if n.startswith("rqOneMainOlmoSite"))
    assert not m.src_of["rqOneMainOlmoSixtyFourTStar"]


def _set_site_auroc(root: Path, prod: str, w: str, auc: float) -> None:
    f = root / "h200_g" / f"GS_{prod}" / "2019-2021_xgb" / f"window_{w}.json"
    res = json.loads(f.read_text())
    res["sets"]["field_sets"]["threshold_free"]["unit_mean"]["point"]["auroc"] = auc
    f.write_text(json.dumps(res))


def test_v2_main_transfer_loss(v2_root: Path) -> None:
    # distinct losses; AEF: rounding first would give 0.958 - 0.898 = 0.060, unrounded 0.0591
    sites = {"aef": (0.9575, 0.8984), "tessera": (0.965, 0.931), "olmo": (0.978, 0.958)}
    for p, (a, b) in sites.items():
        _set_site_auroc(v2_root, p, "2019-2021", a)
        _set_site_auroc(v2_root, p, "2023-2025", b)
    _src, m, _out, gs = _v2_main(v2_root)
    vals = _vals(m)
    tok = "SiteAurocFieldLossWinTwentyThreeTwentyFive"
    per = {p: vals[f"rqOneMain{v2.PTOK[p]}{tok}"] for p in v2.MAIN3}
    assert per == {"aef": "0.059", "tessera": "0.034", "olmo": "0.020"}
    assert vals[f"rqOneMain{tok}Min"] == "0.02"
    assert vals[f"rqOneMain{tok}Max"] == "0.06"
    assert vals[f"rqOneMainOlmoSixtyFour{tok}"] == v2.NA
    # each product's loss names only its own GS run; min and max name all of them
    for p in v2.MAIN3:
        assert m.src_of[f"rqOneMain{v2.PTOK[p]}{tok}"] == [str(gs[p].root)]
    assert len(m.src_of[f"rqOneMain{tok}Min"]) == 3


def test_v2_rq3_ghana_det_min_max(v2_root: Path, tmp_path: Path) -> None:
    gh, _ = write_gh_gt4(v2_root)
    civ = {"aef": 0.89, "tessera": 0.86, "olmo": 0.91}
    xg = write_xg(v2_root, civ, all_det={"aef": 0.949, "tessera": 0.951, "olmo": 0.95})
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, rq3=xg)
    v2.rq3_section(m, src, ghr, out, tmp_path)
    vals = _vals(m)
    assert vals[f"rqThreeCivXgb{W1}GhanaDetMaMin"] == r"86\%"
    assert vals[f"rqThreeCivXgb{W1}GhanaDetMaMax"] == r"91\%"
    assert vals[f"rqThreeAllXgb{W1}GhanaDetMaMin"] == r"95\%"  # 94.9 %
    assert vals[f"rqThreeAllXgb{W1}GhanaDetMaMax"] == r"95\%"  # 95.1 %


def test_v2_rq3_all_range_refuses(v2_root: Path, tmp_path: Path) -> None:
    gh, _ = write_gh_gt4(v2_root)
    xg = write_xg(
        v2_root,
        {"aef": 0.89, "tessera": 0.86, "olmo": 0.91},
        all_det={"aef": 0.94, "tessera": 0.95, "olmo": 0.95},
    )
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, rq3=xg)
    with pytest.raises(v2.ResultError, match="highlight H4 prints AllMin only"):
        v2.rq3_section(m, src, ghr, out, tmp_path)


def test_v2_holm_mismatch_raises(tmp_path: Path) -> None:
    root = tmp_path / "results"
    for p in ("aef", "tessera", "olmo"):
        write_gs(root, p)
    write_pairs(root, holm_override=0.001)
    src, m, out, gs = _v2_main(root)
    with pytest.raises(rpt.ResultError, match="Holm for aef-olmo"):
        v2.pair_section(m, src, {p: (r.root if r else None) for p, r in gs.items()}, out)


def test_v2_refuses_old_sources(v2_root: Path) -> None:
    (v2_root / "B1_aef").mkdir()
    with pytest.raises(rpt.ResultError, match="old"):
        _v2_main(v2_root, _gs_cfg() | {"aef": "B1_aef"})
    (v2_root / "G_aef").mkdir()  # any other name outside the v2 set is refused too
    with pytest.raises(rpt.ResultError, match="does not match"):
        _v2_main(v2_root, _gs_cfg() | {"aef": "G_aef"})
    # an entry left out (instead of null) is an error, not a silent skip
    gs = {k: v for k, v in _gs_cfg().items() if k != "olmo64"}
    with pytest.raises(rpt.ResultError, match="no entry for olmo64"):
        _v2_main(v2_root, gs)


def test_v2_refuses_runs_without_mining_drop(tmp_path: Path) -> None:
    root = tmp_path / "results"
    for p in ("aef", "tessera"):
        write_gs(root, p)
    write_gs(root, "olmo", drop=False)
    with pytest.raises(rpt.ResultError, match="mining sites out"):
        _v2_main(root)


def test_v2_refuses_non_common_units(tmp_path: Path) -> None:
    root = tmp_path / "results"
    for p in ("aef", "tessera"):
        write_gs(root, p)
    write_gs(root, "olmo", units=4800)
    with pytest.raises(rpt.ResultError, match="not common units"):
        _v2_main(root)


def test_v2_refuses_old_outputs(v2_root: Path, tmp_path: Path) -> None:
    sources = write_sources(v2_root, _gs_cfg())
    with pytest.raises(rpt.ResultError, match="old output"):
        v2.generate(sources, tmp_path / "results.tex", tmp_path / "tables_v2")
    with pytest.raises(rpt.ResultError, match="old tables"):
        v2.generate(sources, tmp_path / "results_v2.tex", tmp_path / "tables")


def _vals(m: v2.Macros) -> dict[str, str]:
    return {n: v for _, items in m.groups for n, v in items}


# seeds ------------------------------------------------------------------------------------


def write_seeds(root: Path, prod: str, heads: list[int] | None = None) -> str:
    def stat(mean: float, sd: float) -> dict:
        return {
            "threshold_free/unit_mean/auroc": {
                "mean": mean,
                "std": sd,
                "min": mean - sd,
                "max": mean + sd,
            }
        }

    evals = {
        "2019-2021_xgb/window_2019-2021": {
            s: stat(V2_AUC[prod], 0.001) for s in ("field_sets", "ghana", "coldci")
        },
        "2019-2021_xgb/window_2023-2025": {
            s: stat(V2_AUC[prod] - 0.05, 0.004) for s in ("field_sets", "ghana", "coldci")
        },
        "2019-2021_pooled_xgb/pooled_2025": {  # other heads do not count
            s: stat(0.8, 0.03) for s in ("field_sets", "ghana", "coldci")
        },
    }
    doc = {
        "runs": [f"data/results/G_{prod}", f"data/results/G_{prod}_hs1"],
        "head_seeds": heads or [0, 1, 2],
        "identity": {
            "drop_classes": ["galamsey"],
            "train_drop_classes": ["galamsey"],
            "holdout_cells_hash": "h",
        },
        "evals": evals,
    }
    (root / f"G_{prod}_seeds.json").write_text(json.dumps(doc))
    return f"G_{prod}_seeds.json"


def test_v2_seeds(v2_root: Path) -> None:
    seeds = {p: write_seeds(v2_root, p) for p in ("aef", "tessera", "olmo")} | {"olmo64": None}
    src = v2.Sources(write_sources(v2_root, _gs_cfg(), seeds=seeds), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    v2.seeds_section(m, src, gs)
    vals = _vals(m)
    assert vals["rqOneSeedOlmoFieldMean"] == "0.978"
    assert vals["rqOneSeedOlmoFieldSd"] == "0.001"
    assert vals["rqOneSeedOlmoFieldMax"] == "0.979"
    assert vals["rqOneSeedMaxSd"] == "0.0010"  # the 2019-2021 window only
    assert vals["rqOneSeedMaxSdAllWindows"] == "0.0040"  # every window of the window head
    assert vals["rqOneSeedOlmoSixtyFourFieldMean"] == v2.NA
    write_seeds(v2_root, "tessera", heads=[0, 1])
    with pytest.raises(rpt.ResultError, match="head seeds"):
        v2.seeds_section(v2.Macros(), src, gs)


# heads (GH) and upper bound (GT4) ---------------------------------------------------------

HEAD_AUC = {"lr": 0.90, "rf": 0.92, "xgb": 0.95}


def _map_head_rule(tie: bool = False) -> dict:
    """A complete map_head_rule.json in the format of the GH runs: xgb first, its interval above
    0, or (tie) an interval across 0 so the cheaper head decides, as for TESSERA and OlmoEarth."""
    ranking = [
        {"head": "xgb", "auroc": 0.92, "ci95": [0.85, 0.96]},
        {"head": "rf", "auroc": 0.88, "ci95": [0.79, 0.94]},
        {"head": "lr", "auroc": 0.87, "ci95": [0.81, 0.92]},
    ]
    return {
        "set": "ghana",
        "input": "window_2023-2025",
        "candidates": ["lr", "rf", "xgb"],
        "ranking": ranking,
        "top_two": ["xgb", "rf"],
        "evidence": {
            "delta_top_minus_second": {
                "point": 0.02,
                "ci95": [-0.01, 0.05] if tie else [0.01, 0.07],
            }
        },
        "decided_by": (
            "tie: paired 95 percent interval includes zero, cheaper head"
            if tie
            else "pixel AUROC, paired 95 percent interval excludes zero"
        ),
        "predict_cost": {"rf": {"cpu_s": 2403.3}, "xgb": {"cpu_s": 296.7}},
        "chosen_head": "xgb",
    }


def _write_head_comparison(d: Path) -> None:
    """GH head_comparison.json: xgb minus lr on the GH draws (fingerprint added to the GH
    result files), deltas equal to the difference of the two heads' result files."""
    for f in d.glob("*/window_*.json"):
        res = json.loads(f.read_text())
        for s_ in res["sets"].values():
            s_["bootstrap"]["fingerprint"] = "f"  # the draws of the O2 eval fixture
        f.write_text(json.dumps(res))
    dlt = HEAD_AUC["xgb"] - HEAD_AUC["lr"]
    blk = {
        "bootstrap": {"fingerprint": "f"},
        "same_composition": True,
        "delta": {
            "threshold_free": {
                lvl: {"auroc": {"point": dlt, "ci95": _ci(dlt)}} for lvl in ("pixel", "unit_mean")
            }
        },
    }
    inputs = {rpt.win_key(w): {"xgb_minus_lr": blk} for w in v2.WINS2}
    doc = {
        "class_drop": {"classes": ["galamsey"]},
        "train_class_drop": {"classes": ["galamsey"]},
        "train_eval_drop_mismatch": False,
        "groups": {
            "concat_2019-2021": {"sets": {s: {"inputs": inputs} for s in ("field_sets", "coldci")}}
        },
    }
    (d / "head_comparison.json").write_text(json.dumps(doc))


def write_gh_gt4(root: Path, gh_run: str | None = None) -> tuple[dict, dict]:
    gh, gt = {}, {}
    for p in ("aef", "tessera", "olmo"):
        cfgs = {"2019-2021": ("lr", TRAIN), "2019-2021_rf": ("rf", TRAIN)}
        cfgs["2019-2021_xgb"] = ("xgb", TRAIN)

        def auc(c: str, w: list[int], cfgs: dict = cfgs) -> float:
            return HEAD_AUC[cfgs[c][0]] - (0.04 if w == v2.LAST else 0.0)

        extra = {"run": gh_run} if gh_run and p == "olmo" else {}
        d = _v2_run(root / "h200_gh/results" / f"GH_{p}", p, cfgs, auc, list(v2.WINS2), **extra)
        (d / "map_head_rule.json").write_text(json.dumps(_map_head_rule(tie=p == "olmo")))
        _write_head_comparison(d)
        gh[p] = f"h200_gh/results/GH_{p}"
        t4 = [2023, 2024, 2025]
        cfgs4 = {"2023-2025": ("lr", t4), "2023-2025_rf": ("rf", t4)}
        cfgs4["2023-2025_xgb"] = ("xgb", t4)

        def auc4(c: str, _w: list[int], cfgs4: dict = cfgs4) -> float:
            return HEAD_AUC[cfgs4[c][0]] - 0.02

        ref = {"xgb": {"from": f"data/results/GH_{p}/rq1_eval_summary.json"}}
        _v2_run(
            root / "h200_gt4/results" / f"GT4_{p}", p, cfgs4, auc4, [v2.LAST], reference_shares=ref
        )
        gt[p] = f"h200_gt4/results/GT4_{p}"
    return gh, gt


def _gh_section(root: Path, gh: dict, **extra: object) -> tuple:
    src = v2.Sources(write_sources(root, _gs_cfg(), heads=gh, **extra), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    gs_dirs = {p: (r.root if r else None) for p, r in gs.items()}
    return src, m, out, gs, v2.heads_section(m, src, gs_dirs, out)


def test_v2_heads_and_upper(v2_root: Path) -> None:
    gh, gt = write_gh_gt4(v2_root)
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, upper=gt)
    v2.upper_section(m, src, ghr, out)
    vals = _vals(m)
    assert vals["rqOneHeadsTessMapHead"] == "XGBoost"
    assert (vals["rqOneHeadsAefRuleTie"], vals["rqOneHeadsOlmoRuleTie"]) == ("no", "yes")
    assert vals["rqOneHeadsOlmoRuleDelta"] == r"\ensuremath{+0.020}"
    assert vals["rqOneHeadsTessLrPixAurocFieldWinNineteenTwentyOne"] == "0.896"
    assert vals["rqOneHeadsTessRfSiteAurocFieldWinNineteenTwentyOne"] == "0.920"
    assert vals["rqOneHeadsAefXgbSiteAurocFieldWinTwentyThreeTwentyFive"] == "0.910"
    assert vals["rqOneUpperOlmoXgbSiteAurocField"] == "0.930"
    # gap: 2023-2025 model minus the 2019-2021 model, both on 2023-2025 (0.93 - 0.91)
    assert vals["rqOneUpperOlmoXgbGapSiteField"] == r"\ensuremath{+0.020}"
    assert vals["rqOneUpperOlmoLrGapPixColdci"] == r"\ensuremath{+0.020}"
    assert "XGBoost$^\\dagger$" in v2.rq1_heads_table(out, "%")


def test_v2_heads_must_be_the_gs_models(v2_root: Path) -> None:
    gh, _ = write_gh_gt4(v2_root, gh_run="data/olmo/yrwindow_other")
    with pytest.raises(rpt.ResultError, match="is not the GS_olmo run"):
        _gh_section(v2_root, gh)


# sensitivity (S, SU) and the Holm family ---------------------------------------------------


def _robust_doc(runs: dict, p: dict, family: list[str], p_boot: dict | None = None) -> dict:
    adj = v2.holm({k: (p_boot or p)[k] for k in family})
    return {
        "runs": runs,
        "primary": {
            "head": "xgb",
            "input": "window_2019-2021",
            "set": "field_sets",
            "variant": "all",
        },
        "holm_primary": {k: {"p_boot": (p_boot or p)[k], "p_holm": adj[k]} for k in family},
        "pairs": {k: _robust_pair(-0.01, v) for k, v in p.items()},
    }


def write_sens(root: Path, family: list[str] | None = None, p_boot: dict | None = None) -> dict:
    sens = {}
    p_s = {"aef-tessera": 0.58, "aef-olmo": 0.47, "tessera-olmo": 0.001}
    for key in ("S", "SU"):
        runs = {}
        for prod in v2.PRODUCTS:
            if key == "SU" and prod == "olmo64":
                runs[prod] = None
                continue
            _v2_run(
                root / "h200_s" / f"{key}_{prod}",
                prod,
                {"2019-2021_xgb": ("xgb", TRAIN)},
                lambda _c, _w: 0.97,
                list(v2.WINS2),
                drop=False,
                units=7172,
            )
            runs[prod] = f"h200_s/{key}_{prod}"
        rd = root / f"P{key}_robust"
        rd.mkdir()
        doc = _robust_doc(
            {q: f"data/results/{r}" for q, r in runs.items() if r and q != "olmo64"},
            p_s,
            family or list(p_s),
            p_boot,
        )
        (rd / "robust_result.json").write_text(json.dumps(doc))
        sens[key] = {"runs": runs, "robust": f"P{key}_robust"}
    return sens


def _sens(root: Path, sens: dict) -> v2.Macros:
    src = v2.Sources(write_sources(root, _gs_cfg(), sensitivity=sens), None, None)
    m = v2.Macros()
    v2.sensitivity_section(m, src, {})
    return m


def test_v2_sensitivity(v2_root: Path) -> None:
    vals = _vals(_sens(v2_root, write_sens(v2_root)))
    assert vals["rqOneSensSOlmoSixtyFourSiteAurocFieldWinNineteenTwentyOne"] == "0.970"
    assert vals["rqOneSensSuOlmoSixtyFourSiteAurocFieldWinNineteenTwentyOne"] == v2.NA
    assert vals["rqOneSensSNUnitsField"] == "7,172"
    assert vals["rqOneSensSPairAefMinusTessPHolm"] == "0.940"  # min(1, 2 * 0.47) then max
    assert vals["rqOneSensSPairTessMinusOlmoPHolm"] == "0.003"


def test_v2_sensitivity_holm_family(tmp_path: Path) -> None:
    root = tmp_path / "a"
    root.mkdir()
    sens = write_sens(root, family=["aef-tessera", "tessera-olmo"])
    with pytest.raises(rpt.ResultError, match="Holm family"):
        _sens(root, sens)
    root = tmp_path / "b"
    root.mkdir()
    pb = {"aef-tessera": 0.58, "aef-olmo": 0.47, "tessera-olmo": 0.002}
    sens = write_sens(root, p_boot=pb)
    with pytest.raises(rpt.ResultError, match="differs from its primary cell"):
        _sens(root, sens)


def test_v2_sensitivity_must_keep_mining(tmp_path: Path) -> None:
    root = tmp_path / "r"
    root.mkdir()
    sens = write_sens(root)
    summ = root / "h200_s/S_aef/rq1_eval_summary.json"
    doc = json.loads(summ.read_text()) | {"class_drop": {"classes": ["galamsey"]}}
    summ.write_text(json.dumps(doc))
    with pytest.raises(rpt.ResultError, match="with-mining"):
        _sens(root, sens)


# RQ3 transfer (XG) --------------------------------------------------------------------------


def _xsum(det: float, fpr: float = 0.2, auc: float = 0.9) -> dict:
    pc = {c: {"point": 0.1, "ci95": _ci(0.1)} for c in v2.RQ3_CLASSES}
    row = {
        "point": {"recall": det, "fpr": fpr},
        "ci95": {"recall": _ci(det), "fpr": _ci(fpr)},
        "per_class_called_cocoa": pc,
    }
    return {
        "primary_level": "unit_primary",
        "composition": {"by_class": {"cocoa": {}, "oil_palm": {}}},
        "threshold_free": {
            lvl: {"point": {"auroc": auc}, "ci95": {"auroc": _ci(auc)}}
            for lvl in ("pixel", "unit_mean")
        },
        "operating_points": {op: {"unit_primary": row} for op in ("own_t_star", "matched_area")},
    }


def _xcfg(det: float, fraction: float | None = None, **extra: object) -> dict:
    sets = {s: {"summary": _xsum(det)} for s in ("ghana", "field_sets", "coldci", "cssvd")}
    c = {
        "t_star": 0.35,
        "n_rows": 1000,
        "weight_mode": "full_set_rows" if fraction is not None else "renormalised",
        "windows": {"2019-2021": {"sets": sets}, "2023-2025": {"sets": sets}},
        **extra,
    }
    if fraction is not None:
        c["ghana_cell_fraction"] = fraction
    return c


def _guard_doc(prod: str) -> dict:
    return {
        "data_paths": {"drop_classes": ["galamsey"]},
        "class_drop": {"classes": ["galamsey"]},
        "train_class_drop": {"classes": ["galamsey"]},
        "b1_run": f"data/{prod}/yrwindow_x",
    }


def _write_xg_units(d: Path) -> None:
    """Saved site tables of the civ / ghana / all models: Ghana farms in 98 blocks, the 1,226
    surveyed non-cocoa sites in 54 of them, and COLD-CI sites (not counted)."""
    import pandas as pd

    rows = [("ghana", 1, f"c{i % 98}") for i in range(3449)]
    rows += [("ghana", 0, f"c{i % 54}") for i in range(1226)]
    rows += [("coldci", 0, f"k{i % 7}") for i in range(20)]
    u = pd.DataFrame(rows, columns=["set", "y", "cell"])
    for cfg in ("civ", "ghana", "all"):
        for w in v2.WINS2:
            u.to_parquet(d / f"units_{cfg}_xgb_{w[0]}-{w[-1]}.parquet")


def write_xg(
    root: Path, civ: dict[str, float] | None = None, all_det: dict[str, float] | None = None
) -> dict:
    """XG runs; civ / all_det: Ghana detection of the civ / all model per product (default
    AEF only, all 0.95)."""
    civ = civ or {"aef": 0.70}
    out: dict[str, str | None] = dict.fromkeys(("aef", "tessera", "olmo"))
    for prod, civ_det in civ.items():
        configs = {
            "civ:xgb": _xcfg(civ_det),
            "ghana:xgb": _xcfg(0.80),
            "all:xgb": _xcfg((all_det or {}).get(prod, 0.95)) | {"weight_mode": None},
            "ladder_0:xgb": _xcfg(0.75, 0.0),
            "ladder_100_s0:xgb": _xcfg(0.94, 1.0),
        }
        for f, dets in ((10, (0.80, 0.82, 0.84)), (25, (0.85, 0.86, 0.87)), (50, (0.9,) * 3)):
            for s, d in enumerate(dets):
                configs[f"ladder_{f}_s{s}:xgb"] = _xcfg(d, f / 100)
        d = root / "h200_xg" / f"XG_{prod}"
        d.mkdir(parents=True)
        (d / "x2_result.json").write_text(json.dumps(_guard_doc(prod) | {"configs": configs}))
        _write_xg_units(d)
        out[prod] = f"h200_xg/XG_{prod}"
    return out


def test_v2_rq3(v2_root: Path, tmp_path: Path) -> None:
    gh, _ = write_gh_gt4(v2_root)
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, rq3=write_xg(v2_root))
    tables = tmp_path / "tables_v2"
    tables.mkdir()
    v2.rq3_section(m, src, ghr, out, tables)
    vals = _vals(m)
    base = "rqThreeAefLadder{}XgbWinNineteenTwentyOneDetTs"
    assert vals[base.format("Zero") + "Mean"] == r"75\%"  # ladder_0 is f = 0, not civ (70)
    assert vals[base.format("Zero") + "NSeeds"] == "1"
    assert vals[base.format("Ten") + "Mean"] == r"82\%"
    assert vals[base.format("Ten") + "Min"] == r"80\%"
    assert vals[base.format("Ten") + "Max"] == r"84\%"
    assert vals[base.format("Hundred") + "Mean"] == r"94\%"
    assert vals["rqThreeAefCivXgbWinNineteenTwentyOneGhanaDetTs"] == r"70\%"
    assert vals["rqThreeAefLadderZeroXgbWeightMode"] == "full set rows"
    assert vals["rqThreeTessCivXgbWinNineteenTwentyOneGhanaDetTs"] == v2.NA
    assert vals["rqThreeCivXgbWinNineteenTwentyOneGhanaDetMaMin"] == v2.NA  # a product missing
    table = v2.rq3_table(out, "%")
    # site AUROC (stacked interval), then DR / FPR, on the Ghana and then the COLD-CI test sites
    # bold: highest site AUROC per product and column (all configs tie in the fixture); the
    # rates are never bolded (App. C review CD-D3)
    assert "AEF & C\\^ote d'Ivoire only & \\begin{tabular}[t]{@{}l@{}}\\textbf{0.900}" in table
    assert "\\end{tabular} & 70 & 20 & \\begin{tabular}[t]{@{}l@{}}\\textbf{0.900}" in table
    assert table.count("\\multicolumn{3}{c}{COLD-CI}") == 2
    assert vals["rqThreeAefLadderTenXgbWinNineteenTwentyOneSiteAurocMean"] == "0.900"
    assert "TESSERA & C\\^ote d'Ivoire only & n/a" in table
    rows = (tables / "rq3_ladder.csv").read_text().splitlines()
    assert "base_model" in rows[0]
    assert any(",all,b1-shares," in r and ",True," in r for r in rows)
    assert any(",ladder_100_s0,full_set_rows," in r and ",False," in r for r in rows)


# RQ4 ablations (AG) -------------------------------------------------------------------------


def write_ag(root: Path) -> dict:
    configs, entries = {}, []

    def add(axis: str, value: object, seed: int | None, cfg: str, auc: float) -> None:
        entries.append({"axis": axis, "value": value, "seed": seed, "config": cfg})
        sets = {s: {"summary": _xsum(0.9, auc=auc)} for s in ("field_sets", "coldci", "ghana")}
        configs[f"{cfg}:xgb"] = {
            "weight_mode": "renormalised",
            "windows": {"2019-2021": {"sets": sets}, "2023-2025": {"sets": sets}},
        }
        if axis == "share" and cfg != "base":
            kept = round(1000 * float(value))  # type: ignore[arg-type]
            configs[f"{cfg}:xgb"]["units_kept"] = {"cocoa": {"coldci": kept}}

    for v, aucs in ((0.05, (0.90, 0.92, 0.94)), (0.1, (0.93,) * 3), (0.25, (0.94,) * 3)):
        for s, a in enumerate(aucs):
            add("share", v, s, f"share{round(100 * v)}_s{s}", a)
    for s in range(3):
        add("share", 0.5, s, f"share50_s{s}", 0.945)
        add("share", 1.0, s, "base", 0.95)  # base listed once per seed, one model
    for px in (25, 100, 300):
        add("px", px, 0, f"px{px}_s0", 0.948)
    add("px", "all", 0, "base", 0.95)
    add("weighting", "none", None, "w_none", 0.93)
    add("weighting", "b1-shares", None, "base", 0.95)
    d = root / "h200_ag" / "AG_aef"
    d.mkdir(parents=True)
    composition = {"units": {"cocoa": {"coldci": 1000}, "background": {"coldci": 800}}}
    doc = _guard_doc("aef") | {"configs": configs, "entries": entries, "composition": composition}
    (d / "ablation_result.json").write_text(json.dumps(doc))
    return {"aef": "h200_ag/AG_aef", "tessera": None, "olmo": None}


def test_v2_rq4(v2_root: Path, tmp_path: Path) -> None:
    gh, _ = write_gh_gt4(v2_root)
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, rq4=write_ag(v2_root))
    tables = tmp_path / "tables_v2"
    tables.mkdir()
    v2.rq4_section(m, src, ghr, out, tables)
    vals = _vals(m)
    tok = "rqFourAefShareFiveWinNineteenTwentyOneFieldPixAuroc"
    assert (vals[tok + "Mean"], vals[tok + "Min"], vals[tok + "Max"]) == ("0.920", "0.900", "0.940")
    assert vals[tok + "NSeeds"] == "3"
    assert vals["rqFourAefShareHundredWinNineteenTwentyOneFieldPixAurocNSeeds"] == "1"
    assert vals["rqFourAefPxAllWinNineteenTwentyOneFieldPixAurocMean"] == "0.950"
    delta = "rqFourAefWNoneWinNineteenTwentyOneFieldPixAurocDelta"
    assert vals[delta] == r"\ensuremath{-0.020}"
    assert vals["rqFourTessShareFiveWinNineteenTwentyOneFieldPixAurocMean"] == v2.NA
    cell = v2.stack("0.920", "[0.900, 0.940]")
    assert "\\quad 5\\% & " + cell in v2.rq4_table(out, "%")  # share rows under a group heading


# maps -----------------------------------------------------------------------------------------


def write_maps(root: Path, tiles: list[str], t_matched: float = 0.42) -> dict:
    maps = root / "maps"
    aoi = {"tiles": tiles, "jobs": {}}
    for w in v2.WINS2:
        d = maps / "tessera_gh" / rpt.win_key(w)
        d.mkdir(parents=True)
        man = {
            "head": "xgb",
            "config_key": "2019-2021_xgb",
            "skipped": {},
            "tiles": {t: {} for t in [*tiles, "29PQJ"] if t != "29PQJ" or "29PQJ" not in tiles},
            "model_path": "data/results/h200_gh/runs/tessera/yrwindow_x/model_2019-2021_xgb.joblib",
            "thresholds_from": "data/results/h200_gh/results/GH_tessera/2019-2021_xgb/x.json",
            "t_matched": t_matched,
            "t_star": 0.35,
        }
        (d / "manifest.json").write_text(json.dumps(man))
        sha = v2.hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
        aoi["jobs"][f"tessera/{rpt.win_key(w)}"] = {
            "dir": str(d),
            "manifest_sha256": sha,
            "n_aoi": 1000,
            "n_valid_aoi": 900,
            "n_matched": 300,
            "n_tstar": 270,
        }
    (root / "MapAoi_G").mkdir()
    (root / "MapAoi_G" / "map_aoi_shares.json").write_text(json.dumps(aoi))
    return {"jobs": {"aef": None, "tessera": "tessera_gh", "olmo": None}, "aoi_shares": "MapAoi_G"}


def _maps(root: Path, maps: dict) -> dict[str, str]:
    gh, _ = write_gh_gt4(root)
    src = v2.Sources(write_sources(root, _gs_cfg(), heads=gh, maps=maps), None, root / "maps")
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    ghr = v2.heads_section(m, src, {p: (r.root if r else None) for p, r in gs.items()}, out)
    v2.maps_section(m, src, gs, ghr, dup={"29PQJ": "29NQJ"})
    return _vals(m)


def test_v2_maps(v2_root: Path) -> None:
    vals = _maps(v2_root, write_maps(v2_root, ["29NQJ", "30NVN"]))
    w = "WinNineteenTwentyOne"
    assert vals[f"rqMapTess{w}NTiles"] == "2"  # 29PQJ (in the manifest) left out
    assert vals[f"rqMapTess{w}ShareMapMaOwn"] == r"33\%"  # 300 / 900 valid study-area px
    assert vals[f"rqMapTess{w}ShareMapTsOwn"] == r"30\%"
    assert vals[f"rqMapTess{w}ValidShareAoi"] == r"90\%"
    assert vals[f"rqMapTess{w}TMaOwn"] == "0.42"
    assert vals[f"rqMapTess{w}ShareSampleMaOwn"] == r"33\%"  # GH, own reference
    assert vals[f"rqMapTess{w}ShareSampleMaShared"] == r"33\%"  # GS, shared reference
    assert vals[f"rqMapAef{w}ShareMapMaOwn"] == v2.NA
    assert vals[f"rqMapAef{w}ShareSampleMaOwn"] == r"33\%"  # the AOI sample exists for AEF
    assert vals[f"rqMapOlmo{w}NTiles"] == v2.NA


def test_v2_maps_guards(tmp_path: Path) -> None:
    for name, kw, match in (
        ("dup", {"tiles": ["29NQJ", "29PQJ"]}, "duplicate"),
        ("thr", {"tiles": ["29NQJ"], "t_matched": 0.40}, "t_matched differs"),
    ):
        root = tmp_path / name / "results"
        for p in ("aef", "tessera", "olmo"):
            write_gs(root, p)
        write_pairs(root)
        with pytest.raises(rpt.ResultError, match=match):
            _maps(root, write_maps(root, **kw))


# operational sections: reference heads, O2, O1, U1 ----------------------------------------

W1, W2 = "WinNineteenTwentyOne", "WinTwentyThreeTwentyFive"


def _base_auc(prod: str, common: bool, w: list[int]) -> float:
    """Site AUROC (field sets) of the window xgb in the synthetic GS / GH runs."""
    if common:
        return V2_AUC[prod] - (0.05 if w == v2.LAST else 0.0)
    return HEAD_AUC["xgb"] - (0.04 if w == v2.LAST else 0.0)


def _delta(x: float) -> dict:
    blk = {"auroc": {"point": x, "ci95": [x - 0.02, x + 0.01]}}
    return {"same_composition": True, "delta": {"threshold_free": {"pixel": blk, "unit_mean": blk}}}


def _ref_sets(a: float, common: bool) -> dict:
    out = {}
    for s, aa, n in (("field_sets", a, 4713), ("coldci", a + 0.01, 16204)):
        blk = {"summary": _v2_set(aa, n), "delta_vs_all_xgb": _delta(-0.012)}
        if not common:
            blk["delta_vs_all_lr"] = _delta(0.031)
        out[s] = blk
    return out


def _ref_doc(prod: str, common: bool, grid: list[int], with_lr: bool) -> dict:
    def windows(off: float) -> dict:
        return {
            f"{w[0]}-{w[-1]}": {"sets": _ref_sets(_base_auc(prod, common, w) + off, common)}
            for w in v2.WINS2
        }

    chosen = 50 if grid == v2.KNN_NARROW else 100
    knn_cv = {str(k): {"mean_auroc_weighted": 0.95 + k / 10000, "mean_auroc": 0.94} for k in grid}
    config: dict = {
        "knn": {
            "grid": grid,
            "cv": {"chosen": chosen, "per_value": knn_cv},
            "t_star": 0.512,
            "map_head_eligible": False,
            "reference_set": {"n_rows": 2000},
        }
    }
    configs = {
        "all:xgb": {"config": "all", "t_star": 0.35, "windows": windows(0.0)},
        "ref:knn": {
            "k": chosen,
            "t_star": 0.512,
            "map_head_eligible": False,
            "windows": windows(-0.01),
        },
    }
    if with_lr:
        lr_cv = {
            str(c): {"mean_auroc_weighted": 0.97 + c / 1e5, "mean_auroc": 0.96} for c in v2.LR_GRID
        }
        config["lrtuned"] = {
            "grid": v2.LR_GRID,
            "cv": {"chosen": 0.001, "per_value": lr_cv},
            "t_star": 0.358,
        }
        configs["ref:lrtuned"] = {"C": 0.001, "t_star": 0.358, "windows": windows(-0.05)}
    gs_or_gh = "GS" if common else "GH"
    return {
        "class_drop": {"classes": ["galamsey"]},
        "train_class_drop": {"classes": ["galamsey"]},
        "train_eval_drop_mismatch": False,
        "results": f"data/results/{gs_or_gh}_{prod}",
        "run": f"data/{prod}/yrwindow_x",
        "matched_share": "xgb" if common else "own",
        "units_from": {"paths": [f"data/results/G_{q}" for q in v2.MAIN3]} if common else None,
        "pair_heads": ["xgb"] if common else ["xgb", "lr"],
        "reference_shares": {"xgb": {"share": 0.3164}},
        "config": config,
        "configs": configs,
    }


def write_ref(root: Path, products: tuple[str, ...] = v2.MAIN3) -> dict:
    cfg: dict = {}
    for kind, folder, names, grid, with_lr in (
        ("lr_knn", "h200_rh", ("RH", "RHS"), v2.KNN_NARROW, True),
        ("knn_wide", "h200_rk", ("RHK", "RHKS"), v2.KNN_WIDE, False),
    ):
        cfg[kind] = {}
        for units, name in zip(("own", "common"), names, strict=True):
            cfg[kind][units] = {}
            for p in v2.MAIN3:
                if p not in products:
                    cfg[kind][units][p] = None
                    continue
                d = root / folder / f"{name}_{p}"
                d.mkdir(parents=True)
                doc = _ref_doc(p, units == "common", grid, with_lr)
                (d / "ref_heads_result.json").write_text(json.dumps(doc))
                cfg[kind][units][p] = f"{folder}/{name}_{p}"
    return cfg


def _ops_setup(root: Path, **extra: object) -> tuple:
    gh, gt = write_gh_gt4(root)
    sources = write_sources(root, _gs_cfg(), heads=gh, upper=gt, **extra)
    src = v2.Sources(sources, None, root / "maps")
    m, out = v2.Macros(), {"files": {}, "figures": {}}
    gs = v2.main_section(m, src, out)
    ghr = v2.heads_section(m, src, {p: (r.root if r else None) for p, r in gs.items()}, out)
    gtr = v2.upper_section(m, src, ghr, out)
    return src, v2.Macros(), out, gs, ghr, gtr


def _fresh_root(base: Path) -> Path:
    root = base / "results"
    for p in ("aef", "tessera", "olmo"):
        write_gs(root, p)
    write_pairs(root)
    return root


def test_v2_ref_heads(v2_root: Path) -> None:
    ref = write_ref(v2_root, products=("aef", "olmo"))
    src, m, out, gs, gh, _ = _ops_setup(v2_root, ref_heads=ref)
    v2.ref_heads_section(m, src, gs, gh, out)
    vals = _vals(m)
    assert vals["rqRefAefLrC"] == "0.001"
    assert vals["rqRefAefKnnK"] == "100"  # wide grid
    assert vals["rqRefAefKnnNarrowK"] == "50"
    assert vals["rqRefAefKnnNarrowAtGridEdge"] == "yes"
    assert vals["rqRefAefKnnAtGridEdge"] == "no"
    assert vals["rqRefAefKnnCvAurocKTwoHundred"] == "0.9700"
    # kNN own units: GH xgb 0.95 - 0.01; common units: GS 0.957 - 0.01
    assert vals[f"rqRefAefKnnOwnSiteAurocField{W1}"] == "0.940"
    assert vals[f"rqRefAefKnnCommonSiteAurocField{W1}"] == "0.947"
    assert vals[f"rqRefAefLrOwnPixAurocColdci{W2}"] == "0.866"  # 0.91 - 0.05 + 0.01 - 0.004
    assert vals[f"rqRefOlmoKnnOwnMinusXgbSiteField{W1}"] == r"\ensuremath{-0.012}"
    assert vals[f"rqRefOlmoLrOwnMinusLrPixField{W2}Hi"] == r"\ensuremath{+0.041}"
    assert f"rqRefAefLrCommonMinusLrSiteField{W1}" not in vals  # lr pairs on own units only
    assert vals[f"rqRefTessKnnOwnSiteAurocField{W1}"] == v2.NA  # product not given
    assert vals["rqRefTessLrC"] == v2.NA
    assert vals["rqRefKnnRole"].startswith("evaluation only")


def _edit_json(path: Path, fn: "Callable[[dict], None]") -> None:
    doc = json.loads(path.read_text())
    fn(doc)
    path.write_text(json.dumps(doc))


def test_v2_ref_heads_guards(tmp_path: Path) -> None:
    def eligible(d: dict) -> None:
        d["configs"]["ref:knn"]["map_head_eligible"] = True

    def other_run(d: dict) -> None:
        d["run"] = "data/aef/yrwindow_other"

    def not_gh(d: dict) -> None:
        sets = d["configs"]["all:xgb"]["windows"]["2019-2021"]["sets"]
        sets["field_sets"]["summary"] = _v2_set(0.9, 4713)

    def grid(d: dict) -> None:
        d["config"]["knn"]["grid"] = [5, 10, 20, 50]

    for name, rel, fn, match in (
        ("eligible", "h200_rh/RH_aef", eligible, "not eligible as map head"),
        ("run", "h200_rh/RHS_aef", other_run, "is not the GH_aef run"),
        ("repro", "h200_rk/RHK_aef", not_gh, "does not reproduce"),
        ("grid", "h200_rk/RHKS_aef", grid, "kNN grid"),
    ):
        root = _fresh_root(tmp_path / name)
        ref = write_ref(root, products=("aef",))
        _edit_json(root / rel / "ref_heads_result.json", fn)
        src, m, out, gs, gh, _ = _ops_setup(root, ref_heads=ref)
        with pytest.raises(rpt.ResultError, match=match):
            v2.ref_heads_section(m, src, gs, gh, out)


# O2 ---------------------------------------------------------------------------------------

PI = 0.25
GRID = [round(0.01 * i, 2) for i in range(101)]
O2_SENS_T = {"youden_j": 0.5, "oof_recall_90": 0.6, "oof_recall_95": 0.45}


def _top_doc(prod: str) -> dict:
    recall = [1 - t for t in GRID]
    fpr = [(1 - t) ** 4 for t in GRID]
    loss = [(1 - PI) * f + PI * (1 - r) for f, r in zip(fpr, recall, strict=True)]
    i = min(range(len(GRID)), key=lambda j: (loss[j], -GRID[j]))
    sens = {
        k: {"threshold": t, "recall_w": 1 - t, "fpr_w": (1 - t) ** 4} for k, t in O2_SENS_T.items()
    }
    return {
        "product": prod,
        "pi": PI,
        "pi_doc": {"aoi_sample_sha256": "s"},
        "oof_t_star_check": {"status": "passed"},
        "run": f"data/{prod}/yrwindow_x",
        "config_key": "2019-2021_xgb",
        "t_op": {"threshold": GRID[i], "recall_w": recall[i], "fpr_w": fpr[i]},
        "sensitivity": sens,
        "own_t_star": {"threshold": 0.35, "recall_w": 0.97, "fpr_w": 0.08},
        "curve": {"threshold": GRID, "recall_w": recall, "fpr_w": fpr, "loss": loss},
    }


def _o2_rates(lvl: str, recall: float, fpr: float) -> dict:
    return {
        lvl: {
            "recall": {"point": recall, "ci95": _ci(recall)},
            "fpr": {"point": fpr, "ci95": _ci(fpr)},
        }
    }


def _o2_eval(prod: str, t_op: float) -> dict:
    ops = {"t_op": t_op, "own_t_star": 0.35, "matched_area": 0.42} | O2_SENS_T
    windows = {}
    for w in v2.WINS2:
        sets: dict = {}
        for s, lvl in (("field_sets", "unit_primary"), ("coldci", "unit_vote")):
            summ: dict = {"primary_level": lvl}
            for op, t in ops.items():
                r = (0.9, 0.2) if op == "own_t_star" else (0.8 if s == "coldci" else 0.85, 0.05)
                summ[op] = {"threshold": t} | _o2_rates(lvl, *r)
            sets[s] = {"summary": summ, "bootstrap": {"fingerprint": "f"}}
        pc = {c: {"point": 0.07, "ci95": _ci(0.07)} for c in ("forest", "worldcover")}
        ff = {c: {"point": 0.01, "ci95": _ci(0.01)} for c in ("primary", "naturally_regenerating")}
        sets["map_derived"] = {
            "summary": {
                "primary_level": "unit_vote",
                **{op: {"pixel": {"per_class_called_cocoa": pc}} for op in ops},
            },
            "forest_forty_class": {"operating_points": {op: {"fpr": ff} for op in ops}},
        }
        windows[f"{w[0]}-{w[-1]}"] = {"thresholds": ops, "sets": sets}
    return {
        "t_op_file": f"data/results/O2/t_op_{prod}.json",
        "t_op": {"threshold": t_op},
        "pi": PI,
        "drop_classes": ["galamsey"],
        "class_drop": {"classes": ["galamsey"]},
        "units_from": None,
        "units_restriction": None,
        "results": f"data/results/h200_gh/results/GH_{prod}",
        "run": f"data/{prod}/yrwindow_x",
        "windows": windows,
    }


def write_o2(root: Path) -> tuple[dict, dict[str, float]]:
    o2 = root / "O2"
    o2.mkdir()
    pi = {"pi": PI, "threshold": 0.65, "n_sample": 1010, "n_valid": 1000}
    pi["aoi_sample_sha256"] = "s"
    (o2 / "pi.json").write_text(json.dumps(pi | {"check_against": {"value": PI}}))
    t_ops = {}
    for p in v2.MAIN3:
        top = _top_doc(p)
        t_ops[p] = top["t_op"]["threshold"]
        (o2 / f"t_op_{p}.json").write_text(json.dumps(top))
        (o2 / f"eval_{p}").mkdir()
        (o2 / f"eval_{p}" / "o2_eval.json").write_text(json.dumps(_o2_eval(p, t_ops[p])))
    aoi = json.loads((root / "MapAoi_G" / "map_aoi_shares.json").read_text())
    jobs = {}
    for w in v2.WINS2:
        a = aoi["jobs"][f"tessera/{rpt.win_key(w)}"]
        jobs[f"tessera/{rpt.win_key(w)}"] = {
            "dir": a["dir"],
            "t_op": t_ops["tessera"],
            "t_op_file": "data/results/O2/t_op_tessera.json",
            "manifest_sha256": a["manifest_sha256"],
            "model_path": "data/results/h200_gh/runs/tessera/yrwindow_x/model_2019-2021_xgb.joblib",
            "t_matched": 0.42,
            "n_valid_aoi": a["n_valid_aoi"],
            "n_tstar": a["n_tstar"],
            "n_op": 180,
            "share_op": 180 / a["n_valid_aoi"],
        }
    doc = {"tiles": aoi["tiles"], "n_tiles": len(aoi["tiles"]), "jobs": jobs}
    (o2 / "maps").write_text(json.dumps(doc))
    cfg = {
        "pi": "O2/pi.json",
        "t_op": {p: f"O2/t_op_{p}.json" for p in v2.MAIN3},
        "eval": {p: f"O2/eval_{p}" for p in v2.MAIN3},
        "maps": "O2/maps",
    }
    return cfg, t_ops


def _o2(root: Path, edit: "Callable[[Path], None] | None" = None, **extra: object) -> tuple:
    maps = write_maps(root, ["29NQJ", "30NVN"])
    cfg, t_ops = write_o2(root)
    if edit:
        edit(root / "O2")
    src, m, out, gs, gh, gt = _ops_setup(root, maps=maps, operating=cfg, **extra)
    v2.operating_section(m, src, gh, out)
    return m, out, t_ops, (src, gs, gh, gt)


def test_v2_operating(v2_root: Path) -> None:
    m, out, t_ops, _ = _o2(v2_root)
    vals = _vals(m)
    assert t_ops["aef"] == 0.56  # grid argmin of 0.75 (1-t)^4 + 0.25 t
    assert vals["rqOpPi"] == r"25.0\%"
    assert (vals["rqOpPiNSample"], vals["rqOpPiNValid"]) == ("1,010", "1,000")
    assert vals["rqOpAefTOp"] == "0.56"
    assert vals["rqOpAefTRNinety"] == "0.60"
    assert vals["rqOpAefOofRecallOp"] == r"44.0\%"
    assert vals[f"rqOpAefField{W1}OpRecall"] == r"85\%"
    assert vals[f"rqOpAefColdci{W2}OpRecall"] == r"80\%"  # read at unit_vote
    assert vals[f"rqOpAefField{W1}TsRecall"] == r"90\%"
    assert vals["rqOpLevelColdci"] == "unit vote"
    assert vals["rqOpLevelField"] == "unit primary"
    assert vals[f"rqOpTess{W1}OpPixForest"] == r"7.0\%"
    assert vals[f"rqOpTess{W1}ShareMapOp"] == r"20\%"  # 180 / 900
    assert vals[f"rqOpAef{W1}ShareMapOp"] == v2.NA  # no AEF maps
    assert vals[f"rqOpOlmo{W1}ShareMapOp"] == v2.NA
    assert "TESSERA & 2019--2021 & 0.56" in v2.o2_table(out, "%")


def test_v2_operating_guards(tmp_path: Path) -> None:
    def bad_top(o2: Path) -> None:
        _edit_json(o2 / "t_op_olmo.json", lambda d: d["t_op"].update(threshold=0.7))

    def bad_eval(o2: Path) -> None:
        def fn(d: dict) -> None:
            s = d["windows"]["2023-2025"]["sets"]["field_sets"]["summary"]
            s["own_t_star"]["unit_primary"]["recall"]["point"] = 0.5

        _edit_json(o2 / "eval_aef" / "o2_eval.json", fn)

    def common_units(o2: Path) -> None:
        _edit_json(
            o2 / "eval_tessera" / "o2_eval.json",
            lambda d: d.update(units_from=["data/results/G_aef"]),
        )

    def bad_pi(o2: Path) -> None:
        _edit_json(o2 / "t_op_aef.json", lambda d: d.update(pi=0.3))

    for name, edit, match in (
        ("top", bad_top, "curve argmin"),
        ("eval", bad_eval, "own-t\\* recall"),
        ("units", common_units, "own units"),
        ("pi", bad_pi, "pi is 0.3"),
    ):
        with pytest.raises(rpt.ResultError, match=match):
            _o2(_fresh_root(tmp_path / name), edit)


# O1 ---------------------------------------------------------------------------------------

O1_HEAD_C = "product,window,set,level,recall_from,recall_target,threshold,fpr,fpr_lo,fpr_hi,"
O1_HEAD_C += "n_pos,n_neg,band_note"
O1_HEAD_P = "product,window,set,level,op,threshold,recall,recall_lo,recall_hi,fpr,fpr_lo,fpr_hi,"
O1_HEAD_P += "band_note"


def write_o1(root: Path, t_ops: dict[str, float], products: tuple[str, ...] = v2.MAIN3) -> None:
    d = root / "O1"
    d.mkdir()
    meta: dict = {
        "products": {v2.PNAME[p]: f"data/results/h200_g/GS_{p}" for p in products},
        "t_op": {v2.PNAME[p]: t_ops[p] for p in products},
        "config": "2019-2021_xgb",
        "per": {},
    }
    curves, points = [], []
    for p in products:
        name = v2.PNAME[p]
        for w in v2.WINS2:
            wk = f"{w[0]}-{w[-1]}"
            meta["per"][f"{name}/{wk}"] = {
                "thresholds": {"matched_area": 0.42, "own_t_star": 0.35, "t_op": t_ops[p]},
                "n_units": {"field_sets": 4713, "coldci": 16204},
            }
            for s in ("field_sets", "coldci"):
                for r in (0.5, 0.9, 0.95, 1.0):
                    f = 0.2 * r if p == "aef" else 0.1 * r
                    curves.append(
                        f"{name},{wk},{s},sites,{s},{r},{1 - r / 2},{f},{f - 0.01},{f + 0.02},"
                        "3492,1221,"
                    )
                for op, t in (("matched_area", 0.42), ("own_t_star", 0.35), ("t_op", t_ops[p])):
                    points.append(f"{name},{wk},{s},sites,{op},{t},0.93,0.92,0.94,0.07,0.05,0.09,")
    (d / "o1_curves.csv").write_text("\n".join([O1_HEAD_C, *curves]) + "\n")
    (d / "o1_points.csv").write_text("\n".join([O1_HEAD_P, *points]) + "\n")
    (d / "o1_meta.json").write_text(json.dumps(meta))
    (d / "o1_curves_sites.pdf").write_bytes(b"%PDF-1.4 synthetic")


def test_v2_curves(v2_root: Path, tmp_path: Path) -> None:
    m, out, t_ops, (src, gs, _gh, _gt) = _o2(v2_root, curves="O1")
    write_o1(v2_root, t_ops)
    figs = tmp_path / "figures_v2"
    v2.curves_section(m, src, gs, out, figs)
    vals = _vals(m)
    assert vals[f"rqCurveAefField{W1}FprAtRNinety"] == r"18\%"
    assert vals[f"rqCurveAefField{W1}FprAtRNinetyHi"] == r"20\%"
    assert vals[f"rqCurveTessColdci{W2}FprAtRNinetyFive"] == r"10\%"  # 9.5 %, whole percent
    assert vals[f"rqCurveTessColdci{W2}ThrAtRNinetyFive"] == "0.525"
    assert vals[f"rqCurveOlmoField{W1}OpFpr"] == r"7\%"
    pdf = (figs / "o1_curves_sites.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert pdf != b"%PDF-1.4 synthetic"  # drawn from the CSVs, not copied
    assert not (figs / "o1_curves_sites.png").exists()
    assert "figures_v2/o1_curves_sites.pdf" in out["figures"]
    v2.curves_section(v2.Macros(), src, gs, out, figs)  # a redraw gives the same file
    assert (figs / "o1_curves_sites.pdf").read_bytes() == pdf


def test_v2_curves_guards(tmp_path: Path) -> None:
    for name, products, other_t, match in (
        ("prod", ("aef", "tessera"), False, "not the GS products"),
        ("t_op", v2.MAIN3, True, "t_op is 0.5"),
    ):
        root = _fresh_root(tmp_path / name)
        m, out, t_ops, (src, gs, _gh, _gt) = _o2(root, curves="O1")
        write_o1(root, dict.fromkeys(t_ops, 0.5) if other_t else t_ops, products)
        with pytest.raises(rpt.ResultError, match=match):
            v2.curves_section(m, src, gs, out, tmp_path / name / "figures_v2")


# U1 ---------------------------------------------------------------------------------------


def _u1_set(auc: float, n: int, classes: tuple[str, ...], fpr90: float = 0.2) -> dict:
    s = _v2_set(auc, n, forest="forest" in classes)
    lvl = s["primary_level"]
    s["fpr_at_recall"] = {
        k: {"point": {"fpr": f}, "ci95": {"fpr": _ci(f)}}
        for k, f in (("recall_90", fpr90), ("recall_95", fpr90 + 0.1))
    }
    s["fpr_by_background_class"] = {
        "classes": list(classes),
        "unit_level": lvl,
        "own_t_star": {lvl: {c: {"point": 0.3, "ci95": _ci(0.3)} for c in classes}},
    }
    return s


def _u1_cfg(site: float, coldci: float, fpr90: float, **extra: object) -> dict:
    sets = {
        "field_sets": _u1_set(site, 4713, ("oil_palm", "open_degraded_forest", "rubber"), fpr90),
        "coldci": _u1_set(coldci, 16204, ("background",)),
    }
    for ms, _, _ in v2.U1_MAPSETS:
        sets[ms] = _u1_set(0.5, 1876, ("forest", "worldcover"))
    win = {"sets": {k: {"summary": v} for k, v in sets.items()}}
    return {"t_star": 0.35, "windows": {"2023-2025": win}} | extra


def write_u1(root: Path, prod: str = "aef", drop: str | None = None) -> str:
    configs = {"reembed_0:xgb": _u1_cfg(0.89, 0.94, 0.3, update_fraction=0.0, cell_seed=None)}
    configs["reembed_0:xgb"] |= {f"ghana_{k}": 0 for k in ("polygons", "points", "cells", "units")}
    mm = {}
    for fr, _ft, seeds in v2.U1_FRACS:
        sites = []
        for s in seeds:
            site = round(0.90 + 0.06 * fr + 0.002 * s, 4)
            sites.append(site)
            c = _u1_cfg(site, 0.945, 0.3 - 0.2 * fr, update_fraction=fr, cell_seed=s)
            c |= {
                "ghana_polygons": int(1000 * fr) + s,
                "ghana_points": 10 + s,
                "ghana_cells": 4 + s,
            }
            c["ghana_units"] = c["ghana_polygons"] + c["ghana_points"]
            configs[f"update_{round(100 * fr)}_s{s}:xgb"] = c
        mm[f"update:xgb:{fr}"] = {
            "field_sets": {"site_auroc": [min(sites), max(sites)]},
            "coldci": {"site_auroc": [0.945, 0.945]},
        }
    configs["gh:xgb"] = _u1_cfg(0.91, 0.92, 0.3, config="gh")
    configs["target_only:xgb"] = _u1_cfg(
        0.93, 0.94, 0.08, config="target_only", run=f"data/{prod}/yrwindow_x"
    )
    if drop:
        del configs[drop]
    doc = {
        "class_drop": {"classes": ["galamsey"]},
        "train_class_drop": {"classes": ["galamsey"]},
        "train_eval_drop_mismatch": False,
        "elapsed_s": 1.0,
        "training_window": "2019-2021",
        "target_window": "2023-2025",
        "fractions": [0.01, 0.05, 0.25, 1.0],
        "cell_seeds": [0, 1, 2],
        "hansen_filter": {"eval_shares": [0.0, 0.01, 0.05, 0.1]},
        "g_run": f"data/{prod}/yrwindow_x",
        "gh_results": f"data/results/GH_{prod}",
        "target_window_only_reference": {"results": f"data/results/GT4_{prod}"},
        "configs": configs,
        "min_max_over_seeds": mm,
    }
    d = root / "h200_u1" / f"U1_{prod}"
    d.mkdir(parents=True)
    (d / "u1_result.json").write_text(json.dumps(doc))
    return f"h200_u1/U1_{prod}"


def test_v2_update(v2_root: Path, tmp_path: Path) -> None:
    upd = {"aef": write_u1(v2_root), "tessera": None, "olmo": None}
    src, m, out, _gs, gh, gt = _ops_setup(v2_root, update=upd)
    v2.update_section(m, src, gh, gt, out, tmp_path)
    vals = _vals(m)
    assert vals["rqUpdateAefReembedFieldSiteAuroc"] == "0.890"
    assert vals["rqUpdateAefGhFieldSiteAuroc"] == "0.910"  # reproduces GH 2023-2025
    assert vals["rqUpdateAefTargetOnlyFieldSiteAuroc"] == "0.930"  # reproduces GT4
    assert vals["rqUpdateAefFHundredSZeroFieldSiteAuroc"] == "0.960"
    assert vals["rqUpdateAefFOneFieldSiteAurocMean"] == "0.903"  # 0.9006, 0.9026, 0.9046
    assert vals["rqUpdateAefFOneFieldSiteAurocMin"] == "0.901"
    assert vals["rqUpdateAefFOneFieldSiteAurocMax"] == "0.905"
    assert vals["rqUpdateAefFTwentyFiveSOneFieldFprAtRNinety"] == r"25\%"
    assert vals["rqUpdateAefReembedFieldClsRubber"] == r"30\%"
    assert vals["rqUpdateAefFFiveSTwoNPolygons"] == "52"
    assert vals["rqUpdateAefFFiveNPolygonsMean"] == "51"
    assert vals["rqUpdateAefFOneNSeeds"] == "3"
    assert vals["rqUpdateAefReembedMapFprHTen"] == r"20\%"
    assert vals["rqUpdateTessReembedFieldSiteAuroc"] == v2.NA
    assert vals["rqUpdateOlmoFFiveFieldSiteAurocMean"] == v2.NA
    rows = (tmp_path / "u1_curve.csv").read_text().splitlines()
    assert rows[0].startswith("product,set,config,fraction,n_seeds,site_auroc_mean")
    assert len(rows) == 1 + 2 * 7  # one product, two sets, seven series
    table = v2.u1_table(out, "%")
    assert (
        r"$f = 25\%$ & \begin{tabular}[t]{@{}r@{}}0.917\\[-2pt]{\tiny[0.915, 0.919]}\end{tabular}"
        in table
    )
    assert "Trained on 2023--2025 only & 0.930 & 8 & n/a" in table


def test_v2_update_refuses_partial(tmp_path: Path) -> None:
    root = _fresh_root(tmp_path)
    upd = {"aef": write_u1(root, drop="update_25_s2:xgb"), "tessera": None, "olmo": None}
    src, m, out, _gs, gh, gt = _ops_setup(root, update=upd)
    with pytest.raises(rpt.ResultError, match="partial U1 run"):
        v2.update_section(m, src, gh, gt, out, tmp_path)
    # a run whose gh row does not reproduce GH is refused as well
    root = _fresh_root(tmp_path / "gh")
    upd = {"aef": write_u1(root), "tessera": None, "olmo": None}
    f = root / upd["aef"] / "u1_result.json"
    _edit_json(f, lambda d: d["configs"]["gh:xgb"].update(t_star=0.4))
    src, m, out, _gs, gh, gt = _ops_setup(root, update=upd)
    with pytest.raises(rpt.ResultError, match="gh t\\*"):
        v2.update_section(m, src, gh, gt, out, tmp_path)


def test_prec_f1_at_pi() -> None:
    pr, f1 = v2.prec_f1_at_pi(0.96, 0.09, 0.231)
    assert pr == pytest.approx(0.231 * 0.96 / (0.231 * 0.96 + 0.769 * 0.09))
    assert f1 == pytest.approx(2 * pr * 0.96 / (pr + 0.96))
    assert v2.prec_f1_at_pi(None, 0.1, 0.2) == (None, None)
    assert v2.prec_f1_at_pi(0.0, 0.0, 0.2) == (None, None)


# O2U: updated models at their own operating threshold ------------------------------------


class _StubSrc:
    """Minimal Sources for update_operating_section: operating/update and update sections."""

    def __init__(self, o2u: dict, u1: dict) -> None:
        self.o2u, self.u1 = o2u, u1

    def section(self, *key: str) -> dict:
        return {"update": self.o2u} if key == ("operating",) else {}

    def per_product(self, kind: str, products: tuple, *key: str, **_: object) -> dict:
        return {p: (self.o2u if kind == "o2u" else self.u1).get(p) for p in products}


def _o2u_config(root: Path, name: str, rec: float, fpr: float) -> dict:
    top = root / f"t_op_{name}.json"
    top.write_text(json.dumps({"t_op": {"threshold": 0.74, "recall_w": 0.9, "fpr_w": 0.03}}))

    def rates(r: float, f: float) -> dict:
        return {"recall": {"point": r}, "fpr": {"point": f}}

    summ = {"primary_level": "unit_primary", "t_op": {"unit_primary": rates(rec, fpr)}}
    pcc = {"forest": {"point": 0.17}, "worldcover": {"point": 0.07}}
    return {
        "line_up": "passed (own t*, fingerprint)",
        "t_op_file": str(top),
        "thresholds": {"t_op": 0.74},
        "sets": {
            "field_sets": {"summary": summ},
            "coldci": {"summary": summ},
            v2.O2U_MD: {"summary": {"t_op": {"pixel": {"per_class_called_cocoa": pcc}}}},
        },
    }


def _o2u_setup(tmp_path: Path, **change: object) -> tuple:
    d = tmp_path / "O2U" / "olmo"
    d.mkdir(parents=True)
    u1 = tmp_path / "h200_u1" / "U1_olmo"
    configs = {"update_100_s0": _o2u_config(d, "update_100_s0", 0.98, 0.13)}
    for k, r in enumerate((0.96, 0.97, 0.98)):
        configs[f"update_25_s{k}"] = _o2u_config(d, f"update_25_s{k}", r, 0.12 + 0.02 * k)
    doc = {"product": "olmo", "target_window": "2023-2025", "pi": 0.23, "u1_dir": str(u1),
           "configs": configs}  # fmt: skip
    for k, v in change.items():
        if k == "drop":
            del doc["configs"][v]
        elif k == "line_up":
            doc["configs"]["update_100_s0"]["line_up"] = v
        else:
            doc[k] = v
    (d / "eval.json").write_text(json.dumps(doc))
    src = _StubSrc({"aef": None, "tessera": None, "olmo": d}, {"olmo": u1})
    return src, v2.Macros(), {"o2": {"pi": 0.23, "rows": {}}}


def test_v2_update_operating(tmp_path: Path) -> None:
    src, m, out = _o2u_setup(tmp_path)
    v2.update_operating_section(m, src, out)
    vals = _vals(m)
    assert vals["rqOpOlmoUpdHundredFieldRecall"] == r"98\%"
    assert vals["rqOpOlmoUpdTwentyFiveFieldFprMin"] == r"12\%"
    assert vals["rqOpOlmoUpdTwentyFiveFieldFprMax"] == r"16\%"
    pr, f1 = v2.prec_f1_at_pi(0.98, 0.13, 0.23)
    assert vals["rqOpOlmoUpdHundredFieldPrecPi"] == f"{pr:.2f}"
    assert vals["rqOpOlmoUpdHundredFieldFOnePi"] == f"{f1:.2f}"
    assert vals["rqOpAefUpdHundredFieldRecall"] == v2.NA
    assert out["o2"]["rows"]["olmo", "upd", "Hundred"]["forest"] == (0.17, 0.17)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"product": "tessera"}, "not the olmo 2023-2025"),
        ({"target_window": "2019-2021"}, "not the olmo 2023-2025"),
        ({"pi": 0.3}, "pi"),
        ({"u1_dir": "/x/h200_u1/U1_other"}, "is not the configured"),
        ({"line_up": "failed"}, "line-up check did not pass"),
        ({"drop": "update_25_s2"}, "update_25_s2"),  # a missing draw refuses (missing key)
    ],
)
def test_v2_update_operating_refuses(tmp_path: Path, change: dict, match: str) -> None:
    src, m, out = _o2u_setup(tmp_path, **change)
    with pytest.raises(rpt.ResultError, match=match):
        v2.update_operating_section(m, src, out)


# ---------------------------------------------------------------------------- C1 cost


class _CostSrc:
    """Minimal Sources for cost_section: the C1_G folder plus heads, maps and update dirs."""

    def __init__(self, root: Path, maps: dict, cfg: dict | None = None) -> None:
        self.root, self.maps, self.cfg = root, maps, cfg or {}

    def section(self, *key: str) -> str:
        return "C1_G"

    def path_for(self, kind: str, rel: str, *a: object, **k: object) -> Path:
        return self.root / rel

    def per_product(self, kind: str, products: tuple, *key: str, **_: object) -> dict:
        if kind == "maps":
            return {p: self.maps.get(p) for p in products}
        name = {"heads": "GH_{p}", "u1": "U1_{p}"}[kind]
        return {p: self.root / name.format(p=p) for p in products}


def _cost_product(p: str, with_maps: bool, fit_host: str = "server") -> dict:
    fits = {
        f"{w}{mode}{head}": {"wall_s": 360.0, "host": "server", "n_train_rows": 20_000_000}
        for w in ("2019-2021", "2023-2025")
        for mode in ("", "_pooled")
        for head in ("", "_rf", "_xgb")
    }
    fits["2019-2021_xgb"].update(wall_s=1800.0, host=fit_host)
    maps = {}
    if with_maps:
        maps = {
            f"window_{w}": {
                "log": f"/x/data/maps/{p}_gh/window_{w}/cost_log.json",
                "host": "workstation",
                "head": "xgb",
                "input": f"window_{w}",
                "wall_s": 18000.0,
                "peak_rss_mib": 10240.0,
                "read_frac": 0.985,
                "cpu_count": 24,
                "n_pixels_predicted": 5e9,
            }
            for w in ("2019-2021", "2023-2025")
        }
    return {
        "sweep": {
            "build_wall_s": 3600.0 * 5,
            "build_host": "workstation",
            "logs": [
                {
                    "log": f"/x/{p}_build.log",
                    "host": "workstation",
                    "process": {"max_rss_gib": 50.0, "cpu_s": 7200.0},
                },
                {"log": f"/x/g_{p}_fit.log", "host": "server", "process": {"max_rss_gib": 250.0}},
            ],
            "fits": fits,
        },
        "eval": {
            "log": f"/x/GH_{p}/cost_log.json",
            "host": "server",
            "totals": {"wall_s": 300.0},
        },
        "stages": {
            "U1": {
                "log": f"/x/U1_{p}/cost_log.json",
                "host": "server",
                "totals": {"wall_s": 7200.0, "peak_rss_mib": 102400.0},
                "per_kind": {"fit": {"n": 11}},
            }
        },
        "maps": maps,
    }


_COST_SETTINGS = {"n_jobs": 8, "read_threads": 8, "input": "window_2019-2021", "head": "xgb"}


def _cost_setup(tmp_path: Path, aef_fit_host: str = "server") -> tuple:
    d = tmp_path / "C1_G"
    d.mkdir()
    manifest = tmp_path / "aef_manifest.json"
    years = list(range(2019, 2026))
    manifest.write_text(
        json.dumps({"summary": {"years_per_tile": {"30NWN": years, "30NSL": years}}})
    )
    doc = {
        "products": {
            "aef": _cost_product("aef", False, aef_fit_host),
            "tessera": _cost_product("tessera", True),
            "olmo": _cost_product("olmo", True),
        },
        "eval": {"cpu_count": 32},
        "acquisition": {
            "manifest": str(manifest),
            "years": years,
            "volume_bytes": 1.89e12,
            "download_full_set_extrapolated_s": 75600.0,
            "download": {"bytes_per_s": 25e6},
        },
        "comparators": {
            "kalischek2023cocoa": {"runs": 10, "days_per_run": 5, "train_hours_lower_bound": 1200},
            "orlowski2026submetre": {"models": 25, "max_epochs": 80},
        },
    }
    for p, pc in doc["products"].items():
        log = tmp_path / f"g_{p}_fit.log"
        log.write_text(f"Model saved to /h/data/{p}/yrwindow_1_x/model_2019-2021_xgb.joblib\n")
        pc["sweep"]["fits"]["2019-2021_xgb"]["log"] = str(log)
        for w in pc["maps"]:
            (tmp_path / f"{p}_gh" / w).mkdir(parents=True)
            mp = f"data/results/runs/{p}/yrwindow_1_x/model_2019-2021_xgb.joblib"
            man = {"model_path": mp, **_COST_SETTINGS, "input": w}
            (tmp_path / f"{p}_gh" / w / "manifest.json").write_text(json.dumps(man))
    mp = "data/results/runs/{p}/yrwindow_1_x/model_2019-2021_xgb.joblib"
    sample = {
        "products": {
            p: {
                "tiles": ["29NPH", "30NWN", "30NYN"],
                "settings": {
                    "model_path": mp.format(p=p),
                    **{k: str(v) for k, v in _COST_SETTINGS.items()},
                    "host": "workstation",
                },
                "totals": {
                    "share": {"s_per_gpx": 3600.0},
                    "memory": {"s_per_gpx": 1500.0, "n_pixels": 4e7},
                },
            }
            for p in ("tessera", "olmo")
        }
    }
    per = {
        f"{t}_{y}": {"n_products": 0 if t == "30NSL" else 100}
        for t in ("30NWN", "30NSL")
        for y in years
    }
    s2 = {
        "tiles": ["30NSL", "30NWN"],
        "years": years,
        "bytes": 23e12,
        "n_products": 700,
        "per_tile_year": per,
    }
    files = {"cost": doc, "sample": sample, "s2": s2}
    _cost_write(tmp_path, files)
    maps = {"aef": None, "tessera": tmp_path / "tessera_gh", "olmo": tmp_path / "olmo_gh"}
    return files, _CostSrc(tmp_path, maps)


def _cost_write(tmp_path: Path, files: dict) -> None:
    d = tmp_path / "C1_G"
    (d / "cost.json").write_text(json.dumps(files["cost"]))
    (d / "map_sample.json").write_text(json.dumps(files["sample"]))
    (d / "s2_archive.json").write_text(json.dumps(files["s2"]))


def test_v2_cost_section(tmp_path: Path) -> None:
    _, src = _cost_setup(tmp_path, aef_fit_host="workstation")
    m, out = v2.Macros(), {}
    v2.cost_section(m, src, out)
    text = m.render("")
    assert r"\newcommand{\rqCostTessChainH}{7}" in text  # 2 CPU-h + 0.5 h + 4.17 h from memory
    assert r"\newcommand{\rqCostTessMapsMemH}{4.2}" in text  # 1e10 px x 1500 s/Gpx
    # ranges over all three products: n/a while a product (here AEF) has no maps
    assert r"\newcommand{\rqCostMapsSamplePxPctMax}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostMapsSampleErrWinPct}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostBuildCpuHMax}{2.0}" in text
    assert r"\newcommand{\rqCostMapsSampleErrPct}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostSampleTiles}{3}" in text
    assert r"\newcommand{\rqCostSTwoVolumeTb}{23}" in text
    assert r"\newcommand{\rqCostSTwoDownloadDays}{11}" in text  # 23e12 B / 25e6 B/s
    assert r"\newcommand{\rqCostSTwoTilesEmpty}{1}" in text
    assert r"\newcommand{\rqCostAefMapsH}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostAefChainH}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostOlmoFitsH}{1.6}" in text  # 11 x 0.1 h + 0.5 h
    assert r"\newcommand{\rqCostFitRssMax}{250}" in text
    assert r"\newcommand{\rqCostMapsReadPctMin}{\rqNotAvailable}" in text
    assert r"\newcommand{\rqCostKalischekHours}{1,200}" in text
    assert r"\newcommand{\rqCostAefDownloadH}{21}" in text
    tab = v2.cost_table(out, "% h")
    assert r"30\textsuperscript{a}" in tab
    assert "Some AEF fits ran on the workstation (the AEF map classifier among them)." in tab
    assert r"\textsuperscript{b}" not in tab
    assert "& n/a &" in tab
    assert "Maps of both windows & W & h & n/a & 4.2 (10) & 4.2 (10)" in tab
    assert "Training data & W & CPU-h & 2.0 (50)" in tab


def _build_local_file(tmp_path: Path, **over: object) -> str:
    doc = {
        p: {
            "sample_exit": 0.0,
            "share_log": f"/y/{p}_build.log",
            "share_full_cpu_s": 7200.0,
            "est_full_local_s": 2880.0,
        }
        for p in ("aef", "tessera", "olmo")
    }
    doc["olmo"].update(over)
    (tmp_path / "build_local.json").write_text(json.dumps(doc))
    return "build_local.json"


def test_v2_cost_build_local(tmp_path: Path) -> None:
    """build_local replaces the CPU time of the training data in the chain, the macros and the
    table (unit h, caption); its guards check the share build it was scaled against."""
    _, src = _cost_setup(tmp_path)
    src.cfg = {"build_local": _build_local_file(tmp_path)}
    m, out = v2.Macros(), {}
    v2.cost_section(m, src, out)
    text = m.render("")
    assert r"\newcommand{\rqCostTessBuildLocalH}{0.8}" in text
    assert r"\newcommand{\rqCostBuildLocalHMax}{0.8}" in text
    assert r"\newcommand{\rqCostTessChainH}{5}" in text  # 0.8 h + 0.5 h + 4.17 h = 5.47 h
    tab = v2.cost_table(out, "% h")
    assert "Training data & W & h & 0.8 (50)" in tab
    assert "read from the local disk" in tab
    for over, match in (
        ({"sample_exit": 1.0}, "exit 0"),
        ({"share_log": "/y/other_build.log"}, "scaled against"),
        ({"share_full_cpu_s": 7300.0}, "CPU time differs"),
    ):
        src.cfg = {"build_local": _build_local_file(tmp_path, **over)}
        with pytest.raises(v2.ResultError, match=match):
            v2.cost_section(v2.Macros(), src, {})


@pytest.mark.parametrize(
    ("breaks", "match"),
    [
        (lambda f: f["cost"]["products"]["olmo"]["sweep"]["fits"].pop("2023-2025"), "11 fits"),
        (
            lambda f: f["cost"]["products"]["olmo"]["eval"].update(log="/x/GH_aef/cost_log.json"),
            "eval log",
        ),
        (
            lambda f: f["cost"]["products"]["tessera"]["stages"]["U1"].update(
                log="/x/U1_olmo/c.json"
            ),
            "U1 log",
        ),
        (
            lambda f: f["cost"]["products"]["tessera"]["maps"]["window_2019-2021"].update(
                log="/x/data/maps/olmo_gh/window_2019-2021/cost_log.json"
            ),
            "map log",
        ),
        (lambda f: f["cost"]["products"]["olmo"]["maps"].pop("window_2023-2025"), "map jobs"),
        (lambda f: f["cost"]["products"]["aef"]["maps"].update(x={}), "no configured map jobs"),
        (lambda f: f["cost"]["products"]["aef"]["sweep"]["logs"].pop(0), "build log"),
        (None, "not the timed map model"),
        (
            lambda f: f["sample"]["products"]["olmo"]["totals"]["share"].update(s_per_gpx=5000.0),
            "share samples",
        ),
        (
            lambda f: f["sample"]["products"]["tessera"]["settings"].update(n_jobs="16"),
            "sample n_jobs",
        ),
        (lambda f: f["s2"].update(tiles=["30NWN"]), "tiles differ"),
        (
            lambda f: [  # the sum still matches, one window misses by a third
                f["cost"]["products"]["tessera"]["maps"][w].update(wall_s=t)
                for w, t in (("window_2019-2021", 13500.0), ("window_2023-2025", 22500.0))
            ],
            "miss window_2019-2021",
        ),
        (lambda f: f["s2"].update(years=[2019]), "not the AEF years"),
    ],
)
def test_v2_cost_section_refuses(tmp_path: Path, breaks, match: str) -> None:
    files, src = _cost_setup(tmp_path)
    if breaks is None:  # the map used another model than the timed fit
        (tmp_path / "olmo_gh" / "window_2023-2025" / "manifest.json").write_text(
            json.dumps({"model_path": "x/yrwindow_2_y/model_2019-2021_xgb.joblib"})
        )
    else:
        breaks(files)
    _cost_write(tmp_path, files)
    with pytest.raises(v2.ResultError, match=match):
        v2.cost_section(v2.Macros(), src, {})


# R13 WorldCover classes and R4 common-site share models =================================

R13_HEAD = "product,window,threshold,class_code,class,n_sites,n_sites_called,n_cells,"
R13_HEAD += "site_rate,site_lo,site_hi,n_pixels,pixel_rate,pixel_lo,pixel_hi"
KAL_HEAD = "product,window,level,group,n,median_P,mean_P,share_P_ge_0.65,share_P_ge_0.40,"
KAL_HEAD += "share_P_lt_0.20"


def write_r13(root: Path, wc_rate: float = 0.27) -> str:
    d = root / "R13_worldcover_classes"
    d.mkdir()
    sizes = {"shrubland": 1000, "grassland": 700, "cropland": 40, "built-up": 300}
    sizes |= {"bare/sparse": 200, "water": 60, "tie (no majority class)": 100}
    rows, kal, checks = [R13_HEAD], [KAL_HEAD], {}
    for p in v2.MAIN3:
        for w in v2.WINS2:
            wk = f"{w[0]}-{w[-1]}"
            for cls, n in sizes.items():
                rate = 0.5 if cls == "shrubland" else 0.0
                rows.append(
                    f"{p},{wk},0.42,0,{cls},{n},{round(n * rate)},9,{rate},0,{rate},1,0,0,0"
                )
            rows.append(f"{p},{wk},0.42,0,all WorldCover,2400,600,9,{wc_rate},")
            rows[-1] += f"{wc_rate - 0.01},{wc_rate + 0.01},1,0,0,0"
            kal.append(f"{p},{wk},site|shrubland,called,500,0.63,0.6,0.48,0.8,0.03")
            kal.append(f"{p},{wk},site|shrubland,not called,499,0.27,0.3,0.02,0.2,0.4")
            checks[f"{p}|{wk}|forest"] = {"unit": [0.32, _ci(0.32)]}
            checks[f"{p}|{wk}|composition"] = {
                "sites": 2400,
                "sites_without_located_pixel": 0,
                "sites_mixed_classes": 1900,
                "sites_majority_tie": 100,
                "median_majority_share_mixed": 0.681,
                "pixels": 200000,
                "pixels_located_with_class": 195950,
                "pixels_ambiguous_class": 4000,
                "pixels_unlocated": 50,
            }
    (d / "per_class_rates.csv").write_text("\n".join(rows) + "\n")
    (d / "kalischek_called_vs_not.csv").write_text("\n".join(kal) + "\n")
    (d / "s4_checks.json").write_text(json.dumps(checks))
    loc = {"rows": 1000, "located": 1000, "matched": 790, "wc_ambiguous": 20}
    for f in v2.WC_LOCATION.values():
        (d / f).write_text(json.dumps(loc))
    return "R13_worldcover_classes"


def test_v2_worldcover(tmp_path: Path) -> None:
    root = _fresh_root(tmp_path)
    src = v2.Sources(write_sources(root, _gs_cfg(), r13=write_r13(root)), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    v2.worldcover_section(m, src, gs, out)
    vals = _vals(m)
    assert vals[f"rqTwoWcAefShrublandMa{W1}"] == r"50\%"
    assert vals[f"rqTwoWcTessShrublandMa{W2}NSites"] == "1,000"
    assert vals[f"rqTwoWcOlmoAllMa{W1}Hi"] == r"28\%"
    assert vals[f"rqTwoWcKalAefShrublandCalled{W1}Median"] == "0.63"
    assert vals[f"rqTwoWcKalOlmoShrublandNotCalled{W2}GeSixtyFive"] == r"2\%"
    assert vals["rqSetupWcAefLocatedShare"] == r"100.0\%"
    assert vals["rqSetupWcTessLocatedShare"] == r"79.0\%"
    assert vals["rqSetupWcOlmoPixUnlocatedShare"] == r"0.03\%"
    assert vals["rqSetupWcNSites"] == "2,400"
    table = v2.worldcover_table(out, "%")
    assert "Shrubland & 1,000 & " + v2.stack("50", "[0, 50]") in table
    assert "shared target share" in table
    # the Kalischek medians of the shrubland sites (2019-2021) equal the macros
    for p in v2.MAIN3:
        n, pt = v2.PNAME[p], v2.PTOK[p]
        assert f"{n} {vals[f'rqTwoWcKal{pt}ShrublandCalled{W1}Median']}" in table
    assert "sites not called AEF 0.27, TESSERA 0.27, OlmoEarth 0.27" in table
    assert "itself a model" in table


def test_v2_worldcover_guard(tmp_path: Path) -> None:
    root = _fresh_root(tmp_path)
    src = v2.Sources(write_sources(root, _gs_cfg(), r13=write_r13(root, 0.25)), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    with pytest.raises(rpt.ResultError, match="worldcover site rate"):
        v2.worldcover_section(m, src, gs, out)


def write_r4(root: Path, olmo_base_minus_aef: float = 0.021) -> str:
    d = root / "R4_common_sites"
    d.mkdir()

    def diff(delta: float, lo: float, hi: float) -> dict:
        return {"delta": delta, "ci95": [lo, hi], "excludes_zero": lo > 0 or hi < 0}

    windows = {}
    for w in v2.WINS2:
        wk = f"{w[0]}-{w[-1]}"
        auc = {p: V2_AUC[p] - (0.05 if w == v2.LAST else 0.0) for p in v2.MAIN3}
        draws = [auc["olmo"] - 0.004, auc["olmo"] - 0.008, auc["olmo"] - 0.006]
        scores = {
            "olmo": {f"share5_s{s}": {"point": x, "ci95": _ci(x)} for s, x in enumerate(draws)}
        }
        mean = sum(draws) / 3
        scores["olmo"]["share5_meanauroc"] = {"point": mean, "ci95": _ci(mean)}
        diffs = {
            "olmo:base - aef:base": diff(olmo_base_minus_aef, 0.01, 0.03),
            "tessera:base - aef:base": diff(0.007, -0.001, 0.02),
            "olmo:base - tessera:base": diff(0.013, 0.005, 0.02),
        }
        for b in ("aef", "tessera"):
            for s, x in enumerate(draws):
                diffs[f"olmo:share5_s{s} - {b}:base"] = diff(x - auc[b], 0.001 - 0.001 * s, 0.03)
            diffs[f"olmo:share5_meanauroc - {b}:base"] = diff(mean - auc[b], 0.004, 0.03)
        windows[wk] = {
            "n_sites": 4713,
            "n_cells": 110,
            "draws_fingerprint": "fp",
            "n_draws": 2000,
            "gs_main": {p: {"point": a, "ci95": _ci(a)} for p, a in auc.items()},
            "ag_base_vs_gs_mean_prob_maxabs": dict.fromkeys(v2.MAIN3, 0.0),
            "scores": scores,
            "diffs": diffs,
        }
    gs = {p: f"data/results/h200_g/GS_{p}" for p in v2.MAIN3}
    (d / "r4_result.json").write_text(json.dumps({"gs_runs": gs, "windows": windows}))
    return "R4_common_sites"


def _r4(root: Path, edit: "Callable[[dict], None] | None" = None, **kw: float) -> v2.Macros:
    rel = write_r4(root, **kw)
    if edit:
        f = root / rel / "r4_result.json"
        doc = json.loads(f.read_text())
        edit(doc)
        f.write_text(json.dumps(doc))
    src = v2.Sources(write_sources(root, _gs_cfg(), r4=rel), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    v2.pair_section(m, src, {p: (r.root if r else None) for p, r in gs.items()}, out)
    v2.r4_section(m, src, gs, out)
    return m


def test_v2_r4(v2_root: Path) -> None:
    vals = _vals(_r4(v2_root))
    base = f"rqFourCommonOlmoShareFive{{}}{W1}FieldSiteAuroc{{}}"
    assert vals[base.format("", "MeanMinusAefBase")] == r"\ensuremath{+0.015}"
    assert vals[base.format("", "MeanMinusTessBaseLo")] == r"\ensuremath{+0.004}"
    assert vals[base.format("STwo", "MinusAefBaseLo")] == r"\ensuremath{-0.001}"
    assert vals[base.format("", "MinusAefBaseNSeedsExclZero")] == "1"
    assert vals[base.format("", "MinusTessBaseNSeeds")] == "3"
    assert vals[f"rqFourCommonOlmoShareFive{W2}FieldSiteAurocMean"] == "0.922"


def test_v2_r4_guard(tmp_path: Path) -> None:
    root = _fresh_root(tmp_path)
    with pytest.raises(rpt.ResultError, match="PG pair"):
        _r4(root, olmo_base_minus_aef=0.02)


def _gs_edit(root: Path, prod: str, edit: "Callable[[dict], None]") -> None:
    for f in (root / "h200_g" / f"GS_{prod}" / "2019-2021_xgb").glob("*.json"):
        res = json.loads(f.read_text())
        edit(res["sets"]["ghana"])
        f.write_text(json.dumps(res))


def _ghana_drop_rubber(g: dict) -> None:
    del g["operating_points"]["matched_area"]["unit_primary"]["per_class_called_cocoa"]["rubber"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda g: g.update(primary_level="unit_vote"), "ghana primary level"),
        (_ghana_drop_rubber, "ghana classes"),
    ],
)
def test_v2_main_ghana_classes_refuses(tmp_path: Path, edit, match: str) -> None:
    root = _fresh_root(tmp_path)
    _gs_edit(root, "tessera", edit)
    with pytest.raises(v2.ResultError, match=match):
        _v2_main(root)


def _sub(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def _json_edit(path: Path, edit: "Callable[[dict], None]") -> None:
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))


R13_BREAKS = {
    "threshold": (
        lambda d: _sub(d / "per_class_rates.csv", "aef,2019-2021,0.42,", "aef,2019-2021,0.4,"),
        "shrubland threshold is",
    ),
    "forest": (
        lambda d: _json_edit(
            d / "s4_checks.json", lambda c: c["olmo|2023-2025|forest"].update(unit=[0.3, _ci(0.3)])
        ),
        "forest site rate",
    ),
    "class_sum": (
        lambda d: _sub(
            d / "per_class_rates.csv",
            "tessera,2019-2021,0.42,0,water,60,",
            "tessera,2019-2021,0.42,0,water,61,",
        ),
        "do not add up",
    ),
    "tie": (
        lambda d: _json_edit(
            d / "s4_checks.json",
            lambda c: c["aef|2023-2025|composition"].update(sites_majority_tie=99),
        ),
        "tie row differs",
    ),
    "kalischek": (
        lambda d: _sub(
            d / "kalischek_called_vs_not.csv",
            "olmo,2019-2021,site|shrubland,called,500,",
            "olmo,2019-2021,site|shrubland,called,501,",
        ),
        "called shrubland n",
    ),
    "composition": (
        lambda d: _json_edit(
            d / "s4_checks.json",
            lambda c: c["olmo|2023-2025|composition"].update(sites_mixed_classes=1899),
        ),
        "composition differs between the windows",
    ),
}


@pytest.mark.parametrize("case", list(R13_BREAKS))
def test_v2_worldcover_refuses(tmp_path: Path, case: str) -> None:
    root = _fresh_root(tmp_path)
    rel = write_r13(root)
    breaks, match = R13_BREAKS[case]
    breaks(root / rel)
    src = v2.Sources(write_sources(root, _gs_cfg(), r13=rel), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    with pytest.raises(v2.ResultError, match=match):
        v2.worldcover_section(m, src, gs, out)


def _r4_win(key: str, value: object) -> "Callable[[dict], None]":
    def edit(doc: dict) -> None:
        doc["windows"]["2023-2025"][key] = value

    return edit


def _r4_mean_off(doc: dict) -> None:
    doc["windows"]["2019-2021"]["scores"]["olmo"]["share5_meanauroc"]["point"] += 0.001


def _r4_flip_excl(doc: dict) -> None:
    x = doc["windows"]["2019-2021"]["diffs"]["olmo:share5_s0 - tessera:base"]
    x["excludes_zero"] = not x["excludes_zero"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (
            lambda d: d["gs_runs"].update(aef="data/results/h200_g/GS_x"),
            "not the configured GS_aef",
        ),
        (_r4_win("draws_fingerprint", "other"), "draws differ"),
        (
            _r4_win("ag_base_vs_gs_mean_prob_maxabs", dict.fromkeys(v2.MAIN3, 1e-6)),
            "not the GS model",
        ),
        (_r4_mean_off, "three-draw mean"),
        (_r4_flip_excl, "excludes_zero"),
    ],
)
def test_v2_r4_refuses(tmp_path: Path, edit, match: str) -> None:
    root = _fresh_root(tmp_path)
    with pytest.raises(v2.ResultError, match=match):
        _r4(root, edit)


# batch 3 (step 5b): ranges over products, Ghana classes table, sampling set-up, O4 seams ---


def _set_ghana_cls(root: Path, prod: str, w: str, cls: str, v: float) -> None:
    f = root / "h200_g" / f"GS_{prod}" / "2019-2021_xgb" / f"window_{w}.json"
    res = json.loads(f.read_text())
    pc = res["sets"]["ghana"]["operating_points"]["matched_area"]["unit_primary"]
    pc["per_class_called_cocoa"][cls] = {"point": v, "ci95": _ci(v)}
    f.write_text(json.dumps(res))


def _set_forest(root: Path, prod: str, w: str, v: float) -> None:
    f = root / "h200_g" / f"GS_{prod}" / "2019-2021_xgb" / f"window_{w}.json"
    res = json.loads(f.read_text())
    md = res["sets"]["map_derived"]["operating_points"]["matched_area"]["unit_vote"]
    md["per_class_called_cocoa"]["forest"] = {"point": v, "ci95": _ci(v)}
    f.write_text(json.dumps(res))


def test_v2_main_ranges_equal_per_product_min_max(v2_root: Path) -> None:
    # oil palm: AEF 0.284, TESSERA 0.2449 (25 when rounded), OlmoEarth 0.1651 (17)
    palm = {"aef": 0.284, "tessera": 0.2449, "olmo": 0.1651}
    forest = {"aef": 0.312, "tessera": 0.3749, "olmo": 0.33}
    for p in v2.MAIN3:
        _set_ghana_cls(v2_root, p, "2019-2021", "oil_palm", palm[p])
        _set_forest(v2_root, p, "2023-2025", forest[p])
    _src, m, _out, _gs = _v2_main(v2_root)
    vals = _vals(m)
    for fam, w in (("ClsOilPalmMa", W1), ("ForestMa", W2), ("ClsCocoaMa", W2)):
        per = [vals[f"rqOneMain{v2.PTOK[p]}{fam}{w}"] for p in v2.MAIN3]
        key = lambda s: float(s.rstrip("%").rstrip("\\"))  # noqa: E731
        assert vals[f"rqOneMain{fam}{w}Min"] == min(per, key=key)
        assert vals[f"rqOneMain{fam}{w}Max"] == max(per, key=key)
    assert vals[f"rqOneMainClsOilPalmMa{W1}Min"] == r"17\%"
    assert vals[f"rqOneMainClsOilPalmMa{W1}Max"] == r"28\%"
    assert vals[f"rqOneMainForestMa{W2}Max"] == r"37\%"
    # olmo64 is not part of the range
    assert f"rqOneMainOlmoSixtyFourClsOilPalmMa{W1}Min" not in vals


def test_v2_ghana_classes_table(v2_root: Path) -> None:
    _src, _m, out, _gs = _v2_main(v2_root)
    tab = v2.ghana_classes_table(out, "%")
    assert r"\label{tab:v2-ghana-classes}" in tab
    assert r"Oil palm & n/a" not in tab
    assert "shared target share (32\\%)" in tab
    assert "1,200 sites in 110 held-out blocks" in tab
    assert r"28 {\tiny[" in tab  # AEF oil palm 0.284


def test_v2_ghana_classes_table_refuses_different_sites(v2_root: Path) -> None:
    f = v2_root / "h200_g" / "GS_tessera" / "2019-2021_xgb" / "window_2023-2025.json"
    res = json.loads(f.read_text())
    res["sets"]["ghana"]["composition"]["n_units"] = 1199
    f.write_text(json.dumps(res))
    _src, _m, out, _gs = _v2_main(v2_root)
    with pytest.raises(v2.ResultError, match="units differ"):
        v2.ghana_classes_table(out, "%")


def test_v2_worldcover_ranges_equal_per_product_min_max(tmp_path: Path) -> None:
    root = _fresh_root(tmp_path)
    r13 = write_r13(root)
    f = root / r13 / "per_class_rates.csv"
    shrub = {"aef": 0.531, "tessera": 0.4949, "olmo": 0.526}
    lines = []
    for line in f.read_text().splitlines():
        c = line.split(",")
        if len(c) > 8 and c[4] == "shrubland" and c[1] == "2019-2021":
            c[8] = str(shrub[c[0]])
        lines.append(",".join(c))
    f.write_text("\n".join(lines) + "\n")
    k = root / r13 / "kalischek_called_vs_not.csv"
    med = {"aef": 0.651, "tessera": 0.634, "olmo": 0.64}
    kl = []
    for line in k.read_text().splitlines():
        c = line.split(",")
        if c[0] in med and c[1] == "2019-2021" and c[3] == "called":
            c[5] = str(med[c[0]])
        kl.append(",".join(c))
    k.write_text("\n".join(kl) + "\n")
    src = v2.Sources(write_sources(root, _gs_cfg(), r13=r13), None, None)
    m, out = v2.Macros(), {"files": {}}
    gs = v2.main_section(m, src, out)
    v2.worldcover_section(m, src, gs, out)
    vals = _vals(m)
    assert vals[f"rqTwoWcShrublandMa{W1}Min"] == r"49\%"
    assert vals[f"rqTwoWcShrublandMa{W1}Max"] == r"53\%"
    assert vals[f"rqTwoWcShrublandMa{W2}Min"] == vals[f"rqTwoWcAefShrublandMa{W2}"]
    assert vals[f"rqTwoWcKalShrublandCalled{W1}MedianMin"] == "0.63"
    assert vals[f"rqTwoWcKalShrublandCalled{W1}MedianMax"] == "0.65"
    per = {vals[f"rqTwoWcKal{v2.PTOK[p]}ShrublandCalled{W1}Median"] for p in v2.MAIN3}
    assert per == {"0.65", "0.63", "0.64"}


SAMPLING_RC = {
    "aef": "yrwindow_20261101_054601_drop-galamsey",
    "tessera": "yrwindow_20261101_054822_drop-galamsey",
    "olmo": "yrwindow_20261101_070058_drop-galamsey",
}
SAMPLING_WRS = {
    "cocoa": {"coldci": 0.6, "cssvd": 0.1, "ghana_farm": 0.3},
    "background": {"coldci": 0.76, "forest": 0.09, "ghana_point": 0.0231, "worldcover": 0.1269},
}


def _build_log(cache_key: str, **chg: object) -> str:
    """A synthetic dataset-build log with the lines parse_build_log reads."""
    buf = {
        "Extracting CSSVD cocoa positive aef pixels across all years": 0,
        "Extracting Ghana reference-dataset cocoa positives (multi-year)": 113,
        "Extracting COLD-CI cocoa positives (multi-year)": 17,
        "Extracting Ghana reference-dataset land-use negatives (multi-year)": 89,
        "Extracting COLD-CI background negatives (multi-year)": 53,
    }
    if chg.get("drop_buffer"):
        buf.pop("Extracting COLD-CI background negatives (multi-year)")
    lines = ["[10:00:00] Building wide dataset (no cache found) ..."]
    for h, n in buf.items():
        lines += [
            f"[10:00:01] {h} …",
            f"[10:00:02]   spatial holdout: 1/2 tiles, 20% held out, {n} units dropped as buffer (0.1% of train)",
        ]
    lines.append("[10:00:03] Extracting COLD-CI cocoa held-out (multi-year) …")
    lines.append(
        "[10:00:03]   spatial holdout: 1/2 tiles, 20% held out, 17 polygons dropped as buffer (0.0% of train)"
    )
    classes = ("shrubland", "grassland", "cropland", "built-up", "bare/sparse veg", "water")
    held_q = chg.get("held_quota", 62_500)
    for rep in range(2):  # the map-derived draws are logged twice (recorded, replayed)
        for i, c in enumerate(classes):
            lines.append(
                f"[10:01:00]   {c} (class {20 + 10 * i}): 9,000,000 available, quota 250,000, sampled 250,000"
            )
        for i, c in enumerate(classes):
            got = 16_640 if c == "cropland" else held_q
            if rep == 1 and c == "cropland" and chg.get("disagree"):
                got = 16_000
            lines.append(
                f"[10:02:00]   {c} (class {20 + 10 * i}): {got:,} available, quota {held_q:,}, sampled {got:,}"
            )
        lines += [
            "[10:02:01]   forest_bg_holdout: 1 px on a cell edge outside the held-out cells dropped",
            "[10:02:01]   worldcover_bg_holdout: 1 px on a cell edge outside the held-out cells dropped",
        ]
    cap = chg.get("cap", 200_000)
    lines += [
        f"[10:03:00]   store polygon capped before the read: 401,237 -> {cap:,} px (seed 0)"
    ] * 4
    lines.append(
        f"[10:04:00]   Cached wide dataset to /x/{chg.get('cache', cache_key)}.npz (verified)"
    )
    return "\n".join(lines) + "\n"


def _sampling_setup(tmp_path: Path, **change: object) -> tuple[v2.Sources, dict, dict]:
    """Synthetic GS summaries with build_info, GH run configs, build logs and the AOI-sample
    summary for sampling_section."""
    import hashlib

    root = tmp_path / "results"
    gs = {}
    logs: dict[str, object] = {"olmo64": None}
    fp = change.get("scheme", v2._scheme_fingerprint())
    delivered = {"aef": (1_000_000, 938_283), "tessera": (996_609, 925_818)}
    delivered["olmo"] = (1_000_000, 1_000_000)
    adj = {
        "cocoa": SAMPLING_WRS["cocoa"],
        "background": SAMPLING_WRS["background"] | {"ghana_point": 0.0137},
    }
    for p in v2.MAIN3:
        bi = {
            "exclusion_extra_positives": (
                change["excl_tess"]
                if p == "tessera" and "excl_tess" in change
                else change.get("excl", {"drone": 9, "pluto": 1670})
            ),
            "cache_key": f"bin_yrwindow_{p}_v4_cpolyall_cpx3000_scheme{fp}",
            "holdout_params": {"diagnostics": {"n_tiles_combined": 2098, "n_holdout_tiles": 405}},
            "rule_counts": {
                "forest_train_in_heldout_cell_dropped": 0,
                "worldcover_train_in_heldout_cell_dropped": 0,
            },
            "build_config": {
                "coldci_max_px_per_polygon": 3000,
                "cross_source_buffer_m": 100.0,
                "holdout_frac": 0.2,
                "worldcover_classes": change.get("wc_classes", [20, 30, 40, 50, 60, 80]),
                "embedding": p,  # differs per product, not compared
            },
            "n_forest_neg": 1_000_000,
            "n_worldcover_neg": 1_000_000,
            "cross_source_buffer": {
                "per_source": {
                    "forest": {"px_before": delivered[p][0]},
                    "worldcover": {"px_before": delivered[p][1]},
                }
            },
        }
        comp = {
            k: {"pixels_before": 249_999} for k in ("forest_bg_holdout", "worldcover_bg_holdout")
        }
        summary = {
            "models": {},
            "class_drop": {"classes": ["galamsey"], "components": comp},
            "train_class_drop": {"classes": ["galamsey"], "reference_shares_adjusted": adj},
            "train_eval_drop_mismatch": False,
            "holdout_cells_hash": "h",
            "sets": {},
            "build_info": bi,
            "data_paths": {"run_config": f"data/{p}/{SAMPLING_RC[p]}/run_config.json"},
            "reference_shares": {"xgb": {"n_sample": 604_095}},
            "composition": {
                "map_derived": {
                    "n_cells": 340 if p == "olmo" and change.get("md_olmo") else 339,
                    "by_class": {"forest": {"n_units": 1876}, "worldcover": {"n_units": 2644}},
                }
            },
        }
        d = root / "h200_g" / f"GS_{p}"
        d.mkdir(parents=True)
        (d / "rq1_eval_summary.json").write_text(json.dumps(summary))
        gs[p] = v2.RunV2(d, f"GS_{p}", ["galamsey"])
        folder = change.get("rc_folder", {}).get(p, SAMPLING_RC[p])
        rcd = root / "h200_gh" / "runs" / p / folder
        rcd.mkdir(parents=True)
        wrs = SAMPLING_WRS
        if p == "olmo" and "olmo_wrs" in change:
            wrs = change["olmo_wrs"]
        a = adj
        if p == "tessera" and "tess_adj" in change:
            a = change["tess_adj"]
        rc = {
            "weighting_reference_shares": wrs,
            "train_class_drop": {"reference_shares_adjusted": a},
        }
        (rcd / "run_config.json").write_text(json.dumps(rc))
        ops = root / "ops"
        ops.mkdir(exist_ok=True)
        lp = ops / f"c3o_{p}_build.log"
        lchg = change.get("log", {}) if p == "tessera" else {}
        lp.write_text(_build_log(bi["cache_key"], **lchg), encoding="utf-8")
        sha = hashlib.sha256(lp.read_bytes()).hexdigest()
        if p == "olmo" and change.get("bad_sha"):
            sha = "0" * 64
        logs[p] = {"path": str(lp), "sha256": sha}
    aoi = {"partition_overlap": change.get("partition", True), "dropped_overlap": 245_209}
    aoi["n_samples"] = change.get("n_samples", 604_095)
    ap = root / "aoi_sample_aef_2019-2025.json"
    ap.write_text(json.dumps(aoi))
    aoi_entry = {"path": str(ap), "sha256": hashlib.sha256(ap.read_bytes()).hexdigest()}
    gs["olmo64"] = None
    rcs = {
        p: f"h200_gh/runs/{p}/{change.get('rc_folder', {}).get(p, SAMPLING_RC[p])}/run_config.json"
        for p in v2.MAIN3
    } | {"olmo64": None}
    if change.get("no_rc"):
        rcs = dict.fromkeys(v2.PRODUCTS)
    src = v2.Sources(
        write_sources(root, _gs_cfg(), run_configs=rcs, build_logs=logs, aoi_sample_json=aoi_entry),
        None,
        None,
    )
    if change.get("drop_gs_tess"):
        gs["tessera"] = None
    return src, gs, rcs


def test_v2_sampling_macros_equal_run_config_fields(tmp_path: Path) -> None:
    src, gs, _ = _sampling_setup(tmp_path)
    m, out = v2.Macros(), {}
    v2.sampling_section(m, src, gs, out)
    vals = _vals(m)
    assert vals["rqSetupLabelledCells"] == "2,098"  # holdout diagnostics n_tiles_combined
    assert vals["rqSetupExclDroneFields"] == "9"  # exclusion_extra_positives.drone
    assert vals["rqSetupExclPlutoPoints"] == "1,670"  # exclusion_extra_positives.pluto
    # weighting_reference_shares.background.ghana_point of the run config (before the drop)
    assert vals["rqSetupRefShareBeforeDropBackgroundGhanaPoint"] == r"2.3\%"
    assert vals["rqSetupRefShareBeforeDropCocoaGhanaFarm"] == r"30.0\%"
    assert vals["rqSetupNForestDeliveredTess"] == "996,609"
    assert vals["rqSetupNWorldcoverDeliveredAef"] == "938,283"
    assert vals["rqSetupRuleCellEdgeDroppedTrain"] == "0"
    assert vals["rqSetupWcQuotaPerClass"] == "250,000"  # 1,000,000 x 1.5 / 6
    assert vals["rqSetupHoldoutDrawForest"] == "250,000"  # 1,000,000 x 0.2 / 0.8
    assert vals["rqSetupPolygonReadLimitPx"] == "200,000"
    # counts from the build logs (cache names checked) and the AOI-sample summary
    assert vals["rqSetupPolygonsReadLimitedTess"] == "4"
    assert vals["rqSetupRuleWithinBufferDroppedGhanaFarm"] == "113"
    assert vals["rqSetupRuleWithinBufferDroppedColdciBackground"] == "53"
    assert vals["rqSetupRuleCellEdgeDroppedHoldoutWorldcover"] == "1"
    assert vals["rqSetupWcHoldoutQuotaPerClass"] == "62,500"
    assert vals["rqSetupWcHoldoutCroplandSampled"] == "16,640"
    assert vals["rqSetupAoiOverlapDropped"] == "245,209"
    assert m.src_of["rqSetupAoiOverlapDropped"][-1].endswith("aoi_sample_aef_2019-2025.json")
    # every macro names a source; the before-drop shares name the run configs
    assert m.src_of["rqSetupRefShareBeforeDropBackgroundGhanaPoint"][0].endswith("run_config.json")
    assert out["sampling"]["max_px"] == 3000
    tab = v2.sampling_table(out, "%")
    assert r"\label{tab:sampling-details}" in tab
    assert "Drone fields 9, PLUTo points 1,670; CAPRESSA plots: not recorded" in tab
    assert "AEF 1,000,000 / 938,283; TESSERA 996,609 / 925,818" in tab
    assert "249,999 / 249,999 in each product" in tab
    assert "cropland 16,640 of 62,500 (all available), every other class filled" in tab
    assert "Sample pixels dropped in overlaps: 245,209" in tab
    assert "Ghana farms 113" in tab
    assert "Kalischek pixel drop" in tab
    assert "not recorded \\\\" in tab  # no E4 counts given
    out["sampling"]["kal_nodata"] = {"coldci": (1436, 1), "field_sets": (0, 0)}
    assert "COLD-CI: 1,436 pixels, 1 site dropped" in v2.sampling_table(out, "%")
    assert "All (per-polygon limit 3,000)" in v2.rq4_table(out | {"rq4": {}}, "%")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"rc_folder": {"tessera": "yrwindow_other"}}, "was evaluated on"),
        ({"tess_adj": {"cocoa": {}, "background": {}}}, "adjusted reference shares differ"),
        ({"olmo_wrs": {"cocoa": {"coldci": 1.0}, "background": {}}}, "differ across run configs"),
        ({"excl": {"drone": None, "pluto": 1670}}, "drone is None"),
        ({"wc_classes": [20, 30, 40, 50, 60]}, "not the code's"),
        ({"excl_tess": {"drone": 8, "pluto": 1670}}, "build_info differs across GS runs"),
        ({"md_olmo": True}, "map_derived units differs"),
        ({"drop_gs_tess": True}, "run_configs/tessera is given, but GS_tessera"),
        ({"no_rc": True}, "no run config"),
        ({"scheme": "deadbeef"}, "is not scheme"),
        ({"bad_sha": True}, "SHA256"),
        ({"log": {"cache": "bin_other"}}, "not the cache of"),
        ({"log": {"drop_buffer": True}}, "expected all five sources"),
        ({"log": {"disagree": True}}, "disagree"),
        ({"log": {"cap": 100_000}}, "polygons cut to"),
        ({"log": {"held_quota": 60_000}}, "no WorldCover quota line"),
        ({"partition": False}, "tile-overlap partition"),
        ({"n_samples": 1}, "n_samples"),
    ],
)
def test_v2_sampling_refuses(tmp_path: Path, change: dict, match: str) -> None:
    src, gs, _ = _sampling_setup(tmp_path, **change)
    with pytest.raises(v2.ResultError, match=match):
        v2.sampling_section(v2.Macros(), src, gs, {})


def test_v2_sampling_refuses_different_precaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, gs, _ = _sampling_setup(tmp_path)
    monkeypatch.setattr(v2, "_polygon_precap", lambda: {200_000, 100_000})
    with pytest.raises(v2.ResultError, match="pre-cap"):
        v2.sampling_section(v2.Macros(), src, gs, {})


def _seam_setup(
    tmp_path: Path, maps: str = "data/maps/olmo_gh/window_2023-2025", n: int = 2
) -> v2.Sources:
    root = tmp_path / "results"
    root.mkdir(parents=True)
    d = root / "olmo_gh_o4" / "window_2023-2025"
    d.mkdir(parents=True)
    doc = {"maps": maps, "summary": {"n_tiles": n, "seam_px_share": 0.0019612}, "tiles": [{}, {}]}
    (d / "o4_report.json").write_text(json.dumps(doc))
    maps_cfg = {"jobs": {"aef": None, "tessera": "tessera_gh", "olmo": "olmo_gh"}}
    rel = "olmo_gh_o4/window_2023-2025/o4_report.json"
    return v2.Sources(write_sources(root, {}, maps=maps_cfg, seam_fix=rel), None, None)


def test_v2_seam_share_equals_report(tmp_path: Path) -> None:
    m = v2.Macros()
    v2.seam_section(m, _seam_setup(tmp_path))
    assert _vals(m)[f"rqMapOlmo{W2}SeamPxShare"] == r"0.2\%"  # summary.seam_px_share


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"maps": "data/maps/olmo_gh/window_2019-2021"}, "not the map job"),
        ({"n": 3}, "n_tiles"),
    ],
)
def test_v2_seam_refuses(tmp_path: Path, kw: dict, match: str) -> None:
    with pytest.raises(v2.ResultError, match=match):
        v2.seam_section(v2.Macros(), _seam_setup(tmp_path, **kw))


def _margin_setup(tmp_path: Path, **change: object) -> v2.Sources:
    root = tmp_path / "results"
    d = root / "O4_margin"
    d.mkdir(parents=True)
    years = {
        str(y): {"n_windows": 10, "n_without_margin": 0, "n_with_margin": 10}
        for y in range(2019, 2026)
    }
    years["2024"] = {"n_windows": 10, "n_without_margin": 7, "n_with_margin": 3}
    years["2025"] = {"n_windows": 10, "n_without_margin": 10, "n_with_margin": 0}
    years.update(change.get("years", {}))  # type: ignore[arg-type]
    doc = {
        "source": change.get("source", v2.OLMO_SOURCE),
        "selection": {
            "set": change.get("set", "tile_union"),
            "n_tile_entries": 44,
            "n_tiles_distinct": change.get("distinct", 43),
        },
        "years": years,
        "provenance": {"parquets": {y: {"sha256": "ab"} for y in years}},
    }
    (d / "o4_margin_counts.json").write_text(json.dumps(doc))
    rel = "O4_margin/o4_margin_counts.json"
    return v2.Sources(write_sources(root, {}, seam_margin=rel), None, None)


def test_v2_margin_macros_from_counts(tmp_path: Path) -> None:
    m = v2.Macros()
    v2.margin_section(m, _margin_setup(tmp_path))
    vals = _vals(m)
    assert vals["rqMapOlmoMarginNWindows"] == "10"
    assert vals["rqMapOlmoMarginShareNoneTwentyFour"] == r"70\%"  # 7 of 10, from the counts
    assert vals["rqMapOlmoMarginNNoneTwentyFive"] == "10"
    assert "rqMapOlmoMarginNWithTwentyFive" not in vals  # always 0 (guard), no macro


def test_v2_margin_absent_is_na(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    m = v2.Macros()
    v2.margin_section(m, v2.Sources(write_sources(root, {}), None, None))
    assert _vals(m)["rqMapOlmoMarginShareNoneTwentyFour"] == v2.NA


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"source": "s3://elsewhere/"}, "is not"),
        ({"distinct": 44}, "tile duplicates"),
        ({"set": "bbox"}, "not tile_union"),
        (
            {"years": {"2025": {"n_windows": 10, "n_without_margin": 9, "n_with_margin": 1}}},
            "none",
        ),
        (
            {"years": {"2021": {"n_windows": 10, "n_without_margin": 1, "n_with_margin": 9}}},
            "Limitations",
        ),
        (
            {"years": {"2024": {"n_windows": 10, "n_without_margin": 7, "n_with_margin": 2}}},
            "!= n_windows",
        ),
        (
            {"years": {"2025": {"n_windows": 11, "n_without_margin": 11, "n_with_margin": 0}}},
            "other years",
        ),
    ],
)
def test_v2_margin_refuses(tmp_path: Path, change: dict, match: str) -> None:
    with pytest.raises(v2.ResultError, match=match):
        v2.margin_section(v2.Macros(), _margin_setup(tmp_path, **change))


def test_v2_cost_orlowski_models_from_c1_not_cost_json(tmp_path: Path) -> None:
    # the cost.json fixture holds the old 25; the macro must come from c1_cost_table (20)
    _, src = _cost_setup(tmp_path)
    m = v2.Macros()
    v2.cost_section(m, src, {})
    assert _vals(m)["rqCostOrlowskiModels"] == "20"  # 4 inputs x 5 (pp. 13-14)
    assert m.src_of["rqCostOrlowskiModels"] == ["scripts/c1_cost_table.py"]


def _rq3_cls_out(v2_root: Path, tmp_path: Path) -> dict:
    gh, _ = write_gh_gt4(v2_root)
    xg = write_xg(v2_root)
    f = v2_root / xg["aef"] / "x2_result.json"
    doc = json.loads(f.read_text())
    comp = {"n_units": 1226, "n_cells": 98, "by_class": {}}
    comp["by_class"] = {
        c: {"n_units": n} for c, n in zip(v2.RQ3_CLASSES, (677, 299, 250), strict=True)
    }
    for c in doc["configs"].values():
        for w in c["windows"].values():
            w["sets"]["ghana"]["summary"]["composition"] = comp
    f.write_text(json.dumps(doc))
    src, m, out, _gs, ghr = _gh_section(v2_root, gh, rq3=xg)
    v2.rq3_section(m, src, ghr, out, tmp_path)
    return out


def test_v2_rq3_classes_table(v2_root: Path, tmp_path: Path) -> None:
    out = _rq3_cls_out(v2_root, tmp_path)
    tab = v2.rq3_classes_table(out, "%")
    assert r"\label{tab:v2-rq3-classes}" in tab
    assert r"AEF & C\^ote d'Ivoire only & 10 {\tiny[" in tab  # rqThreeAefCivXgb...ClsOilPalmMa
    assert "TESSERA & C\\^ote d'Ivoire only & n/a" in tab
    assert "AEF 677 oil palm, 299 rubber, 250 open or degraded forest sites in 54 blocks" in tab


def test_v2_rq3_classes_table_refuses_different_sites(v2_root: Path, tmp_path: Path) -> None:
    out = _rq3_cls_out(v2_root, tmp_path)
    key = next(k for k in out["rq3_cls_sm"] if k[1] == "ghana")
    sm, s_ = out["rq3_cls_sm"][key]
    out["rq3_cls_sm"][key] = (sm | {"composition": sm["composition"] | {"n_units": 1}}, s_)
    with pytest.raises(v2.ResultError, match="test sites differ"):
        v2.rq3_classes_table(out, "%")
