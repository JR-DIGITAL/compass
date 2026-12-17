"""RQ1 result files (experiments.yaml T1, T2, T4 input, T5) from a finished sweep run.

Infrastructure item I9: scores the models an aef_yearwindow_sweep.py run saved on its
held-out units with compass_eval (polygon rows, composition, paired cluster bootstrap),
with no retraining. The run folder and the dataset cache are only read.

Inputs
------
--run      sweep run folder: model_<key>.joblib + model_<key>.meta.json per head (concat
           window models and, with --pooled, the single-year models), metrics.json (the
           own t* per model: windows[key]["threshold"], pooled[key]["threshold"]) and
           run_config.json (locates the cache).
--cache    dataset cache .npz (default: located like aef_window_eval.resolve_cache). It
           must carry the unit keys of I1/I7: for every held-out set <set> the arrays
           <set> (N, n_years, 64), <set>_groups, <set>_units and <set>_sources; a cache
           built before them stops the script with a message.
--aoi-sample  optional .npz for the matched-area operating point (T2), either
           * probability samples, one key per model and input: "<config_key>__<input_key>"
             (float probabilities, or uint8 P x 100 with nodata 255), or
           * an embedding sample: "embeddings" (M, n_years, 64) and "years"; every model is
             then applied to it here. Rows that are all zero in any year are dropped
             once, so every year, head and window sees the same pixels.
           Without it the matched-area operating point is skipped and the outputs say so.
--reference-share-from  rq1_eval_summary.json of the run that holds the 2019-2021 window
           models (B1): its "reference_shares" (per head) are the matched-area reference
           for a run without them, e.g. the ceiling run (T4, --windows 2023-2025). The
           AOI sample (sha256) and the map grid must be the same, else the script stops.
           Without it the reference is taken automatically from this run's concat model
           of the same head on protocol.training_window; a model with no reference gets
           no matched-area row and no T2 tag.
--reference-share  fixed per-head matched-area reference shares, "xgb=0.316,lr=0.35",
           e.g. one share for every product of a cross-product comparison (review
           2026-11-01: each product's own share puts the products at different mapped
           areas). It replaces this run's own share and --reference-share-from for the
           listed heads; this run's own share is still recorded under
           "own_reference_shares".
--map-dtype  uint8 (default) or float32: the maps the matched-area threshold is applied
           to. C2 writes uint8 P x 100 (floor), so by default every threshold applied to
           the AOI sample (t* for the mapped share, the reference share, the matched-area
           search) lies on the 0.01 grid; recorded as "threshold_quantised".
--allow-skipped-sets  without it, an evaluation set skipped because its group keys do not
           end in an H3 cell stops the script (a warning lists every such set either way).
--no-unit-tables  skip the per-unit tables (see Outputs).
--units-from  a units_*.parquet file, or a directory whose units_*.parquet are read (union
           of unit_id; every head and input holds the same units): every held-out pixel of a
           unit not listed is dropped after loading, e.g. AEF on the units of the TESSERA
           run. Several paths: the intersection of their unit_id lists (units kept by every
           product, e.g. --units-from data/results/R_tessera data/results/R_olmo). Counts, path and the sha256 of the sorted unit_id list are recorded under
           "units_restriction"; a component left empty is dropped (its sets skipped as
           "no held-out pixels"). Not with --check.
--drop-classes  comma list of held-out classes (the names below, e.g. "galamsey",
           case-insensitive) whose units are dropped from every component before the sets,
           the draws (their fingerprint follows the reduced cells), the thresholds on the
           sets and the per-class and unit tables. Applied before --units-from. Recorded
           as data_paths "drop_classes" and, with the counts, as "class_drop" (the run's
           own --drop-train-classes is copied as "train_class_drop", None without one, and
           "train_eval_drop_mismatch" is true when the two lists differ); p_aef_tessera.py,
           p_robust.py and seed_spread.py refuse to pair two outputs whose eval or training
           lists differ. A class held by no
           held-out unit, and "cocoa", are refused. Not with --check (metrics.json is
           computed on the whole held-out set; run --check without it).
--cost-log  cost_log.json with the I8 predict stages for map_head_rule (default:
           <run>/cost_log.json, else the <out>/cost_log.json this script writes).

Evaluation sets (one paired Draws each, `--bootstrap` replicates from `--seed`, made once
and reused for every head, input and operating point)
    field_sets   Ghana farms + Ghana other-land-use points + CSSVD held-out plots
    ghana        Ghana farms + points (the map-head rule's set)
    cssvd        CSSVD held-out plots only (positives only; unit mean is its primary row)
    coldci       the COLD-CI set (cocoa + background, circular by construction)
    map_derived  forest_bg_holdout + worldcover_bg_holdout, if the cache has them
                 (with 'forest_bg_holdout_forty_class', scheme v4, its "forest_forty_class"
                 block adds the pixel FPR on the forest block per ForTy 2020 class,
                 primary and naturally regenerating, at every operating point)
A set with fewer than 20 cells is flagged "small_set": its unit rows also carry Wilson
intervals (compass_eval.wilson_interval) and the text summary marks it "reported, not
compared" (experiments.yaml intervals.small_sets).
A set is built from the held-out arrays that exist and are non-empty. Classes: cocoa
for every positive, the Ghana point CLASS from unit_attrs_json as a snake-case name
("oil_palm", "rubber", "open_degraded_forest", "galamsey"), "background" for COLD-CI
background, the source tag ("forest", "worldcover") for map-derived background. The
bootstrap cluster is the H3 cell, the trailing token of the group key (as
aef_window_eval.h3_cell_ids); a set whose keys do not end in a valid H3 cell is skipped,
listed under "skipped_sets" and "skipped_non_h3", and stops the script unless
--allow-skipped-sets is given.

Unit rows: unit_vote (majority vote, ties not cocoa) is the primary row for polygons;
for point units (source ghana_point, 1-4 pixels, review B7) and CSSVD plots (spec
cssvd_plots.unit) the unit mean is primary. Sets holding such units get a
"unit_primary" row (unit mean for those sources, vote for the rest; primary_level in
every row), unit_vote stays as the secondary row. The composition prints n_pixels per
unit (min, median, max) per source.

Evaluation inputs per model (probabilities predicted once per input and held-out array)
    concat window model   window_<a>-<b>: every run of len(train window) consecutive
                          cached years (or --windows), the training window always;
                          single_year_x<n>_<y>: year y repeated n times (T5 probe,
                          out of distribution)
    pooled single-year    pooled_<y>: every cached year
Operating points: own_t_star (metrics.json) and matched_area: the threshold whose mapped
share on the AOI sample equals the reference share, i.e. the share of the same head's
concat model on its training window at its own t* (experiments.yaml
protocol.matched_area.reference_share), via compass_eval.threshold_for_share.
Deltas: compass_eval.paired_delta of every input against the reference input of the same
model (concat: the training window, so its own delta is zero; pooled: the last training
year). "unseen_years" counts the input years outside the training window.
Head versus head (review F4): for models of the same mode and training window, every
pair of heads on the same set and input, on the same draws: "delta_vs_head/<other>"
(this head minus the other) in the summary rows and head_comparison.json. Only the
replicate arrays are kept across models (compass_eval.slim_evaluation), not the
probabilities. map_head_rule (experiments.yaml protocol.map_head_rule) is then applied
and written to map_head_rule.json; it can also be run alone on a finished summary:
    uv run python scripts/rq1_eval.py map-head --summary <out>/rq1_eval_summary.json

Outputs under --out
    <config_key>/<input_key>.json   one per model and input, compass_eval.write_result
                                    (provenance, sorted keys); per set the full
                                    compass_eval summary and "delta_vs_reference"
    rq1_eval_summary.json           table-ready numbers: sets/<set>/composition and
                                    sets/<set>/rows/<config_key>/<input_key>
    rq1_eval_summary.txt            plain-text tables like aef_window_eval's
    head_comparison.json            paired head-versus-head deltas per group, set, input
    map_head_rule.json              the map head and the interval it rests on
    cost_log.json                   compass_cost.CostLog of the held-out prediction: one
                                    stage "predict_<head>" per model and input (counters
                                    n_pixels, n_dims, head, config_key, input_key)
    units_<config_key>_<input_key>.parquet  one row per held-out unit (every component):
                                    unit_id, source, cls, y, cell, n_pixels, mean_prob,
                                    vote and n_above at own t* (and matched area),
                                    primary call, area_ha from unit_attrs_json; CSV with
                                    a log line when no parquet engine is installed
Every result JSON carries aef_manifest_hash (the manifest's internal "manifest_hash",
the value aoi_sample.py and the spec use), holdout_cells_hash, training_seed,
build_info (run_config.json, else the cache's build_info_json), the run_config path
and the cache's size and mtime.
Experiment tags per file: T1 (window models on windows, single-year models on years),
T2 (when the matched-area point is present), T4 (a window model trained on
protocol.ceiling_window), T5 (the x<n> probe).

--check recomputes the pixel AUROC/AUPRC/F1/P/R of every concat model's training and
shifted window (and every pooled model's per-year scores) and compares them with
metrics.json (tolerance 1e-5); a mismatch exits non-zero after the files are written.

Memory: each held-out array is opened once as a read-only memory map of the cache (loaded
only when the member is compressed) and sliced in --chunk row blocks for prediction; only the per-pixel
probabilities (float64) of the current input are kept.

Usage:
    uv run python scripts/rq1_eval.py --run <run> --out data/results/T1_aef
    uv run python scripts/rq1_eval.py --run <run> --out <dir> --aoi-sample <npz> --check
    uv run python scripts/rq1_eval.py --run <run> --out <dir> --heads lr,xgb --windows 2023-2025
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aef_window_eval as awe
import compass_common as cc
import compass_cost
import compass_eval as ce
import h3
import numpy as np
import yaml
from compass_models import load_model
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sweep = awe.sweep
cm = awe.cm
_log = awe._log

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPEC = REPO_ROOT / "experiments.yaml"
OPS = ("own_t_star", "matched_area")
CHECK_TOL = awe.CHECK_TOL

# Held-out arrays of the cache: key -> label (1 cocoa, 0 background).
COMPONENTS = {
    "ghana_cocoa_holdout": 1,
    "ghana_bg_holdout": 0,
    "cssvd_cocoa_holdout": 1,
    "coldci_cocoa_holdout": 1,
    "coldci_bg_holdout": 0,
    "forest_bg_holdout": 0,
    "worldcover_bg_holdout": 0,
}
# Evaluation set -> (table block, component keys).
SETS = {
    "field_sets": (
        "field sets",
        ("ghana_cocoa_holdout", "ghana_bg_holdout", "cssvd_cocoa_holdout"),
    ),
    "ghana": ("field sets", ("ghana_cocoa_holdout", "ghana_bg_holdout")),
    "cssvd": ("field sets", ("cssvd_cocoa_holdout",)),
    "coldci": ("COLD-CI set", ("coldci_cocoa_holdout", "coldci_bg_holdout")),
    "map_derived": ("map-derived", ("forest_bg_holdout", "worldcover_bg_holdout")),
}
UNIT_FIELDS = ("groups", "units", "sources")
# Sources whose units are called by their mean probability in the primary row.
MEAN_PRIMARY_SOURCES = ("ghana_point", "cssvd")
POINT_SOURCES = ("ghana_point",)
SMALL_SET_CELLS = 20
HEAD_ORDER = tuple(cm.MODEL_KEYS)
MAP_GRID = 0.01  # uint8 P x 100 maps
# ForTy 2020 argmax class per held-out forest pixel ('forest_bg_holdout_forty_class',
# scheme v4 caches): code -> name. Other codes (-1: no class stored) are not reported.
FORTY_COMPONENT = "forest_bg_holdout"
FORTY_CLASS_NAMES = {0: "primary", 1: "naturally_regenerating"}


# --------------------------------------------------------------------------------------
# CLI and spec
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RQ1 result files from a sweep run (no retraining)")
    p.add_argument("--run", required=True, type=Path, help="sweep run folder (read only)")
    p.add_argument("--out", required=True, type=Path, help="output directory")
    p.add_argument("--cache", type=Path, default=None, help="dataset cache .npz")
    p.add_argument("--aoi-sample", type=Path, default=None, help="AOI sample .npz (matched area)")
    p.add_argument("--heads", default=None, help="comma subset of " + ",".join(cm.MODEL_KEYS))
    p.add_argument(
        "--windows",
        default=None,
        help="comma list of 'a-b' windows for the concat models (default: every window of "
        "the model's length in the cached years; the training window is always scored)",
    )
    p.add_argument("--bootstrap", type=int, default=2000, help="replicates (default 2000)")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    p.add_argument("--chunk", type=int, default=262_144, help="rows per predict_proba call")
    p.add_argument("--check", action="store_true", help="reproduce metrics.json (tol 1e-5)")
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="experiments.yaml")
    p.add_argument(
        "--aef-manifest",
        type=Path,
        default=None,
        help="AEF manifest to hash (default: experiments.yaml provenance.aef_manifest)",
    )
    p.add_argument(
        "--holdout-cells",
        type=Path,
        default=None,
        help="holdout_cells.json to hash (default: <run>/holdout_cells.json, else "
        "experiments.yaml provenance.holdout_cells)",
    )
    p.add_argument(
        "--reference-share-from",
        type=Path,
        default=None,
        help="rq1_eval_summary.json whose per-head reference_shares (the 2019-2021 window "
        "share at own t*) set the matched-area reference, e.g. for the ceiling run (T4)",
    )
    p.add_argument(
        "--reference-share",
        default=None,
        help='fixed per-head matched-area reference shares, "xgb=0.316,lr=0.35" (replaces '
        "this run's own share and --reference-share-from for those heads)",
    )
    p.add_argument(
        "--map-dtype",
        choices=("uint8", "float32"),
        default="uint8",
        help="dtype of the maps the matched-area threshold is applied to; uint8 puts every "
        "AOI threshold on the 0.01 grid (default uint8)",
    )
    p.add_argument(
        "--allow-skipped-sets",
        action="store_true",
        help="go on when an evaluation set is skipped for group keys that are not H3 cells",
    )
    p.add_argument("--no-unit-tables", action="store_true", help="skip units_*.parquet")
    p.add_argument(
        "--units-from",
        type=Path,
        nargs="+",
        default=None,
        help="units_*.parquet file, or a directory of them (union of unit_id): keep only "
        "the held-out pixels of those units; several paths: their intersection (not with "
        "--check)",
    )
    p.add_argument(
        "--drop-classes",
        default=None,
        help="comma list of held-out classes (e.g. galamsey) whose units are dropped from "
        "every set before metrics and draws (not with --check)",
    )
    p.add_argument(
        "--cost-log",
        type=Path,
        default=None,
        help="cost_log.json for map_head_rule (default <run>/cost_log.json, else <out>/)",
    )
    return p.parse_args(argv)


def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text())
    if "version" not in spec:
        raise SystemExit(f"{path} has no 'version'")
    return spec


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest_hash(path: Path | None) -> str | None:
    """The AEF manifest's internal "manifest_hash" (what aoi_sample.py and the spec use);
    None when the file is absent or has no such field."""
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text()).get("manifest_hash")
    except (json.JSONDecodeError, AttributeError):
        return None


def file_stat(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    st = path.stat()
    return {
        "size_bytes": st.st_size,
        "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(st.st_mtime)),
    }


def window_range(pair: list[int]) -> list[int]:
    return list(range(int(pair[0]), int(pair[-1]) + 1))


def window_name(w: list[int] | tuple[int, ...]) -> str:
    return f"{w[0]}-{w[-1]}"


# --------------------------------------------------------------------------------------
# Cache: held-out arrays and evaluation sets
# --------------------------------------------------------------------------------------
# 'Open/Degraded Forest' -> 'open_degraded_forest' (shared with the sweep's class drop).
class_slug = cc.class_slug


def pixel_classes(
    units: np.ndarray, sources: np.ndarray, label: int, point_cls: dict
) -> np.ndarray:
    """Class name per pixel (see the module docstring), computed per unique unit."""
    if label == 1:
        return np.full(len(units), ce.COCOA, dtype=object)
    uniq, inv = np.unique(np.asarray(units).astype(str), return_inverse=True)
    first = np.zeros(len(uniq), dtype=np.int64)
    first[inv[::-1]] = np.arange(len(units))[::-1]
    src = np.asarray(sources).astype(str)[first]
    names = []
    for u, s in zip(uniq.tolist(), src.tolist(), strict=True):
        if s == "ghana_point":
            names.append(class_slug(point_cls.get(u) or "ghana_point"))
        elif s == "coldci":
            names.append(ce.BACKGROUND)
        else:
            names.append(s)
    return np.asarray(names, dtype=object)[inv]


@dataclass
class Holdout:
    """The held-out arrays of the cache that exist and are non-empty."""

    X: dict[str, np.ndarray]
    meta: dict[str, dict[str, np.ndarray]]  # key -> units, sources, cells, cls
    years: list[int]
    nodata_rows: dict[str, dict[str, int]] = field(default_factory=dict)
    area_ha: dict[str, float | None] = field(default_factory=dict)  # unit_attrs_json
    build_info: dict[str, Any] | None = None  # the cache's build_info_json


def load_holdout(cache: Path, years: list[int], chunk: int) -> Holdout:
    with np.load(cache, allow_pickle=True) as z:
        files = set(z.files)
        if not any(k in files for k in COMPONENTS):
            raise SystemExit(f"{cache} holds none of the held-out arrays {list(COMPONENTS)}")
        missing = [
            f"{k}_{f}"
            for k in COMPONENTS
            if k in files
            for f in UNIT_FIELDS
            if f"{k}_{f}" not in files
        ]
        if missing:
            raise SystemExit(
                f"dataset cache {cache} lacks the unit keys {missing} (built before I1/I7); "
                "rebuild it with the current aef_yearwindow_sweep.py for polygon-level metrics"
            )
        point_cls: dict[str, Any] = {}
        area_ha: dict[str, float | None] = {}
        if "unit_attrs_json" in files:
            for rec in json.loads(str(np.asarray(z["unit_attrs_json"]).item())):
                if "CLASS" in rec:
                    point_cls[rec["unit_id"]] = rec["CLASS"]
                if "area_ha" in rec:
                    area_ha[rec["unit_id"]] = rec["area_ha"]
        build_info = None
        if "build_info_json" in files:
            build_info = json.loads(str(np.asarray(z["build_info_json"]).item()))
        X: dict[str, np.ndarray] = {}
        meta: dict[str, dict[str, np.ndarray]] = {}
        for k, label in COMPONENTS.items():
            if k not in files:
                continue
            mm = cc.npz_member_memmap(cache, k)  # read-only map; predictions read row chunks
            arr = mm if mm is not None else z[k]
            if len(arr) == 0:
                continue
            if arr.ndim != 3 or arr.shape[1] != len(years):
                raise SystemExit(f"{k} has shape {arr.shape}, expected (N, {len(years)}, D)")
            units, sources, groups = (z[f"{k}_{f}"] for f in ("units", "sources", "groups"))
            if not len(units) == len(sources) == len(groups) == len(arr):
                raise SystemExit(f"{k}: units/sources/groups out of step with the array")
            X[k] = arr
            meta[k] = {
                "units": units,
                "sources": sources,
                "cells": awe.h3_cell_ids(groups),
                "cls": pixel_classes(units, sources, label, point_cls),
            }
            fc_key = f"{k}_forty_class"
            if k == FORTY_COMPONENT and fc_key in files:
                fc = np.asarray(z[fc_key]).astype(np.int8)
                if len(fc) != len(arr):
                    raise SystemExit(f"{fc_key} out of step with {k}")
                meta[k]["forty_class"] = fc
    hold = Holdout(X=X, meta=meta, years=years, area_ha=area_ha, build_info=build_info)
    for k, arr in X.items():  # all-zero rows = AEF nodata; counted, not dropped
        hold.nodata_rows[k] = nodata_counts(arr, years, chunk)
    return hold


def nodata_counts(arr: np.ndarray, years: list[int], chunk: int) -> dict[str, int]:
    n0 = np.zeros(len(years), dtype=np.int64)
    for s in range(0, len(arr), chunk):
        n0 += np.all(arr[s : s + chunk] == 0, axis=2).sum(axis=0)
    return {str(y): int(v) for y, v in zip(years, n0, strict=True)}


def read_unit_ids(path: Path) -> tuple[np.ndarray, list[str]]:
    """Sorted unique unit_id of one units_*.parquet, or the union over every
    units_*.parquet in a directory; and the files read."""
    import pandas as pd

    files = sorted(path.glob("units_*.parquet")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"--units-from: no units_*.parquet in {path}")
    ids = []
    for f in files:
        s = pd.read_parquet(f, columns=["unit_id"])["unit_id"]
        if s.isna().any():
            raise SystemExit(f"--units-from: {f} has empty unit_id values")
        ids.append(s.astype(str).to_numpy().astype(str))
    return np.unique(np.concatenate(ids)), [str(f) for f in files]


def read_unit_ids_all(paths: list[Path]) -> tuple[np.ndarray, list[str]]:
    """read_unit_ids for each path, intersected: the units every listed run kept."""
    keep, files = read_unit_ids(paths[0])
    for path in paths[1:]:
        ids, f = read_unit_ids(path)
        keep = np.intersect1d(keep, ids)
        files += f
    return keep, files


def parse_reference_share(text: str | None) -> dict[str, float]:
    """'xgb=0.316,lr=0.35' -> {'xgb': 0.316, 'lr': 0.35}; shares in (0, 1)."""
    out: dict[str, float] = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        head, sep, val = part.partition("=")
        try:
            share = float(val)
        except ValueError:
            share = float("nan")
        if not sep or not head.strip() or not 0.0 < share < 1.0:
            raise SystemExit(
                f"--reference-share: cannot read {part!r} (want head=share, 0<share<1)"
            )
        out[head.strip()] = share
    return out


def restrict_units(hold: Holdout, keep: np.ndarray, chunk: int) -> dict[str, dict[str, int]]:
    """Drop every held-out pixel whose unit_id is not in `keep` (in place). A component
    left empty is dropped as load_holdout drops an empty array. Returns the counts."""
    # A str array, never object: np.isin falls back to one pass over the pixels per kept
    # unit when either side is object dtype (hours on COLD-CI), and sorts otherwise.
    keep = np.asarray(keep, dtype=str)
    return filter_pixels(
        hold, {k: np.isin(m["units"].astype(str), keep) for k, m in hold.meta.items()}, chunk
    )


def parse_drop_classes(text: str | None) -> list[str]:
    """'Galamsey, oil palm' -> ['galamsey', 'oil_palm'] (class_slug, sorted, unique)."""
    out = sorted({class_slug(c) for c in (text or "").split(",") if c.strip()})
    if text is not None and not out:
        raise SystemExit("--drop-classes: give at least one class")
    if ce.COCOA in out:
        raise SystemExit("--drop-classes: 'cocoa' would drop every positive")
    return out


def class_drop_masks(hold: Holdout, classes: list[str]) -> dict[str, np.ndarray]:
    """Keep mask per held-out component: False on the pixels whose class is in `classes`.
    Refuses a class no held-out pixel has. Scripts that hold per-pixel arrays next to the
    Holdout (coordinates, Kalischek values) filter them with the same masks."""
    held = set()
    for m in hold.meta.values():
        held |= set(np.unique(m["cls"].astype(str)).tolist())
    unknown = sorted(set(classes) - held)
    if unknown:
        raise SystemExit(f"--drop-classes: {unknown} not among the held-out classes {sorted(held)}")
    return {k: ~np.isin(m["cls"].astype(str), classes) for k, m in hold.meta.items()}


def drop_classes(hold: Holdout, classes: list[str], chunk: int) -> dict[str, Any]:
    """Drop every held-out pixel whose class is in `classes` (in place, every component).
    Refuses a class no held-out pixel has. Returns the classes, units dropped per class
    and the per-component counts."""
    masks = class_drop_masks(hold, classes)
    per_class = {
        c: int(
            sum(
                np.unique(m["units"][m["cls"].astype(str) == c].astype(str)).size
                for m in hold.meta.values()
            )
        )
        for c in classes
    }
    return {
        "classes": classes,
        "units_dropped": per_class,
        "components": filter_pixels(hold, masks, chunk),
    }


def filter_pixels(
    hold: Holdout, masks: dict[str, np.ndarray], chunk: int
) -> dict[str, dict[str, int]]:
    """Keep the pixels of each component where its mask is True (in place). A component
    left empty is dropped as load_holdout drops an empty array. Returns the counts."""
    counts: dict[str, dict[str, int]] = {}
    for k in list(hold.X):
        m = hold.meta[k]
        units = m["units"].astype(str)
        mask = masks[k]
        c = {
            "units_before": int(np.unique(units).size),
            "units_after": int(np.unique(units[mask]).size),
            "pixels_before": int(mask.size),
            "pixels_after": int(mask.sum()),
        }
        counts[k] = c
        _log(
            f"  {k}: {c['units_before']:,} -> {c['units_after']:,} units, "
            f"{c['pixels_before']:,} -> {c['pixels_after']:,} px"
        )
        if not mask.any():
            del hold.X[k], hold.meta[k], hold.nodata_rows[k]
            continue
        if mask.all():
            continue
        hold.X[k] = hold.X[k][mask]
        hold.meta[k] = {f: v[mask] for f, v in m.items()}
        hold.nodata_rows[k] = nodata_counts(hold.X[k], hold.years, chunk)
    return counts


# --------------------------------------------------------------------------------------
# Shared by the downstream scripts that re-score or read an rq1_eval output (E4, T3, T7,
# Kalischek band and share checks, young-farm trajectory, X5, E2)
# --------------------------------------------------------------------------------------
def results_data_paths(results: Path) -> dict[str, Any]:
    """data_paths of an rq1_eval output folder (from its rq1_eval_summary.json)."""
    path = Path(results) / "rq1_eval_summary.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: --results must be an rq1_eval output folder")
    return json.loads(path.read_text()).get("data_paths") or {}


def check_results_run(results: Path, run: Path) -> dict[str, Any]:
    """Refuse an rq1_eval output made from another run folder than `run` (compared by
    folder name: the output records the path on the host it ran on). Returns its
    data_paths."""
    dp = results_data_paths(results)
    if not dp.get("run"):
        raise SystemExit(f"{results}: data_paths records no run; cannot check it is of {run}")
    if Path(dp["run"]).name != Path(run).name:
        raise SystemExit(
            f"{results} was evaluated on the run {dp['run']}, not on --run {run}; give the "
            "rq1_eval output of this run"
        )
    return dp


def check_results_drop(
    results: Path, dropped: list[str], run: Path | None = None
) -> dict[str, Any]:
    """Refuse a downstream analysis whose held-out units cannot match the rq1_eval output
    it reproduces or reads: the output was made with other --drop-classes than `dropped`
    (pass the same list), on a --units-from restriction (use the product's own-unit
    output), or, with `run`, from another run folder (compared by folder name, since the
    output records the path on the host it ran on). Returns the output's data_paths."""
    dp = check_results_run(results, run) if run is not None else results_data_paths(results)
    have = sorted(dp.get("drop_classes") or [])
    if have != sorted(dropped):
        raise SystemExit(
            f"{results} was evaluated with --drop-classes {','.join(have) or '(none)'}, this "
            f"run drops {','.join(dropped) or '(none)'}: pass "
            + (f"--drop-classes {','.join(have)}" if have else "no --drop-classes")
            + " so the units and bootstrap draws match"
        )
    if dp.get("units_from"):
        raise SystemExit(
            f"{results} was evaluated on --units-from {dp['units_from']}; give the "
            "product's own-unit rq1_eval output (GH_<product>, not GS_<product>)"
        )
    return dp


def resolve_holdout_cells(
    run: Path, results: Path, given: Path | None = None, spec: dict | None = None
) -> Path:
    """The holdout_cells.json of a run for a downstream script, as rq1_eval resolves it:
    --holdout-cells, else <run>/holdout_cells.json, else the run_config's
    holdout_cells_path, else the rq1_eval output's data_paths.holdout_cells, else the
    spec's provenance.holdout_cells (paths of other hosts through remap_path). The file's
    sha256 must equal the output's holdout_cells_hash and the run_config's
    holdout_cells_sha256 where they are recorded."""
    import compass_common as cc

    run_cfg_path = Path(run) / "run_config.json"
    run_cfg = json.loads(run_cfg_path.read_text()) if run_cfg_path.is_file() else {}
    summary = json.loads((Path(results) / "rq1_eval_summary.json").read_text())
    dp = summary.get("data_paths") or {}
    prov = (spec or {}).get("provenance", {})
    cands = [
        given,
        Path(run) / "holdout_cells.json",
        run_cfg.get("holdout_cells_path"),
        dp.get("holdout_cells"),
        REPO_ROOT / prov["holdout_cells"] if prov.get("holdout_cells") else None,
    ]
    path = None
    for c in cands:
        if c is None:
            continue
        p = cc.remap_path(c)
        if p is not None and p.is_file():
            path = p
            break
        if c is given:
            raise SystemExit(f"--holdout-cells {given} not found")
    if path is None:
        raise SystemExit(
            f"no holdout_cells.json for {run} (tried {[str(c) for c in cands if c]}); "
            "give --holdout-cells"
        )
    sha = file_sha256(path)
    for what, want in (
        (f"{results} holdout_cells_hash", summary.get("holdout_cells_hash")),
        (f"{run_cfg_path} holdout_cells_sha256", run_cfg.get("holdout_cells_sha256")),
    ):
        if want and want != sha:
            raise SystemExit(f"{path}: sha256 {sha[:12]} differs from {what} {want[:12]}")
    return path


def find_model(run: Path, head: str, mode: str, train_years: list[int]) -> dict:
    """The one saved model of `head` and `mode` ('concat' window model or 'pooled'
    single-year model) trained on `train_years`, with its joblib on disk."""
    found = [
        m
        for m in awe.discover_models(Path(run), {head})
        if m["mode"] == mode and [int(y) for y in m["years"]] == list(train_years)
    ]
    if len(found) != 1:
        raise SystemExit(
            f"{run}: expected one {mode} {head} model on {list(train_years)}, found "
            f"{len(found)} ({[m['config_key'] for m in found]})"
        )
    if not Path(found[0]["path"]).is_file():
        raise SystemExit(
            f"{found[0]['path']} missing (a merged run folder without this head's joblib?); "
            "choose other --heads or copy the model in"
        )
    return found[0]


def parse_heads(text: str) -> list[str]:
    """'xgb,lr' -> ['xgb', 'lr'] (order kept, unique); refuses heads outside MODEL_KEYS."""
    heads = list(dict.fromkeys(h.strip() for h in (text or "").split(",") if h.strip()))
    if not heads or not set(heads) <= set(cm.MODEL_KEYS):
        raise SystemExit(f"--heads {text!r}: give a comma subset of {list(cm.MODEL_KEYS)}")
    return heads


def training_years(spec: dict) -> list[int]:
    """The spec's training window as a year list (protocol.training_window [a, b])."""
    return window_range(spec["protocol"]["training_window"])


@dataclass
class ESet:
    name: str
    block: str
    keys: tuple[str, ...]
    es: ce.EvalSet
    draws: ce.Draws

    @property
    def small_set(self) -> bool:
        return int(self.es.cells.size) < SMALL_SET_CELLS


def forty_class_fpr(
    hold: Holdout,
    s: ESet,
    proba: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any] | None:
    """Pixel FPR on the held-out forest block per ForTy 2020 class (FORTY_CLASS_NAMES),
    at every operating point, with the set's cluster bootstrap (same draws, so the
    intervals are those of the set's other pixel rows). None when the set has no forest
    block or the cache stores no ForTy class for it. Pixel level only: a forest unit is
    a 2 km block that mixes both classes."""
    if FORTY_COMPONENT not in s.keys or "forty_class" not in hold.meta[FORTY_COMPONENT]:
        return None
    fc = np.concatenate(
        [
            hold.meta[k]["forty_class"]
            if k == FORTY_COMPONENT
            else np.full(len(hold.X[k]), -1, np.int8)
            for k in s.keys
        ]
    )
    if len(fc) != len(proba):
        raise ValueError("ForTy classes out of step with the probabilities")
    sub = np.isin(fc, list(FORTY_CLASS_NAMES))
    names = np.array([FORTY_CLASS_NAMES.get(int(c), "") for c in fc[sub]], dtype=object)
    pcell = ce._cell_index(s.es, s.draws)[s.es.unit_cell][s.es.pixel_unit][sub]
    W = s.draws.weights
    ones = np.ones((1, W.shape[1]), dtype=W.dtype)
    y = s.es.y[sub]
    out: dict[str, Any] = {
        "component": FORTY_COMPONENT,
        "level": "pixel",
        "n_px": {n: int((names == n).sum()) for n in FORTY_CLASS_NAMES.values()},
        "n_px_without_class": int(len(hold.X[FORTY_COMPONENT]) - sub.sum()),
        "operating_points": {},
    }
    for op, t in thresholds.items():
        pred = proba[sub] >= float(t)
        kw = {"score": proba[sub], "pred": pred, "y": y, "cell": pcell, "cls": names}
        pt = ce.weighted_metrics(weights=ones, rank=False, **kw)["per_class"]
        reps = ce.weighted_metrics(weights=W, rank=False, **kw)["per_class"]
        out["operating_points"][op] = {
            "threshold": float(t),
            "fpr": {
                n: {"point": ce._num(pt[n][0]), "ci95": ce._ci(reps[n])}
                if n in pt
                else {"point": None, "ci95": [None, None]}
                for n in FORTY_CLASS_NAMES.values()
            },
        }
    return out


def component_eval_set(hold: Holdout, k: str) -> ce.EvalSet:
    """EvalSet of one held-out component (cells as stored, H3 or not; unit tables)."""
    m = hold.meta[k]
    return ce.make_eval_set(
        np.full(len(hold.X[k]), COMPONENTS[k], np.int8),
        m["units"],
        m["sources"],
        m["cells"],
        m["cls"],
    )


def build_sets(
    hold: Holdout, n_draws: int, seed: int
) -> tuple[dict[str, ESet], dict[str, str], list[str]]:
    """Evaluation sets, skipped sets (name -> reason) and the names skipped for group
    keys that are not H3 cells."""
    sets: dict[str, ESet] = {}
    skipped: dict[str, str] = {}
    non_h3: list[str] = []
    for name, (block, keys) in SETS.items():
        keys = tuple(k for k in keys if k in hold.X)
        if not keys:
            skipped[name] = "no held-out pixels in the cache"
            continue
        cells = np.concatenate([hold.meta[k]["cells"] for k in keys])
        bad = [c for c in np.unique(cells.astype(str)).tolist() if not h3.is_valid_cell(c)]
        if bad:
            skipped[name] = f"{len(bad)} group key(s) do not end in an H3 cell, e.g. {bad[:3]}"
            non_h3.append(name)
            continue
        es = ce.make_eval_set(
            np.concatenate([np.full(len(hold.X[k]), COMPONENTS[k], np.int8) for k in keys]),
            np.concatenate([hold.meta[k]["units"] for k in keys]),
            np.concatenate([hold.meta[k]["sources"] for k in keys]),
            cells,
            np.concatenate([hold.meta[k]["cls"] for k in keys]),
        )
        draws = ce.make_draws(es.cells, n_draws, seed)
        sets[name] = ESet(name, block, keys, es, draws)
        small = (
            " (small set: Wilson intervals, reported, not compared)" if sets[name].small_set else ""
        )
        _log(
            f"  set {name}: {es.n_units:,} units, {es.n_pixels:,} px, {es.cells.size:,} cells{small}"
        )
    for name, why in skipped.items():
        _log(f"  set {name} skipped: {why}")
    return sets, skipped, non_h3


# --------------------------------------------------------------------------------------
# Inputs and prediction
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Input:
    key: str
    kind: str  # "window", "probe", "year"
    years: tuple[int, ...]
    repeat: int = 1


def window_input(w: list[int]) -> Input:
    return Input(f"window_{w[0]}-{w[-1]}", "window", tuple(w))


def inputs_for(model: dict, years: list[int], windows_arg: str | None, check: bool) -> list[Input]:
    """Inputs of one model, the delta reference first."""
    train = list(model["years"])
    if model["mode"] == "pooled":
        ref = train[-1] if train[-1] in years else years[0]
        ys = [ref] + [y for y in years if y != ref]
        return [Input(f"pooled_{y}", "year", (y,)) for y in ys]
    n = len(train)
    if windows_arg:
        wins = [sweep.parse_window(w) for w in windows_arg.split(",")]
        bad = [w for w in wins if len(w) != n or not set(w) <= set(years)]
        if bad:
            raise SystemExit(f"--windows {bad} must be {n} consecutive years in {years}")
    else:
        wins = [list(range(s, s + n)) for s in range(years[0], years[-1] - n + 2)]
    extra = [sweep.later_window_same_length(train, years)] if check else []
    out = [window_input(train)]
    for w in wins + extra:
        if window_input(w) not in out:
            out.append(window_input(w))
    out += [Input(f"single_year_x{n}_{y}", "probe", (y,), n) for y in years]
    return out


def features(Xc: np.ndarray, years: list[int], inp: Input) -> np.ndarray:
    if inp.kind == "window":
        f = sweep.slice_window(Xc, years, list(inp.years))
    else:
        f = Xc[:, years.index(inp.years[0]), :]
        if inp.repeat > 1:
            f = np.tile(f, (1, inp.repeat))
    return np.asarray(f, dtype=np.float32)


def predict(pipe: Any, X: np.ndarray, years: list[int], inp: Input, chunk: int) -> np.ndarray:
    """Cocoa probability (float64) per row of X (N, len(years), 64) for one input."""
    out = np.empty(len(X), dtype=np.float64)
    for s in range(0, len(X), chunk):
        out[s : s + chunk] = pipe.predict_proba(features(X[s : s + chunk], years, inp))[:, 1]
    return out


class AoiSample:
    """Probability or embedding sample of the AOI for the matched-area threshold."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._z = np.load(path, allow_pickle=False)
        self.files = set(self._z.files)
        self.emb = None
        self.years: list[int] = []
        if "embeddings" in self.files:
            emb = self._z["embeddings"]
            self.years = [int(y) for y in self._z["years"]]
            valid = ~np.any(np.all(emb == 0, axis=2), axis=1)
            self.emb = emb[valid]
            _log(f"AOI sample: {valid.sum():,} of {len(valid):,} pixels valid in every year")
        n_prob = sum("__" in k for k in self.files)
        if self.emb is None and not n_prob:
            raise SystemExit(f"{path}: neither 'embeddings' nor '<config_key>__<input>' keys")

    def proba(
        self, config_key: str, inp: Input, pipe: Any, chunk: int
    ) -> tuple[np.ndarray | None, bool]:
        """(probabilities, True when they come from a uint8 P x 100 map sample)."""
        k = f"{config_key}__{inp.key}"
        if k in self.files:
            v = self._z[k]
            if v.dtype == np.uint8:
                return v[v != ce.U8_NODATA].astype(np.float64) / 100.0, True
            v = v.astype(np.float64)
            return v[np.isfinite(v)], False
        if self.emb is not None and set(inp.years) <= set(self.years):
            return predict(pipe, self.emb, self.years, inp, chunk), False
        return None, False


# --------------------------------------------------------------------------------------
# Reproduction check against metrics.json
# --------------------------------------------------------------------------------------
def pixel_scores(p_pos: np.ndarray, p_neg: np.ndarray, t: float) -> dict | None:
    """sweep.eval_holdout's numbers from precomputed probabilities."""
    if len(p_pos) == 0 or len(p_neg) == 0:
        return None
    p = np.concatenate([p_pos, p_neg])
    y = np.concatenate([np.ones(len(p_pos)), np.zeros(len(p_neg))]).astype(int)
    pred = (p >= t).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "n_pos": len(p_pos),
        "n_neg": len(p_neg),
    }


def check_scores(probs: dict[str, np.ndarray], t: float) -> dict[str, dict | None]:
    e = np.empty(0)
    g = {k: probs.get(k, e) for k in COMPONENTS}
    return {
        "ghana": pixel_scores(g["ghana_cocoa_holdout"], g["ghana_bg_holdout"], t),
        "coldci": pixel_scores(g["coldci_cocoa_holdout"], g["coldci_bg_holdout"], t),
        "all": pixel_scores(
            np.concatenate([g["ghana_cocoa_holdout"], g["coldci_cocoa_holdout"]]),
            np.concatenate([g["ghana_bg_holdout"], g["coldci_bg_holdout"]]),
            t,
        ),
    }


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def resolve_years(run: Path, cache: Path) -> list[int]:
    try:
        return awe.cache_years(cache)
    except (IndexError, ValueError):
        cfg = run / "run_config.json"
        if cfg.exists():
            return [int(y) for y in json.loads(cfg.read_text())["years"]]
        raise SystemExit(
            f"cannot tell the cached years from {cache.name} or run_config.json"
        ) from None


def experiments_for(model: dict, inp: Input, ceiling: list[int], matched: bool) -> list[str]:
    if inp.kind == "probe":
        tags = ["T5"]
    elif model["mode"] == "concat" and list(model["years"]) == ceiling:
        tags = ["T4"]
    else:
        tags = ["T1"]
    return tags + (["T2"] if matched and inp.kind != "probe" else [])


def strip_compositions(delta: dict) -> dict:
    """A paired_delta block without the two per-side compositions (the enclosing set
    carries the composition; same_composition stays)."""
    return {k: v for k, v in delta.items() if k != "composition"}


def table_row(s: dict, delta: dict, shares: dict, extra: dict) -> dict:
    """Table-ready numbers of one (set, model, input) from its evaluate() summary."""
    ops = {op: {**blk, "mapped_share": shares.get(op)} for op, blk in s["operating_points"].items()}
    row = {
        **extra,
        "primary_level": s["primary_level"],
        "primary_rule": s["primary_rule"],
        "threshold_free": s["threshold_free"],
        "operating_points": ops,
        "delta_vs_reference": delta["delta"],
        "delta_vs_head": {},
    }
    for k in ("dropped_operating_points", "dropped_keys"):
        if k in delta:
            row[f"delta_vs_reference_{k}"] = delta[k]
    if "forest_forty_class" in s:
        row["forest_forty_class"] = s["forest_forty_class"]
    return row


def fmt(v: float | None, spec: str = ".3f") -> str:
    return "n/a" if v is None else format(v, spec)


def fmt_ci(ci: list | None, spec: str = ".2f") -> str:
    if not ci:
        return "[n/a]"
    return f"[{fmt(ci[0], spec)},{fmt(ci[1], spec)}]"


# --------------------------------------------------------------------------------------
# Head versus head (review F4) and the map head rule
# --------------------------------------------------------------------------------------
def group_name(mode: str, train: list[int] | tuple[int, ...]) -> str:
    return f"{mode}_{window_name(train)}"


def head_comparison(
    head_evs: dict[str, dict[str, dict[str, dict[str, ce.Evaluation]]]],
) -> tuple[dict[str, dict[str, dict[str, dict[str, dict]]]], list[str]]:
    """Paired deltas between every ordered pair of heads on the same draws.

    Args:
        head_evs: group -> set -> input key -> head -> (slim) Evaluation.

    Returns:
        (deltas, warnings) with deltas[group][set][input]["<a>_minus_<b>"] the
        paired_delta block (compositions stripped), for both orders of every pair.
    """
    out: dict[str, dict[str, dict[str, dict[str, dict]]]] = {}
    warnings: list[str] = []
    for g, by_set in head_evs.items():
        for set_name, by_input in by_set.items():
            for inp_key, by_head in by_input.items():
                hs = [h for h in HEAD_ORDER if h in by_head]
                for a in hs:
                    for b in hs:
                        if a == b:
                            continue
                        d = ce.paired_delta(by_head[a], by_head[b], on_missing="drop")
                        if "dropped_operating_points" in d:
                            warnings.append(
                                f"{g}/{set_name}/{inp_key} {a}-{b}: operating points on one "
                                f"side only, not compared: {d['dropped_operating_points']}"
                            )
                        out.setdefault(g, {}).setdefault(set_name, {}).setdefault(inp_key, {})[
                            f"{a}_minus_{b}"
                        ] = strip_compositions(d)
    return out, warnings


def predict_costs(
    cost_log: dict | None, heads: list[str], config_keys: dict[str, str] | None = None
) -> dict[str, dict[str, float]] | None:
    """Predict cost per head from an I8 cost_log.json (compass_cost.CostLog).

    A stage counts for head h when its name contains "predict" and its counter "head"
    is h, or (without that counter) h is one of the name's tokens split on '_', '-',
    ':', ' ' or '/'. With `config_keys` ({head: config_key}), a stage that carries a
    "config_key" counter counts only for that model (so pooled models do not add to the
    concat model's cost). Returns {head: {cpu_s, wall_s, n_stages}} for the heads found,
    or None when no head in `heads` has a predict stage.
    """
    if not cost_log:
        return None
    out: dict[str, dict[str, float]] = {}
    for st in cost_log.get("stages", []):
        name = str(st.get("name", ""))
        if "predict" not in name.lower():
            continue
        counters = st.get("counters") or {}
        head = counters.get("head")
        if head is None:
            tokens = set(re.split(r"[_\-: /]+", name.lower()))
            found = [h for h in heads if h in tokens]
            head = found[0] if len(found) == 1 else None
        if head not in heads:
            continue
        ck = counters.get("config_key")
        if config_keys and ck is not None and config_keys.get(head) not in (None, ck):
            continue
        c = out.setdefault(head, {"cpu_s": 0.0, "wall_s": 0.0, "n_stages": 0})
        c["cpu_s"] += float(st.get("cpu_s") or 0.0)
        c["wall_s"] += float(st.get("wall_s") or 0.0)
        c["n_stages"] += 1
    return out or None


def map_head_rule(summary: dict, spec: dict, cost_log: dict | None = None) -> dict[str, Any]:
    """experiments.yaml protocol.map_head_rule on a finished rq1_eval summary.

    Pixel AUROC on the Ghana set (held-out cells) for the concat models of
    protocol.training_window on the last forward window, among the candidate heads.
    The top head wins when the paired 95 percent interval of (top minus second)
    excludes zero; otherwise the cheaper of the two by the I8 predict cost (cpu_s of
    the predict stages in cost_log.json); without a cost for both the tie is reported
    as unresolved (chosen_head None).
    """
    proto = spec["protocol"]
    rule = proto["map_head_rule"]
    cands = [str(h) for h in rule["candidates"]]
    train = window_range(proto["training_window"])
    inp = window_input(window_range(proto["forward_windows"][-1])).key
    set_name = "ghana"
    out: dict[str, Any] = {
        "rule": rule,
        "set": set_name,
        "input": inp,
        "train_window": train,
        "candidates": cands,
        "chosen_head": None,
    }
    blk = summary.get("sets", {}).get(set_name)
    if blk is None:
        out["status"] = f"unavailable: set {set_name!r} not in the summary"
        return out
    out["evidence"] = {"composition": blk["composition"]}
    keys = {
        info["head"]: key
        for key, info in summary.get("models", {}).items()
        if info["mode"] == "concat"
        and list(info["train_window"]) == train
        and info["head"] in cands
    }
    ranking = []
    for h in cands:
        row = blk["rows"].get(keys.get(h, ""), {}).get(inp)
        if row is None:
            continue
        au = row["threshold_free"]["pixel"]
        ranking.append(
            {
                "head": h,
                "config_key": keys[h],
                "auroc": au["point"]["auroc"],
                "ci95": au["ci95"]["auroc"],
            }
        )
    ranking.sort(key=lambda r: -(r["auroc"] if r["auroc"] is not None else -math.inf))
    out["ranking"] = ranking
    if len(ranking) < 2:
        out["status"] = (
            f"unavailable: {len(ranking)} candidate head(s) scored on {inp} "
            f"(concat models of {window_name(train)} among {cands})"
        )
        if len(ranking) == 1:
            out["chosen_head"] = ranking[0]["head"]
            out["status"] += "; the only candidate is reported"
        return out
    top, second = ranking[0], ranking[1]
    row = blk["rows"][top["config_key"]][inp]
    d = row.get("delta_vs_head", {}).get(second["head"])
    if d is None:
        out["status"] = f"unavailable: no paired delta {top['head']} minus {second['head']}"
        return out
    delta = d["threshold_free"]["pixel"]["auroc"]
    out["top_two"] = [top["head"], second["head"]]
    out["evidence"]["delta_top_minus_second"] = delta
    lo, hi = delta["ci95"]
    # the predict cost of the top two is recorded either way (the paper reports it); it
    # decides only on a tie
    costs = predict_costs(
        cost_log,
        [top["head"], second["head"]],
        {r["head"]: r["config_key"] for r in (top, second)},
    )
    out["predict_cost"] = costs
    if lo is not None and hi is not None and (lo > 0 or hi < 0):
        out["chosen_head"] = top["head"]
        out["decided_by"] = "pixel AUROC, paired 95 percent interval excludes zero"
        out["status"] = "decided"
        return out
    out["decided_by"] = (
        "tie: paired 95 percent interval includes zero, cheaper head by I8 predict cost"
    )
    if not costs or top["head"] not in costs or second["head"] not in costs:
        out["status"] = (
            "tie unresolved: no I8 predict cost for both heads (cost_log.json absent or "
            "without predict stages for them)"
        )
        return out
    cheaper = min((top["head"], second["head"]), key=lambda h: costs[h]["cpu_s"])
    out["chosen_head"] = cheaper
    out["status"] = "decided"
    return out


def map_head_lines(res: dict) -> list[str]:
    lines = [
        f"map head rule (pixel AUROC, set {res['set']}, input {res['input']}, "
        f"candidates {','.join(res['candidates'])}): {res.get('status')}"
    ]
    lines.extend(
        f"  {r['head']:<4} AUROC {fmt(r['auroc'], '.4f')} {fmt_ci(r['ci95'], '.4f')}"
        for r in res.get("ranking", [])
    )
    d = res.get("evidence", {}).get("delta_top_minus_second")
    if d is not None:
        a, b = res["top_two"]
        lines.append(
            f"  {a} minus {b}: {fmt(d['point'], '+.4f')} paired 95% CI {fmt_ci(d['ci95'], '+.4f')}"
        )
    if res.get("predict_cost"):
        for h, c in res["predict_cost"].items():
            lines.append(f"  predict cost {h}: {c['cpu_s']:.1f} cpu_s ({c['n_stages']} stage(s))")
    lines.append(f"  chosen head: {res.get('chosen_head') or 'none'}")
    return lines


def load_cost_log(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def map_head_main(argv: list[str]) -> dict:
    """`rq1_eval.py map-head --summary <json> [--cost-log <json>] [--spec <yaml>]`."""
    p = argparse.ArgumentParser(description="experiments.yaml map_head_rule on an rq1_eval summary")
    p.add_argument("--summary", required=True, type=Path, help="rq1_eval_summary.json")
    p.add_argument("--cost-log", type=Path, default=None, help="cost_log.json (I8)")
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="experiments.yaml")
    a = p.parse_args(argv)
    summary = json.loads(a.summary.read_text())
    cost_path = a.cost_log
    if cost_path is None:
        for cand in (
            a.summary.parent / "cost_log.json",
            Path(summary.get("run", "")) / "cost_log.json",
        ):
            if cand.is_file():
                cost_path = cand
                break
    res = map_head_rule(summary, load_spec(a.spec), load_cost_log(cost_path))
    res["cost_log"] = str(cost_path) if cost_path and cost_path.is_file() else None
    print("\n".join(map_head_lines(res)))
    return res


# --------------------------------------------------------------------------------------
# Unit tables (review F13)
# --------------------------------------------------------------------------------------
def unit_table(
    hold: Holdout,
    comp_es: dict[str, ce.EvalSet],
    probs: dict[str, np.ndarray],
    thresholds: dict[str, float],
    ident: dict[str, str],
) -> dict[str, np.ndarray]:
    """One row per held-out unit of every component for one (model, input)."""
    cols: dict[str, list[np.ndarray]] = {}
    for k, es in comp_es.items():
        p = probs[k]
        t0 = ce.aggregate_units(es, p, thresholds["own_t_star"])
        n = es.n_units
        part: dict[str, np.ndarray] = {
            **{c: np.full(n, v, dtype=object) for c, v in ident.items()},
            "component": np.full(n, k, dtype=object),
            "unit_id": t0["unit_id"].astype(object),
            "source": t0["source"].astype(object),
            "cls": t0["cls"].astype(object),
            "y": t0["y"].astype(np.int8),
            "cell": t0["cell"].astype(object),
            "n_pixels": t0["n_pixels"],
            "mean_prob": t0["mean_prob"],
        }
        by_mean = np.isin(t0["source"].astype(str), MEAN_PRIMARY_SOURCES)
        for op, t in thresholds.items():
            tab = t0 if op == "own_t_star" else ce.aggregate_units(es, p, t)
            part[f"n_above_{op}"] = tab["n_above"]
            part[f"vote_{op}"] = tab["vote"]
            part[f"primary_{op}"] = np.where(by_mean, tab["mean_prob"] >= t, tab["vote"])
        part["area_ha"] = np.array(
            [
                np.nan if hold.area_ha.get(u) is None else float(hold.area_ha[u])
                for u in t0["unit_id"].tolist()
            ],
            dtype=np.float64,
        )
        for c, v in part.items():
            cols.setdefault(c, []).append(v)
    return {c: np.concatenate(v) for c, v in cols.items()}


def write_unit_table(path: Path, table: dict[str, np.ndarray]) -> Path:
    """Parquet at `path` (.parquet); CSV next to it when no parquet engine is installed."""
    import pandas as pd

    df = pd.DataFrame(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
    except ImportError:
        csv = path.with_suffix(".csv")
        df.to_csv(csv, index=False)
        _log(f"    no parquet engine (pyarrow, fastparquet): wrote {csv.name} instead")
        return csv
    return path


# --------------------------------------------------------------------------------------
# Text summary
# --------------------------------------------------------------------------------------
def text_summary(summary: dict) -> list[str]:
    lines: list[str] = []
    keys = list(summary["models"])
    w = 30
    for name, blk in summary["sets"].items():
        c = blk["composition"]
        small = blk.get("small_set", False)
        lines += [
            "=" * 100,
            f"{name} ({blk['block']}): {c['n_units']:,} units, {c['n_pixels']:,} px, "
            f"{c['n_cells']:,} cells; cocoa {c['by_label']['cocoa']['n_units']:,} / background "
            f"{c['by_label']['background']['n_units']:,} units"
            + (
                f"  [SMALL SET, < {SMALL_SET_CELLS} cells: Wilson intervals on units, "
                "reported, not compared]"
                if small
                else ""
            ),
        ]
        for src, st in c.get("n_pixels_per_unit", {}).items():
            tag = " (point units)" if src in POINT_SOURCES else ""
            lines.append(
                f"  n_pixels per unit, {src}{tag}: min {st['min']}, median {st['median']:g}, "
                f"max {st['max']}"
            )
        lines += [
            f"primary unit row: {blk.get('primary_rule', 'unit vote for every unit')} "
            "(unit_vote secondary)",
            "cells: pixel AUROC [95% CI] / primary unit recall at own t* / primary unit FPR at own t*",
            "=" * 100,
        ]
        inputs = list(dict.fromkeys(i for k in keys for i in blk["rows"].get(k, {})))
        lines.append(f"{'input':<26}" + "".join(f"{k:>{w}}" for k in keys))
        for i in inputs:
            cells = []
            for k in keys:
                r = blk["rows"].get(k, {}).get(i)
                if r is None:
                    cells.append("-")
                    continue
                au = r["threshold_free"]["pixel"]
                uv = r["operating_points"]["own_t_star"][r["primary_level"]]["point"]
                cells.append(
                    f"{fmt(au['point']['auroc'])} {fmt_ci(au['ci95']['auroc'])}"
                    f" {fmt(uv['recall'])}/{fmt(uv['fpr'])}"
                )
            lines.append(f"{i:<26}" + "".join(f"{x:>{w}}" for x in cells))
        if any("forest_forty_class" in r for k in keys for r in blk["rows"].get(k, {}).values()):
            lines.append(
                "forest pixel FPR at own t* by ForTy 2020 class: "
                + " / ".join(FORTY_CLASS_NAMES.values())
            )
            for i in inputs:
                cells = []
                for k in keys:
                    r = blk["rows"].get(k, {}).get(i)
                    fo = None if r is None else r.get("forest_forty_class")
                    if fo is None:
                        cells.append("-")
                        continue
                    v = fo["operating_points"]["own_t_star"]["fpr"]
                    cells.append("/".join(fmt(v[n]["point"]) for n in FORTY_CLASS_NAMES.values()))
                lines.append(f"{i:<26}" + "".join(f"{x:>{w}}" for x in cells))
        if small:
            lines.append("Wilson 95% CI (units) of the primary recall / FPR at own t*")
            for i in inputs:
                cells = []
                for k in keys:
                    r = blk["rows"].get(k, {}).get(i)
                    wb = (
                        None
                        if r is None
                        else (
                            r["operating_points"]["own_t_star"][r["primary_level"]].get("wilson95")
                        )
                    )
                    if wb is None:
                        cells.append("-")
                        continue
                    cells.append(f"{fmt_ci(wb['ci95']['recall'])}/{fmt_ci(wb['ci95']['fpr'])}")
                lines.append(f"{i:<26}" + "".join(f"{x:>{w}}" for x in cells))
        lines.append("delta vs reference input: dAUROC (pixel) / d primary unit recall at own t*")
        for i in inputs:
            cells = []
            for k in keys:
                r = blk["rows"].get(k, {}).get(i)
                if r is None:
                    cells.append("-")
                    continue
                d = r["delta_vs_reference"]
                da = d["threshold_free"]["pixel"]["auroc"]["point"]
                dr = d["operating_points"]["own_t_star"][r["primary_level"]]["recall"]["point"]
                cells.append(f"{fmt(da, '+.3f')} / {fmt(dr, '+.3f')}")
            lines.append(f"{i:<26}" + "".join(f"{x:>{w}}" for x in cells))
        hc = [
            (k, i, other, d)
            for k in keys
            for i, r in blk["rows"].get(k, {}).items()
            if not i.startswith("single_year")
            for other, d in r.get("delta_vs_head", {}).items()
            if HEAD_ORDER.index(summary["models"][k]["head"]) < HEAD_ORDER.index(other)
        ]
        if hc:
            lines.append(
                "head vs head: dAUROC (pixel) [paired 95% CI]"
                + (" (reported, not compared)" if small else "")
            )
            for k, i, other, d in hc:
                da = d["threshold_free"]["pixel"]["auroc"]
                lines.append(
                    f"  {i:<24} {summary['models'][k]['head']} minus {other}: "
                    f"{fmt(da['point'], '+.4f')} {fmt_ci(da['ci95'], '+.4f')}"
                )
        lines.append("")
    if summary.get("matched_area_note"):
        lines.append(f"matched area: {summary['matched_area_note']}")
    for name, why in summary["skipped_sets"].items():
        lines.append(f"set {name} skipped: {why}")
    if summary.get("map_head_rule"):
        lines += map_head_lines(summary["map_head_rule"])
    chk = summary.get("check")
    if chk is not None:
        lines.append(f"check vs metrics.json: {'passed' if chk['passed'] else 'FAILED'}")
    return lines


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def load_reference_shares(path: Path, aoi_sha: str | None, grid: float | None) -> dict[str, dict]:
    """Per-head reference shares from an earlier rq1_eval_summary.json (review F5)."""
    doc = json.loads(path.read_text())
    refs = doc.get("reference_shares") or {}
    if not refs:
        raise SystemExit(f"{path} has no reference_shares (written by rq1_eval with --aoi-sample)")
    out = {}
    for head, r in refs.items():
        if aoi_sha is not None and r.get("aoi_sample_sha256") not in (None, aoi_sha):
            raise SystemExit(
                f"--reference-share-from {path}: head {head} was computed on another AOI "
                f"sample (sha256 {r.get('aoi_sample_sha256')}, this run {aoi_sha})"
            )
        if r.get("grid") != grid:
            raise SystemExit(
                f"--reference-share-from {path}: head {head} used map grid {r.get('grid')}, "
                f"this run {grid} (--map-dtype)"
            )
        out[head] = {**r, "from": str(path)}
    return out


def main(argv: list[str] | None = None) -> None:
    if argv and argv[0] == "map-head":
        map_head_main(argv[1:])
        return
    t0 = time.time()
    args = parse_args(argv)
    if args.units_from is not None and args.check:
        raise SystemExit(
            "--check reproduces metrics.json on the full held-out set and cannot hold "
            "under --units-from; drop one of them"
        )
    dropped = parse_drop_classes(args.drop_classes)
    if dropped and args.check:
        raise SystemExit(
            "--check reproduces metrics.json on the full held-out set and cannot hold "
            "under --drop-classes; run --check without it"
        )
    run: Path = args.run
    spec = load_spec(args.spec)
    spec_version = spec["version"]
    ceiling = window_range(spec["protocol"]["ceiling_window"])
    training_window = window_range(spec["protocol"]["training_window"])
    heads = set(args.heads.split(",")) if args.heads else None
    if heads is not None and not heads <= set(cm.MODEL_KEYS):
        raise SystemExit(f"--heads must be a subset of {cm.MODEL_KEYS}")
    grid = MAP_GRID if args.map_dtype == "uint8" else None

    metrics = json.loads((run / "metrics.json").read_text())
    models = awe.discover_models(run, heads)
    if not models:
        raise SystemExit(f"no model_*.meta.json in {run} (heads={args.heads})")
    # concat models of the training window first: they set the matched-area reference
    models.sort(
        key=lambda m: (
            m["mode"] != "concat",
            list(m["years"]) != training_window,
            m["config_key"],
        )
    )
    cache = awe.resolve_cache(run, models[0]["region"], args.cache)
    if not cache.exists():
        raise SystemExit(f"dataset cache not found: {cache}")
    years = resolve_years(run, cache)
    _log(f"Run: {run}\nCache: {cache} (years {years})")

    prov = spec.get("provenance", {})
    manifest = args.aef_manifest or REPO_ROOT / prov.get("aef_manifest", "")
    holdout_cells = args.holdout_cells
    if holdout_cells is None:
        holdout_cells = run / "holdout_cells.json"
        if not holdout_cells.exists():
            holdout_cells = REPO_ROOT / prov.get("holdout_cells", "")
    m_hash, cells_hash = manifest_hash(manifest), file_sha256(holdout_cells)
    run_cfg_path = run / "run_config.json"
    run_cfg = json.loads(run_cfg_path.read_text()) if run_cfg_path.is_file() else {}
    aoi_sha = file_sha256(args.aoi_sample) if args.aoi_sample else None
    data_paths = {
        "run": str(run),
        "run_config": str(run_cfg_path) if run_cfg else None,
        "cache": str(cache),
        "aoi_sample": str(args.aoi_sample) if args.aoi_sample else None,
        "spec": str(args.spec),
        "aef_manifest": str(manifest) if manifest.is_file() else None,
        "holdout_cells": str(holdout_cells) if cells_hash else None,
        "reference_share_from": str(args.reference_share_from)
        if args.reference_share_from
        else None,
        "reference_share": args.reference_share,
        # held-out classes dropped before the sets and draws (None = every class)
        "drop_classes": dropped or None,
    }
    # The heads' seed (--head-seed replicates); the data draws and folds follow "seed".
    training_seed = run_cfg.get("head_seed", run_cfg.get("seed"))
    seeds = {
        "bootstrap": args.seed,
        "n_draws": args.bootstrap,
        "training": training_seed,
        "data": run_cfg.get("seed"),
    }

    _log("Loading the held-out arrays ...")
    hold = load_holdout(cache, years, args.chunk)
    class_drop = None
    if dropped:
        _log(f"Dropping the held-out units of the classes {dropped} ...")
        class_drop = drop_classes(hold, dropped, args.chunk)
    train_drop = run_cfg.get("drop_train_classes")
    drop_mismatch = sorted(train_drop or []) != dropped
    if drop_mismatch:
        _log(
            f"WARNING: the run dropped training classes {train_drop}, this evaluation drops "
            f"held-out classes {dropped or None}"
        )
    restriction = None
    if args.units_from is not None:
        keep, unit_files = read_unit_ids_all(args.units_from)
        from_txt = " & ".join(str(u) for u in args.units_from)
        _log(f"Restricting to the {keep.size:,} units of {from_txt} ...")
        restriction = {
            "path": from_txt,
            "paths": [str(u) for u in args.units_from],
            "files": unit_files,
            "n_unit_ids": int(keep.size),
            "unit_ids_sha256": hashlib.sha256("\n".join(keep.tolist()).encode()).hexdigest(),
            "components": restrict_units(hold, keep, args.chunk),
        }
        # listed units this cache does not hold (should be 0 for a subset)
        held = [np.unique(m["units"].astype(str)) for m in hold.meta.values()]
        held = np.concatenate(held) if held else np.array([], dtype=str)
        restriction["n_unit_ids_not_held"] = int(np.setdiff1d(keep, held).size)
        _log(f"  {restriction['n_unit_ids_not_held']:,} listed unit(s) not in this cache")
        data_paths["units_from"] = from_txt
    build_info = run_cfg.get("build_info") or hold.build_info
    provenance = {
        "aef_manifest_hash": m_hash,
        "holdout_cells_hash": cells_hash,
        "aoi_sample_sha256": aoi_sha,
        "training_seed": training_seed,
        "build_info": build_info,
        "build_info_from": "run_config.json"
        if run_cfg.get("build_info")
        else ("cache build_info_json" if hold.build_info else None),
        "cache_stat": file_stat(cache),
        # I11: product and coverage block of the run (None for runs before I11).
        "embedding": run_cfg.get("embedding", "aef"),
        "coverage": run_cfg.get("coverage"),
    }
    if restriction is not None:
        provenance["units_restriction"] = restriction
    if class_drop is not None:
        provenance["class_drop"] = class_drop
    # the run's own --drop-train-classes (None: every training row kept)
    provenance["train_class_drop"] = run_cfg.get("train_class_drop") if train_drop else None
    provenance["train_eval_drop_mismatch"] = drop_mismatch
    sets, skipped, non_h3 = build_sets(hold, args.bootstrap, args.seed)
    if non_h3:
        bar = "!" * 100
        _log(
            f"{bar}\nWARNING: {len(non_h3)} evaluation set(s) SKIPPED because their group keys "
            "do not end in an H3 cell (no cluster bootstrap possible):"
        )
        for n in non_h3:
            _log(f"  {n}: {skipped[n]}")
        _log(bar)
        if not args.allow_skipped_sets:
            raise SystemExit(
                f"evaluation sets skipped for non-H3 group keys: {non_h3}; rebuild the cache "
                "with H3-keyed held-out groups or pass --allow-skipped-sets"
            )
    if not sets:
        raise SystemExit("no evaluation set could be built from the cache")
    unit_tables = not args.no_unit_tables
    needed = sorted(
        {k for s in sets.values() for k in s.keys}
        | (set(hold.X) if (args.check or unit_tables) else set())
    )
    comp_es = {k: component_eval_set(hold, k) for k in hold.X} if unit_tables else {}

    aoi = AoiSample(args.aoi_sample) if args.aoi_sample else None
    ma_note = None if aoi else "skipped: no --aoi-sample given"
    if ma_note:
        _log(f"Matched area {ma_note}")
    ref_shares: dict[str, dict] = {}
    if args.reference_share_from:
        ref_shares = load_reference_shares(args.reference_share_from, aoi_sha, grid)
        _log(f"Reference shares from {args.reference_share_from}: {sorted(ref_shares)}")
    fixed_shares = parse_reference_share(args.reference_share)
    if fixed_shares and aoi is None:
        raise SystemExit("--reference-share needs --aoi-sample (the matched-area operating point)")
    unknown = sorted(set(fixed_shares) - {m["model"] for m in models})
    if unknown:
        raise SystemExit(f"--reference-share: no {unknown} model in this run")
    own_shares: dict[str, dict] = {}
    for head, share in fixed_shares.items():
        ref_shares[head] = {
            "share": share,
            "config_key": None,
            "window": window_name(training_window),
            "grid": grid,
            "n_sample": None,
            "aoi_sample_sha256": None,
            "from": "--reference-share",
        }
    if fixed_shares:
        _log(f"Fixed reference shares (--reference-share): {fixed_shares}")

    summary_sets = {
        n: {
            "block": s.block,
            "components": list(s.keys),
            "composition": ce.composition(s.es),
            "small_set": s.small_set,
            **({"note": "reported, not compared"} if s.small_set else {}),
            "rows": {},
        }
        for n, s in sets.items()
    }
    summary_models: dict[str, dict] = {}
    # I8 predict cost of every (head, input) over the same held-out arrays: what the map
    # head rule's tie-break compares
    cost = compass_cost.CostLog(run=str(run), what="rq1_eval held-out prediction", cache=str(cache))
    checks: dict[str, dict[str, float]] = {}
    failed: list[str] = []
    delta_warnings: list[str] = []
    # group -> set -> input -> head -> slim Evaluation (replicates only, review F4)
    head_evs: dict[str, dict[str, dict[str, dict[str, ce.Evaluation]]]] = {}
    group_info: dict[str, dict[str, Any]] = {}

    for m in models:
        key, mode, head, train = m["config_key"], m["mode"], m["model"], list(m["years"])
        block = (metrics["windows"] if mode == "concat" else metrics.get("pooled", {})).get(key)
        if block is None:
            _log(f"WARNING: {key} not in metrics.json, skipped")
            continue
        t_star = float(block["threshold"])
        _log(f"\n{'=' * 60}\n{key}  mode={mode} head={head} t*={t_star:.4f}\n{'=' * 60}")
        pipe = load_model(m["path"])
        inputs = inputs_for(m, years, args.windows, args.check)
        shifted = window_input(sweep.later_window_same_length(train, years)).key
        gname = group_name(mode, train)
        gi = group_info.setdefault(gname, {"mode": mode, "train_window": train, "heads": {}})
        if head in gi["heads"]:
            _log(f"WARNING: two {head} models in group {gname}; {key} not head-compared")
        else:
            gi["heads"][head] = key
        ref_ev: dict[str, ce.Evaluation] = {}
        model_info: dict[str, Any] = {
            "head": head,
            "mode": mode,
            "train_window": train,
            "t_star": t_star,
            "delta_reference": inputs[0].key,
            "inputs": {},
        }
        for inp in inputs:
            _log(f"  {inp.key}")
            n_px = sum(len(hold.X[k]) for k in needed)
            n_dims = len(inp.years) * inp.repeat * int(hold.X[needed[0]].shape[2])
            with cost.stage(
                f"predict_{head}",
                n_pixels=n_px,
                n_dims=n_dims,
                head=head,
                config_key=key,
                input_key=inp.key,
            ):
                probs = {k: predict(pipe, hold.X[k], years, inp, args.chunk) for k in needed}

            if args.check and mode == "concat" and inp.key in (inputs[0].key, shifted):
                tag = "same" if inp.key == inputs[0].key else "shifted"
                if tag == "same" or shifted != inputs[0].key:
                    for s_name, got in check_scores(probs, t_star).items():
                        fld = f"{s_name}_{tag}_window"
                        diff = awe.compare(block.get(fld), got)
                        checks.setdefault(key, {})[fld] = diff
                        if diff > CHECK_TOL:
                            failed.append(f"{key}.{fld} (max abs diff {diff})")
            if args.check and mode == "pooled":
                stored = block.get("per_year", {}).get(str(inp.years[0]))
                if stored is not None:
                    got = check_scores(probs, t_star)
                    for s_name in ("ghana", "coldci"):
                        diff = awe.compare(stored.get(s_name), got[s_name])
                        checks.setdefault(key, {})[f"{s_name}_{inp.years[0]}"] = diff
                        if diff > CHECK_TOL:
                            failed.append(f"{key}.{s_name}_{inp.years[0]} (max abs diff {diff})")

            thresholds = {"own_t_star": t_star}
            shares: dict[str, float | None] = {}
            ma: dict[str, Any] = {"skipped": ma_note} if ma_note else {}
            if aoi is not None:
                sample, is_u8 = aoi.proba(key, inp, pipe, args.chunk)
                step = MAP_GRID if (grid is not None or is_u8) else None

                def on_grid(t: float, step: float | None = step) -> float:
                    return ce.quantise_threshold(t, step) if step else t

                if sample is None or sample.size == 0:
                    ma = {"skipped": f"no AOI sample for {key}__{inp.key}"}
                else:
                    shares["own_t_star"] = ce.mapped_share(sample, on_grid(t_star))
                    if mode == "concat" and train == training_window and inp is inputs[0]:
                        own = {
                            "share": shares["own_t_star"],
                            "config_key": key,
                            "window": window_name(train),
                            "t_star": t_star,
                            "t_star_on_map_grid": on_grid(t_star),
                            "grid": step,
                            "n_sample": int(sample.size),
                            "aoi_sample_sha256": aoi_sha,
                            "from": "this run",
                        }
                        own_shares[head] = own
                        prev = ref_shares.get(head)
                        # A fixed share (--reference-share) stays; own_reference_shares
                        # records this run's own one.
                        if head in fixed_shares:
                            # Fill the fixed entry's sample fields from this run (readers
                            # such as rq1_paper_tables and e4 need them); share stays fixed.
                            ref_shares[head] |= {
                                k: own[k]
                                for k in (
                                    "config_key",
                                    "t_star",
                                    "t_star_on_map_grid",
                                    "n_sample",
                                    "aoi_sample_sha256",
                                    "grid",
                                )
                            }
                        else:
                            if prev is not None and abs(prev["share"] - own["share"]) > 1e-12:
                                _log(
                                    f"    WARNING: reference share of {head} from "
                                    f"{prev['from']} ({prev['share']:.6f}) differs from this "
                                    f"run's ({own['share']:.6f}); using this run's"
                                )
                            ref_shares[head] = own
                    ref = ref_shares.get(head)
                    if ref is None:
                        ma = {
                            "skipped": f"no {window_name(training_window)} reference share for "
                            f"head {head}: no concat {head} model on the training window in this "
                            "run and no --reference-share-from"
                        }
                    else:
                        t_m, achieved = ce.threshold_for_share(sample, ref["share"], step=step)
                        thresholds["matched_area"] = t_m
                        shares["matched_area"] = achieved
                        ma = {
                            "reference_share": ref["share"],
                            "reference": "fixed (--reference-share)"
                            if ref["from"] == "--reference-share"
                            else f"concat {head} model, window {ref['window']}, own t*, AOI sample",
                            "reference_from": ref["from"],
                            "reference_config_key": ref["config_key"],
                            "threshold": t_m,
                            "threshold_quantised": step is not None,
                            "grid": step,
                            "achieved_share": achieved,
                            "n_sample": int(sample.size),
                        }
                        if step is not None:
                            t_c, a_c = ce.threshold_for_share(sample, ref["share"])
                            ma["threshold_unquantised"] = t_c
                            ma["achieved_share_unquantised"] = a_c
                    if "matched_area" not in thresholds:
                        _log(f"    matched area {ma['skipped']}")

            set_out: dict[str, Any] = {}
            for name, s in sets.items():
                proba = np.concatenate([probs[k] for k in s.keys])
                ev = ce.evaluate(
                    s.es,
                    proba,
                    s.draws,
                    thresholds,
                    mean_primary_sources=MEAN_PRIMARY_SOURCES,
                    wilson=s.small_set,
                )
                if inp is inputs[0]:
                    ref_ev[name] = ev
                delta = ce.paired_delta(ev, ref_ev[name], on_missing="drop")
                if "dropped_operating_points" in delta:
                    msg = (
                        f"{key}/{inp.key}/{name}: delta vs {inputs[0].key} lacks operating "
                        f"point(s) {delta['dropped_operating_points']}"
                    )
                    delta_warnings.append(msg)
                    _log(f"    WARNING: {msg}")
                if head not in gi["heads"] or gi["heads"][head] == key:
                    head_evs.setdefault(gname, {}).setdefault(name, {}).setdefault(inp.key, {})[
                        head
                    ] = ce.slim_evaluation(ev)
                set_out[name] = {
                    "block": s.block,
                    "components": list(s.keys),
                    "small_set": s.small_set,
                    **({"note": "reported, not compared"} if s.small_set else {}),
                    **ev.summary,
                    "delta_vs_reference": delta,
                }
                forty = forty_class_fpr(hold, s, proba, thresholds)
                if forty is not None:
                    set_out[name]["forest_forty_class"] = forty
                prim = ev.summary["primary_level"]
                summary_sets[name].setdefault("primary_level", prim)
                summary_sets[name].setdefault("primary_rule", ev.summary["primary_rule"])
                uv = ev.summary["operating_points"]["own_t_star"][prim]["point"]
                _log(
                    f"    {name:<12} AUROC={fmt(ev.summary['threshold_free']['pixel']['point']['auroc'], '.4f')}"
                    f" {prim} R={fmt(uv['recall'])} FPR={fmt(uv['fpr'])}"
                )
                if forty is not None:
                    fo = forty["operating_points"]["own_t_star"]["fpr"]
                    _log(
                        f"    {'':<12} forest pixel FPR by ForTy class: "
                        + ", ".join(
                            f"{n}={fmt(v['point'])} (n={forty['n_px'][n]:,})" for n, v in fo.items()
                        )
                    )
                del ev

            unit_file = None
            if unit_tables:
                tab = unit_table(
                    hold,
                    comp_es,
                    probs,
                    thresholds,
                    {"config_key": key, "head": head, "mode": mode, "input_key": inp.key},
                )
                unit_file = write_unit_table(args.out / f"units_{key}_{inp.key}.parquet", tab).name
                del tab
            del probs

            unseen = len(set(inp.years) - set(train))
            exps = experiments_for(m, inp, ceiling, "matched_area" in thresholds)
            rel = Path(key) / f"{inp.key}.json"
            info = {
                "experiment": exps,
                "input": {
                    "key": inp.key,
                    "kind": inp.kind,
                    "years": list(inp.years),
                    "repeat": inp.repeat,
                    "out_of_distribution": inp.kind == "probe",
                },
                "unseen_years": unseen,
                "thresholds": thresholds,
                "mapped_share_at_t": shares,
                "mapped_share_grid": grid if aoi is not None else None,
                "matched_area": ma,
                "unit_table": unit_file,
            }
            payload = {
                **info,
                **provenance,
                "config_key": key,
                "head": head,
                "mode": mode,
                "train_window": train,
                "delta_reference": inputs[0].key,
                "cached_years": years,
                "sets": set_out,
                "skipped_sets": skipped,
                "skipped_non_h3": non_h3,
                "nodata_rows": hold.nodata_rows,
            }
            ce.write_result(
                args.out / rel,
                payload,
                spec_version,
                data_paths,
                seeds,
                started=t0,
                composition={n: set_out[n]["composition"] for n in set_out},
            )
            model_info["inputs"][inp.key] = {**info, "file": str(rel)}
            for name in sets:
                summary_sets[name]["rows"].setdefault(key, {})[inp.key] = table_row(
                    set_out[name],
                    set_out[name]["delta_vs_reference"],
                    shares,
                    {
                        "unseen_years": unseen,
                        "experiment": exps,
                        "file": str(rel),
                        "small_set": sets[name].small_set,
                    },
                )
            del set_out
        summary_models[key] = model_info
        del pipe, ref_ev

    # head versus head on the same draws (review F4)
    hc, hc_warn = head_comparison(head_evs)
    del head_evs
    for head in sorted(set(fixed_shares) - set(own_shares)):
        hc_warn.append(
            f"--reference-share {head}: no concat {head} model on the training window with an "
            "AOI sample in this run, so its own share and sample fields are not recorded"
        )
    for msg in hc_warn:
        _log(f"WARNING: {msg}")
    for gname, by_set in hc.items():
        for set_name, by_input in by_set.items():
            for inp_key, pairs in by_input.items():
                for pair, d in pairs.items():
                    a, b = pair.split("_minus_")
                    row = summary_sets[set_name]["rows"][group_info[gname]["heads"][a]][inp_key]
                    row["delta_vs_head"][b] = d["delta"]
    hc_doc = {
        "note": "paired deltas (a minus b) between heads of the same mode and training "
        "window, on the same draws per set; small sets are reported, not compared",
        "groups": {
            g: {
                **group_info[g],
                "sets": {
                    s: {
                        "block": summary_sets[s]["block"],
                        "composition": summary_sets[s]["composition"],
                        "small_set": summary_sets[s]["small_set"],
                        "inputs": by_input,
                    }
                    for s, by_input in by_set.items()
                },
            }
            for g, by_set in hc.items()
        },
        "warnings": hc_warn,
        "cached_years": years,
        **provenance,
    }
    ce.write_result(
        args.out / "head_comparison.json",
        hc_doc,
        spec_version,
        data_paths,
        seeds,
        started=t0,
        composition={n: b["composition"] for n, b in summary_sets.items()},
    )

    summary = {
        "run": str(run),
        "cache": str(cache),
        "cached_years": years,
        "models": summary_models,
        "sets": summary_sets,
        "skipped_sets": skipped,
        "skipped_non_h3": non_h3,
        "matched_area_note": ma_note,
        "reference_shares": ref_shares,
        "own_reference_shares": own_shares,
        "delta_warnings": delta_warnings + hc_warn,
        "note": "single_year_x<n> = year repeated n times into the n-year window model "
        "(out-of-distribution probe, T5); thresholds fixed from metrics.json; no retraining",
        "nodata_rows": hold.nodata_rows,
        **provenance,
    }
    cost.write(args.out / "cost_log.json")
    cost_path = args.cost_log
    if cost_path is None:
        for cand in (run / "cost_log.json", args.out / "cost_log.json"):
            if cand.is_file():
                cost_path = cand
                break
    mh = map_head_rule(summary, spec, load_cost_log(cost_path))
    mh["cost_log"] = str(cost_path) if cost_path and cost_path.is_file() else None
    summary["map_head_rule"] = mh
    mh_doc = {**mh, "cached_years": years, **provenance}
    ce.write_result(
        args.out / "map_head_rule.json", mh_doc, spec_version, data_paths, seeds, started=t0
    )
    if args.check:
        summary["check"] = {"tolerance": CHECK_TOL, "passed": not failed, "max_abs_diff": checks}
    ce.write_result(
        args.out / "rq1_eval_summary.json",
        summary,
        spec_version,
        data_paths,
        seeds,
        started=t0,
        composition={n: b["composition"] for n, b in summary_sets.items()},
    )
    lines = text_summary(summary)
    (args.out / "rq1_eval_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _log("\n" + "\n".join(lines))
    _log(f"Wrote {args.out}")
    if failed:
        raise SystemExit(
            "CHECK FAILED: recomputed scores differ from metrics.json (wrong cache or "
            "wrong slicing?): " + "; ".join(failed)
        )


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
