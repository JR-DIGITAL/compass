"""Evaluation core for the SRS experiments (experiments.yaml items I2, I3, I4, I5).

Pure functions on numpy arrays; nothing here reads labels, models or the share. The
only I/O is `read_u8_sample` (GeoTIFF windows, rasterio imported lazily) and
`write_result` (one JSON file).

Public API
----------
I2/I4 evaluation set and unit aggregation
    make_eval_set(y, unit, source, cell, cls=None) -> EvalSet
        Factorise per-pixel arrays once. A unit is the pair (source, unit id), so a
        Ghana OBJECT_ID and a COLD-CI fid with the same string never merge.
    aggregate_units(es, proba, threshold) -> dict[str, np.ndarray]
        Unit table: unit_id, source, cls, y, cell, n_pixels, n_above, vote, mean_prob.
    composition(es) -> dict
        n_units and n_pixels per class, per source x class, n_cells (I4).

I3 paired cluster bootstrap
    make_draws(cells, n_draws=2000, seed=0) -> Draws
        Cell-count weights (n_draws x n_cells), drawn once and reused for every head,
        window and operating point of one evaluation set: that reuse is what pairs them.
    weighted_metrics(score, pred, y, cell, weights, cls=None, rank=True) -> dict
        Metrics per weight row (the kernel; W = ones gives the plain metrics).
    evaluate(es, proba, draws, thresholds, *, mean_primary_sources=None, wilson=False)
            -> Evaluation
        Every metric block of one (set, head, window): threshold-free pixel and
        unit-mean AUROC/AUPRC, and per operating point the pixel, unit_vote (primary)
        and unit_mean (secondary) rows with precision, recall, F1, FPR, specificity
        and per-class called-cocoa rates; point, 95 percent percentile interval, and
        the composition. `Evaluation.summary` is the JSON-ready dict. With
        `mean_primary_sources` (for example {"ghana_point"}) a "unit_primary" row calls
        units of those sources by their mean and every other unit by its vote; with
        `wilson` the unit rows also carry Wilson intervals on unit counts.
    paired_delta(a, b, on_missing="raise") -> dict
        a minus b for every metric, interval from the shared replicates; an operating
        point present on one side only raises (or, with on_missing="drop", is listed).
    slim_evaluation(ev, dtype=np.float32) -> Evaluation
        The replicate arrays a head-versus-head delta needs (no per-class rates), for
        keeping many evaluations in memory.
    wilson_interval(k, n) -> (lo, hi)
        Wilson score interval of k successes in n (sets with fewer than 20 clusters).

I5 matched area
    sample_stride(n_pixels, n_target=1_000_000) -> int
    systematic_sample(arr, stride, offset=None, nodata=None, scale=1.0) -> np.ndarray
    read_u8_sample(paths, n_target=1_000_000, offset=None) -> (np.ndarray, dict)
    mapped_share(sample, threshold) -> float | np.ndarray
    threshold_for_share(sample, target_share, step=None) -> (threshold, achieved_share)
    quantise_threshold(threshold, step=0.01) -> float

Result file
    write_result(path, payload, spec_version, data_paths, seeds, *, started=None,
                 composition=None) -> dict

How a table row is produced (for example tab:rq1-windows, field-set block, one head)
-------------------------------------------------------------------------------
1. Per evaluation set (Ghana field set held-out, CSSVD, ...): `es = make_eval_set(...)`
   from the held-out pixels' labels, unit ids, source tags, H3 res 6 cells and classes;
   `draws = make_draws(es.cells, 2000, seed=0)`, once, before any head is scored.
2. Matched area: `sample = read_u8_sample(map_tiles)[0]` per map; the reference share is
   `mapped_share(ref_sample, 0.65)` (Kalischek) or the training-window map's share at t*;
   `t_m, share = threshold_for_share(sample, ref_share)`.
3. Per head and window: `ev = evaluate(es, proba, draws, {"own_t_star": t_star,
   "matched_area": t_m})`. The table cell is ev.summary["operating_points"][op]
   ["unit_vote"]["point"]["recall"] with its ["ci95"], and the n columns come from
   ev.summary["composition"].
4. Window deltas: `paired_delta(ev_window, ev_train_window)`; same draws, so paired.
5. `write_result(data/results/<id>/metrics.json, {...: ev.summary, ...}, ...)`; the
   table script reads that JSON, never this module's in-memory objects.

Conventions
-----------
* Labels: y = 1 cocoa, 0 background. A pixel is called cocoa when proba >= threshold.
* Majority vote: a unit is called cocoa when strictly more than half of its valid
  pixels are called cocoa (2 * n_above > n_pixels). An exact tie goes to not-cocoa, so
  a two-pixel unit with one pixel above t is background. The same rule applies to
  cocoa and background units.
* Unit mean: a unit is called cocoa when the mean probability of its pixels >= t; the
  unit-level AUROC/AUPRC rank units by that mean.
* Cluster of a unit: the H3 cell holding most of its pixels (ties: the lexicographically
  smallest cell id). Pixels inherit their unit's cluster, so one polygon is never split
  across bootstrap clusters and the pixel and unit rows use the same clusters.
  `composition()["n_units_spanning_cells"]` counts the units this touches.
* Bootstrap: each replicate draws n_cells cells with replacement; an item's weight is
  how often its cell was drawn. Thresholds (t*, matched-area threshold) are held fixed
  inside the bootstrap; the interval does not include the uncertainty of the
  threshold itself.
* Percentile intervals (2.5, 97.5) over the replicates where the metric is defined
  (NaN replicates, for example no background drawn, are dropped and counted in
  "nan_draws").
* Per-class "called_cocoa" is the fraction of units (or pixels) of class k called
  cocoa: detection rate for the cocoa class, commission for a background class.
* Precision/recall/F1 with an empty denominator are 0 (sklearn zero_division=0);
  FPR/specificity with no background are NaN.
"""

from __future__ import annotations

import hashlib
import json
import math
import socket
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pure-python fallback: correct but very slow, fine for tests
    prange = range

    def njit(*_a: object, **_k: object) -> Callable:
        return lambda f: f


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

CI_LEVEL = (2.5, 97.5)
COCOA, BACKGROUND = "cocoa", "background"
THRESHOLD_METRICS = ("precision", "recall", "f1", "fpr", "specificity")
RANK_METRICS = ("auroc", "auprc")
U8_NODATA = 255
_REPO_ROOT = Path(__file__).resolve().parent.parent
_IMPORT_T0 = time.time()


# --------------------------------------------------------------------------------------
# I2 / I4: evaluation set, unit aggregation, composition
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalSet:
    """Factorised pixel table of one evaluation set. Build with `make_eval_set`.

    Per pixel: `y` (int8), `pixel_unit` (index into the unit arrays).
    Per unit: `unit_id`, `unit_source`, `unit_cls`, `unit_y`, `unit_cell` (index into
    `cells`), `unit_n_pixels`. `cells` are the sorted unique H3 cell ids of the units.
    """

    y: np.ndarray
    pixel_unit: np.ndarray
    unit_id: np.ndarray
    unit_source: np.ndarray
    unit_cls: np.ndarray
    unit_y: np.ndarray
    unit_cell: np.ndarray
    unit_n_pixels: np.ndarray
    cells: np.ndarray
    n_units_spanning_cells: int

    @property
    def n_pixels(self) -> int:
        return int(self.y.size)

    @property
    def n_units(self) -> int:
        return int(self.unit_y.size)

    @property
    def pixel_cell(self) -> np.ndarray:
        return self.unit_cell[self.pixel_unit]

    @property
    def pixel_cls(self) -> np.ndarray:
        return self.unit_cls[self.pixel_unit]


def _codes(a: Sequence | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(np.asarray(a).astype(str), return_inverse=True)
    return uniq, inv.astype(np.int64)


def _one_per_unit(codes: np.ndarray, pixel_unit: np.ndarray, n_units: int, what: str) -> np.ndarray:
    """The single value of `codes` in each unit; ValueError if a unit carries two."""
    first = np.full(n_units, -1, dtype=np.int64)
    first[pixel_unit[::-1]] = codes[::-1]  # any member; checked below
    if np.any(first[pixel_unit] != codes):
        bad = np.unique(pixel_unit[first[pixel_unit] != codes])
        raise ValueError(f"{len(bad)} unit(s) mix more than one {what}")
    return first


def make_eval_set(
    y: Sequence | np.ndarray,
    unit: Sequence | np.ndarray,
    source: Sequence | np.ndarray,
    cell: Sequence | np.ndarray,
    cls: Sequence | np.ndarray | None = None,
) -> EvalSet:
    """Build an EvalSet from per-pixel arrays of equal length.

    Args:
        y: 1 cocoa, 0 background.
        unit: unit id per pixel (polygon OBJECT_ID, COLD-CI fid, plot id, point id).
        source: source tag per pixel ("ghana_cersgis", "coldci", ...). Units are keyed
            by (source, unit).
        cell: H3 resolution 6 cell id per pixel (the bootstrap cluster).
        cls: class label per pixel ("cocoa", "oil_palm", "rubber", ...); default
            "cocoa" for y = 1 and "background" for y = 0.

    Raises:
        ValueError: on unequal lengths, labels outside {0, 1}, or a unit that mixes
            labels or classes. A unit whose pixels fall in several cells is assigned the
            cell holding most of them (ties: smallest cell id).
    """
    y = np.asarray(y)
    n = y.size
    arrays = {"unit": unit, "source": source, "cell": cell}
    if cls is not None:
        arrays["cls"] = cls
    for k, a in arrays.items():
        if len(a) != n:
            raise ValueError(f"{k} has length {len(a)}, y has {n}")
    if n == 0:
        raise ValueError("empty evaluation set")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y must be 0 (background) or 1 (cocoa)")
    y = y.astype(np.int8)

    src_names, src_code = _codes(source)
    _, unit_code = _codes(unit)
    key = src_code * (int(unit_code.max()) + 1) + unit_code
    ukeys, pixel_unit = np.unique(key, return_inverse=True)
    pixel_unit = pixel_unit.astype(np.int64)
    n_units = ukeys.size

    first_pixel = np.full(n_units, -1, dtype=np.int64)
    first_pixel[pixel_unit[::-1]] = np.arange(n)[::-1]
    unit_id = np.asarray(unit).astype(str)[first_pixel]
    unit_source = src_names[src_code[first_pixel]]

    unit_y = _one_per_unit(y.astype(np.int64), pixel_unit, n_units, "label").astype(np.int8)
    if cls is None:
        unit_cls = np.where(unit_y == 1, COCOA, BACKGROUND).astype(str)
    else:
        cls_names, cls_code = _codes(cls)
        unit_cls = cls_names[_one_per_unit(cls_code, pixel_unit, n_units, "class")]
        mixed = {
            str(k): sorted({int(v) for v in unit_y[unit_cls == k]})
            for k in np.unique(unit_cls)
            if np.unique(unit_y[unit_cls == k]).size > 1
        }
        if mixed:
            raise ValueError(f"classes carry both labels: {mixed}")

    cell_names, cell_code = _codes(cell)
    n_cells_all = cell_names.size
    pair, pair_n = np.unique(pixel_unit * n_cells_all + cell_code, return_counts=True)
    pu, pc = pair // n_cells_all, pair % n_cells_all
    order = np.lexsort((pc, -pair_n, pu))  # per unit: most pixels first, then smallest id
    pu, pc = pu[order], pc[order]
    is_first = np.ones(pu.size, dtype=bool)
    is_first[1:] = pu[1:] != pu[:-1]
    unit_cell_all = np.empty(n_units, dtype=np.int64)
    unit_cell_all[pu[is_first]] = pc[is_first]
    spanning = int(np.unique(pu[~is_first]).size)
    used, unit_cell = np.unique(unit_cell_all, return_inverse=True)

    return EvalSet(
        y=y,
        pixel_unit=pixel_unit,
        unit_id=unit_id,
        unit_source=unit_source,
        unit_cls=unit_cls,
        unit_y=unit_y,
        unit_cell=unit_cell.astype(np.int64),
        unit_n_pixels=np.bincount(pixel_unit, minlength=n_units).astype(np.int64),
        cells=cell_names[used],
        n_units_spanning_cells=spanning,
    )


def aggregate_units(es: EvalSet, proba: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """Unit table at `threshold`: one row per unit of `es`.

    Columns: unit_id, source, cls, y, cell (H3 id), n_pixels, n_above (pixels with
    proba >= threshold), vote (2 * n_above > n_pixels; ties not cocoa), mean_prob.
    """
    proba = _check_proba(es, proba)
    n_above = np.bincount(es.pixel_unit, weights=proba >= threshold, minlength=es.n_units)
    n_above = n_above.astype(np.int64)
    mean_prob = np.bincount(es.pixel_unit, weights=proba, minlength=es.n_units) / es.unit_n_pixels
    return {
        "unit_id": es.unit_id,
        "source": es.unit_source,
        "cls": es.unit_cls,
        "y": es.unit_y,
        "cell": es.cells[es.unit_cell],
        "n_pixels": es.unit_n_pixels,
        "n_above": n_above,
        "vote": 2 * n_above > es.unit_n_pixels,
        "mean_prob": mean_prob,
    }


def composition(es: EvalSet) -> dict[str, Any]:
    """Class composition of an evaluation set (I4): printed with every metric block."""

    def counts(mask: np.ndarray) -> dict[str, dict[str, int]]:
        out = {}
        for k in np.unique(es.unit_cls[mask]):
            m = mask & (es.unit_cls == k)
            out[str(k)] = {"n_units": int(m.sum()), "n_pixels": int(es.unit_n_pixels[m].sum())}
        return out

    def px_stats(mask: np.ndarray) -> dict[str, float]:
        n = es.unit_n_pixels[mask]
        return {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())}

    every = np.ones(es.n_units, dtype=bool)
    return {
        "n_units": es.n_units,
        "n_pixels": es.n_pixels,
        "n_cells": int(es.cells.size),
        "n_units_spanning_cells": es.n_units_spanning_cells,
        "by_label": {
            name: {
                "n_units": int((es.unit_y == v).sum()),
                "n_pixels": int(es.unit_n_pixels[es.unit_y == v].sum()),
            }
            for name, v in ((COCOA, 1), (BACKGROUND, 0))
        },
        "by_class": counts(every),
        "by_source": {str(s): counts(es.unit_source == s) for s in np.unique(es.unit_source)},
        "n_pixels_per_unit": {
            str(s): px_stats(es.unit_source == s) for s in np.unique(es.unit_source)
        },
    }


def _check_proba(es: EvalSet, proba: np.ndarray) -> np.ndarray:
    proba = np.asarray(proba, dtype=np.float64)
    if proba.shape != es.y.shape:
        raise ValueError(f"proba has shape {proba.shape}, the set has {es.y.shape} pixels")
    if not np.isfinite(proba).all():
        raise ValueError("proba contains NaN or inf; drop invalid pixels before make_eval_set")
    return proba


# --------------------------------------------------------------------------------------
# I3: paired cluster bootstrap
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Draws:
    """Bootstrap replicates over clusters: `weights[b, c]` = how often replicate b drew
    cell `cells[c]`. One Draws per evaluation set, reused for everything scored on it."""

    cells: np.ndarray
    weights: np.ndarray
    seed: int
    fingerprint: str

    @property
    def n_draws(self) -> int:
        return int(self.weights.shape[0])

    def info(self) -> dict[str, Any]:
        return {
            "method": "cluster bootstrap, percentile interval",
            "cluster": "H3 cell",
            "n_draws": self.n_draws,
            "n_cells": int(self.cells.size),
            "seed": self.seed,
            "ci_level": list(CI_LEVEL),
            "fingerprint": self.fingerprint,
        }


def make_draws(cells: Iterable[str], n_draws: int = 2000, seed: int = 0) -> Draws:
    """Draw `n_draws` replicates of len(unique(cells)) cells with replacement."""
    uniq = np.unique(np.asarray(list(cells)).astype(str))
    n = uniq.size
    if n == 0 or n_draws < 1:
        raise ValueError("need at least one cell and one draw")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n)) + (np.arange(n_draws) * n)[:, None]
    w = np.bincount(idx.ravel(), minlength=n_draws * n).reshape(n_draws, n).astype(np.int32)
    h = hashlib.sha1(f"{seed}|{n_draws}|".encode() + "\x1f".join(uniq).encode())
    return Draws(cells=uniq, weights=w, seed=int(seed), fingerprint=h.hexdigest()[:16])


@njit(parallel=True, cache=False)
def _rank_kernel(
    ci: np.ndarray, y: np.ndarray, gend: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted AUROC / AUPRC per weight row. Items sorted by DESCENDING score; `gend[i]`
    marks the last item of a tie group; item i weighs W[b, ci[i]]. Tied scores count half
    in AUROC; AUPRC steps only at distinct thresholds (both as sklearn)."""
    B = W.shape[0]
    n = ci.shape[0]
    auc = np.empty(B)
    ap = np.empty(B)
    for b in prange(B):
        tp = 0.0
        fp = 0.0
        dtp = 0.0
        dfp = 0.0
        num = 0.0
        aps = 0.0
        for i in range(n):
            w = float(W[b, ci[i]])
            if y[i] == 1:
                dtp += w
            else:
                dfp += w
            if gend[i]:
                num += dfp * (tp + 0.5 * dtp)
                tp += dtp
                fp += dfp
                if dtp > 0.0:
                    aps += dtp * (tp / (tp + fp))
                dtp = 0.0
                dfp = 0.0
        if tp > 0.0 and fp > 0.0:
            auc[b] = num / (tp * fp)
            ap[b] = aps / tp
        else:
            auc[b] = np.nan
            ap[b] = np.nan
    return auc, ap


def _ratio(a: np.ndarray, b: np.ndarray, empty: float) -> np.ndarray:
    out = np.full(np.broadcast(a, b).shape, empty, dtype=np.float64)
    np.divide(a, b, out=out, where=b > 0)
    return out


def weighted_metrics(
    score: np.ndarray,
    pred: np.ndarray | None,
    y: np.ndarray,
    cell: np.ndarray,
    weights: np.ndarray,
    cls: np.ndarray | None = None,
    rank: bool = True,
) -> dict[str, Any]:
    """Metrics for every row of `weights` (B x n_cells, integer counts).

    Item i (a pixel or a unit) weighs weights[b, cell[i]]; with integer weights every
    metric equals sklearn's with sample_weight = weights[b][cell].

    Args:
        score: ranking score per item (probability or unit mean probability).
        pred: bool call per item (None: rank metrics only).
        y: 1 cocoa, 0 background.
        cell: integer cluster index per item, into the columns of `weights`.
        weights: B x n_cells.
        cls: class label per item; adds "per_class": {k: (B,) called-cocoa rate}.
        rank: compute AUROC/AUPRC (one sorted pass per row, numba).

    Returns:
        {metric: (B,) array}, metrics from THRESHOLD_METRICS (if pred) and RANK_METRICS
        (if rank), plus "per_class" when cls is given.
    """
    y = np.asarray(y)
    cell = np.asarray(cell, dtype=np.int64)
    W = np.ascontiguousarray(weights)
    n_cells = W.shape[1]
    out: dict[str, Any] = {}
    if pred is not None:
        pred = np.asarray(pred, dtype=bool)
        pos = y == 1
        cnt = np.stack(
            [
                np.bincount(cell, weights=m, minlength=n_cells)
                for m in (pred & pos, pred & ~pos, ~pred & pos, ~pred & ~pos)
            ]
        )
        tp, fp, fn, tn = (W.astype(np.float64) @ cnt.T.astype(np.float64)).T
        out["precision"] = _ratio(tp, tp + fp, 0.0)
        out["recall"] = _ratio(tp, tp + fn, 0.0)
        out["f1"] = _ratio(2 * tp, 2 * tp + fp + fn, 0.0)
        out["fpr"] = _ratio(fp, fp + tn, np.nan)
        out["specificity"] = _ratio(tn, fp + tn, np.nan)
        if cls is not None:
            cls = np.asarray(cls)
            names = np.unique(cls)
            called = np.stack(
                [np.bincount(cell, weights=pred & (cls == k), minlength=n_cells) for k in names]
            )
            total = np.stack(
                [np.bincount(cell, weights=cls == k, minlength=n_cells) for k in names]
            )
            wc = W.astype(np.float64) @ called.T
            wt = W.astype(np.float64) @ total.T
            rate = _ratio(wc, wt, np.nan)
            out["per_class"] = {str(k): rate[:, j] for j, k in enumerate(names)}
    if rank:
        order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
        s = np.asarray(score, dtype=np.float64)[order]
        gend = np.ones(s.size, dtype=np.bool_)
        gend[:-1] = s[1:] != s[:-1]
        out["auroc"], out["auprc"] = _rank_kernel(
            cell[order].astype(np.int64), y[order].astype(np.int8), gend, W
        )
    return out


def _ci(x: np.ndarray) -> list[float | None]:
    ok = x[np.isfinite(x)]
    if ok.size == 0:
        return [None, None]
    lo, hi = np.percentile(ok, CI_LEVEL)
    return [float(lo), float(hi)]


def _num(v: float) -> float | None:
    v = float(v)
    return v if math.isfinite(v) else None


Z95 = 1.959963984540054


def wilson_interval(k: float, n: float, z: float = Z95) -> tuple[float | None, float | None]:
    """Wilson score interval (default 95 percent) of k successes in n trials.

    Used for the unit-level rates of sets with fewer than 20 clusters, where a cluster
    bootstrap has too few clusters to be read (experiments.yaml intervals.small_sets).
    The units are treated as independent, which they are not within a cell; the
    interval is reported next to the bootstrap one, "reported, not compared".

    Returns:
        (lo, hi); (None, None) when n == 0.

    Raises:
        ValueError: if k is outside [0, n].
    """
    if n <= 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, n={n}]")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def _wilson_block(pred: np.ndarray, y: np.ndarray, cls: np.ndarray) -> dict[str, Any]:
    """Unweighted unit counts and Wilson intervals of the unit-level rates."""
    pos, neg = y == 1, y == 0
    counts = {
        "recall": (int((pred & pos).sum()), int(pos.sum())),
        "precision": (int((pred & pos).sum()), int(pred.sum())),
        "fpr": (int((pred & neg).sum()), int(neg.sum())),
        "specificity": (int((~pred & neg).sum()), int(neg.sum())),
    }
    per_class = {
        str(k): (int((pred & (cls == k)).sum()), int((cls == k).sum())) for k in np.unique(cls)
    }
    return {
        "method": "Wilson score, units as independent trials",
        "counts": {k: {"k": a, "n": b} for k, (a, b) in counts.items()},
        "ci95": {k: list(wilson_interval(a, b)) for k, (a, b) in counts.items()},
        "per_class_called_cocoa": {
            k: {"k": a, "n": b, "ci95": list(wilson_interval(a, b))}
            for k, (a, b) in per_class.items()
        },
    }


def _summarise(point: dict, reps: dict) -> dict[str, Any]:
    """{point, ci95, nan_draws[, per_class]} from point (1-row) and replicate arrays."""
    keys = [k for k in point if k != "per_class"]
    block: dict[str, Any] = {
        "point": {k: _num(point[k][0]) for k in keys},
        "ci95": {k: _ci(reps[k]) for k in keys},
    }
    nan = {k: int((~np.isfinite(reps[k])).sum()) for k in keys}
    if any(nan.values()):
        block["nan_draws"] = {k: v for k, v in nan.items() if v}
    if "per_class" in point:
        block["per_class_called_cocoa"] = {
            k: {"point": _num(point["per_class"][k][0]), "ci95": _ci(reps["per_class"][k])}
            for k in point["per_class"]
        }
    return block


@dataclass
class Evaluation:
    """Result of `evaluate`: `summary` (JSON-ready) and `reps`, the replicate arrays in
    the same nesting (used by `paired_delta`)."""

    summary: dict[str, Any]
    reps: dict[str, Any] = field(repr=False)
    points: dict[str, Any] = field(repr=False)
    fingerprint: str = ""


def _cell_index(es: EvalSet, draws: Draws) -> np.ndarray:
    """Index of each of es.cells in draws.cells (ValueError if one is missing)."""
    pos = np.searchsorted(draws.cells, es.cells)
    pos = np.minimum(pos, draws.cells.size - 1)
    if not np.array_equal(draws.cells[pos], es.cells):
        missing = es.cells[draws.cells[pos] != es.cells]
        raise ValueError(
            f"{missing.size} cell(s) of the set are not in the draws, e.g. {missing[:3]}"
        )
    return pos


def evaluate(
    es: EvalSet,
    proba: np.ndarray,
    draws: Draws,
    thresholds: Mapping[str, float],
    *,
    mean_primary_sources: Collection[str] | None = None,
    wilson: bool = False,
) -> Evaluation:
    """Every metric block for one (evaluation set, head, window).

    Args:
        es: evaluation set.
        proba: cocoa probability per pixel of `es` (same order as make_eval_set's input).
        draws: from make_draws on this set's cells (or a superset); reuse across heads,
            windows and operating points.
        thresholds: operating point name -> threshold, e.g. {"own_t_star": 0.41,
            "matched_area": 0.55, "kalischek_065": 0.65}.
        mean_primary_sources: source tags whose units are called by their mean
            probability in the primary row (point units, 1-4 pixels, where a majority
            vote with ties to background is biased; experiments.yaml point_units). When
            the set holds such units, every operating point gets a "unit_primary" row
            (unit mean for those sources, unit vote for the rest) and
            summary["primary_level"] is "unit_primary"; otherwise "unit_vote".
        wilson: add "wilson95" (unit counts and Wilson intervals) to every unit-level
            row (small sets, experiments.yaml intervals.small_sets).

    Returns:
        Evaluation whose summary is
        {composition, bootstrap,
         threshold_free: {pixel: {...}, unit_mean: {...}},     AUROC, AUPRC
         primary_level, primary_rule,
         operating_points: {name: {threshold,
             pixel: {...}, unit_vote: {...}, unit_mean: {...}[, unit_primary: {...}]}}}
                                                                  precision, recall, f1,
                                                                  fpr, specificity, and
                                                                  per_class_called_cocoa
        where each {...} is {point: {metric: v}, ci95: {metric: [lo, hi]}}.
    """
    proba = _check_proba(es, proba)
    cmap = _cell_index(es, draws)
    W = draws.weights
    ones = np.ones((1, W.shape[1]), dtype=W.dtype)
    ucell = cmap[es.unit_cell]
    pcell = ucell[es.pixel_unit]
    mean_prob = np.bincount(es.pixel_unit, weights=proba, minlength=es.n_units) / es.unit_n_pixels

    reps: dict[str, Any] = {"threshold_free": {}, "operating_points": {}}
    points: dict[str, Any] = {"threshold_free": {}, "operating_points": {}}

    def run(key: tuple[str, ...], **kw: Any) -> None:
        r, p = reps, points
        for k in key[:-1]:
            r, p = r.setdefault(k, {}), p.setdefault(k, {})
        r[key[-1]] = weighted_metrics(weights=W, **kw)
        p[key[-1]] = weighted_metrics(weights=ones, **kw)

    run(("threshold_free", "pixel"), score=proba, pred=None, y=es.y, cell=pcell)
    run(("threshold_free", "unit_mean"), score=mean_prob, pred=None, y=es.unit_y, cell=ucell)
    pcls = es.pixel_cls
    by_mean = np.isin(es.unit_source.astype(str), sorted(mean_primary_sources or ()))
    levels = ["pixel", "unit_vote", "unit_mean"] + (["unit_primary"] if by_mean.any() else [])
    unit_preds: dict[str, dict[str, np.ndarray]] = {}
    for name, t in thresholds.items():
        t = float(t)
        above = proba >= t
        n_above = np.bincount(es.pixel_unit, weights=above, minlength=es.n_units)
        vote = 2 * n_above > es.unit_n_pixels
        preds = {"unit_vote": vote, "unit_mean": mean_prob >= t}
        if by_mean.any():
            preds["unit_primary"] = np.where(by_mean, preds["unit_mean"], vote)
        unit_preds[name] = preds
        base = ("operating_points", name)
        common_u = {"score": mean_prob, "y": es.unit_y, "cell": ucell, "cls": es.unit_cls}
        run((*base, "pixel"), score=proba, pred=above, y=es.y, cell=pcell, cls=pcls, rank=False)
        for lvl, pred in preds.items():
            run((*base, lvl), pred=pred, rank=False, **common_u)

    if by_mean.any():
        srcs = sorted({str(v) for v in es.unit_source[by_mean]})
        primary = "unit_primary"
        rule = f"unit mean for units of {srcs}, unit vote for every other unit"
    else:
        primary, rule = "unit_vote", "unit vote for every unit"
    summary: dict[str, Any] = {
        "composition": composition(es),
        "bootstrap": draws.info(),
        "primary_level": primary,
        "primary_rule": rule,
        "threshold_free": {
            lvl: _summarise(points["threshold_free"][lvl], reps["threshold_free"][lvl])
            for lvl in ("pixel", "unit_mean")
        },
        "operating_points": {},
    }
    for name, t in thresholds.items():
        blk = {"threshold": float(t)}
        for lvl in levels:
            blk[lvl] = _summarise(
                points["operating_points"][name][lvl], reps["operating_points"][name][lvl]
            )
            if wilson and lvl != "pixel":
                blk[lvl]["wilson95"] = _wilson_block(unit_preds[name][lvl], es.unit_y, es.unit_cls)
        summary["operating_points"][name] = blk
    return Evaluation(summary=summary, reps=reps, points=points, fingerprint=draws.fingerprint)


def paired_delta(a: Evaluation, b: Evaluation, on_missing: str = "raise") -> dict[str, Any]:
    """a minus b for every metric both share, with paired percentile intervals.

    Both must come from the same Draws (same fingerprint); the composition of each is
    attached, and "same_composition" says whether the two were scored on the same units.
    Any other metric, level or class present on one side only is listed under
    "dropped_keys" (never dropped without a trace).

    Args:
        on_missing: what to do when an operating point is present on one side only:
            "raise" (default) or "drop", which computes the deltas of the shared
            operating points and lists the others under "dropped_operating_points".

    Raises:
        ValueError: if the draws differ (the intervals would not be paired), or an
            operating point is missing on one side and on_missing is "raise".
    """
    if on_missing not in ("raise", "drop"):
        raise ValueError(f"on_missing must be 'raise' or 'drop', got {on_missing!r}")
    if a.fingerprint != b.fingerprint:
        raise ValueError("evaluations use different draws; deltas would not be paired")
    ops_a = set(a.points.get("operating_points", {}))
    ops_b = set(b.points.get("operating_points", {}))
    one_sided = {"only_in_a": sorted(ops_a - ops_b), "only_in_b": sorted(ops_b - ops_a)}
    if (one_sided["only_in_a"] or one_sided["only_in_b"]) and on_missing == "raise":
        raise ValueError(f"operating point(s) on one side only: {one_sided}")
    dropped: list[str] = []

    def walk(pa: Any, pb: Any, ra: Any, rb: Any, path: str) -> Any:
        if isinstance(pa, dict):
            if path != "/operating_points":
                dropped.extend(f"{path}/{k}" for k in sorted(set(pa) ^ set(pb)))
            return {k: walk(pa[k], pb[k], ra[k], rb[k], f"{path}/{k}") for k in pa if k in pb}
        return {"point": _num(pa[0] - pb[0]), "ci95": _ci(np.asarray(ra) - np.asarray(rb))}

    ca, cb = a.summary["composition"], b.summary["composition"]
    out = {
        "composition": {"a": ca, "b": cb},
        "same_composition": ca == cb,
        "bootstrap": a.summary["bootstrap"],
        "delta": walk(a.points, b.points, a.reps, b.reps, ""),
    }
    if one_sided["only_in_a"] or one_sided["only_in_b"]:
        out["dropped_operating_points"] = one_sided
    if dropped:
        out["dropped_keys"] = dropped
    return out


def slim_evaluation(ev: Evaluation, dtype: Any = np.float32) -> Evaluation:
    """Copy of `ev` with only what a head-versus-head `paired_delta` needs.

    Keeps every threshold-free metric and, per operating point, the pixel and unit rows'
    precision, recall, F1, FPR and specificity (per-class rates dropped), replicates cast
    to `dtype`; the summary keeps composition and bootstrap only. About 34 arrays of
    n_draws values, so hundreds of (set, head, input) evaluations fit in memory.
    """

    def trim(d: Any, cast: bool) -> Any:
        if isinstance(d, dict):
            return {k: trim(v, cast) for k, v in d.items() if k != "per_class"}
        return np.asarray(d, dtype=dtype) if cast else np.asarray(d, dtype=np.float64)

    return Evaluation(
        summary={k: ev.summary[k] for k in ("composition", "bootstrap")},
        reps=trim(ev.reps, True),
        points=trim(ev.points, False),
        fingerprint=ev.fingerprint,
    )


# --------------------------------------------------------------------------------------
# I5: matched mapped area
# --------------------------------------------------------------------------------------
def sample_stride(n_pixels: int, n_target: int = 1_000_000) -> int:
    """Grid step s so a regular s x s grid over `n_pixels` pixels has >= n_target nodes.
    The valid sample is smaller where the rasters hold nodata."""
    return max(1, math.isqrt(max(1, n_pixels // max(1, n_target))))


def systematic_sample(
    arr: np.ndarray,
    stride: int,
    offset: int | None = None,
    nodata: float | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Values of `arr` on the grid rows/cols offset, offset + stride, ... (offset
    defaults to stride // 2), nodata and NaN dropped, divided by `scale` (100 for
    uint8 P x 100), as a flat float64 array."""
    off = stride // 2 if offset is None else offset
    v = np.asarray(arr)[off::stride, off::stride].ravel()
    keep = np.ones(v.shape, dtype=bool) if nodata is None else v != nodata
    v = v[keep].astype(np.float64) / scale
    return v[np.isfinite(v)]


def read_u8_sample(
    paths: Sequence[str | Path],
    n_target: int = 1_000_000,
    offset: int | None = None,
    block_rows: int = 2048,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Systematic sample of uint8 P x 100 GeoTIFFs (nodata 255) as probabilities.

    One stride for all rasters (from their summed pixel count), so each raster
    contributes in proportion to its extent; read in row bands to bound memory.
    Returns (sample, info) with info = {stride, offset, n_grid, n_valid, per_path}.
    """
    import rasterio
    from rasterio.windows import Window

    shapes = []
    for p in paths:
        with rasterio.open(p) as src:
            shapes.append((src.height, src.width))
    stride = sample_stride(sum(h * w for h, w in shapes), n_target)
    off = stride // 2 if offset is None else offset
    band = stride * max(1, block_rows // stride)
    parts, per_path, n_grid = [], {}, 0
    for p, (h, w) in zip(paths, shapes, strict=True):
        got = []
        with rasterio.open(p) as src:
            nodata = U8_NODATA if src.nodata is None else src.nodata
            for r0 in range(0, h, band):
                win = Window(0, r0, w, min(band, h - r0))
                a = src.read(1, window=win)
                n_grid += a[off::stride, off::stride].size
                got.append(systematic_sample(a, stride, off, nodata=nodata, scale=100.0))
        v = np.concatenate(got) if got else np.empty(0)
        per_path[str(p)] = int(v.size)
        parts.append(v)
    sample = np.concatenate(parts) if parts else np.empty(0)
    info = {
        "stride": stride,
        "offset": off,
        "n_grid": n_grid,
        "n_valid": int(sample.size),
        "per_path": per_path,
    }
    return sample, info


def mapped_share(sample: np.ndarray, threshold: float | np.ndarray) -> float | np.ndarray:
    """Share of sample pixels with probability >= threshold (scalar or array)."""
    s = np.sort(np.asarray(sample, dtype=np.float64))
    if s.size == 0:
        raise ValueError("empty sample")
    t = np.asarray(threshold, dtype=np.float64)
    share = (s.size - np.searchsorted(s, t, side="left")) / s.size
    return float(share) if share.ndim == 0 else share


def quantise_threshold(threshold: float, step: float = 0.01) -> float:
    """Smallest multiple of `step` that is >= threshold (ceil onto the map grid).

    A uint8 P x 100 map written as floor(100 p) (scripts/aef_predict_tile.py) calls a
    pixel cocoa at grid threshold k / 100 exactly when p >= k / 100, so a threshold on
    the grid gives the same calls on the map and on the continuous probabilities.
    +inf stays +inf.
    """
    t = float(threshold)
    if not math.isfinite(t):
        return t
    k = math.ceil(round(t / step, 9))
    return round(k * step, 10)


def threshold_for_share(
    sample: np.ndarray, target_share: float, step: float | None = None
) -> tuple[float, float]:
    """Threshold whose mapped share (proba >= t) on `sample` is closest to target_share.

    Candidates are the distinct sample values (each gives a distinct share), or with
    `step` the grid 0, step, 2 step, ..., 1 (the thresholds a uint8 P x 100 map can
    express, step 0.01), and +inf (share 0). A tie in distance goes to the higher
    threshold (smaller mapped area). On a grid the achieved share can differ from the
    target by more than one sample pixel; report the achieved share next to the
    threshold.

    Returns:
        (threshold, achieved_share). +inf means "nothing mapped".
    """
    if not 0.0 <= target_share <= 1.0:
        raise ValueError("target_share must lie in [0, 1]")
    s = np.sort(np.asarray(sample, dtype=np.float64))
    if s.size == 0:
        raise ValueError("empty sample")
    if step is None:
        cand = np.append(np.unique(s), np.inf)
    else:
        n_steps = round(1.0 / step)
        cand = np.append(np.round(np.arange(n_steps + 1) * step, 10), np.inf)
    share = (s.size - np.searchsorted(s, cand, side="left")) / s.size
    dist = np.abs(share - target_share)
    # highest threshold among ties (shares are k / n, so compare up to rounding)
    best = np.flatnonzero(dist <= dist.min() + 1e-12)[-1]
    return float(cand[best]), float(share[best])


# --------------------------------------------------------------------------------------
# Result file
# --------------------------------------------------------------------------------------
def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=20, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip()


def _jsonable(obj: Any) -> Any:
    """Plain JSON types; NaN and inf become null so the file is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _find_compositions(obj: Any, path: str = "") -> dict[str, Any]:
    found: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}/{k}"
            if k == "composition":
                found[path or "/"] = v
            else:
                found.update(_find_compositions(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.update(_find_compositions(v, f"{path}/{i}"))
    return found


def _uncomposed_points(obj: Any, covered: bool = False, path: str = "") -> list[str]:
    """Paths of metric blocks ({point: ...}) with no composition at or above them."""
    bad: list[str] = []
    if isinstance(obj, dict):
        covered = covered or "composition" in obj
        if "point" in obj and not covered:
            bad.append(path or "/")
        for k, v in obj.items():
            bad += _uncomposed_points(v, covered, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += _uncomposed_points(v, covered, f"{path}/{i}")
    return bad


def write_result(
    path: str | Path,
    payload: Mapping[str, Any],
    spec_version: int | str,
    data_paths: Mapping[str, Any] | Sequence[Any],
    seeds: Mapping[str, Any] | Sequence[int] | int,
    *,
    started: float | None = None,
    composition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a result JSON with the provenance fields of experiments.yaml.

    Adds git_hash, git_dirty, host, started, finished (UTC ISO), elapsed_s, spec_version,
    data_paths, seeds, and composition (the argument, else every composition found in
    the payload keyed by its JSON path). Keys sorted, indent 2, trailing newline, NaN
    written as null (the repo's pretty-format-json hook accepts the file as is).

    Args:
        started: time.time() at the start of the run (default: when this module was
            imported).

    Raises:
        ValueError: if a metric block (a dict with "point") has no "composition" at or
            above it in the payload (I4: no number without its composition), or the
            payload uses a reserved provenance key.

    Returns:
        The document as written.
    """
    bad = _uncomposed_points(payload)
    if bad:
        raise ValueError(f"metric blocks without composition: {bad[:5]}")
    t0 = _IMPORT_T0 if started is None else float(started)
    now = time.time()
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    meta = {
        "git_hash": _git("rev-parse", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
        "host": socket.gethostname(),
        "started": datetime.fromtimestamp(t0, UTC).isoformat(timespec="seconds"),
        "finished": datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
        "elapsed_s": round(now - t0, 3),
        "spec_version": spec_version,
        "data_paths": data_paths,
        "seeds": seeds,
        "composition": composition if composition is not None else _find_compositions(payload),
    }
    clash = set(meta) & set(payload)
    if clash:
        raise ValueError(f"payload uses reserved keys {sorted(clash)}")
    doc = _jsonable({**payload, **meta})
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return doc
