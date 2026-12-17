"""O3 / U1: the yearly update with new Ghana labels (operational chapter).

The Ghana labels were surveyed in 2024 and 2025, so they match the embeddings of the
2023-2025 window in time. This script asks how much a fraction of them, with their
target-window embeddings, improves the 2019-2021 model on the target window.

Rows (training_window.load_training_rows, as x2_transfer):

    base     --base no-ghana (default, plan 4f): exactly XG's ladder_0 rows, the G run's
             training rows of the training window (2019-2021) with
             x2_transfer.row_country == "civ" (labels by source; forest and WorldCover
             2 km blocks by the country of their block centre, so blocks in Ghana or in
             neither country are not in the base). --base full: every G training row
             (galamsey dropped, b1-shares weights).
    copies   the base rows again with their target-window embeddings (--target-window,
             default 2023-2025; sweep.slice_window, the concat construction of
             rq1_eval's window input), labels unchanged (--reembed all, decided
             2026-11-05; reembed_label_epoch per source): the target window then holds
             both classes in about the base class balance. Without them the
             target-window rows are of one class and a model learns "2023-2025 signature
             = that class" (a window/class confound, seen both ways in the smokes).
             --reembed map re-embeds only the base's forest and WorldCover rows (the
             earlier variant, kept for the record), none nothing.
    rung f   as XG's ladder: every Ghana row (row_country == "ghana": Ghana labels and the
             Ghana forest/WorldCover blocks) of a fraction f of the Ghana label cells, but
             with target-window embeddings only. The cells are drawn as the RQ3 ladder
             draws them (x2_transfer.ladder_cells: Ghana label cells = the group keys of
             the label rows, round(f * n) cells, generator 1000 * seed + round(100 * f));
             f in --fractions, seeds --seeds for f < 1, one draw at f = 1. With --base
             full a rung adds the Ghana label rows only (the blocks are in the base).
    checks   only training rows are added (the held-out cells are not training rows); a
             check refuses any target-window row whose H3 cell is held out and any Ghana
             label row whose unit is held out (other units, e.g. 2 km blocks, may
             straddle a training and a held-out cell, split by cell as in the main fit).
             Per config: rows per source, absolute Ghana counts, the cocoa share of the
             target-window rows against the base share, and their nodata rows.

Compared with the RQ3 ladder at equal f (XG), U1 differs in (a) the embedding epoch: the
Ghana rows enter with 2023-2025 embeddings only and the base is added again in 2023-2025,
and (b) the weight mode: U1 weighs with renorm_by_source (plan 4f), XG's ladder used
RESTRICT (full_set_rows). Both are recorded (comparison_with_rq3_ladder).

Arms (config names <arm>_<100 f>_s<seed>):

    update       base + added. update_0 = the base rows alone (with --base full the
                 main fit exactly);
                 reembed_0 = base + every old label re-embedded, f = 0 (re-embed the old
                 labels, no new labels); update_<f> = reembed_0 + f Ghana target rows
    update_only  the target-window rows alone (every old label re-embedded plus f Ghana
                 label rows, no 2019-2021 rows); f > 0 only. At f = 1 these are GT4's
                 training rows; it differs from GT4 only by being refitted here
    gh           reference: the G run's model of the head (GH_<e> t*), not refitted
    target_only  the target-window-only reference (GT4, --gt4-run/--gt4-results): the
                 GT4 model trained on the target window (GT4_<e> t*), not refitted; a
                 reference, not an upper bound; against gh compare threshold-free only

Hansen GFC loss filter (plan 4f; block proxy decided 2026-11-05): the dataset caches do
not store the pixel coordinates of the forest and WorldCover rows, so by default (block
mode) every map-derived unit, a 2 km block '<source>:blk_<i>_<j>' (lon [i, i+1) x
cc.BLOCK_DEG, lat [j, j+1) x cc.BLOCK_DEG, cc.block_index), gets its Hansen loss share in
--hansen-years (2021-2024, lossyear codes 21-24; GFC-2024 v1.12 ends in 2024) over its
land pixels (datamask 1; cc.hansen_block_loss). Training: a block with a loss share >=
--hansen-block-min-share (10 %, decided 2026-11-05) is dropped with all its rows from the
re-embedded copies (the base rows keep them); "any loss > 0" is recorded as sensitivity.
Evaluation (no refit): the map_derived set on the target window is scored at every
--hansen-eval-shares threshold (none, 1, 5, 10 %; sets map_derived, map_derived_h01, _h05,
_h10, the 10 % row the main one), each with its kept block and row counts. Per source:
blocks and rows dropped and the loss-share distribution (hansen_filter). With
--map-coords (pixel lon/lat, load_map_coords) the rule is per pixel instead; --no-hansen
runs without the filter (recorded).

Weights (weight_mode "renorm_by_source", the rule "same source weights renormalised
over the present sources"): per class, every source of a config's rows, target-window
copies included, gets its b1-shares reference share (drop-adjusted) renormalised over the
sources present, shared equally by its rows, so a row and its copy weigh the same; mean
1 per class (cc.b1_share_weights on the config's rows, as the sweep). On the base rows
alone (update_0) this is the main fit's weighting exactly (asserted). Each config logs
the weighted cocoa share of its target-window rows and the weight share per source.

CV and t* as x2_transfer.fit_config (the sweep's run_cv): grouped five-fold CV
(cc.make_cv_splits, StratifiedGroupKFold, seed --seed) over the config's rows by their
group key, the H3 cell (the G run's h3_cv_groups keys 'h3_<cell>'); an added row keeps
the group key of its base row, so the base and the target-window rows of one cell (and
every other row of that cell) are in one fold. t* = the weighted OOF F1-max.

Evaluation: the held-out units on the target window only, with --drop-classes (default:
the training drop) as rq1_eval, sets --sets (default ghana, field_sets, coldci,
map_derived; COLD-CI is the spill-over, map_derived holds the forest and WorldCover
held-out blocks), the seed --seed draws of rq1_eval.build_sets (--bootstrap), so every
number pairs with GH_<e> and GT4_<e>. Per set: site AUROC (threshold_free unit_mean),
pixel AUROC, recall and FPR at the own t* and at the matched area (AOI sample at the GH
reference share of the head, as GT4), and the site FPR at --recall-targets recall
(unit mean probability, the score of the site AUROC; the highest threshold whose
recall reaches the target), the FPR per background class (forest, worldcover, the Ghana
point classes, COLD-CI background; fpr_by_background_class) at the own t* and the matched
area, all with cluster-bootstrap intervals, and paired deltas of every config against gh
(and gt4).

Configs whose grouped five-fold split leaves one class in the train or test part of a
fold (small update_only rungs) are skipped, as is any config whose fit fails (except a
MemoryError, which stops the run); both are listed in skipped_configs with the reason.

Grid (plan 4f): arm update, head xgb, reembed_0, f in --fractions (0.01, 0.05, 0.25 with
--seeds 0,1,2; 1.0 one draw); --extra-fractions and --extra-update-only (cell seed 0) add
rungs; update_0 only with --fit-update-0 (gh is the reference). Per config the absolute
Ghana counts (polygons, points, units, cells, rows) are recorded, and the result JSON
gives min-max over the cell seeds per f (min_max_over_seeds). The full grid stays
reachable, e.g.
--arms update,update_only --fractions 0.01,0.02,0.05,0.1,0.25,0.5,1.0 --seeds 0,1,2
--fit-update-0.

Memory: one float32 buffer is allocated once with the layout [base rows | re-embedded
old labels | Ghana label copies]: the training rows are read straight into block 1
(load_training_rows extra_rows), the target-window rows of the old labels into block 2
(load_window_rows out=), and per config the drawn Ghana copies are written into block 3;
a config's features are a view (update = buf[:n], update_only = buf[n_base:n]), never a
concatenation. The rows are therefore ordered base, re-embedded, Ghana (not as in
96425bd): the grouped folds stay valid (groups decide them), but CV folds and fits are
not bit-identical to 96425bd. RSS is logged per config, fold and fit.

Lean xgb (--lean-xgb, default on): the xgb fits skip the StandardScaler (tree splits do
not change under its per-feature affine map) and never copy X[tr] or X: each fold's and
the final fit's QuantileDMatrix is built from row batches of the buffer view
(x2_transfer.fit_xgb_lean), and the OOF predictions are made in batches. Folds, weights,
t* and the OOF files are unchanged; the probabilities differ only by the histogram cuts.
The scaled copy path peaked at about the buffer plus 2.8 x (folds) to 3.5 x (refit) the
config's features (X[tr], the scaler's float64 temporary, its scaled copy, the
QuantileDMatrix); the lean path peaks at about the buffer plus 0.7 x the final fit's
features (QuantileDMatrix ~0.6 x resident, ~0.7 x while built) plus ~3 GiB (chunk
copy, float64 weights, int64 class inverse). The buffer is allocated for 2 x the kept
base rows but only its filled rows are resident; for reembed_0 and the update rungs
the config view is about the whole filled buffer, so buffer ~ X. OlmoEarth at full size
(39.2 M rows x 384, X = 56 GiB): 56 + 0.7 x 56 + 3 ~ 98 GiB, ~105 GiB with the other
loaded arrays (server run: loaded RSS 63.5 GiB), against 209-267 GiB on the copy path (oomd
kill at 267 GiB, 2026-11-06). The saved models then hold no scaler (Pipeline [clf], raw features;
meta lean_xgb). --no-lean-xgb restores the scaled copy path.

Writes <out>/u1_result.json, u1_summary.txt, units_<config>_<head>_<window>.parquet,
model_<config>_<head>.joblib + .meta.json (with arm, f, seed, weight_mode, drawn cells),
oof/<config>_<head>.npz (out-of-fold probabilities, y, weights, groups, fold, source and
the logged t*, x2_transfer.save_oof; no operating threshold is computed here),
cost_log.json.

    uv run python scripts/u1_yearly_update.py --run <G run> --results data/results/GH_<e>
        --cache <cache> --aoi-sample <npz> --out data/results/U1_<e>
        [--gt4-run <GT4 run> --gt4-results data/results/GT4_<e>] [--heads xgb]
        [--target-window 2023-2025] [--fractions 0,0.01,...,1.0] [--seeds 0,1,2]
        [--arms update,update_only] [--drop-classes galamsey] [--max-rows N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_common as cc  # noqa: E402
import compass_cost  # noqa: E402
import compass_eval as ce  # noqa: E402
import rq1_eval  # noqa: E402
import training_window as tw  # noqa: E402
import x2_transfer as xt  # noqa: E402
from compass_models import load_model  # noqa: E402

OUT = REPO / "data/results/U1_update"
FRACTIONS = "0.01,0.05,0.25,1.0"  # plan 4f; full grid: 0.01,0.02,0.05,0.1,0.25,0.5,1.0
ARMS = ("update", "update_only")
WEIGHT_MODE = "renorm_by_source"
TARGET_ONLY = "target_only"
HANSEN_HOLDOUT = (
    "forest_bg_holdout",
    "worldcover_bg_holdout",
)  # GT4, the target-window-only reference
SETS = "ghana,field_sets,coldci,map_derived"
ADDED_SOURCES = "ghana_farm,ghana_point"
MAP_NEG_SOURCES = "forest,worldcover"
LABEL_EPOCH = {  # label epoch of the re-embedded sources (labels kept, embeddings moved)
    "coldci": "COLD-CI, Pleiades 2020/2021 (filtered with Kalischek 2019-2021)",
    "cssvd": "CSSVD plots, 2021",
    "forest": "forest map 2020",
    "worldcover": "WorldCover 2020/2021",
}
T0 = time.time()
_log = xt._log


def parse_window(text: str) -> list[int]:
    a, b = (int(x) for x in text.split("-"))
    if b < a:
        raise SystemExit(f"window {text} ends before it starts")
    return list(range(a, b + 1))


def window_name(w: list[int]) -> str:
    return f"{w[0]}-{w[-1]}"


def config_name(arm: str, f: float, seed: int | None) -> str:
    return f"{arm}_0" if f == 0 else f"{arm}_{round(100 * f)}_s{seed}"


def heldout_keys(cache: Path) -> tuple[set[str], set[str]]:
    """Units and H3 cells of every held-out array of the cache (only the key members
    are read)."""
    units: set[str] = set()
    cells: set[str] = set()
    with np.load(cache, allow_pickle=True) as z:
        for k in rq1_eval.COMPONENTS:
            if f"{k}_units" not in z.files:
                continue
            units.update(np.unique(z[f"{k}_units"]).astype(str).tolist())
            g = np.unique(z[f"{k}_groups"]).astype(str)
            cells.update(rq1_eval.awe.h3_cell_ids(g).tolist())
    return units, cells


def reembed_sources(sources: np.ndarray, added_sources: list[str], mode: str,
                    map_sources: list[str]) -> list[str]:  # fmt: skip
    """The sources whose training rows are re-embedded in the target window: every
    source but the Ghana labels (all), the map negatives (map), none (none)."""
    if mode == "all":
        return sorted(set(np.unique(sources).astype(str).tolist()) - set(added_sources))
    if mode == "map":
        return list(map_sources)
    if mode == "none":
        return []
    raise ValueError(f"unknown --reembed {mode!r}")


def candidate_rows(
    sources: np.ndarray,
    groups: np.ndarray,
    added_sources: list[str],
    reembed_src: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(sorted positions of the rows that can be added, the Ghana label cells the
    fractions are drawn from). The cells are the unique group keys of the label rows
    (added_sources); the candidates are every label row plus every row of the
    re-embedded sources (reembed_src)."""
    lab = np.isin(sources, added_sources)
    cells = np.unique(groups[lab])
    m = lab | np.isin(sources, reembed_src or [])
    return np.flatnonzero(m), cells


def nodata_rows(X: np.ndarray, n_years: int) -> np.ndarray:
    """True where a row (n, n_years * D) is all zero in any year (AEF nodata)."""
    if len(X) == 0:
        return np.zeros(0, bool)
    return np.all(X.reshape(len(X), n_years, -1) == 0, axis=2).any(axis=1)


def folds_ok(y: np.ndarray, groups: np.ndarray, seed: int) -> str | None:
    """None when the grouped five-fold split of fit_config has both classes in the
    train and the test part of every fold, else the reason."""
    n_groups = len(np.unique(groups))
    if n_groups < cc.N_SPLITS or len(np.unique(y)) < 2:
        return f"{n_groups} CV groups (cells), {len(np.unique(y))} classes"
    try:
        splits = cc.make_cv_splits(y, groups, "grouped", seed=seed)
    except ValueError as e:
        return f"grouped split failed: {e}"
    for k, (tr, te) in enumerate(splits):
        for part, ix in (("train", tr), ("test", te)):
            if len(np.unique(y[ix])) < 2:
                return f"fold {k} {part} part has one class"
    return None


def check_not_heldout(
    units: np.ndarray, groups: np.ndarray, held_units: set[str], held_cells: set[str]
) -> None:
    """Refuse candidate rows whose unit or H3 cell is held out."""
    bad_u = set(np.unique(units).astype(str).tolist()) & held_units
    cells = set(rq1_eval.awe.h3_cell_ids(np.unique(groups).astype(str)).tolist())
    bad_c = cells & held_cells
    if bad_u or bad_c:
        raise SystemExit(
            f"{len(bad_u)} candidate units and {len(bad_c)} candidate cells are held out "
            f"(e.g. {sorted(bad_u)[:3]} {sorted(bad_c)[:3]}); refusing to train on them"
        )


def draw_added(
    cand_groups: np.ndarray, cells: np.ndarray, f: float, seed: int
) -> tuple[np.ndarray, list[str]]:
    """Positions (into the candidates) of the rows of the cells drawn for (f, seed), and
    the drawn cells (sorted)."""
    if f <= 0:
        return np.zeros(0, np.int64), []
    chosen = xt.ladder_cells(cells, f, seed)
    return np.flatnonzero(np.isin(cand_groups, list(chosen))), sorted(map(str, chosen))


def compact_rows(buf: np.ndarray, keep: np.ndarray, chunk: int = 500_000) -> int:
    """Move the rows `keep` (sorted positions) of buf to its front, in place and chunk by
    chunk (a destination never overtakes its source); returns len(keep)."""
    keep = np.asarray(keep, np.int64)
    if len(keep) and np.any(np.diff(keep) <= 0):
        raise ValueError("keep must be sorted and unique")
    for a in range(0, len(keep), chunk):
        src = keep[a : a + chunk]
        buf[a : a + len(src)] = buf[src]
    return len(keep)


def config_rows(
    arm: str, base_pos: np.ndarray | int, re_pos: np.ndarray, lab_pos: np.ndarray, reembed: bool
) -> tuple[np.ndarray, np.ndarray]:
    """(training-row position of every row of a config, True where the row carries the
    target-window embeddings), in the order of the shared buffer
    [base | re-embedded old labels | Ghana label copies]: update = base (+ the
    re-embedded rows when reembed) + the drawn Ghana rows (lab_pos); update_only = the
    re-embedded rows + the drawn Ghana rows. The features of a config are the matching
    contiguous view of the buffer (buffer_view). base_pos: the base rows' positions (an
    int n means every row 0..n-1, --base full)."""
    if isinstance(base_pos, (int, np.integer)):
        base_pos = np.arange(int(base_pos))
    re_pos = re_pos if reembed else np.zeros(0, np.int64)
    added = np.r_[re_pos, lab_pos].astype(np.int64)
    if arm == "update":
        idx = np.r_[np.asarray(base_pos, np.int64), added]
        is_added = np.r_[np.zeros(len(base_pos), bool), np.ones(len(added), bool)]
    elif arm == "update_only":
        idx, is_added = added, np.ones(len(added), bool)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return idx.astype(np.int64), is_added


def buffer_view(
    buf: np.ndarray, arm: str, n_base: int, n_re: int, X_lab: np.ndarray, lab_sel: np.ndarray,
    reembed: bool,
) -> np.ndarray:  # fmt: skip
    """Write the drawn Ghana label copies (X_lab[lab_sel]) into the third block of the
    buffer and return the config's rows as a view (no copy of the base or the
    re-embedded block). Without reembed the re-embedded block must be empty (n_re = 0)
    or the config must add no Ghana rows (update_0)."""
    k = len(lab_sel)
    if not reembed and n_re and k:
        raise ValueError("a config without re-embedding cannot add Ghana rows behind them")
    o3 = n_base + n_re
    if k:
        buf[o3 : o3 + k] = X_lab[lab_sel]
    end = o3 + k if (reembed or k) else n_base
    return buf[:end] if arm == "update" else buf[n_base:end]


def source_weights(
    y: np.ndarray, sources: np.ndarray, ref_shares: dict[str, dict[str, float]] | None
) -> np.ndarray | None:
    """weight_mode "renorm_by_source": per class, every source of the config's rows
    (copies included) gets its reference share renormalised over the present sources,
    shared equally by its rows (a row and its copy weigh the same), mean 1 per class
    (cc.b1_share_weights on the config's rows). On the base rows alone this is the main
    fit's weighting exactly."""
    if ref_shares is None:
        return None
    return cc.b1_share_weights(y, sources, ref_shares)


def weight_record(
    w: np.ndarray | None, y: np.ndarray, sources: np.ndarray, is_added: np.ndarray
) -> dict[str, Any]:
    """Weighted cocoa share of the target-window rows and of all rows, and the weight
    share of every source per class."""
    ww = np.ones(len(y)) if w is None else w
    out: dict[str, Any] = {}
    a = is_added
    out["target_cocoa_share_weighted"] = (
        float(ww[a & (y == 1)].sum() / ww[a].sum()) if a.any() else None
    )
    out["cocoa_share_weighted"] = float(ww[y == 1].sum() / ww.sum())
    shares: dict[str, dict[str, float]] = {}
    for c, cname in ((1, "cocoa"), (0, "background")):
        m = y == c
        tot = ww[m].sum()
        srcs = np.unique(sources[m])
        shares[cname] = {str(src): float(ww[m & (sources == src)].sum() / tot) for src in srcs}
    out["source_weight_shares"] = shares
    return out


def ghana_counts(units: np.ndarray, sources: np.ndarray, groups: np.ndarray) -> dict[str, int]:
    """Absolute counts of the added Ghana labels: farm polygons, other-land-use points,
    units, cells, rows."""
    farm = sources == "ghana_farm"
    point = sources == "ghana_point"
    return {
        "ghana_rows": int((farm | point).sum()),
        "ghana_units": len(np.unique(units[farm | point])),
        "ghana_polygons": len(np.unique(units[farm])),
        "ghana_points": len(np.unique(units[point])),
        "ghana_cells": len(np.unique(groups[farm | point])),
    }


def load_map_coords(path: Path | None, n_cache: int) -> dict[str, np.ndarray] | None:
    """Pixel lon/lat for the Hansen filter (--map-coords): 'train_lon', 'train_lat'
    aligned with the cache's training rows (cocoa then background; NaN where unknown)
    and '<component>_lon', '<component>_lat' for forest_bg_holdout and
    worldcover_bg_holdout, aligned with the cache's held-out arrays. The dataset caches
    do not store these coordinates (the build discards them), so they come from a
    replay of the map-derived draws."""
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    for k in ("train_lon", "train_lat"):
        if k not in out or len(out[k]) != n_cache:
            raise SystemExit(f"{path}: {k} missing or not of the cache's {n_cache:,} rows")
    return out


def hansen_drop(
    lon: np.ndarray, lat: np.ndarray, first: int, last: int, workers: int
) -> np.ndarray:
    """True where the pixel has Hansen loss in first..last (cc.hansen_loss_after); NaN
    coordinates are never dropped."""
    ok = np.isfinite(lon) & np.isfinite(lat)
    out = np.zeros(len(lon), bool)
    if ok.any():
        out[ok] = cc.hansen_loss_after(lon[ok], lat[ok], first, last, workers)
    return out


def unit_block_shares(
    units: np.ndarray, first: int, last: int, block_loss: Any = None
) -> dict[str, float]:
    """Hansen loss share per map-derived block unit (cc.hansen_block_loss once per
    distinct block; forest and WorldCover keys on the same block share the value)."""
    block_loss = block_loss or cc.hansen_block_loss
    uniq = np.unique(np.asarray(units).astype(str))
    if not len(uniq):
        return {}
    bi, bj = cc.block_index(uniq)
    ij, inv = np.unique(np.c_[bi, bj], axis=0, return_inverse=True)
    _, _, share = block_loss(ij[:, 0], ij[:, 1], first, last)
    return dict(zip(uniq.tolist(), np.asarray(share)[inv.ravel()].tolist(), strict=True))


def block_rule(
    units: np.ndarray, sources: np.ndarray, shares: dict[str, float], min_share: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rows to drop (their block's loss share >= min_share; no land -> kept) and, per
    source, blocks / rows dropped by the main rule and by "any loss > 0" (sensitivity),
    and the loss-share distribution over the source's blocks."""
    units = np.asarray(units).astype(str)
    sh = np.array([shares.get(u, np.nan) for u in units.tolist()], dtype=np.float64)
    drop = np.nan_to_num(sh, nan=-1.0) >= min_share
    anyl = np.nan_to_num(sh, nan=-1.0) > 0
    rec: dict[str, Any] = {}
    for src in np.unique(np.asarray(sources).astype(str)):
        m = np.asarray(sources).astype(str) == src
        ub, first_ix = np.unique(units[m], return_index=True)
        bsh = sh[m][first_ix]
        ok = np.isfinite(bsh)
        q = np.percentile(bsh[ok], [50, 90, 99, 100]).tolist() if ok.any() else [None] * 4
        rec[src] = {
            "blocks": len(ub),
            "rows": int(m.sum()),
            "blocks_dropped": int((np.nan_to_num(bsh, nan=-1.0) >= min_share).sum()),
            "rows_dropped": int((drop & m).sum()),
            "sensitivity_any_loss": {
                "blocks": int((np.nan_to_num(bsh, nan=-1.0) > 0).sum()),
                "rows": int((anyl & m).sum()),
            },
            "blocks_without_land": int((~ok).sum()),
            "loss_share": {
                "p50": q[0], "p90": q[1], "p99": q[2], "max": q[3],
                "share_of_blocks_with_loss": float((bsh[ok] > 0).mean()) if ok.any() else None,
            },
        }  # fmt: skip
    return drop, rec


def eval_set_name(share: float) -> str:
    """map_derived (no Hansen filter) or map_derived_h<percent> (blocks with a loss share
    >= share dropped)."""
    return "map_derived" if share <= 0 else f"map_derived_h{round(100 * share):02d}"


def hansen_eval_sets(
    hold: Any, shares: dict[str, float], eval_shares: list[float], n_draws: int, seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The map_derived evaluation at several block thresholds without refitting: per
    share > 0 an ESet over the map_derived pixels whose block's loss share is below it
    (pixel_mask selects them from the full set's pixel order, which score_configs
    honours), with its own cluster draws (seed). Returns the sets and, per threshold and
    component, the kept / dropped blocks and rows (block_rule)."""
    keys = tuple(k for k in rq1_eval.SETS["map_derived"][1] if k in hold.X)
    out: dict[str, Any] = {}
    rec: dict[str, Any] = {}
    if not keys:
        return out, rec
    for sh in sorted(set(eval_shares)):
        name = eval_set_name(sh)
        masks, r = [], {}
        for k in keys:
            m = hold.meta[k]
            if sh > 0:
                drop, rr = block_rule(m["units"], m["sources"], shares, sh)
            else:
                drop = np.zeros(len(m["units"]), bool)
                rr = {str(src): {"blocks": len(np.unique(np.asarray(m["units"])[np.asarray(m["sources"]) == src])),
                                 "rows": int((np.asarray(m["sources"]) == src).sum()),
                                 "blocks_dropped": 0, "rows_dropped": 0}
                      for src in np.unique(np.asarray(m["sources"]).astype(str))}  # fmt: skip
            masks.append(~drop)
            r[k] = rr
        rec[name] = {"min_share": sh, "components": r}
        if sh <= 0:
            continue  # the plain map_derived set of build_sets
        mask = np.concatenate(masks)
        if not mask.any():
            rec[name]["skipped"] = "no pixel kept"
            continue
        cat = {f: np.concatenate([np.asarray(hold.meta[k][f]) for k in keys])[mask]
               for f in ("units", "sources", "cells", "cls")}  # fmt: skip
        comp = np.concatenate([np.full(len(hold.X[k]), rq1_eval.COMPONENTS[k], np.int8)
                               for k in keys])[mask]  # fmt: skip
        es = ce.make_eval_set(comp, cat["units"], cat["sources"], cat["cells"], cat["cls"])
        eset = rq1_eval.ESet(name, "map-derived", keys, es, ce.make_draws(es.cells, n_draws, seed))
        eset.pixel_mask = mask
        out[name] = eset
    return out, rec


def hansen_filter_holdout(
    hold: Any, coords: dict[str, np.ndarray], first: int, last: int, workers: int, chunk: int
) -> dict[str, int]:
    """Drop the held-out forest and WorldCover pixels with Hansen loss in first..last
    (rq1_eval.filter_pixels, in place; run before any class drop so the coordinates
    align with the cache's arrays). Returns the dropped pixel counts."""
    masks = {k: np.ones(len(v), bool) for k, v in hold.X.items()}
    counts = {}
    for k in HANSEN_HOLDOUT:
        if k not in hold.X:
            continue
        if f"{k}_lon" not in coords:
            raise SystemExit(f"--map-coords has no {k}_lon/_lat for the map_derived filter")
        lon, lat = coords[f"{k}_lon"], coords[f"{k}_lat"]
        if len(lon) != len(hold.X[k]):
            raise SystemExit(f"{k}: {len(lon)} coordinates, the cache {len(hold.X[k])} rows")
        lost = hansen_drop(lon, lat, first, last, workers)
        masks[k] = ~lost
        counts[k] = int(lost.sum())
    rq1_eval.filter_pixels(hold, masks, chunk)
    return counts


def min_max_over_seeds(configs: dict[str, Any], wname: str, targets: list[float]) -> dict:
    """Per arm, head, fraction and set: min and max over the cell seeds of the headline
    numbers (site and pixel AUROC, recall and FPR at own t*, site FPR at the target
    recalls), next to the bootstrap intervals."""
    out: dict[str, Any] = {}
    for key, c in configs.items():
        if c.get("update_fraction") in (None, 0, 0.0) or c.get("arm") is None:
            continue
        head = key.split(":")[1]
        grp = out.setdefault(f"{c['arm']}:{head}:{c['update_fraction']}", {"configs": []})
        grp["configs"].append(key.split(":")[0])
        for sname, blk in c["windows"][wname]["sets"].items():
            sm = blk["summary"]
            lvl = sm.get("primary_level", "unit_vote")
            op = sm["operating_points"]["own_t_star"][lvl]["point"]
            vals = {
                "site_auroc": sm["threshold_free"]["unit_mean"]["point"].get("auroc"),
                "pixel_auroc": sm["threshold_free"]["pixel"]["point"].get("auroc"),
                "recall_own_t_star": op.get("recall"),
                "fpr_own_t_star": op.get("fpr"),
                **{
                    f"site_fpr_at_{recall_key(t)}": sm.get("fpr_at_recall", {})
                    .get(recall_key(t), {})
                    .get("point", {})
                    .get("fpr")
                    for t in targets
                },
            }
            st = grp.setdefault(sname, {})
            for m, v in vals.items():
                if v is None:
                    continue
                lo, hi = st.get(m, [v, v])
                st[m] = [min(lo, v), max(hi, v)]
    return out


def rss_gib() -> tuple[float | None, float | None]:
    """(current, peak) resident set size of this process in GiB (Linux /proc); the
    process peak across the per-step resets of x2_transfer.fit_config (mem_log)."""
    return xt.rss_gib()


def fpr_at_recall(
    score: np.ndarray,
    y: np.ndarray,
    cell: np.ndarray,
    weights: np.ndarray,
    targets: list[float],
    block: int = 250,
) -> dict[float, dict[str, np.ndarray]]:
    """FPR, achieved recall and threshold at the highest threshold whose recall reaches
    each target, for every row of `weights` (B x n_cells cluster-bootstrap counts; item i
    weighs weights[b, cell[i]]). Ties are called together. -> {target: {fpr, recall,
    threshold: (B,)}}; NaN when a replicate has no positive or no negative item."""
    order = np.argsort(-np.asarray(score, np.float64), kind="stable")
    s = np.asarray(score, np.float64)[order]
    pos = np.asarray(y)[order] == 1
    c = np.asarray(cell, np.int64)[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True]) if len(s) else np.zeros(0, np.int64)
    W = np.asarray(weights, np.float64)
    out = {t: {k: np.full(len(W), np.nan) for k in ("fpr", "recall", "threshold")} for t in targets}
    if len(s) == 0:
        return out
    for a in range(0, len(W), block):
        wu = W[a : a + block][:, c]
        tp = np.cumsum(wu * pos, axis=1)[:, ends]
        fp = np.cumsum(wu * ~pos, axis=1)[:, ends]
        P, N = tp[:, -1:], fp[:, -1:]
        with np.errstate(invalid="ignore", divide="ignore"):
            tpr, fpr = tp / P, fp / N
        ok = (P[:, 0] > 0) & (N[:, 0] > 0)
        rows = np.arange(len(wu))
        for t in targets:
            j = np.argmax(tpr >= t - 1e-12, axis=1)
            sl = slice(a, a + len(wu))
            out[t]["fpr"][sl] = np.where(ok, fpr[rows, j], np.nan)
            out[t]["recall"][sl] = np.where(ok, tpr[rows, j], np.nan)
            out[t]["threshold"][sl] = np.where(ok, s[ends[j]], np.nan)
    return out


def recall_key(t: float) -> str:
    return f"recall_{round(100 * t)}"


def add_fpr_at_recall(ev: ce.Evaluation, s: Any, p: np.ndarray, targets: list[float]) -> None:
    """Add the site FPR at the target recalls to an Evaluation in place: points/reps
    under ("fpr_at_recall", "unit_mean", recall_<r>) so ce.paired_delta pairs them, and
    summary["fpr_at_recall"]."""
    es = s.es
    mean_prob = np.bincount(es.pixel_unit, weights=p, minlength=es.n_units) / es.unit_n_pixels
    ucell = ce._cell_index(es, s.draws)[es.unit_cell]
    W = s.draws.weights
    pt = fpr_at_recall(mean_prob, es.unit_y, ucell, np.ones((1, W.shape[1])), targets)
    rp = fpr_at_recall(mean_prob, es.unit_y, ucell, W, targets)
    ev.points["fpr_at_recall"] = {"unit_mean": {recall_key(t): pt[t]["fpr"] for t in targets}}
    ev.reps["fpr_at_recall"] = {"unit_mean": {recall_key(t): rp[t]["fpr"] for t in targets}}
    ev.summary["fpr_at_recall"] = {
        "level": "unit_mean",
        "rule": "highest threshold on the unit mean probability whose site recall reaches "
        "the target; FPR of the background sites at it",
        **{
            recall_key(t): {
                "target": t,
                "point": {k: ce._num(v[0]) for k, v in pt[t].items()},
                "ci95": {"fpr": ce._ci(rp[t]["fpr"])},
            }
            for t in targets
        },
    }


def add_background_fpr(ev: ce.Evaluation, s: Any) -> None:
    """summary["fpr_by_background_class"]: the called-cocoa rate (= FPR) of every
    background class of the set (forest, worldcover, the Ghana point classes, COLD-CI
    background, ...) at each operating point, at the primary unit level and per pixel,
    taken from evaluate's per_class_called_cocoa (same draws, so paired_delta covers
    them under operating_points/<op>/<level>/per_class)."""
    es = s.es
    bg = sorted({str(c) for c in es.unit_cls[es.unit_y == 0]})
    lvl = ev.summary.get("primary_level", "unit_vote")
    out: dict[str, Any] = {"classes": bg, "unit_level": lvl}
    for op, blk in ev.summary["operating_points"].items():
        out[op] = {
            level: {c: blk[level].get("per_class_called_cocoa", {}).get(c) for c in bg}
            for level in (lvl, "pixel")
        }
    ev.summary["fpr_by_background_class"] = out


def reference_model(
    name: str, run: Path, results: Path, head: str, window: list[int]
) -> dict[str, Any]:
    """A run's concat model of `head` on `window`, reloaded, with its own t* from the
    rq1_eval output (results/<config_key>/window_<window>.json)."""
    found = [
        m
        for m in rq1_eval.awe.discover_models(run, {head})
        if m["mode"] == "concat" and list(m["years"]) == list(window)
    ]
    if len(found) != 1:
        raise SystemExit(f"{run}: {len(found)} concat {head} models on {window_name(window)}")
    cfg = found[0]["config_key"]
    doc = json.loads((results / cfg / f"window_{window_name(window)}.json").read_text())
    return {
        "pipe": load_model(found[0]["path"]),
        "meta": {
            "arm": name,
            "config": name,
            "head": head,
            "run": str(run),
            "results": str(results),
            "config_key": cfg,
            "trained_on": window_name(window),
            "t_star": float(doc["thresholds"]["own_t_star"]),
            "cv": None,
        },
    }


def check_gt4(gt4_cfg: dict, run_cfg: dict, cache: Path, summary: dict, dropped: list[str]) -> None:
    """The GT4 run must use the same cache, held-out cells and drop as the G run."""
    tw.check_cache(gt4_cfg, cache)
    a, b = gt4_cfg.get("holdout_cells_sha256"), run_cfg.get("holdout_cells_sha256")
    if a and b and a != b:
        raise SystemExit(f"GT4 held-out cells {a[:12]} differ from the G run's {b[:12]}")
    if sorted(gt4_cfg.get("drop_train_classes") or []) != sorted(
        run_cfg.get("drop_train_classes") or []
    ):
        raise SystemExit("GT4 run drops other training classes than the G run")
    tw.check_results_drop(summary, dropped, "--gt4-results")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help=xt.RUN_HELP)
    ap.add_argument("--results", type=Path, required=True, help=xt.RESULTS_HELP)
    ap.add_argument("--gt4-run", type=Path, default=None, help="GT4 run folder (reference)")
    ap.add_argument("--gt4-results", type=Path, default=None, help="rq1_eval output of --gt4-run")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--aoi-sample", type=Path, default=xt.AOI)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--heads", default="xgb")
    ap.add_argument("--target-window", default="2023-2025")
    ap.add_argument("--fractions", default=FRACTIONS)
    ap.add_argument("--seeds", default="0,1,2", help="cell-draw seeds for f < 1")
    ap.add_argument(
        "--base",
        choices=("no-ghana", "full"),
        default="no-ghana",
        help="base rows: the G training rows without the Ghana labels (no-ghana, plan 4f; the "
        "CIV-only rows of XG's ladder_0) or every G training row (full)",
    )
    ap.add_argument(
        "--map-coords",
        type=Path,
        default=None,
        help="npz of pixel lon/lat for the Hansen filter (load_map_coords)",
    )
    ap.add_argument("--hansen-years", default="2021-2024", help="loss years (GFC v1.12 ends 2024)")
    ap.add_argument(
        "--hansen-block-min-share",
        type=float,
        default=0.10,
        help="block mode: re-embedded forest/WorldCover blocks with at least this Hansen "
        "loss share are dropped (decided 2026-11-05: 10 %%)",
    )
    ap.add_argument(
        "--hansen-eval-shares",
        default="0,0.01,0.05,0.10",
        help="block thresholds of the map_derived evaluation (0 = unfiltered; no refit)",
    )
    ap.add_argument("--hansen-sources", default="forest,worldcover")
    ap.add_argument("--hansen-workers", type=int, default=4)
    ap.add_argument(
        "--no-hansen",
        action="store_true",
        help="run without the Hansen loss filter (recorded)",
    )
    ap.add_argument("--arms", default="update", help=f"of {','.join(ARMS)}")
    ap.add_argument(
        "--extra-fractions",
        default="",
        help="more update fractions (with --seeds), e.g. 0.01",
    )
    ap.add_argument(
        "--extra-update-only",
        default="",
        help="update_only fractions fitted with cell seed 0 only, e.g. 0.25",
    )
    ap.add_argument(
        "--fit-update-0",
        action="store_true",
        help="also refit update_0 (= the main fit; gh is the reference, so off by default)",
    )
    ap.add_argument("--added-sources", default=ADDED_SOURCES)
    ap.add_argument(
        "--reembed",
        choices=("all", "map", "none"),
        default="all",
        help="training rows re-embedded in the target window in every rung: every non-Ghana "
        "row (all, decided 2026-11-05), only the map negatives (map, the earlier variant), "
        "or none",
    )
    ap.add_argument(
        "--map-negative-sources",
        default=MAP_NEG_SOURCES,
        help="the map-negative sources of --reembed map",
    )
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--recall-targets", default="0.9,0.95")
    ap.add_argument("--drop-train-classes", default=None, help="check only (the run's)")
    ap.add_argument("--drop-classes", default=None, help="held-out drop (default: training)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="CV folds and draws; = the run's")
    ap.add_argument("--head-seed", type=int, default=None)
    ap.add_argument("--allow-seed-override", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=None, help="xgb/rf threads (default all)")
    ap.add_argument(
        "--lean-xgb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="xgb fits without the StandardScaler and without per-fold copies of the "
        "features (x2_transfer.fit_xgb_lean: QuantileDMatrix from row batches of the "
        "buffer); --no-lean-xgb is the scaled copy path of the earlier runs",
    )
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--max-rows", type=int, default=None, help="subsample (quick test only)")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    heads = args.heads.split(",")
    arms = args.arms.split(",")
    if bad := [a for a in arms if a not in ARMS]:
        raise SystemExit(f"unknown arms {bad} (choose from {ARMS})")

    def fl(text: str) -> list[float]:
        return sorted({float(x) for x in text.split(",") if x.strip()})

    fractions = fl(args.fractions + "," + args.extra_fractions)
    extra_only = fl(args.extra_update_only)
    if any(f < 0 or f > 1 for f in fractions + extra_only):
        raise SystemExit("fractions must lie in [0, 1]")
    seeds = [int(x) for x in args.seeds.split(",")]
    targets = [float(x) for x in args.recall_targets.split(",")]
    added_sources = args.added_sources.split(",")
    map_neg = args.map_negative_sources.split(",")
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    cache = cc.remap_path(args.cache) or cc.remap_path(run_cfg["dataset_cache"])
    years = [int(y) for y in run_cfg["years"]]
    train = parse_window(run_cfg["windows"][0])
    target = parse_window(args.target_window)
    wname = window_name(target)
    if len(target) != len(train) or not set(target) <= set(years):
        raise SystemExit(f"--target-window {wname}: {len(train)} years within {years}")
    setup = tw.setup_from_run(run_cfg, args.drop_train_classes, cache)
    _, head_seed = tw.resolve_seeds(run_cfg, args.seed, args.head_seed, args.allow_seed_override)
    dropped = tw.eval_drop(args.drop_classes, setup)
    summary = json.loads((args.results / "rq1_eval_summary.json").read_text())
    tw.check_heads(args.run, heads, train, summary)
    tw.check_results_drop(summary, dropped, str(args.results))
    if (args.gt4_run is None) != (args.gt4_results is None):
        raise SystemExit("give --gt4-run and --gt4-results together")
    if args.gt4_run is not None:
        gt4_cfg = json.loads((args.gt4_run / "run_config.json").read_text())
        gt4_summary = json.loads((args.gt4_results / "rq1_eval_summary.json").read_text())
        check_gt4(gt4_cfg, run_cfg, cache, gt4_summary, dropped)
        tw.check_heads(args.gt4_run, heads, target, None)
    ref_shares = summary["reference_shares"]
    grid = float(ref_shares[heads[0]].get("grid", 0.01))
    args.out.mkdir(parents=True, exist_ok=True)
    cost = compass_cost.CostLog(what="U1 yearly update", run=str(args.run), cache=str(cache))

    hy = parse_window(args.hansen_years)
    hansen_src = args.hansen_sources.split(",")
    hmode = "none" if args.no_hansen else ("coords" if args.map_coords else "block")
    hansen: dict[str, Any] = {
        "applied": not args.no_hansen,
        "mode": hmode,
        "block_min_share": args.hansen_block_min_share if hmode == "block" else None,
        "loss_years": [hy[0], hy[-1]],
        "sources": hansen_src,
        "hansen_last_year_available": cc.HANSEN_VERSION_LAST_YEAR,
    }

    # one buffer [base | re-embedded base rows | Ghana rows], sized once the kept rows
    # are known (re-embedded + Ghana rows never exceed the kept rows: they are disjoint
    # subsets); the training rows are read straight into the first block
    def extra_rows(y_k: np.ndarray, src_k: np.ndarray) -> int:
        return len(y_k)

    _log(f"Loading the training rows (set-up {setup.record()}) ...")
    with cost.stage("load_training"):
        rows = tw.load_training_rows(
            cache, years, train, setup, args.chunk, max_rows=args.max_rows, seed=args.seed,
            extra_rows=extra_rows,
        )  # fmt: skip
    buf = rows.extra.pop("buffer")
    n_rows = len(rows.y)
    is_lab = np.isin(rows.sources, added_sources)
    cells = np.unique(rows.groups[is_lab])  # the Ghana label cells (XG's ladder cells)
    country_counts: dict[str, Any] = {}
    if args.base == "no-ghana":
        # exactly XG's ladder_0 rows and rung pool (x2_transfer.row_country: labels by
        # source, forest/WorldCover blocks by the country of their 2 km block centre)
        country, country_counts["blocks"] = xt.row_country(rows.units, rows.sources)
        base_pos = np.flatnonzero(country == "civ")
        pool_pos = np.flatnonzero(country == "ghana")
        country_counts["rows"] = {
            k: int(v) for k, v in zip(*np.unique(country, return_counts=True), strict=True)
        }
    else:
        base_pos = np.arange(n_rows)
        pool_pos = np.flatnonzero(is_lab)
    if args.reembed == "all":
        re_pos = base_pos if args.base == "no-ghana" else np.flatnonzero(~is_lab)
    elif args.reembed == "map":
        re_pos = base_pos[np.isin(rows.sources[base_pos], map_neg)]
    else:
        re_pos = np.zeros(0, np.int64)
    re_src = sorted(set(np.unique(rows.sources[re_pos]).astype(str).tolist()))
    held_units, held_cells = heldout_keys(cache)
    # Ghana label units must not be held out at all; other units (2 km blocks, COLD-CI
    # polygons) can have pixels on both sides of a cell split (training and held-out
    # cells, as in the main fit), so every target-window row is checked by cell
    lab_rows = pool_pos[is_lab[pool_pos]]
    check_not_heldout(rows.units[lab_rows], rows.groups[lab_rows], held_units, held_cells)
    tgt = np.r_[re_pos, pool_pos]
    check_not_heldout(rows.units[tgt], rows.groups[tgt], set(), held_cells)
    lab_pos = pool_pos  # the rows a rung draws from (by cell)

    # Hansen GFC loss filter on the re-embedded copies (the base rows keep them)
    coords = load_map_coords(args.map_coords, rows.n_rows_cache)
    block_shares: dict[str, float] = {}
    if hmode == "block":
        is_h = np.isin(rows.sources[re_pos], hansen_src)
        is_hp = np.isin(rows.sources[lab_pos], hansen_src)
        with np.load(cache, allow_pickle=True) as z:
            held_u = [z[f"{k}_units"] for k in HANSEN_HOLDOUT if f"{k}_units" in z.files]
        all_units = np.concatenate([rows.units[re_pos[is_h]].astype(str),
                                    rows.units[lab_pos[is_hp]].astype(str)]
                                   + [np.asarray(u).astype(str) for u in held_u])  # fmt: skip
        with cost.stage("hansen_blocks", n_pixels=len(np.unique(all_units))):
            block_shares = unit_block_shares(all_units, hy[0], hy[-1])
        drop_h, rec = block_rule(rows.units[re_pos[is_h]], rows.sources[re_pos[is_h]],
                                 block_shares, args.hansen_block_min_share)  # fmt: skip
        drop = np.zeros(len(re_pos), bool)
        drop[np.flatnonzero(is_h)[drop_h]] = True
        hansen["reembedded"] = rec
        re_pos = re_pos[~drop]
        drop_p, rec_p = block_rule(rows.units[lab_pos[is_hp]], rows.sources[lab_pos[is_hp]],
                                   block_shares, args.hansen_block_min_share)  # fmt: skip
        dp = np.zeros(len(lab_pos), bool)
        dp[np.flatnonzero(is_hp)[drop_p]] = True
        hansen["ghana_blocks"] = rec_p
        lab_pos = lab_pos[~dp]
        _log(
            f"Hansen loss {hy[0]}-{hy[-1]} (blocks, share >= {args.hansen_block_min_share}): "
            + "; ".join(
                f"{k} {v['blocks_dropped']:,}/{v['blocks']:,} blocks, {v['rows_dropped']:,} rows "
                f"(any loss: {v['sensitivity_any_loss']['blocks']:,} blocks, "
                f"{v['sensitivity_any_loss']['rows']:,} rows)"
                for k, v in rec.items()
            )
        )
    elif coords is not None:
        is_h = np.isin(rows.sources[re_pos], hansen_src)
        ci = rows.cache_index[re_pos[is_h]]
        lost = hansen_drop(coords["train_lon"][ci], coords["train_lat"][ci], hy[0], hy[-1],
                           args.hansen_workers)  # fmt: skip
        drop = np.zeros(len(re_pos), bool)
        drop[np.flatnonzero(is_h)[lost]] = True
        src_d, n_d = np.unique(rows.sources[re_pos[drop]], return_counts=True)
        hansen["reembedded_dropped"] = {str(a): int(b) for a, b in zip(src_d, n_d, strict=True)}
        hansen["reembedded_checked"] = int(is_h.sum())
        hansen["reembedded_no_coords"] = int((~np.isfinite(coords["train_lon"][ci])).sum())
        re_pos = re_pos[~drop]
        _log(
            f"Hansen loss {hy[0]}-{hy[-1]}: re-embedded rows dropped {hansen['reembedded_dropped']}"
        )
    n_re = len(re_pos)

    # base rows moved to the buffer's front (--base no-ghana: XG's ladder_0 rows)
    if args.base == "no-ghana":
        compact_rows(buf, base_pos, args.chunk)
    n_base = len(base_pos)
    rows.X = None  # block 1 of the buffer now holds the base rows only
    lab_groups = rows.groups[lab_pos]
    base_cocoa = float(rows.y[base_pos].mean())
    _log(
        f"base ({args.base}) {n_base:,} of {n_rows:,} training rows (cocoa share "
        f"{base_cocoa:.3f}); {len(lab_pos):,} Ghana rows (labels and, with no-ghana, the "
        f"Ghana blocks) for the rungs, drawn by {len(cells):,} Ghana label cells; "
        f"{n_re:,} re-embedded rows of {re_src} (--reembed {args.reembed}); buffer "
        f"{buf.shape} {buf.nbytes / 2**30:.1f} GiB"
    )
    with cost.stage(f"load_added:{wname}", n_pixels=n_re + len(lab_pos)):
        tw.load_window_rows(cache, years, target, rows.cache_index[re_pos], args.chunk,
                            out=buf[n_base : n_base + n_re])  # fmt: skip
        X_lab = tw.load_window_rows(cache, years, target, rows.cache_index[lab_pos], args.chunk)
    re_nodata = int(nodata_rows(buf[n_base : n_base + n_re], len(target)).sum())
    lab_nodata = nodata_rows(X_lab, len(target))
    _log(f"loaded the target-window rows; RSS {xt.fmt(rss_gib()[0])} GiB")

    # (config name, arm, f, cell seed, old labels re-embedded)
    plan: list[tuple[str, str, float, int | None, bool]] = []
    if args.fit_update_0 and "update" in arms:
        plan.append(("update_0", "update", 0.0, None, False))  # the base rows alone
    if re_src and "update" in arms:
        plan.append(("reembed_0", "update", 0.0, None, True))
    for arm in arms:
        for f in fractions:
            if f > 0:
                plan.extend(
                    (config_name(arm, f, s), arm, f, s, True)
                    for s in (seeds[:1] if f >= 1 else seeds)
                )
    for f in extra_only:
        if f > 0 and config_name("update_only", f, 0) not in {p[0] for p in plan}:
            plan.append((config_name("update_only", f, 0), "update_only", f, 0, True))

    models: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for name, arm, f, s, reembed in plan:
        sel_lab, drawn = draw_added(lab_groups, cells, f, s if s is not None else 0)
        n_lab = len(sel_lab)  # Ghana rows of the drawn cells (labels and Ghana blocks)
        if f > 0 and n_lab == 0:
            skipped[name] = f"round({f} * {len(cells)}) = 0 cells (no Ghana label rows)"
            _log(f"config {name} skipped: {skipped[name]}")
            continue
        idx, is_added = config_rows(arm, base_pos, re_pos, lab_pos[sel_lab], reembed)
        y, groups, srcs = rows.y[idx], rows.groups[idx], rows.sources[idx]
        why = folds_ok(y, groups, args.seed)
        if why is not None:
            skipped[name] = why
            _log(f"config {name} skipped: {why}")
            continue
        X = buffer_view(buf, arm, n_base, n_re, X_lab, sel_lab, reembed)
        if len(X) != len(idx):
            raise RuntimeError(f"{name}: view of {len(X)} rows for {len(idx)} row labels")
        w = source_weights(y, srcs, rows.reference_shares)
        full_base = name == "update_0" and args.base == "full" and w is not None
        if full_base and not np.array_equal(w, rows.weights()):
            raise RuntimeError("update_0 weights differ from the main fit's")
        y_add = y[is_added]
        src_add, n_src = np.unique(srcs[is_added], return_counts=True)
        wrec = weight_record(w, y, srcs, is_added)
        lab_rows = lab_pos[sel_lab]
        meta = {
            "arm": arm,
            "update_fraction": f,
            "cell_seed": s,
            "base": args.base,
            "weight_mode": WEIGHT_MODE if w is not None else None,
            "target_window": wname,
            "training_window": window_name(train),
            "added_sources": added_sources,
            "reembed": args.reembed if reembed else "none",
            "reembed_sources": re_src if reembed else [],
            "reembed_label_epoch": {
                src: LABEL_EPOCH.get(src, "as in the cache") for src in (re_src if reembed else [])
            },
            "hansen_filter": hansen["applied"] if reembed else None,
            "cells_drawn": len(drawn),
            "cells_total": len(cells),
            **ghana_counts(rows.units[lab_rows], rows.sources[lab_rows], rows.groups[lab_rows]),
            "n_rows": len(idx),
            "n_added_rows": int(is_added.sum()),
            "n_added_pos": int(y_add.sum()),
            "added_cocoa_share": float(y_add.mean()) if len(y_add) else None,
            "base_cocoa_share": base_cocoa,
            **wrec,
            "n_added_ghana_rows": n_lab,
            "n_added_reembedded_rows": int(is_added.sum()) - n_lab,
            "n_added_by_source": {str(a): int(b) for a, b in zip(src_add, n_src, strict=True)},
            "n_added_nodata": (re_nodata if reembed else 0) + int(lab_nodata[sel_lab].sum()),
            "n_base_rows": int((~is_added).sum()),
        }
        _log(
            f"config {name}: {len(idx):,} rows ({meta['n_added_rows']:,} target-window rows; "
            f"Ghana {meta['ghana_polygons']:,} polygons, {meta['ghana_points']:,} points, "
            f"{meta['ghana_cells']:,} cells, {n_lab:,} rows; target-window cocoa share rows "
            f"{xt.fmt(meta['added_cocoa_share'])} / weighted "
            f"{xt.fmt(wrec['target_cocoa_share_weighted'])} vs base {base_cocoa:.3f}; by "
            f"source {meta['n_added_by_source']}; weight shares "
            f"{ {c: {k: round(v, 3) for k, v in d.items()} for c, d in wrec['source_weight_shares'].items()} }; "
            f"nodata {meta['n_added_nodata']}; RSS {xt.fmt(rss_gib()[0])} GiB)"
        )
        if arm == "update_only" and f >= 1 and args.reembed == "all":
            _log(
                f"  {name}: every training row in the target window only, as the "
                "target-window-only reference (GT4); it differs by the refit here (this CV's "
                "t*) and the Hansen filter, not by its rows"
            )
        for head in heads:
            try:
                pipe, finfo = xt.fit_config(
                    name, head, X, y, groups, args.seed, cost, args.out, w,
                    n_jobs=args.n_jobs, head_seed=head_seed, oof_dir=args.out / "oof",
                    sources=srcs, lean=args.lean_xgb, mem_log=True,
                )  # fmt: skip
            except MemoryError:
                raise  # out of memory is never a skipped config
            except Exception as e:  # a failing config is recorded, never stops the run
                skipped[f"{name}:{head}"] = f"fit failed: {type(e).__name__}: {e}"
                _log(f"config {name} {head} skipped: {skipped[f'{name}:{head}']}")
                continue
            rss, peak = rss_gib()
            full = {**meta, **finfo, "config": name, "head": head, "rss_gib": rss,
                    "peak_rss_gib": peak}  # fmt: skip
            mp = Path(finfo["model_path"]).with_suffix(".meta.json")
            mp.write_text(json.dumps({**full, "cells": drawn}, indent=1))
            models[f"{name}:{head}"] = {"pipe": pipe, "meta": full}
            _log(f"  {name} {head}: RSS {xt.fmt(rss)} GiB, peak {xt.fmt(peak)} GiB")
        del X
    del buf, X_lab

    for head in heads:
        models[f"gh:{head}"] = reference_model("gh", args.run, args.results, head, train)
        if args.gt4_run is not None:  # GT4: the target-window-only reference
            models[f"{TARGET_ONLY}:{head}"] = reference_model(
                TARGET_ONLY, args.gt4_run, args.gt4_results, head, target
            )

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(cache, years, args.chunk)
    if hmode == "coords" and coords is not None:  # before the class drop: coords align
        hansen["heldout_dropped"] = hansen_filter_holdout(
            hold, coords, hy[0], hy[-1], args.hansen_workers, args.chunk
        )
        _log(f"Hansen loss {hy[0]}-{hy[-1]}: held-out map-derived pixels dropped "
             f"{hansen['heldout_dropped']}")  # fmt: skip
    class_drop = tw.drop_holdout(hold, dropped, args.chunk)
    all_sets, skipped_sets, _ = rq1_eval.build_sets(hold, args.bootstrap, args.seed)
    sets = {k: v for k, v in all_sets.items() if k in args.sets.split(",")}
    if hmode == "block" and "map_derived" in sets:
        eval_shares = [float(x) for x in args.hansen_eval_shares.split(",")]
        h_sets, hansen["heldout"] = hansen_eval_sets(
            hold, block_shares, eval_shares, args.bootstrap, args.seed
        )
        sets.update(h_sets)
        hansen["eval_shares"] = eval_shares
        hansen["eval_main"] = eval_set_name(args.hansen_block_min_share)
        for name, r in hansen["heldout"].items():
            kept = {k: {src: (v["blocks"] - v["blocks_dropped"], v["rows"] - v["rows_dropped"])
                        for src, v in c.items()} for k, c in r["components"].items()}  # fmt: skip
            _log(f"Hansen eval {name}: kept (blocks, rows) {kept}")
    aoi = rq1_eval.AoiSample(args.aoi_sample)

    def on_eval(ev: ce.Evaluation, s: Any, p: np.ndarray) -> None:
        add_fpr_at_recall(ev, s, p, targets)
        add_background_fpr(ev, s)

    configs, evals = xt.score_configs(
        models, hold, sets, aoi, ref_shares, grid, cost, args.out, years, args.chunk,
        windows=(wname,), on_eval=on_eval,
    )  # fmt: skip
    refs = ["gh"] + ([TARGET_ONLY] if args.gt4_run is not None else [])
    for ref in refs:
        xt.add_deltas(configs, evals, sets, reference=ref, windows=(wname,))

    result: dict[str, Any] = {
        **tw.provenance(rows, dropped, class_drop),
        "git_hash": xt._git_hash(),
        "g_run": str(args.run),
        "gh_results": str(args.results),
        "target_window_only_reference": {
            "name": TARGET_ONLY,
            "run": str(args.gt4_run) if args.gt4_run else None,
            "results": str(args.gt4_results) if args.gt4_results else None,
            "note": "GT4: every training row in the target window only; a reference, "
            "not an upper bound; compared with gh threshold-free only",
        },
        "base": args.base,
        "hansen_filter": hansen,
        "cache": str(cache),
        "training_window": window_name(train),
        "target_window": wname,
        "fractions": fractions,
        "cell_seeds": seeds,
        "arms": arms,
        "added_sources": added_sources,
        "reembed": args.reembed,
        "reembed_sources": re_src,
        "reembed_label_epoch": {src: LABEL_EPOCH.get(src, "as in the cache") for src in re_src},
        "base_cocoa_share": base_cocoa,
        "candidate_reembedded_rows": int(n_re),
        "candidate_ghana_rows": len(lab_pos),
        "row_country": country_counts,
        "comparison_with_rq3_ladder": (
            "base = XG's ladder_0 rows (row_country == civ) and a rung adds every Ghana row "
            "of the drawn cells as XG's ladder (same ladder_cells draws), but U1 gives the "
            "Ghana rows 2023-2025 embeddings only and adds the base re-embedded in "
            "2023-2025, and weighs with renorm_by_source where XG's ladder used RESTRICT "
            "(full_set_rows): at equal f the two differ in (a) the embedding epoch of the "
            "Ghana rows plus the re-embedded base and (b) the weight mode"
        )
        if args.base == "no-ghana"
        else None,
        "peak_rss_gib": rss_gib()[1],
        "candidate_cells": len(cells),
        "weight_mode": WEIGHT_MODE if rows.reference_shares is not None else None,
        "cv": "grouped five-fold (StratifiedGroupKFold) over the config's rows by group key "
        "(H3 cell); added rows keep their base row's key, so one cell is in one fold",
        "recall_targets": targets,
        "bootstrap": {"n_draws": args.bootstrap, "seed": args.seed},
        "reference_shares": {h: ref_shares[h] for h in heads},
        "sets": sorted(sets),
        "skipped_sets": skipped_sets,
        "skipped_configs": skipped,
        "configs": configs,
        "min_max_over_seeds": min_max_over_seeds(configs, wname, targets),
    }
    result["elapsed_s"] = time.time() - T0
    cost.write(args.out / "cost_log.json")
    (args.out / "u1_result.json").write_text(json.dumps(ce._jsonable(result), indent=1))
    lines = [f"U1 yearly update on {wname}: site AUROC / pixel AUROC / R, FPR at t* / "
             f"R, FPR matched / FPR at {targets} recall (sites) / background-class FPR at t*"]  # fmt: skip
    for key, cres in configs.items():
        for sname, blk in cres["windows"][wname]["sets"].items():
            sm = blk["summary"]
            tf = sm["threshold_free"]
            lvl = sm.get("primary_level", "unit_vote")
            op = {
                k: sm["operating_points"][k][lvl]["point"] for k in ("own_t_star", "matched_area")
            }
            far = sm.get("fpr_at_recall", {})
            fr = " ".join(
                xt.fmt(far.get(recall_key(t), {}).get("point", {}).get("fpr")) for t in targets
            )
            bgf = sm.get("fpr_by_background_class", {})
            bg_t = bgf.get("own_t_star", {}).get(bgf.get("unit_level"), {})
            bgs = " ".join(f"{c}={xt.fmt((v or {}).get('point'))}" for c, v in bg_t.items())
            lines.append(
                f"  {key:22s} {sname:10s} {xt.fmt(tf['unit_mean']['point'].get('auroc'))} "
                f"{xt.fmt(tf['pixel']['point'].get('auroc'))} | "
                f"{xt.fmt(op['own_t_star'].get('recall'))} {xt.fmt(op['own_t_star'].get('fpr'))} | "
                f"{xt.fmt(op['matched_area'].get('recall'))} {xt.fmt(op['matched_area'].get('fpr'))} | {fr} | {bgs}"
            )
    (args.out / "u1_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _log(f"wrote {args.out} ({time.time() - T0:.0f}s)")


if __name__ == "__main__":
    main()
