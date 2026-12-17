"""E4: the Kalischek 2023 cocoa map scored on the held-out units of the base run B1.

experiments.yaml rq2_errors.E4, headline_claim.kalischek_wording_rule,
protocol.operating_points / matched_area / evaluation_units / intervals, and the
coordinate item of infrastructure I13 (held-out side).

The published Kalischek probability map (Oct 2018 to Dec 2021 composite) is sampled at
the centre of every held-out pixel of B1 and scored with the same compass_eval machinery,
the same evaluation units and the same seed-0 cluster bootstrap draws as our models, so
the paired differences (ours minus Kalischek) that the wording rule asks for come from
one set of replicates.

Steps
-----
1. Held-out pixel coordinates (I13). The dataset cache stores no coordinates, so the
   held-out side of aef_yearwindow_sweep.build_wide_dataset is re-run with the B1
   arguments (run_config.json: all cached years, holdout cells from holdout_cells.json,
   holdout_frac, ring_buffer, seed, small-patch rule, tile dedupe): the five extractor
   calls of the held-out block (Ghana farms, Ghana other-land-use points, CSSVD held-out
   plots, COLD-CI cocoa and background), through an AefReader that also records the
   tile whose grid each polygon was read on (the routing tile of the extractor's
   centroid, or 30NVN for CSSVD, which reads cc.aef_path). The re-extracted rows are
   checked against the cache: unit id per row, H3 group key per row and the int8 pixel
   values must be identical, so the coordinates belong to exactly the cached pixels in
   cache row order. Row/col are taken on the grid tile from the AEF tile transform (the
   Kalischek tiles share it, checked) and must hit a pixel centre. Written to
   heldout_pixel_coords.npz, reused on later runs (--reextract forces a rebuild; a reused
   file is checked against the cache's unit arrays).
2. Kalischek P x 100 (uint8, 255 nodata) at each held-out pixel by exact row/col on the
   grid tile's kalischek_prob_<MGRS>_uint8.tif. Pixels where Kalischek is nodata are
   dropped from both products' rows; a unit with no valid pixel left is dropped
   (protocol.matched_area.matched_units). Counts per set are written.
3. Our probabilities: the B1 concat model of --head (training window 2019-2021) is
   re-applied to the cached held-out pixels for windows 2019-2021 and 2023-2025 (unit
   mean probabilities are checked against the rq1_eval unit tables) at its own t* and
   its matched-area threshold (both from <results>/<config_key>/window_<w>.json).
4. Operating points. Kalischek: the published 0.65, and matched area: the 0.01-grid
   threshold whose share on the AOI sample (aux_pixels.npz, pixels with Kalischek data)
   is closest to our reference share (rq1_eval_summary.json reference_shares[head],
   the 2019-2021 window at own t*; xgb 0.3607).
5. Sets field_sets, ghana, cssvd, coldci (rq1_eval.SETS; COLD-CI labelled circular: its
   cocoa class was selected with Kalischek P >= 0.65). Draws: compass_eval.make_draws on
   the cells of the full (unmatched) set, --bootstrap draws, --seed, exactly as rq1_eval,
   so the fingerprints equal B1's (checked); the matched set is a subset of those cells.
   Both products are scored on the matched set with compass_eval.evaluate
   (mean_primary_sources ghana_point and cssvd, Wilson intervals under 20 cells).
6. Comparisons (paired, compass_eval.paired_delta on operating points renamed to one
   key): ours 2019-2021 at matched area vs Kalischek at matched area (the wording rule's
   comparison), ours 2019-2021 at own t* vs Kalischek at 0.65, and the same two for ours
   2023-2025. Detection = primary-row called-cocoa rate of the cocoa units of field_sets;
   commission = primary-row called-cocoa rate (FPR) of the Ghana other-land-use units of
   the ghana set. Verdict per headline_claim.kalischek_wording_rule:
       comparable               both intervals include zero
       higher on these units    detection interval > 0 and commission interval not > 0
       lower on these units     otherwise
   The young-farm split is applied only if unit_attrs_json carries a young-farm flag
   (it does not in B1; the result says so).

Outputs (--out, default data/results/E4_kalischek)
-------
heldout_pixel_coords.npz  per held-out component <c>: <c>_units, <c>_lon, <c>_lat,
                          <c>_row, <c>_col, <c>_tile (grid tile), in cache row order;
                          meta_json (how it was built, checks)
kalischek_pixels.npz      per component <c>_kalischek_p100 (uint8, 255 nodata), same order
kalischek_units.parquet   one row per held-out unit of the five components: Kalischek
                          n valid pixels, mean P, votes and primary calls at 0.65 and at
                          the matched threshold, next to our window 2019-2021 and
                          2023-2025 mean_prob / votes / primary calls from the rq1_eval
                          unit tables (all pixels) and our mean on the matched pixels
e4_result.json            compass_eval.write_result: per set and product the evaluation
                          summary on the matched units, the comparisons with paired
                          deltas and verdicts, matching counts, checks, provenance
e4_summary.txt            the numbers in plain text

COLD-CI caps: the re-extraction passes the run_config's coldci_max_polygons and
coldci_max_px_per_polygon (None = no cap) to extract_coldci_multiyear; a run_config
without them (runs before the cap fix) keeps the extractor defaults it was built with.

--drop-classes (e.g. galamsey) drops those held-out units, as rq1_eval --drop-classes,
after loading and before the sets and draws; it must equal the --results output's list
(checked), so the units and draw fingerprints match the evaluation. The coordinate file
always holds every held-out pixel. AEF runs only (the re-extraction reads AEF).

Usage:
    uv run python scripts/e4_kalischek_units.py \
        --run data/aef/yrwindow_20261101_054601_drop-galamsey \
        --results data/results/h200_gh/results/GH_aef --drop-classes galamsey \
        --out data/results/E4_kalischek_G --bootstrap 2000 --seed 0 --head xgb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import rasterio
import rasterio.transform
import rasterio.windows

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUN = REPO_ROOT / "data/aef/yrwindow_20261011_091359"
DEFAULT_RESULTS = REPO_ROOT / "data/results/B1_aef"
DEFAULT_OUT = REPO_ROOT / "data/results/E4_kalischek"
DEFAULT_SPEC = REPO_ROOT / "experiments.yaml"
KALISCHEK_NODATA = 255
PUBLISHED_THRESHOLD = 0.65
MAP_GRID = 0.01
CSSVD_GRID_TILE = "30NVN"  # extract_cssvd_multiyear reads cc.aef_path(year), the 30NVN file
CENTRE_TOL = 1e-3  # max |fractional pixel offset - 0.5| of a pixel centre

# Held-out components scored here (rq1_eval.COMPONENTS without the map-derived blocks).
COMPONENTS = {
    "ghana_cocoa_holdout": 1,
    "ghana_bg_holdout": 0,
    "cssvd_cocoa_holdout": 1,
    "coldci_cocoa_holdout": 1,
    "coldci_bg_holdout": 0,
}
SET_NAMES = ("field_sets", "ghana", "cssvd", "coldci")
CIRCULAR_SETS = ("coldci",)
CIRCULAR_NOTE = (
    "circular: COLD-CI cocoa polygons are WAC plots kept where Kalischek P >= 0.65 and part "
    "of its background was drawn from P <= 0.02, so the Kalischek rows on this set are an "
    "upper bound by construction and are not compared"
)
OFFSET_NOTE = (
    "window offset: Kalischek composite Oct 2018 - Dec 2021 vs our 2019-2021 window; both "
    "scored on 2024/25 Ghana farms and points and 2026 CSSVD plots"
)
WINDOWS = ("2019-2021", "2023-2025")
# (comparison id, our window, our operating point, Kalischek operating point)
COMPARISONS = (
    ("w2019-2021_matched_vs_kal_matched", "2019-2021", "matched_area", "matched_area"),
    ("w2019-2021_tstar_vs_kal_065", "2019-2021", "own_t_star", "kalischek_065"),
    ("w2023-2025_matched_vs_kal_matched", "2023-2025", "matched_area", "matched_area"),
    ("w2023-2025_tstar_vs_kal_065", "2023-2025", "own_t_star", "kalischek_065"),
)
HEADLINE_COMPARISON = "w2019-2021_matched_vs_kal_matched"
YOUNG_FARM_KEYS = ("young_farm", "young_farm_flag", "hansen_young_farm")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Pure helpers (tested in tests/test_e4_kalischek_units.py)
# --------------------------------------------------------------------------------------
def unit_runs(units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(start index, length) of every run of equal consecutive unit ids."""
    u = np.asarray(units).astype(str)
    if u.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    change = np.ones(u.size, dtype=bool)
    change[1:] = u[1:] != u[:-1]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.append(starts, u.size))
    return starts, lengths


def tiles_from_hits(units: np.ndarray, hits: Sequence[tuple[str, int]], capped: bool) -> np.ndarray:
    """Grid tile per pixel from the reader's hit log (one (tile, n_px) per polygon read
    that returned pixels, in call order). Each hit is one run of the unit array; with
    capped=False the run length must equal the hit's n_px (COLD-CI caps pixels per
    polygon after the read, so there only the count of runs is checked)."""
    starts, lengths = unit_runs(units)
    if len(starts) != len(hits):
        raise ValueError(f"{len(starts)} unit runs but {len(hits)} reader hits")
    if not capped:
        n_hit = np.array([n for _, n in hits], dtype=np.int64)
        if not np.array_equal(n_hit, lengths):
            bad = int(np.flatnonzero(n_hit != lengths)[0])
            raise ValueError(f"run {bad}: {lengths[bad]} rows but the read returned {n_hit[bad]}")
    out = np.empty(len(np.asarray(units)), dtype=object)
    for s, n, (tile, _) in zip(starts, lengths, hits, strict=True):
        out[s : s + n] = tile
    return out


def compare_component(
    ref_units: np.ndarray,
    new_units: np.ndarray,
    ref_px: np.ndarray | None = None,
    new_px: np.ndarray | None = None,
    ref_groups: np.ndarray | None = None,
    new_groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """Row-by-row match of a re-extracted component against the cache.

    exact is True when the unit id of every row (and, when given, the group key and the
    int8 pixel values) is identical in the same order. Per-unit pixel counts and the
    units present on one side only are reported either way."""
    ru, nu = np.asarray(ref_units).astype(str), np.asarray(new_units).astype(str)
    rk, rc = np.unique(ru, return_counts=True)
    nk, nc = np.unique(nu, return_counts=True)
    only_ref = np.setdiff1d(rk, nk)
    only_new = np.setdiff1d(nk, rk)
    both, ir, inn = np.intersect1d(rk, nk, return_indices=True)
    diff = rc[ir] != nc[inn]
    out: dict[str, Any] = {
        "n_rows_cache": int(ru.size),
        "n_rows_reextracted": int(nu.size),
        "n_units_cache": int(rk.size),
        "n_units_reextracted": int(nk.size),
        "units_only_in_cache": only_ref[:20].tolist(),
        "n_units_only_in_cache": int(only_ref.size),
        "units_only_reextracted": only_new[:20].tolist(),
        "n_units_only_reextracted": int(only_new.size),
        "n_units_count_mismatch": int(diff.sum()),
        "count_mismatch_examples": [
            {"unit_id": str(u), "cache": int(a), "reextracted": int(b)}
            for u, a, b in zip(both[diff][:20], rc[ir][diff][:20], nc[inn][diff][:20], strict=True)
        ],
    }
    same_order = ru.size == nu.size and bool(np.array_equal(ru, nu))
    out["units_same_order"] = same_order
    exact = same_order
    if ref_groups is not None and new_groups is not None:
        g_ok = same_order and bool(
            np.array_equal(np.asarray(ref_groups).astype(str), np.asarray(new_groups).astype(str))
        )
        out["groups_identical"] = g_ok
        exact = exact and g_ok
    if ref_px is not None and new_px is not None:
        px_ok = same_order and ref_px.shape == new_px.shape and bool(np.array_equal(ref_px, new_px))
        out["pixels_identical"] = px_ok
        exact = exact and px_ok
    out["exact"] = bool(exact)
    return out


def pixel_rowcol(
    lon: np.ndarray, lat: np.ndarray, transform: rasterio.Affine, tol: float = CENTRE_TOL
) -> tuple[np.ndarray, np.ndarray, float]:
    """Row/col of the pixels whose centres are (lon, lat) on a north-up grid; raises when
    a point is not within tol (in pixel units) of a pixel centre. Returns (row, col, max
    offset)."""
    inv = ~transform
    colf, rowf = inv * (np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    colf, rowf = np.asarray(colf), np.asarray(rowf)
    col, row = np.floor(colf).astype(np.int64), np.floor(rowf).astype(np.int64)
    off = max(
        float(np.max(np.abs(colf - col - 0.5), initial=0.0)),
        float(np.max(np.abs(rowf - row - 0.5), initial=0.0)),
    )
    if off > tol:
        raise ValueError(f"points are up to {off:.4f} px off a pixel centre (tol {tol})")
    return row, col, off


def matched_counts(units: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    """Pixels and units removed by the matched-units rule (valid = Kalischek has data)."""
    u = np.asarray(units).astype(str)
    valid = np.asarray(valid, dtype=bool)
    all_u = np.unique(u)
    kept_u = np.unique(u[valid])
    return {
        "n_pixels": int(u.size),
        "n_pixels_nodata": int((~valid).sum()),
        "n_units": int(all_u.size),
        "n_units_dropped": int(all_u.size - kept_u.size),
        "n_units_partial": int(np.unique(u[~valid]).size - (all_u.size - kept_u.size)),
    }


def _includes_zero(ci: Sequence[float | None] | None) -> bool | None:
    if ci is None or len(ci) != 2 or ci[0] is None or ci[1] is None:
        return None
    return ci[0] <= 0.0 <= ci[1]


def verdict(detection_ci: Sequence | None, commission_ci: Sequence | None) -> dict[str, Any]:
    """headline_claim.kalischek_wording_rule on paired (ours minus Kalischek) intervals.

    comparable: both include zero; higher on these units: detection excludes zero in our
    favour (lo > 0) and commission does not exclude zero against us (not lo > 0); lower
    on these units: otherwise. 'note' flags the case the rule words as 'lower' although
    detection is comparable and our commission is lower (an interval wholly below zero)."""
    d0, c0 = _includes_zero(detection_ci), _includes_zero(commission_ci)
    if d0 is None or c0 is None:
        return {"verdict": "undefined", "note": "an interval is missing (no defined replicates)"}
    det_lo = detection_ci[0]
    com_lo, com_hi = commission_ci
    if d0 and c0:
        v = "comparable"
    elif det_lo > 0 and not com_lo > 0:
        v = "higher on these units"
    else:
        v = "lower on these units"
    out: dict[str, Any] = {"verdict": v}
    if v == "lower on these units" and d0 and com_hi < 0:
        out["note"] = (
            "detection comparable and our commission lower: the frozen rule words this as "
            "'lower on these units' (rule gap, needs an author decision)"
        )
    return out


def rename_ops(ev: Any, mapping: dict[str, str]) -> Any:
    """Evaluation with operating points renamed (old -> new), others dropped, so two
    products scored at different thresholds can go through compass_eval.paired_delta."""
    import compass_eval as ce

    def sub(d: dict) -> dict:
        out = {k: v for k, v in d.items() if k != "operating_points"}
        out["operating_points"] = {new: d["operating_points"][old] for old, new in mapping.items()}
        return out

    return ce.Evaluation(
        summary=sub(ev.summary),
        reps=sub(ev.reps),
        points=sub(ev.points),
        fingerprint=ev.fingerprint,
    )


def headline_metrics(ev_summary: dict, op: str) -> dict[str, Any]:
    """Detection (cocoa called-cocoa rate) and commission (FPR) of the primary row."""
    lvl = ev_summary["primary_level"]
    row = ev_summary["operating_points"][op][lvl]
    det = row["per_class_called_cocoa"].get("cocoa")
    out = {
        "level": lvl,
        "threshold": ev_summary["operating_points"][op]["threshold"],
        "detection": det,
        "commission": {"point": row["point"].get("fpr"), "ci95": row["ci95"].get("fpr")},
        "per_class_called_cocoa": row["per_class_called_cocoa"],
    }
    if "wilson95" in row:
        out["wilson95"] = row["wilson95"]
    return out


def delta_metrics(delta: dict, level: str) -> dict[str, Any]:
    """Detection and commission deltas of the renamed operating point 'cmp'."""
    row = delta["delta"]["operating_points"]["cmp"][level]
    return {
        "detection": (row.get("per_class") or {}).get("cocoa"),
        "commission": row.get("fpr"),
        "per_class": row.get("per_class"),
        "pixel_auroc": delta["delta"]["threshold_free"]["pixel"]["auroc"],
    }


# --------------------------------------------------------------------------------------
# Coordinates of the held-out pixels (I13)
# --------------------------------------------------------------------------------------
def _recording_reader_cls() -> type:
    import aef_classifier as aef
    import compass_embeddings as cemb

    class RecordingAefReader(cemb.AefReader):
        """AefReader that logs (grid tile, n_px) of every polygon read with pixels."""

        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.hits: list[tuple[str, int]] = []

        def polygon(self, geom_wgs84, at=None) -> tuple | None:
            hit = super().polygon(geom_wgs84, at)
            if hit is not None:
                if at is None:
                    tile = CSSVD_GRID_TILE
                else:
                    tile = str(aef._tile_for_points(np.array([at[0]]), np.array([at[1]]))[0])
                self.hits.append((tile, len(hit[0])))
            return hit

    return RecordingAefReader


def coldci_caps(run_cfg: dict) -> dict[str, int | None]:
    """The COLD-CI caps the run's cache was built with, as extract_coldci_multiyear
    keywords. The sweep passes both caps explicitly and records them in run_config.json
    (None = no cap); a run_config without the keys (runs before the cap fix, e.g. B1) was
    built with the extractor defaults, so nothing is passed for a missing key."""
    out: dict[str, int | None] = {}
    for key, kw in (
        ("coldci_max_polygons", "max_polygons"),
        ("coldci_max_px_per_polygon", "max_px_per_polygon"),
    ):
        if key in run_cfg:
            v = run_cfg[key]
            out[kw] = None if v is None else int(v)
    return out


def drop_coords(
    coords: dict[str, np.ndarray], masks: dict[str, np.ndarray], components: Iterable[str]
) -> dict[str, np.ndarray]:
    """The per-pixel arrays of the coordinate and Kalischek files (keys '<component>_*',
    cache row order) filtered with rq1_eval.class_drop_masks, so they stay row-aligned
    with the Holdout after rq1_eval.filter_pixels. Keys of other components pass."""
    out = dict(coords)
    for k in components:
        if k not in masks:
            continue
        keep = masks[k]
        for name in [n for n in coords if n.startswith(f"{k}_")]:
            if len(coords[name]) != len(keep):
                raise SystemExit(f"{name}: {len(coords[name])} rows, the cache {len(keep)}")
            out[name] = coords[name][keep]
    return out


def coords_with_drop(
    coords_path: Path, hold: Any, components: Iterable[str], dropped: list[str], chunk: int
) -> tuple[dict[str, np.ndarray], dict | None]:
    """For the scripts that reuse E4's heldout_pixel_coords.npz (T3, X5): the arrays of
    `components`, checked to be row-aligned with the full Holdout (unit id per row, cache
    order), then the class drop applied to both (rq1_eval.drop_classes on the Holdout,
    in place). Returns the arrays and the drop record (None without a drop)."""
    import rq1_eval

    with np.load(coords_path, allow_pickle=False) as z:
        coords = {n: z[n] for n in z.files if n != "meta_json"}
    for k in components:
        if f"{k}_units" not in coords:
            raise SystemExit(f"{coords_path} holds no {k}_units")
        if not np.array_equal(
            coords[f"{k}_units"].astype(str), np.asarray(hold.meta[k]["units"]).astype(str)
        ):
            raise SystemExit(
                f"{k}: {coords_path} rows are out of step with the cache (coordinates of "
                "another run's cache? rebuild them with e4_kalischek_units.py on this run)"
            )
    if not dropped:
        return coords, None
    masks = rq1_eval.class_drop_masks(hold, dropped)
    coords = drop_coords(coords, masks, components)
    return coords, rq1_eval.drop_classes(hold, dropped, chunk)


def extract_heldout(run_cfg: dict, cells: set, years: list[int]) -> Iterable[tuple[str, dict]]:
    """Re-run the held-out block of build_wide_dataset with the B1 arguments; yields
    (component, {X, groups, units, lon, lat, tile}) one component at a time."""
    import aef_classifier as aef
    import compass_common as cc

    seed_eff = aef.RANDOM_STATE if run_cfg.get("seed") is None else int(run_cfg["seed"])
    sk = None if seed_eff == aef.RANDOM_STATE else seed_eff
    dedupe = bool(run_cfg.get("dedupe_tiles"))
    aef.DEDUPE_TILES = dedupe
    tiles = cc.distinct_aef_tiles(aef.AEF_TILES) if dedupe else list(aef.AEF_TILES)
    hf, rb = run_cfg["holdout_frac"], run_cfg.get("ring_buffer")
    min_ha = run_cfg.get("coldci_min_background_ha")
    if not run_cfg.get("score_cssvd_holdout"):
        raise SystemExit("run has no CSSVD held-out set (score_cssvd_holdout off)")
    if run_cfg.get("region", "all") != "all":
        raise SystemExit("only region 'all' runs are supported")
    if Path(cc.aef_path(years[0])).name != f"aef_{CSSVD_GRID_TILE}_{years[0]}.tif":
        _log(f"  NOTE: CSSVD default file is {cc.aef_path(years[0])}")
    caps = coldci_caps(run_cfg)
    _log(f"  COLD-CI caps {caps or '(extractor defaults: run_config records none)'}")
    reader = _recording_reader_cls().open(years, tiles=tiles)
    kw = {"holdout": True, "holdout_frac": hf, "holdout_tile_ids": cells, "ring_buffer": rb}
    try:
        coldci_all = cc.load_coldci()
        # The CSSVD rows the run's cache was built from (v3 or no scheme: all rows)
        cssvd = cc.load_cssvd(
            log_note=" after filter",
            dedupe=cc.cssvd_dedupe_for_scheme(cc.dataset_scheme_of(run_config=run_cfg)),
        )
        calls = {
            "ghana_cocoa_holdout": lambda m: aef.extract_ghana_cocoa_multiyear(
                reader, meta_out=m, **kw
            ),
            "ghana_bg_holdout": lambda m: aef.extract_ghana_background_multiyear(
                reader, meta_out=m, **kw
            ),
            "cssvd_cocoa_holdout": lambda m: aef.extract_cssvd_multiyear(
                cssvd, reader, group_by="tile", meta_out=m, **kw
            ),
            "coldci_cocoa_holdout": lambda m: aef.extract_coldci_multiyear(
                coldci_all, reader, class_filter="cocoa", meta_out=m, seed=sk, **kw, **caps
            ),
            "coldci_bg_holdout": lambda m: aef.extract_coldci_multiyear(
                coldci_all,
                reader,
                class_filter="background",
                min_background_ha=min_ha,
                meta_out=m,
                seed=sk,
                **kw,
                **caps,
            ),
        }
        for key, call in calls.items():
            reader.hits = []
            m: dict = {}
            X, groups, xs, ys = call(m)
            tile = tiles_from_hits(m["units"], reader.hits, capped=key.startswith("coldci"))
            yield (
                key,
                {"X": X, "groups": groups, "units": m["units"], "lon": xs, "lat": ys, "tile": tile},
            )
    finally:
        reader.close()


def kalischek_tile_path(tiles_dir: Path, tile: str) -> Path:
    return tiles_dir / f"kalischek_prob_{tile}_uint8.tif"


def rowcol_and_sample(
    lon: np.ndarray, lat: np.ndarray, tile: np.ndarray, tiles_dir: Path, aef_year: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Row/col on each pixel's grid tile and the Kalischek P x 100 there."""
    import compass_common as cc

    n = len(lon)
    row = np.full(n, -1, np.int64)
    col = np.full(n, -1, np.int64)
    val = np.full(n, KALISCHEK_NODATA, np.uint8)
    info: dict[str, Any] = {"max_centre_offset_px": 0.0, "tiles": {}, "missing_tiles": []}
    tile = np.asarray(tile).astype(str)
    for t in sorted(set(tile.tolist())):
        sel = np.flatnonzero(tile == t)
        kp = kalischek_tile_path(tiles_dir, t)
        if not kp.exists():
            info["missing_tiles"].append(t)
            continue
        with rasterio.open(kp) as ks:
            aef_p = cc.aef_tile_year_path(t, aef_year)
            if aef_p is not None:
                with rasterio.open(aef_p) as a:
                    if a.transform != ks.transform or a.shape != ks.shape:
                        raise SystemExit(f"Kalischek tile {t} is not on the AEF grid")
            r, c, off = pixel_rowcol(lon[sel], lat[sel], ks.transform)
            if r.min() < 0 or c.min() < 0 or r.max() >= ks.height or c.max() >= ks.width:
                raise SystemExit(f"held-out pixels outside Kalischek tile {t}")
            win = rasterio.windows.Window(
                int(c.min()), int(r.min()), int(c.max() - c.min() + 1), int(r.max() - r.min() + 1)
            )
            arr = ks.read(1, window=win)
            val[sel] = arr[r - r.min(), c - c.min()]
            row[sel], col[sel] = r, c
            info["max_centre_offset_px"] = max(info["max_centre_offset_px"], off)
            info["tiles"][t] = {
                "n_pixels": int(sel.size),
                "n_nodata": int((val[sel] == KALISCHEK_NODATA).sum()),
            }
    return row, col, val, info


def build_coords(args: argparse.Namespace, run_cfg: dict, cells: set, years: list[int]) -> dict:
    """Re-extract, verify against the cache and write heldout_pixel_coords.npz."""
    out_npz = args.out / "heldout_pixel_coords.npz"
    arrays: dict[str, np.ndarray] = {}
    checks: dict[str, Any] = {}
    t0 = time.time()
    with np.load(args.cache, allow_pickle=True) as z:
        for key, rec in extract_heldout(run_cfg, cells, years):
            ref_px = z[key]
            if np.abs(rec["X"]).max(initial=0) > 127 or not np.array_equal(
                rec["X"], np.round(rec["X"])
            ):
                raise SystemExit(f"{key}: re-extracted values are not int8")
            new_px = rec["X"].astype(ref_px.dtype)
            chk = compare_component(
                z[f"{key}_units"], rec["units"], ref_px, new_px, z[f"{key}_groups"], rec["groups"]
            )
            routed = np.asarray(z[f"{key}_tiles"]).astype(str)
            chk["n_rows_grid_tile_differs_from_cache_routed_tile"] = (
                int((routed != rec["tile"].astype(str)).sum()) if chk["units_same_order"] else None
            )
            checks[key] = chk
            _log(
                f"  {key}: {chk['n_rows_reextracted']:,} rows, exact={chk['exact']} "
                f"(cache {chk['n_rows_cache']:,} rows, {chk['n_units_cache']:,} units; "
                f"count mismatches {chk['n_units_count_mismatch']})"
            )
            row, col, kal, info = rowcol_and_sample(
                rec["lon"], rec["lat"], rec["tile"], args.kalischek_dir, years[0]
            )
            checks[key]["kalischek_sampling"] = info
            arrays[f"{key}_units"] = np.asarray(rec["units"]).astype(str)
            arrays[f"{key}_lon"] = np.asarray(rec["lon"], np.float64)
            arrays[f"{key}_lat"] = np.asarray(rec["lat"], np.float64)
            arrays[f"{key}_row"] = row.astype(np.int32)
            arrays[f"{key}_col"] = col.astype(np.int32)
            arrays[f"{key}_tile"] = np.asarray(rec["tile"]).astype(str)
            arrays[f"{key}_kalischek_p100"] = kal
            del rec, ref_px, new_px
    meta = {
        "what": "lon/lat (pixel centre, EPSG:4326), row/col on the grid tile and grid tile of "
        "every held-out pixel of the dataset cache, in cache row order",
        "how": "held-out block of aef_yearwindow_sweep.build_wide_dataset re-run with the B1 "
        "arguments (scripts/e4_kalischek_units.py), rows checked against the cache",
        "cache": str(args.cache),
        "run": str(args.run),
        "years": years,
        "coldci_caps": coldci_caps(run_cfg),
        "grid_tile_rule": "routing tile of the extractor's centroid (aef._tile_for_points with "
        f"tile dedupe), {CSSVD_GRID_TILE} for CSSVD (cc.aef_path); the cache's <set>_tiles "
        "array is the per-pixel first-match tile and can differ near tile overlaps",
        "checks": checks,
        "extract_seconds": round(time.time() - t0, 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    coords = {k: v for k, v in arrays.items() if not k.endswith("_kalischek_p100")}
    np.savez(out_npz, meta_json=np.array(json.dumps(meta)), **coords)
    np.savez(
        args.out / "kalischek_pixels.npz",
        **{k: v for k, v in arrays.items() if k.endswith("_kalischek_p100")},
        meta_json=np.array(json.dumps({"source": str(args.kalischek_dir), "nodata": 255})),
    )
    _log(f"Wrote {out_npz} and kalischek_pixels.npz")
    return meta


def load_coords(args: argparse.Namespace) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(args.out / "heldout_pixel_coords.npz", allow_pickle=False) as z:
        coords = {k: z[k] for k in z.files if k != "meta_json"}
        meta = json.loads(str(z["meta_json"]))
    with np.load(args.out / "kalischek_pixels.npz", allow_pickle=False) as z:
        coords.update({k: z[k] for k in z.files if k != "meta_json"})
    return coords, meta


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--run",
        type=Path,
        required=True,
        help=f"AEF sweep run folder (the old B1 run was {DEFAULT_RUN.relative_to(REPO_ROOT)})",
    )
    p.add_argument("--cache", type=Path, default=None, help="default: run_config.json's")
    p.add_argument(
        "--results",
        type=Path,
        required=True,
        help="the run's own-unit rq1_eval output (old B1: "
        f"{DEFAULT_RESULTS.relative_to(REPO_ROOT)})",
    )
    p.add_argument(
        "--drop-classes",
        default=None,
        help="comma list of held-out classes dropped before the sets and draws, as "
        "rq1_eval --drop-classes; must equal the --results output's list (e.g. galamsey)",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help=f"output folder (old B1: {DEFAULT_OUT.relative_to(REPO_ROOT)})",
    )
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--head", default="xgb")
    p.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    p.add_argument("--kalischek-dir", type=Path, default=None)
    p.add_argument(
        "--aux-pixels",
        type=Path,
        default=None,
        required=True,
        help="aux_pixels.npz of kalischek_band_check.py on this run (AOI sample Kalischek "
        "values and our probabilities; the old B1 one was <B1>/kalischek_band/)",
    )
    p.add_argument(
        "--holdout-cells",
        type=Path,
        default=None,
        help="holdout_cells.json (default <run>/holdout_cells.json, else the run_config's "
        "holdout_cells_path, else the --results data_paths, else the spec's; sha256 checked "
        "against the --results output and the run_config)",
    )
    p.add_argument("--reextract", action="store_true", help="rebuild the coordinate file")
    p.add_argument("--chunk", type=int, default=200_000)
    return p.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt_ci(blk: dict | None, spec: str = ".3f") -> str:
    if not blk or blk.get("point") is None:
        return "n/a"
    ci = blk.get("ci95") or [None, None]
    lo = "nan" if ci[0] is None else format(ci[0], spec)
    hi = "nan" if ci[1] is None else format(ci[1], spec)
    return f"{format(blk['point'], spec)} [{lo}, {hi}]"


def main(argv: list[str] | None = None) -> None:
    t_start = time.time()
    args = parse_args(argv)
    import compass_common as cc
    import compass_eval as ce
    import joblib
    import pandas as pd
    import rq1_eval
    import yaml

    spec = yaml.safe_load(args.spec.read_text())
    run_cfg = json.loads((args.run / "run_config.json").read_text())
    if run_cfg.get("embedding", "aef") != "aef":
        raise SystemExit(
            f"{args.run} is a {run_cfg['embedding']} run; E4 re-extracts the held-out pixels "
            "with the AEF reader and supports AEF runs only"
        )
    dropped = rq1_eval.parse_drop_classes(args.drop_classes)
    rq1_eval.check_results_drop(args.results, dropped, run=args.run)
    if args.cache is None:
        args.cache = cc.remap_path(run_cfg["dataset_cache"])
    if args.kalischek_dir is None:
        args.kalischek_dir = Path(cc.DATA_PATHS["kalischek_tiles_dir"])
    if args.aux_pixels is None or not args.aux_pixels.is_file():
        raise SystemExit(
            f"{args.aux_pixels} not found: run kalischek_band_check.py on this run first and "
            "give its aux_pixels.npz with --aux-pixels"
        )
    years = [int(y) for y in run_cfg["years"]]
    cells_path = rq1_eval.resolve_holdout_cells(args.run, args.results, args.holdout_cells, spec)
    _log(f"Held-out cells: {cells_path}")
    cells, _, cells_sha = cc.read_holdout_cells(cells_path)
    train = [int(y) for y in spec["protocol"]["training_window"]]
    train = list(range(train[0], train[-1] + 1))
    if f"{train[0]}-{train[-1]}" != WINDOWS[0]:
        raise SystemExit(f"spec training window {train} is not {WINDOWS[0]}")

    # 1-2. coordinates and Kalischek values per held-out pixel
    coord_file = args.out / "heldout_pixel_coords.npz"
    if (
        args.reextract
        or not coord_file.exists()
        or not (args.out / "kalischek_pixels.npz").exists()
    ):
        _log("Re-extracting the held-out pixels with coordinates (B1 arguments) ...")
        build_coords(args, run_cfg, cells, years)
    coords, coord_meta = load_coords(args)

    _log("Loading the held-out arrays of the cache ...")
    hold = rq1_eval.load_holdout(args.cache, years, args.chunk)
    reuse_checks = {}
    for k in COMPONENTS:
        reuse_checks[k] = compare_component(hold.meta[k]["units"], coords[f"{k}_units"])
        if not reuse_checks[k]["units_same_order"]:
            raise SystemExit(f"{k}: coordinate file rows are out of step with the cache")
    match_ok = {k: bool(coord_meta["checks"][k]["exact"]) for k in COMPONENTS}
    if not all(match_ok.values()):
        _log(f"WARNING: re-extraction not exact for {[k for k, v in match_ok.items() if not v]}")
    # The coordinate file holds every held-out pixel (cache row order, reusable by T3, X5,
    # E2); the class drop is applied here, to the Holdout and the per-pixel arrays alike,
    # before any set or draw, exactly as rq1_eval --drop-classes does.
    class_drop = None
    if dropped:
        _log(f"Dropping the held-out units of the classes {dropped} ...")
        masks = rq1_eval.class_drop_masks(hold, dropped)
        coords = drop_coords(coords, masks, COMPONENTS)
        class_drop = rq1_eval.drop_classes(hold, dropped, args.chunk)
        lost = [k for k in COMPONENTS if k not in hold.X]
        if lost:
            raise SystemExit(f"--drop-classes left no pixels in {lost}")

    # 3. our probabilities
    model = rq1_eval.find_model(args.run, args.head, "concat", train)
    config_key = model["config_key"]
    pipe = joblib.load(model["path"])
    ours: dict[str, dict[str, np.ndarray]] = {}
    thresholds: dict[str, dict[str, float]] = {}
    b1_json: dict[str, dict] = {}
    unit_tables: dict[str, pd.DataFrame] = {}
    prob_checks: dict[str, Any] = {}
    for w in WINDOWS:
        a, b = (int(x) for x in w.split("-"))
        inp = rq1_eval.window_input(list(range(a, b + 1)))
        doc = json.loads((args.results / config_key / f"{inp.key}.json").read_text())
        b1_json[w] = doc
        thresholds[w] = {k: float(v) for k, v in doc["thresholds"].items()}
        _log(f"Predicting {config_key} {inp.key} (thresholds {thresholds[w]}) ...")
        ours[w] = {k: rq1_eval.predict(pipe, hold.X[k], years, inp, args.chunk) for k in COMPONENTS}
        ut = pd.read_parquet(args.results / f"units_{config_key}_{inp.key}.parquet")
        unit_tables[w] = ut
        diffs = {}
        for k in COMPONENTS:
            es_k = rq1_eval.component_eval_set(hold, k)
            agg = ce.aggregate_units(es_k, ours[w][k], thresholds[w]["own_t_star"])
            sub = ut[ut["component"] == k].set_index("unit_id")
            if set(sub.index) != set(agg["unit_id"].tolist()):
                raise SystemExit(f"{k} {w}: unit ids differ from the rq1_eval unit table")
            mp = sub.loc[agg["unit_id"], "mean_prob"].to_numpy()
            nn = sub.loc[agg["unit_id"], "n_pixels"].to_numpy()
            diffs[k] = {
                "max_abs_mean_prob_diff": float(np.max(np.abs(mp - agg["mean_prob"]))),
                "n_pixels_equal": bool(np.array_equal(nn, agg["n_pixels"])),
            }
        prob_checks[w] = diffs
        _log(f"  unit table check {w}: {diffs}")

    # 4. operating points
    ref = json.loads((args.results / "rq1_eval_summary.json").read_text())["reference_shares"][
        args.head
    ]
    ref_share = float(ref["share"])
    with np.load(args.aux_pixels, allow_pickle=False) as aux:
        kal_aoi = aux["kalischek_p100"]
        ours_aoi = (
            aux[f"{args.head}_window_2019_2021"]
            if f"{args.head}_window_2019_2021" in aux.files
            else None
        )
    if len(kal_aoi) != int(ref["n_sample"]):
        raise SystemExit(
            f"aux pixels hold {len(kal_aoi)} rows, the reference sample {ref['n_sample']}"
        )
    kal_valid_aoi = kal_aoi != KALISCHEK_NODATA
    kal_sample = kal_aoi[kal_valid_aoi].astype(np.float64) / 100.0
    t_kal_m, kal_share_m = ce.threshold_for_share(kal_sample, ref_share, step=MAP_GRID)
    kal_share_065 = float(ce.mapped_share(kal_sample, PUBLISHED_THRESHOLD))
    matched_area = {
        "reference_share": ref_share,
        "reference": f"{config_key} window {WINDOWS[0]} at own t* on the AOI sample "
        f"(rq1_eval_summary.json reference_shares.{args.head})",
        "aoi_sample_sha256": ref.get("aoi_sample_sha256"),
        "n_sample": int(ref["n_sample"]),
        "n_sample_kalischek_valid": int(kal_valid_aoi.sum()),
        "kalischek_threshold": t_kal_m,
        "kalischek_achieved_share": kal_share_m,
        "kalischek_share_at_065": kal_share_065,
        "grid": MAP_GRID,
    }
    if ours_aoi is not None:
        t_ours = thresholds[WINDOWS[0]]["matched_area"]
        matched_area["ours_share_at_matched_threshold_on_kalischek_valid_pixels"] = float(
            (ours_aoi[kal_valid_aoi] >= t_ours).mean()
        )
    _log(
        f"Matched area: reference share {ref_share:.4f}; Kalischek threshold {t_kal_m:.2f} "
        f"(share {kal_share_m:.4f}); Kalischek share at 0.65 {kal_share_065:.4f}"
    )
    kal_ops = {"kalischek_065": PUBLISHED_THRESHOLD, "matched_area": t_kal_m}

    # 5. sets, draws, matched units, evaluations
    with np.load(args.cache, allow_pickle=True) as z:
        attrs = json.loads(str(np.asarray(z["unit_attrs_json"]).item()))
    young_keys = sorted({k for rec in attrs for k in rec if k in YOUNG_FARM_KEYS})
    del attrs
    sets_out: dict[str, Any] = {}
    evs: dict[str, dict[str, Any]] = {}
    for name in SET_NAMES:
        block, keys = rq1_eval.SETS[name]
        keys = tuple(k for k in keys if k in hold.X)
        y = np.concatenate([np.full(len(hold.X[k]), COMPONENTS[k], np.int8) for k in keys])
        units = np.concatenate([hold.meta[k]["units"] for k in keys])
        sources = np.concatenate([hold.meta[k]["sources"] for k in keys])
        cells_px = np.concatenate([hold.meta[k]["cells"] for k in keys])
        cls = np.concatenate([hold.meta[k]["cls"] for k in keys])
        kal = np.concatenate([coords[f"{k}_kalischek_p100"] for k in keys])
        valid = kal != KALISCHEK_NODATA
        es_full = ce.make_eval_set(y, units, sources, cells_px, cls)
        draws = ce.make_draws(es_full.cells, args.bootstrap, args.seed)
        b1_fp = b1_json[WINDOWS[0]]["sets"][name]["bootstrap"]["fingerprint"]
        es = ce.make_eval_set(y[valid], units[valid], sources[valid], cells_px[valid], cls[valid])
        small = int(es.cells.size) < rq1_eval.SMALL_SET_CELLS
        kw = {"mean_primary_sources": rq1_eval.MEAN_PRIMARY_SOURCES, "wilson": small}
        ev_kal = ce.evaluate(es, kal[valid].astype(np.float64) / 100.0, draws, kal_ops, **kw)
        evs[name] = {"kalischek": ev_kal}
        products: dict[str, Any] = {"kalischek": ev_kal.summary}
        repro: dict[str, Any] = {}
        for w in WINDOWS:
            p = np.concatenate([ours[w][k] for k in keys])
            ev = ce.evaluate(es, p[valid], draws, thresholds[w], **kw)
            evs[name][w] = ev
            products[f"ours_{w}"] = ev.summary
            # reproduction of B1 on the full set (same draws, same thresholds)
            ev_full = ce.evaluate(es_full, p, draws, thresholds[w], **kw)
            b1s = b1_json[w]["sets"][name]
            lvl = b1s["primary_level"]
            diffs = []
            for op in thresholds[w]:
                a_ = ev_full.summary["operating_points"][op][lvl]
                b_ = b1s["operating_points"][op][lvl]
                for met in ("recall", "fpr", "precision"):
                    va, vb = a_["point"].get(met), b_["point"].get(met)
                    if va is not None and vb is not None:
                        diffs.append(abs(va - vb))
                    for i in (0, 1):
                        ca, cb = a_["ci95"].get(met), b_["ci95"].get(met)
                        if ca and cb and ca[i] is not None and cb[i] is not None:
                            diffs.append(abs(ca[i] - cb[i]))
            pa = ev_full.summary["threshold_free"]["pixel"]["point"]["auroc"]
            pb = b1s["threshold_free"]["pixel"]["point"]["auroc"]
            if pa is not None and pb is not None:
                diffs.append(abs(pa - pb))
            repro[w] = {"max_abs_diff_vs_B1": max(diffs) if diffs else None}
        mc = matched_counts(units, valid)
        sets_out[name] = {
            "block": block,
            "components": list(keys),
            "circular": name in CIRCULAR_SETS,
            **({"note": CIRCULAR_NOTE} if name in CIRCULAR_SETS else {}),
            "small_set": small,
            **({"small_set_note": "reported, not compared"} if small else {}),
            "composition": ce.composition(es),
            "composition_full": ce.composition(es_full),
            "matched_units": mc,
            "bootstrap": draws.info(),
            "draws_fingerprint_equals_B1": draws.fingerprint == b1_fp,
            "reproduces_B1_full_set": repro,
            "products": products,
            "headline": {
                "kalischek": {op: headline_metrics(ev_kal.summary, op) for op in kal_ops},
                **{
                    f"ours_{w}": {
                        op: headline_metrics(evs[name][w].summary, op) for op in thresholds[w]
                    }
                    for w in WINDOWS
                },
            },
            "pixel_auroc": {
                "kalischek": ev_kal.summary["threshold_free"]["pixel"],
                **{f"ours_{w}": evs[name][w].summary["threshold_free"]["pixel"] for w in WINDOWS},
            },
        }
        _log(
            f"set {name}: {es.n_units:,}/{es_full.n_units:,} units, {es.n_pixels:,}/"
            f"{es_full.n_pixels:,} px with Kalischek data; draws equal B1: "
            f"{draws.fingerprint == b1_fp}; reproduces B1: {repro}"
        )

    # 6. comparisons
    comparisons: dict[str, Any] = {}
    for cid, w, our_op, kal_op in COMPARISONS:
        per_set = {}
        for name in SET_NAMES:
            a = rename_ops(evs[name][w], {our_op: "cmp"})
            b = rename_ops(evs[name]["kalischek"], {kal_op: "cmp"})
            d = ce.paired_delta(a, b)
            lvl = evs[name][w].summary["primary_level"]
            per_set[name] = {
                "composition": evs[name][w].summary["composition"],
                "same_composition": d["same_composition"],
                "level": lvl,
                **delta_metrics(d, lvl),
            }
        det = per_set["field_sets"]["detection"]
        com = per_set["ghana"]["commission"]
        v = verdict(det["ci95"] if det else None, com["ci95"] if com else None)
        comparisons[cid] = {
            "composition": {
                "field_sets": per_set["field_sets"]["composition"],
                "ghana": per_set["ghana"]["composition"],
            },
            "ours": {"window": w, "operating_point": our_op, "threshold": thresholds[w][our_op]},
            "kalischek": {"operating_point": kal_op, "threshold": kal_ops[kal_op]},
            "detection_field_set_cocoa_units": det,
            "commission_ghana_other_land_use_units": com,
            **v,
            "headline": cid == HEADLINE_COMPARISON,
            "by_set": per_set,
        }
        _log(f"{cid}: detection {fmt_ci(det)}, commission {fmt_ci(com)} -> {v['verdict']}")

    payload = {
        "experiment": "E4",
        "head": args.head,
        "config_key": config_key,
        "wording_rule": spec["headline_claim"]["kalischek_wording_rule"],
        "offset_note": OFFSET_NOTE,
        "operating_points": {
            "kalischek": kal_ops,
            **{f"ours_{w}": thresholds[w] for w in WINDOWS},
        },
        "matched_area": matched_area,
        "sets": sets_out,
        "comparisons": comparisons,
        "young_farm_split": (
            {"flag_keys": young_keys}
            if young_keys
            else {
                "available": False,
                "note": "unit_attrs_json carries no young-farm flag (attributes: OBJECT_ID, "
                "Canopy_Sta, Shd_Trees, No_Shd_Tre, Region, District, Date, CLASS, cls, "
                "area_ha); split not computed",
            }
        ),
        "matching": {
            "reextraction_exact": match_ok,
            "reextraction_checks": coord_meta["checks"],
            "coordinate_file_rows_match_cache": {
                k: v["units_same_order"] for k, v in reuse_checks.items()
            },
            "ours_vs_rq1_unit_tables": prob_checks,
        },
        "class_drop": class_drop,
        "coldci_caps": coldci_caps(run_cfg),
        "aef_manifest_hash": b1_json[WINDOWS[0]].get("aef_manifest_hash"),
        "holdout_cells_hash": cells_sha,
        "spec_version_note": "spec version from experiments.yaml",
    }
    data_paths = {
        "run": str(args.run),
        "cache": str(args.cache),
        "results": str(args.results),
        "holdout_cells": str(cells_path),
        "aux_pixels": str(args.aux_pixels),
        "aux_pixels_sha256": _sha256(args.aux_pixels),
        "kalischek_tiles": str(args.kalischek_dir),
        "coords": str(coord_file),
        "spec": str(args.spec),
        "drop_classes": dropped or None,
    }
    seeds = {"bootstrap": args.seed, "n_draws": args.bootstrap, "training": run_cfg.get("seed")}
    ce.write_result(
        args.out / "e4_result.json", payload, spec["version"], data_paths, seeds, started=t_start
    )

    # per-unit table
    rows = []
    for k in COMPONENTS:
        es_k = rq1_eval.component_eval_set(hold, k)
        kal = coords[f"{k}_kalischek_p100"]
        valid = kal != KALISCHEK_NODATA
        p_k = np.where(valid, kal.astype(np.float64) / 100.0, 0.0)
        n_valid = np.bincount(es_k.pixel_unit, weights=valid, minlength=es_k.n_units)
        s_p = np.bincount(es_k.pixel_unit, weights=p_k, minlength=es_k.n_units)
        df = pd.DataFrame(
            {
                "component": k,
                "unit_id": es_k.unit_id,
                "source": es_k.unit_source,
                "cls": es_k.unit_cls,
                "y": es_k.unit_y,
                "cell": es_k.cells[es_k.unit_cell],
                "n_pixels": es_k.unit_n_pixels,
                "kal_n_valid": n_valid.astype(np.int64),
            }
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            df["kal_mean_p"] = np.where(n_valid > 0, s_p / n_valid, np.nan)
        by_mean = np.isin(df["source"].astype(str), rq1_eval.MEAN_PRIMARY_SOURCES)
        for op, t in kal_ops.items():
            n_above = np.bincount(
                es_k.pixel_unit, weights=valid & (p_k >= t), minlength=es_k.n_units
            )
            vote = 2 * n_above > n_valid
            df[f"kal_vote_{op}"] = np.where(n_valid > 0, vote, False)
            df[f"kal_primary_{op}"] = np.where(by_mean, df["kal_mean_p"] >= t, df[f"kal_vote_{op}"])
        for w in WINDOWS:
            tag = w.replace("-", "_")
            ut = unit_tables[w]
            sub = ut[ut["component"] == k].set_index("unit_id").loc[df["unit_id"]]
            df[f"ours_{tag}_mean_prob"] = sub["mean_prob"].to_numpy()
            for op in ("own_t_star", "matched_area"):
                df[f"ours_{tag}_vote_{op}"] = sub[f"vote_{op}"].to_numpy()
                df[f"ours_{tag}_primary_{op}"] = sub[f"primary_{op}"].to_numpy()
            s_o = np.bincount(
                es_k.pixel_unit, weights=np.where(valid, ours[w][k], 0.0), minlength=es_k.n_units
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                df[f"ours_{tag}_mean_prob_matched_px"] = np.where(
                    n_valid > 0, s_o / n_valid, np.nan
                )
        rows.append(df)
    units_df = pd.concat(rows, ignore_index=True)
    units_df.to_parquet(args.out / "kalischek_units.parquet", index=False)

    lines = summary_lines(payload)
    (args.out / "e4_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    _log(f"Done in {time.time() - t_start:.0f} s; outputs in {args.out}")


def summary_lines(payload: dict) -> list[str]:
    ma = payload["matched_area"]
    L = [
        f"E4: Kalischek 2023 map on the B1 held-out units (head {payload['head']})",
        payload["offset_note"],
        "",
        "Matching (re-extraction of the held-out pixels against the cache):",
    ]
    for k, c in payload["matching"]["reextraction_checks"].items():
        L.append(
            f"  {k:24s} exact={c['exact']} rows {c['n_rows_reextracted']:,}/{c['n_rows_cache']:,} "
            f"units {c['n_units_reextracted']:,}/{c['n_units_cache']:,} count mismatches "
            f"{c['n_units_count_mismatch']}, max centre offset "
            f"{c['kalischek_sampling']['max_centre_offset_px']:.2e} px"
        )
    L += [
        "",
        f"Matched area: reference share {ma['reference_share']:.4f} ({ma['reference']}); "
        f"Kalischek threshold {ma['kalischek_threshold']:.2f} gives {ma['kalischek_achieved_share']:.4f} "
        f"on {ma['n_sample_kalischek_valid']:,} AOI pixels with data; Kalischek share at 0.65 "
        f"{ma['kalischek_share_at_065']:.4f}",
        f"Operating points: {json.dumps(payload['operating_points'])}",
        "",
    ]
    for name, s in payload["sets"].items():
        mc = s["matched_units"]
        flag = " [CIRCULAR, not compared]" if s["circular"] else ""
        flag += " [small set: reported, not compared]" if s["small_set"] else ""
        L.append(
            f"Set {name}{flag}: {s['composition']['n_units']:,} units / "
            f"{s['composition']['n_pixels']:,} px with Kalischek data, {s['composition']['n_cells']} "
            f"cells; dropped {mc['n_units_dropped']} units, {mc['n_pixels_nodata']:,} nodata px "
            f"({mc['n_units_partial']} units partly); draws equal B1: "
            f"{s['draws_fingerprint_equals_B1']}"
        )
        for prod, ops in s["headline"].items():
            for op, h in ops.items():
                L.append(
                    f"  {prod:16s} {op:14s} t={h['threshold']:.4f} detection "
                    f"{fmt_ci(h['detection'])}  commission {fmt_ci(h['commission'])}"
                )
        for prod, blk in s["pixel_auroc"].items():
            L.append(
                f"  {prod:16s} pixel AUROC {fmt_ci({'point': blk['point']['auroc'], 'ci95': blk['ci95']['auroc']})}"
            )
        L.append("")
    L.append("Paired differences, ours minus Kalischek (same draws):")
    for cid, c in payload["comparisons"].items():
        star = " (wording-rule comparison)" if c["headline"] else ""
        L.append(
            f"  {cid}{star}: detection (field-set cocoa units) "
            f"{fmt_ci(c['detection_field_set_cocoa_units'])}; commission (Ghana other land use) "
            f"{fmt_ci(c['commission_ghana_other_land_use_units'])} -> {c['verdict']}"
            + (f" ({c['note']})" if c.get("note") else "")
        )
        for name, d in c["by_set"].items():
            L.append(
                f"      {name:10s} detection {fmt_ci(d['detection'])} commission "
                f"{fmt_ci(d['commission'])} pixel AUROC {fmt_ci(d['pixel_auroc'])}"
            )
    L += ["", f"Young-farm split: {json.dumps(payload['young_farm_split'])}"]
    return L


if __name__ == "__main__":
    main()
