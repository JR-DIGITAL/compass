# Supplementary checks

Scripts of the checks behind the appendices and single sentences of the paper, and helper
modules that the tests import. The pipeline itself is in `scripts/`. Each script below
`scripts/supplement/` imports `_paths` first (or inserts `scripts/` itself), so it runs from the
repository root as `uv run python scripts/supplement/<name>.py`. The keys in brackets are the
keys of `paper_srs/results_v2_sources.yaml` that read the output, and R4 to R15 are the names of
the result folders.

## Checks

- `r4_common_sites.py` (R4): the RQ4 label-share models scored on the common test sites of the
    RQ1 main runs, paired with the base models (`r4`).
- `r5_retrain_pairs.py` (R5): the difference in site AUROC between XGBoost retrained on
    2023-2025 and the 2019-2021 model applied to 2023-2025, with a paired bootstrap (`r5`).
- `r6_head_pairs.py` (R6): product differences per classifier on the common test sites (`r6`;
    with `--heads lrtuned_deq,knn_deq`, `r6d`).
- `r13_worldcover_classes/` (R13): WorldCover test sites that the classifier labels as cocoa, per WorldCover class
    (`r13`); see its README.
- `sampling_outside_tiles.py` (R14): ForTy forest and WorldCover training pixels outside the
    AEF tiles, per product (`outside_tiles`).
- `tessera_share_effect.py` (R15): effect of setting the shared target share on TESSERA's valid
    study-area pixels (`tessera_share`).
- `utm_strip_check.py`: site AUROC inside and outside a strip around the UTM zone boundaries
    (`utm_strip_check`).
- `pooled_years_sites.py`, `pooled_years_obs_counts.py`, `pooled_years_obs_flicker.py`,
    `pooled_years_maps.py`: pooled-year models compared with the stacked model; rates per year, call
    changes and observation counts, and the maps of the pooled-year figure (`pooled_years`).
- `galamsey_change_extract.py`, `galamsey_change_analyse.py`: change at the Ghana point
    labels, for the appendix on the mining sites (`galamsey_change`).
- `r5_aef_halfpixel/`: AEF half-pixel georeferencing check; re-extraction of the held-out
    field-set pixels with corrected transforms and paired scores (`aef_halfpixel`).
- `capressa_plots_summary.py`: number and walk years of the CAPRESSA plot outlines that enter
    only the 1 km exclusion mask (`capressa`). Needs the partner data, which is not shared.
- `ghana_replant_summary.py`: replanting dates of the Ghana farms compared with the 2019-2021
    training window (`ghana_replant`).
- `c1_build_local/`: the training-set build timed on local disk on three sample tiles and
    scaled to the full build (`build_local`); see its README.
- `xgb_tune_extract.py`, `xgb_tune.py`: the XGBoost hyperparameter search (needs the `tune`
    extra); its result is stated in the Methods, no sources key.
- `holdout_cells_gpkg.py`: GeoPackage of the held-out H3 cells and the training cells with
    counts per cell, for maps of the spatial split; no sources key.
- `a2_margin_check.py`: jumps of the OlmoEarth v1.3 embeddings at the edges of its inference
    windows, the diagnosis behind the seam correction (`seam_fix`, `seam_margin` come from
    `scripts/o4_seam_fix.py` and `scripts/o4_margin_counts.py`).

## Helper modules kept for the tests

- `t1_kal_ops.py`: per-product Kalischek matched-area threshold for
    `scripts/t1_kalischek_tiles.py --e4`.
- `t7_calibration.py`: calibration check per window.
- `e0_multiclass.py`: a binary model compared with a multiclass model (an earlier analysis, not in the paper).
- `l_labels.py`: label counts and sources (an earlier analysis, not in the paper).
