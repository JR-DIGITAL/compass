#!/usr/bin/env bash
# shellcheck disable=SC2034  # variables are read by the shell that sources this file
# rq1_eval.py arguments of the R5 runs (r5_eval.py ... -- $RQ1_COMMON). Paths as in the
# public layout: <results_root> = data/results, the AEF v4 dataset cache under
# <dataset_cache_dir>/aef (set CACHE_ROOT). RUN: a folder holding the AEF GH run's
# model_2019-2021_xgb.joblib, metrics.json and run_config.json (only the window XGBoost
# model, so the pooled head is not scored); the R5 runs used such a copy of the run below.
RUN=${RUN:-data/results/h200_gh/runs/aef/yrwindow_20261101_054601_drop-galamsey}
CACHE_ROOT=${CACHE_ROOT:-data/aef/_dataset_cache}
RQ1_COMMON="--run $RUN --cache $CACHE_ROOT/bin_yrwindow_years2019-2020-2021-2022-2023-2024-2025_hf0.2_forty2020_cwbalanced_regionall_cbgmin0.25_cssvdho_seed0_h3grp_xbuf100_exdp_mapho_cellsd7e43cac_dedup_v4_cpolyall_cpx3000_nf1000000_nw1000000_scheme582e4b33.npz --aoi-sample data/results/aoi_sample_aef_2019-2025.npz --heads xgb --windows 2019-2021,2023-2025 --bootstrap 2000 --seed 0 --reference-share xgb=0.3164 --drop-classes galamsey --holdout-cells data/holdout_cells.json --aef-manifest data/results/aef_manifest.json"
UNITS_GS="data/results/G_aef data/results/h200_g/G_tessera data/results/h200_g/G_olmo data/results/G_olmo64"
