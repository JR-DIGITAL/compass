# R13: WorldCover test sites called cocoa, per WorldCover class

These scripts made the result folder `R13_worldcover_classes` (sources key `r13` in
`paper_srs/results_v2_sources.yaml`): the WorldCover test sites called cocoa per WorldCover
class, at the shared target share, on the common test sites of the RQ1 main runs.

The code is as it ran, except for the paths: the absolute paths of the run became data_paths
keys (`results_root`, `dataset_cache_dir`, `kalischek_tiles_dir`) and optional arguments. The
scripts import `compass_common`, `compass_embeddings`, `compass_eval`, `rq1_eval` and
`aef_yearwindow_sweep` from `scripts/`. Outputs go to `<results_root>/R13_worldcover_classes`
(`s4_eval.py` writes to `R13_OUT` when that environment variable is set).

Order, run from the repository root:

1. `s1_predict.py <product> [<model.joblib> [<cache_root>]]` for aef, tessera and olmo
1. `s2c_locate_aef.py` (`s2_` and `s2b_` are earlier versions that `s2c_` supersedes; they are
    kept because their outputs are in the result folder)
1. `s3_match_store.py <tessera|olmo>`
1. `s3v_unmatched_sample.py <tessera|olmo>`
1. `s4_eval.py`

`scripts/paper_tables_v2.py` reads `per_class_rates.csv`, `kalischek_called_vs_not.csv`,
`s4_checks.json` and the location summaries of the result folder.
