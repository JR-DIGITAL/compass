"""Pooled-year check (2026-12-09): maps of the pooled-year XGBoost models for single years 2019-2025.

Code of the pooled-year check of 2026-12-09 (c2_pooled_years.py), kept for the provenance of
the maps that the pooled_years_zoom figure draws; the maps were made with it on 2026-12-09.
A wrapper around scripts/c2_maps.py: it adds the jobs year_2019 ...
year_2025 (input pooled_<year>, the pooled-year model of the run) and fills constructor
parameters added to XGBClassifierSafe after the models were pickled (e.g. device) with
their defaults, so set_params works.

Models: <results_root>/h200_gh/runs/{aef,tessera,olmo}/yrwindow_20261101_*_drop-galamsey/
model_2019-2021_pooled_xgb.joblib; thresholds from GH_<p>/2019-2021_pooled_xgb/pooled_<year>.json
(t_matched = the year's area-matched threshold). Tiles 29NRG and 30NXM (the tiles of the
maps_zoom figure). Output: <maps_root>/pooled_check_20261209/<p>/year_<year>/
(prob_<tile>.tif, manifest.json); the AEF stacked windows (window_2019-2021, window_2023-2025)
there come from plain c2_maps.py jobs with the same driver. One stream per product,
--n-jobs 8, under a memory guard of 60 GiB summed RSS.

Usage (from the repository root, with results_root and maps_root at data/results, data/maps):
    uv run python scripts/supplement/pooled_years_maps.py --job year_2020 --embedding olmo \\
        --run data/results/h200_gh/runs/olmo/yrwindow_20261101_070058_drop-galamsey \\
        --results data/results/h200_gh/results/GH_olmo \\
        --out data/maps/pooled_check_20261209/olmo --tiles 29NRG,30NXM --n-jobs 8
"""

import inspect
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
import c2_maps

_load = c2_maps.load_model


def _load_fill(path: Any, *a: Any, **k: Any) -> Any:
    obj = _load(path, *a, **k)
    est = obj.steps[-1][1] if hasattr(obj, "steps") else obj
    for name, p in inspect.signature(type(est).__init__).parameters.items():
        if name != "self" and p.default is not inspect.Parameter.empty and not hasattr(est, name):
            print(
                f"[wrapper] {type(est).__name__}.{name} missing in pickle, set to default {p.default!r}",
                flush=True,
            )
            setattr(est, name, p.default)
    return obj


if __name__ == "__main__":
    c2_maps.load_model = _load_fill
    c2_maps.JOBS = c2_maps.JOBS + tuple(
        f"year_{y}" for y in range(2019, 2026) if f"year_{y}" not in c2_maps.JOBS
    )
    c2_maps.main()
