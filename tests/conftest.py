import os
import sys
from pathlib import Path

import pytest

# Thread caps for the test run, set before numpy/torch/xgboost load their thread pools.
# The heads default to n_jobs=-1 (all cores); on a shared 24-core box the tiny synthetic
# fits then oversubscribe (xgboost + torch + BLAS + joblib) and the suite ran >11 min.
# COMPASS_TEST_THREADS overrides the cap; an explicitly set variable is kept.
_THREADS = os.environ.get("COMPASS_TEST_THREADS", "2")
for _var in (
    "OMP_NUM_THREADS",  # xgboost n_jobs=-1, torch intra-op, OpenMP BLAS
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",  # joblib cpu_count(): RandomForest n_jobs=-1
    "COMPASS_TESSERA_WORKERS",  # I/O thread pools (default 32 / 16)
    "COMPASS_OLMO_WORKERS",
):
    os.environ.setdefault(_var, _THREADS)
# keep the MLP tests on the CPU, off GPUs that other jobs on the host use
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# scripts/ is not a package - mirror how the scripts import each other
_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS / "supplement"))
sys.path.insert(0, str(_SCRIPTS))


@pytest.fixture
def small_heads(monkeypatch):
    """Registry heads with small budgets (50 trees for RF/XGBoost, 30 MLP epochs) for
    end-to-end tests that check plumbing, not model quality. Defaults stay untouched."""
    import dataclasses

    import compass_models as cm

    def rf(cw: str | None, n_pca: int | None) -> object:
        return cm._build_rf(cw, n_pca).set_params(n_estimators=50)

    def xgb(cw: str | None, n_pca: int | None) -> object:
        return cm._build_xgb(cw, n_pca).set_params(n_estimators=50)

    def mlp(cw: str | None, n_pca: int | None) -> object:
        return cm._build_mlp(cw, n_pca).set_params(max_epochs=30, patience=5)

    for key, build in (("rf", rf), ("xgb", xgb), ("mlp", mlp)):
        monkeypatch.setitem(cm.MODELS, key, dataclasses.replace(cm.MODELS[key], build=build))
