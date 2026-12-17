"""Export a fitted XGBoost pipeline (model_<config>.joblib of a sweep run) to a portable pair:
model.json (the native XGBoost booster) and config.json (StandardScaler mean and scale, class
order, feature count, versions, the sha256 of the joblib, and the fields of the run's
model_<config>.meta.json when --meta is given: window years, feature layout). The map
thresholds are not part of the export; they are in the paper.

The joblib pickles compass_models.XGBClassifierSafe and loads only with this repository on
sys.path; the export loads with xgboost and numpy alone (compass_models.load_model, or the
rule in config.json's scaler_rule). After writing, the export is reloaded and its
predict_proba compared with the joblib's on --check-rows random rows (normal draws around
the scaler mean with the scaler's spread); the script stops when any value differs.

    uv run python scripts/export_model.py --model RUN/model_2019-2021_xgb.joblib \\
        --meta RUN/model_2019-2021_xgb.meta.json --out data/release/model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import compass_models as cm  # noqa: E402

# meta.json fields copied into config.json (when present). The features are the embeddings of
# the window years concatenated year by year (year-major: all dimensions of the first year,
# then the next year), as rq1_eval and c2_maps build them.
META_FIELDS = (
    "config_key",
    "mode",
    "model",
    "years",
    "n_pca",
    "n_features_in",
    "region",
    "embedding",
    "drop_train_classes",
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_export(pipe: object, out: Path, n_rows: int, seed: int) -> dict:
    """Max abs difference and count of differing rows between the joblib pipeline and the
    reloaded export on n_rows random float32 rows."""
    model = cm.load_model(out)
    rng = np.random.default_rng(seed)
    sc = model.config.get("scaler")
    n = model.n_features_in_
    mean = np.zeros(n) if sc is None else np.asarray(sc["mean"])
    scale = np.ones(n) if sc is None else np.asarray(sc["scale"])
    X = (mean + scale * rng.standard_normal((n_rows, n))).astype(np.float32)
    a = pipe.predict_proba(X)[:, 1]
    b = model.predict_proba(X)[:, 1]
    return {
        "n_rows": n_rows,
        "max_abs_diff": float(np.max(np.abs(a - b))),
        "n_rows_differ": int(np.sum(a != b)),
        "n_rows_differ_floor100": int(np.sum(np.floor(100 * a) != np.floor(100 * b))),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True, help="model_<config>.joblib")
    ap.add_argument("--out", type=Path, required=True, help="folder for model.json, config.json")
    ap.add_argument("--meta", type=Path, default=None, help="model_<config>.meta.json of the run")
    ap.add_argument("--check-rows", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pipe = cm.load_model(args.model)
    extra: dict = {"source_joblib": args.model.name, "source_joblib_sha256": sha256_of(args.model)}
    if args.meta is not None:
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        extra["meta"] = {k: meta[k] for k in META_FIELDS if k in meta}
        extra["feature_order"] = "year-major: dims of years[0], then years[1], ..."
    config = cm.export_xgb_json(pipe, args.out, extra)
    check = check_export(pipe, args.out, args.check_rows, args.seed)
    print(json.dumps({"out": str(args.out), "n_features": config["n_features"], **check}))
    if check["n_rows_differ"]:
        raise SystemExit("the export's probabilities differ from the joblib's")


if __name__ == "__main__":
    main()
