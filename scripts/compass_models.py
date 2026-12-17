"""
CoMPASS - classifier registry: the model axis of the experiment grid.

Implements the classifier ladder distilled from Ball et al. 2026 (Science of
Remote Sensing 14, 100466) and Lisaius et al. 2026 (arXiv:2601.16900): one
head per model family - LR (linear floor), Random Forest (bagged trees),
XGBoost (boosted trees; the variant present in BOTH papers' ladders and in
Lisaius's winning Tessera ensemble), and a shallow torch MLP (both papers'
single-head winner on embeddings). kNN and SVM were grilled out (kNN can't
predict wall-to-wall tiles, SVM is O(n^2) at our pixel counts); LightGBM/HGB
add boosted-tree table columns without information.

Every model runs behind the same StandardScaler → [PCA] front end (see
compass_common.build_pipeline), so swapping the classifier never changes the
preprocessing. Hyperparameters are fixed screening defaults, matching the
pipeline's philosophy (LR has always run at C=1.0): both reference papers
found the linear→nonlinear step is the big gain and capacity beyond a shallow
MLP saturates - reproducing that doesn't need per-model tuning. The MLP
follows the papers' winning shape: one hidden layer, strong regularisation,
early stopping.

Every model takes per-row sample_weight (--class-weight stratified, and the
multiclass pipelines' Horvitz-Thompson weights) and class_weight='balanced'.
lr/rf pass the latter straight to sklearn; XGBoost and the torch MLP have no
native class_weight, so their wrappers expand it to per-row weights at fit
(balanced_row_weights - sklearn's n / (k * n_c) formula, multiplied into any
sample_weight exactly as sklearn does), which also covers multiclass where
xgboost's scale_pos_weight would not. validate_model_options() fails fast on
an unsupported combination instead of crashing mid-sweep.

Non-LR probability caveat: tree/boosted probabilities are uncalibrated. Rank
metrics (AUROC/AUPRC) are unaffected, but F1/precision/recall at t* are
computed at a head-specific threshold selected on the TRAINING fold, which
high-capacity heads partially memorise - so threshold-derived numbers are NOT
directly comparable across heads (compare heads on AUROC/AUPRC; see the
adversarial review of the classifier ladder, 2026-09-01). A non-LR
probability MAP additionally needs a calibration pass before anything ships.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

RANDOM_STATE = 42  # keep in sync with compass_common.RANDOM_STATE

# torch requires this env var for deterministic cuBLAS, and it must be set
# before the first CUDA context is created - module import time is the
# earliest hook we control (setdefault: an explicit user choice wins).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def balanced_row_weights(
    y: np.ndarray, class_weight: str | None, sample_weight: np.ndarray | None
) -> np.ndarray | None:
    """class_weight as per-row weights for heads without a native class_weight.
    'balanced' gives each row n / (k * n_c) (sklearn's formula), multiplied into
    sample_weight as sklearn's own estimators do; None returns sample_weight
    unchanged."""
    if class_weight is None:
        return sample_weight
    if class_weight != "balanced":
        raise ValueError(f"class_weight must be None or 'balanced', got {class_weight!r}")
    cw = compute_sample_weight("balanced", np.asarray(y))
    return cw if sample_weight is None else cw * np.asarray(sample_weight, dtype=np.float64)


# ---------------------------------------------------------------------------
# Torch MLP with a sklearn face
# ---------------------------------------------------------------------------


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Shallow MLP (1 hidden layer) trained with AdamW + early stopping.

    sklearn-compatible (fit/predict/predict_proba, clone, Pipeline) and
    joblib-safe: only a CPU state dict is stored, so a model trained on GPU
    loads fine on a CPU-only machine. Trains/predicts on CUDA when available.
    Seeded: same data + seed reproduces the same model on CPU exactly; on GPU
    torch's deterministic mode is requested (warn_only), which holds in
    practice for this op set but is not a bitwise guarantee. CPU and GPU runs
    are not bit-identical to each other. Multiclass works out of the box
    (softmax over len(classes_)).

    sample_weight is supported (weighted cross-entropy; weights are
    normalised to global mean 1 so a per-batch (loss*w).mean() is an unbiased
    estimator of the global weighted mean loss) because the multiclass/
    stratified pipelines always fit with Horvitz-Thompson weights.
    class_weight='balanced' is expanded to per-row weights and multiplied
    into sample_weight (see balanced_row_weights).

    The 10% early-stopping split is stratified over ROWS by default, so
    pixels of one plot/block can sit on both sides and the stopping epoch is
    chosen on optimistically-easy data. Test-fold metrics stay honest (the
    outer CV is grouped). Passing groups= to fit() holds out whole groups
    instead (see _group_val_split; aef_yearwindow_sweep.py --mlp-params with
    es_split 'groups' passes the CV groups); without it, as in the B1 run,
    their models keep the row split.

    n_hidden_layers=1 is the screening default (1x128); deeper nets repeat
    the Linear-ReLU-Dropout block at the same width (mlp_tune.py searches it).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_hidden_layers: int = 1,
        dropout: float = 0.2,
        weight_decay: float = 1e-3,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 20,
        val_fraction: float = 0.1,
        random_state: int = RANDOM_STATE,
        class_weight: str | None = None,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_hidden_layers = n_hidden_layers
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.class_weight = class_weight

    def __setstate__(self, state: dict) -> None:
        # models pickled before n_hidden_layers existed (the B1 run) have one hidden layer
        state.setdefault("n_hidden_layers", 1)
        super().__setstate__(state)

    @staticmethod
    def _device() -> str:
        import torch

        if torch.cuda.is_available():
            try:
                (torch.zeros(1, device="cuda") + 1).cpu()
            except Exception as e:
                print(f"  CUDA reported available but a smoke-test op failed ({e}) -- using CPU")
            else:
                return "cuda"
        return "cpu"

    @staticmethod
    def _seed_torch(seed: int) -> None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    def _build_net(self, n_features: int, n_classes: int) -> torch.nn.Sequential:
        from torch import nn

        layers: list[nn.Module] = []
        width = n_features
        for _ in range(self.n_hidden_layers):
            layers += [nn.Linear(width, self.hidden_dim), nn.ReLU(), nn.Dropout(self.dropout)]
            width = self.hidden_dim
        layers.append(nn.Linear(width, n_classes))
        return nn.Sequential(*layers)

    def _group_val_split(
        self, y_idx: np.ndarray, groups: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Early-stopping split over whole groups: groups are shuffled (seeded) and
        taken until val_fraction of the rows is reached. Returns None when either
        side misses a class (the caller then uses the row split and records it in
        es_split_used_)."""
        rng = np.random.default_rng(self.random_state)
        uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
        sizes = np.bincount(inv)
        order = rng.permutation(len(uniq))
        n_take = int(np.searchsorted(np.cumsum(sizes[order]), self.val_fraction * len(y_idx))) + 1
        is_val = np.zeros(len(uniq), dtype=bool)
        is_val[order[: min(n_take, len(uniq) - 1)]] = True
        va = np.flatnonzero(is_val[inv])
        tr = np.flatnonzero(~is_val[inv])
        n_classes = len(np.unique(y_idx))
        if len(np.unique(y_idx[va])) < n_classes or len(np.unique(y_idx[tr])) < n_classes:
            return None
        return tr, va

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> TorchMLPClassifier:
        import torch
        from torch import nn

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if not np.isfinite(X).all():
            raise ValueError("TorchMLPClassifier: X contains NaN/inf - clean or impute first")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        n_classes = len(self.classes_)

        # Per-row weights (Horvitz-Thompson in the stratified pipelines) enter
        # as a weighted cross-entropy. Normalising to global mean 1 makes the
        # per-batch (loss*w).mean() an unbiased estimator of the GLOBAL
        # weighted mean loss - a per-batch sum/sum renormalisation would make
        # a row's effective weight depend on its batch companions and
        # systematically under-weight heavy rows.
        sample_weight = balanced_row_weights(y_idx, self.class_weight, sample_weight)
        if sample_weight is None:
            w = np.ones(len(X), dtype=np.float32)
        else:
            w = np.asarray(sample_weight, dtype=np.float32)
            if not np.isfinite(w).all():
                raise ValueError("TorchMLPClassifier: sample_weight contains NaN/inf")
            w = w / w.mean()

        self._seed_torch(self.random_state)
        device = self._device()
        self.device_ = device

        # Early-stopping split (stratified); tiny inputs (tests) fall back to
        # training on everything without early stopping. A class with a single
        # row cannot be stratified (sklearn raises) - a grouped CV fold of the
        # 8-class pipeline can leave a rare class with one row - so such rows
        # always go to the training side and the split runs over the rest.
        # With no rare class this is row-for-row the plain stratified split.
        counts = np.bincount(y_idx, minlength=n_classes)
        always_train = counts[y_idx] < 2
        idx_split = np.flatnonzero(~always_train)
        n_strata = int((counts >= 2).sum())
        n_val = round(len(idx_split) * self.val_fraction)
        group_split = self._group_val_split(y_idx, groups) if groups is not None else None
        self.es_split_used_ = "groups" if group_split is not None else "rows"
        if groups is not None and group_split is None:
            print("  TorchMLPClassifier: grouped early-stopping split misses a class -- row split")
        if group_split is not None:
            tr, va = group_split
            X_tr, y_tr, w_tr = X[tr], y_idx[tr], w[tr]
            X_val, y_val, w_val = X[va], y_idx[va], w[va]
        elif n_strata >= 1 and n_val >= 2 * n_strata:
            tr, va = train_test_split(
                idx_split,
                test_size=self.val_fraction,
                stratify=y_idx[idx_split],
                random_state=self.random_state,
            )
            tr = np.concatenate([tr, np.flatnonzero(always_train)])
            X_tr, y_tr, w_tr = X[tr], y_idx[tr], w[tr]
            X_val, y_val, w_val = X[va], y_idx[va], w[va]
        else:
            X_tr, y_tr, w_tr, X_val, y_val, w_val = X, y_idx, w, None, None, None

        net = self._build_net(self.n_features_in_, n_classes).to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = nn.CrossEntropyLoss(reduction="none")

        def batch_loss(
            logits: torch.Tensor, target: torch.Tensor, wt: torch.Tensor
        ) -> torch.Tensor:
            # wt is globally mean-1, so this is an unbiased estimate of the
            # global weighted mean loss (see the normalisation comment above)
            return (loss_fn(logits, target) * wt).mean()

        def full_set_loss(
            logits: torch.Tensor, target: torch.Tensor, wt: torch.Tensor
        ) -> torch.Tensor:
            # exact weighted mean over a full, fixed set (the val split)
            return (loss_fn(logits, target) * wt).sum() / wt.sum()

        Xt = torch.from_numpy(X_tr).to(device)
        yt = torch.from_numpy(np.asarray(y_tr, dtype=np.int64)).to(device)
        wt_t = torch.from_numpy(np.asarray(w_tr, dtype=np.float32)).to(device)
        if X_val is not None:
            Xv = torch.from_numpy(X_val).to(device)
            yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(device)
            wv = torch.from_numpy(np.asarray(w_val, dtype=np.float32)).to(device)

        gen = torch.Generator().manual_seed(self.random_state)
        best_val = float("inf")
        best_state = None
        epochs_since_best = 0
        self.best_epoch_ = None  # 1-based epoch of the kept weights (None: no early stopping)
        self.n_epochs_run_ = 0

        for _epoch in range(self.max_epochs):
            self.n_epochs_run_ = _epoch + 1
            net.train()
            perm = torch.randperm(len(Xt), generator=gen)
            for start in range(0, len(Xt), self.batch_size):
                idx = perm[start : start + self.batch_size].to(device)
                opt.zero_grad()
                loss = batch_loss(net(Xt[idx]), yt[idx], wt_t[idx])
                loss.backward()
                opt.step()

            if X_val is None:
                continue
            net.eval()
            with torch.no_grad():
                val_loss = float(full_set_loss(net(Xv), yv, wv))
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                self.best_epoch_ = _epoch + 1
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if epochs_since_best >= self.patience:
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        # CPU-only state dict → joblib files stay loadable without CUDA
        self._state_ = {k: v.cpu() for k, v in net.state_dict().items()}
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        X = np.asarray(X, dtype=np.float32)
        device = self._device()
        net = self._build_net(self.n_features_in_, len(self.classes_))
        net.load_state_dict(self._state_)
        net.to(device).eval()
        out = np.empty((len(X), len(self.classes_)), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(X), 65536):
                chunk = torch.from_numpy(X[start : start + 65536]).to(device)
                out[start : start + 65536] = torch.softmax(net(chunk), dim=1).cpu().numpy()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def aef_dequantise(X: np.ndarray) -> np.ndarray:
    """AEF int8 values q to the embedding e = sign(q) (|q| / 127.5)^2 (float32). Lives here,
    not in ref_heads.py (run as __main__), so pickled FunctionTransformers load anywhere."""
    Z = np.asarray(X, dtype=np.float32)
    return np.sign(Z) * np.square(np.abs(Z) / np.float32(127.5))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def _build_lr(class_weight: str | None, n_pca: int | None) -> BaseEstimator:
    # max_iter budget kept exactly as the historical build_pipeline had it
    # (2000 full-dim, 1000 with PCA) so LR numbers stay bit-identical.
    return LogisticRegression(
        max_iter=2000 if n_pca is None else 1000,
        C=1.0,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
    )


def _build_rf(class_weight: str | None, n_pca: int | None) -> BaseEstimator:
    # min_samples_leaf=2 smooths predict_proba a little (pure-leaf 0/1 votes
    # make threshold selection noisy).
    # max_samples=0.1 fits each tree on a 10% bootstrap sample: full-depth trees on
    # millions of rows exhausted RAM in the RQ1 sweep (2026-10-05).
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_samples=0.1,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
    )


class XGBClassifierSafe(BaseEstimator, ClassifierMixin):
    """XGBClassifier behind a label encoding. xgboost requires y == 0..K-1 and
    crashes when a class is absent from a training fold (real in the 8-class
    multiclass pipeline: a masked WorldCover class can contribute zero rows to
    a grouped fold). This wrapper encodes y to the observed classes at fit and
    maps predictions back; classes_/predict_proba columns follow the observed
    classes, matching sklearn convention."""

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        tree_method: str = "hist",
        eval_metric: str = "logloss",
        n_jobs: int = -1,
        random_state: int = RANDOM_STATE,
        class_weight: str | None = None,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        device: str = "cpu",
    ) -> None:
        # min_child_weight, reg_lambda, gamma and device default to xgboost's own defaults,
        # so a default fit is unchanged; scripts/xgb_tune.py sets them for a tuned refit
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.device = device
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.tree_method = tree_method
        self.eval_metric = eval_metric
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.class_weight = class_weight

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> XGBClassifierSafe:
        from xgboost import XGBClassifier

        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = np.asarray(X).shape[1]
        self._xgb_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            tree_method=self.tree_method,
            eval_metric=self.eval_metric,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            gamma=self.gamma,
            device=self.device,
        )
        sample_weight = balanced_row_weights(y_enc, self.class_weight, sample_weight)
        self._xgb_.fit(X, y_enc, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._xgb_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _build_xgb(class_weight: str | None, n_pca: int | None) -> BaseEstimator:
    return XGBClassifierSafe(class_weight=class_weight)


def _build_mlp(class_weight: str | None, n_pca: int | None) -> BaseEstimator:
    return TorchMLPClassifier(random_state=RANDOM_STATE, class_weight=class_weight)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    supports_class_weight: bool
    supports_sample_weight: bool
    build: Callable[[str | None, int | None], BaseEstimator]


MODELS: dict[str, ModelSpec] = {
    "lr": ModelSpec("lr", "Logistic Regression", True, True, _build_lr),
    "rf": ModelSpec("rf", "Random Forest", True, True, _build_rf),
    "xgb": ModelSpec("xgb", "XGBoost", True, True, _build_xgb),
    "mlp": ModelSpec("mlp", "Torch MLP (1x128, early stopping)", True, True, _build_mlp),
}

MODEL_KEYS = tuple(MODELS)


def get_spec(model: str) -> ModelSpec:
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}' - choose from {list(MODELS)}")
    return MODELS[model]


def build_estimator(model: str, class_weight: str | None, n_pca: int | None) -> BaseEstimator:
    spec = get_spec(model)
    if class_weight is not None and not spec.supports_class_weight:
        raise ValueError(
            f"class_weight={class_weight!r} requested but {spec.label} has no class_weight "
            "support - run it with the default equal-size trim instead"
        )
    return spec.build(class_weight, n_pca)


def parse_models_arg(arg: str | None) -> list[str]:
    """Parse a --models comma list ('all' = every registered model). None → ['lr']."""
    if arg is None:
        return ["lr"]
    if arg.strip().lower() == "all":
        return list(MODEL_KEYS)
    models = list(dict.fromkeys(m.strip().lower() for m in arg.split(",") if m.strip()))
    if not models:
        raise ValueError("--models is empty")
    for m in models:
        get_spec(m)
    return models


def config_key(mode: str, n_pca: int | None, model: str) -> str:
    """'<mode>_<pcaK|full>[_<model>]' - LR keeps the historical un-suffixed keys
    so metrics.json entries and model filenames stay comparable across runs."""
    k_name = "full" if n_pca is None else f"pca{n_pca}"
    base = f"{mode}_{k_name}"
    return base if model == "lr" else f"{base}_{model}"


def validate_model_options(
    models: list[str], class_weight: str | None, use_sample_weight: bool
) -> None:
    """Fail fast (before any extraction) if a requested model can't honour the
    requested weighting scheme."""
    for m in models:
        spec = get_spec(m)
        if class_weight is not None and not spec.supports_class_weight:
            raise SystemExit(
                f"--class-weight {class_weight} is not supported by model '{m}' "
                f"({spec.label}) - drop it from --models or use the default 1:1 trim"
            )
        if use_sample_weight and not spec.supports_sample_weight:
            raise SystemExit(
                f"--class-weight stratified needs per-row sample_weight support, which model "
                f"'{m}' ({spec.label}) lacks - drop it from --models or use the default 1:1 trim"
            )


# ---------------------------------------------------------------------------
# Model export: XGBoost booster as JSON plus the scaler as numbers
# ---------------------------------------------------------------------------
# A fitted pipeline pickled with joblib holds XGBClassifierSafe and loads only with this
# module on sys.path. export_xgb_json writes a portable pair instead: model.json (the native
# XGBoost booster) and config.json (the StandardScaler's mean_ and scale_, the class order
# and versions). load_model reads either form and returns an object whose predict_proba
# equals the pipeline's.

EXPORT_FORMAT = "compass-xgb-json/1"


def _pipeline_parts(pipe: Any) -> tuple[Any, Any]:
    """(scaler or None, XGBClassifierSafe) of a [scaler ->] clf pipeline; anything else
    (PCA, a dequantise step, another head) is refused."""
    names = [n for n, _ in pipe.steps]
    if names not in (["scaler", "clf"], ["clf"]):
        raise ValueError(f"export needs a [scaler ->] clf pipeline, got steps {names}")
    clf = pipe.named_steps["clf"]
    if not isinstance(clf, XGBClassifierSafe):
        raise TypeError(f"export needs an XGBClassifierSafe head, got {type(clf).__name__}")
    scaler = pipe.named_steps.get("scaler")
    if scaler is not None and not (scaler.with_mean and scaler.with_std):
        raise ValueError("export needs a StandardScaler with mean and std")
    return scaler, clf


def export_xgb_json(pipe: Any, out_dir: str | Path, extra_config: dict | None = None) -> dict:
    """Write <out_dir>/model.json (the booster) and <out_dir>/config.json (scaler, classes,
    feature count, versions, plus extra_config) for a fitted [StandardScaler ->]
    XGBClassifierSafe pipeline. Returns the config dict."""
    import json

    import sklearn
    import xgboost

    scaler, clf = _pipeline_parts(pipe)
    classes = np.asarray(clf.classes_).tolist()
    if classes != [0, 1]:
        raise ValueError(f"classes_ {classes}: export expects [0, 1] (identity label encoding)")
    config: dict[str, Any] = {
        "format": EXPORT_FORMAT,
        "booster": "model.json",
        "objective": "binary:logistic",
        "classes": classes,
        "n_features": int(clf.n_features_in_),
        "scaler": None
        if scaler is None
        else {
            "mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
        },
        "scaler_rule": "x -> (x - mean) / scale, computed in the dtype of x when x is "
        "float32 or float64 (mean and scale cast to that dtype first), else in float64 "
        "(sklearn StandardScaler.transform); then the booster's P(class 1)",
        "xgboost_version": xgboost.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    if extra_config:
        overlap = set(extra_config) & set(config)
        if overlap:
            raise ValueError(f"extra_config may not override {sorted(overlap)}")
        config.update(extra_config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clf._xgb_.save_model(str(out / "model.json"))
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return config


class ExportedXGBModel:
    """An exported model (model.json + config.json) with the pipeline's predict_proba."""

    def __init__(self, model_json: str | Path, config: dict) -> None:
        from xgboost import XGBClassifier

        if config.get("format") != EXPORT_FORMAT:
            raise ValueError(f"unknown export format {config.get('format')!r}")
        self.config = config
        self.classes_ = np.asarray(config["classes"])
        self.n_features_in_ = int(config["n_features"])
        sc = config.get("scaler")
        self._mean = None if sc is None else np.asarray(sc["mean"], dtype=np.float64)
        self._scale = None if sc is None else np.asarray(sc["scale"], dtype=np.float64)
        self._xgb = XGBClassifier()
        self._xgb.load_model(str(model_json))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """The StandardScaler step, with sklearn's dtype rule (see config scaler_rule)."""
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has shape {X.shape}, the model takes {self.n_features_in_} features"
            )
        if self._mean is None:
            return X
        if X.dtype not in (np.float64, np.float32, np.float16):
            X = X.astype(np.float64)
        return (X - self._mean.astype(X.dtype)) / self._scale.astype(X.dtype)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._xgb.predict_proba(self.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def load_model(path: str | Path) -> Any:
    """A fitted model with predict_proba: a .joblib pipeline (needs this module, since it
    pickles XGBClassifierSafe), or an export of export_xgb_json given as its folder,
    its model.json or its config.json."""
    import json

    p = Path(path)
    if p.suffix == ".joblib":
        import joblib

        return joblib.load(p)
    folder = p if p.is_dir() else p.parent
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return ExportedXGBModel(folder / config.get("booster", "model.json"), config)
