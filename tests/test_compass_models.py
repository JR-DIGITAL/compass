"""Registry + TorchMLPClassifier unit tests (synthetic data only, no repo data)."""

import compass_models as cm
import joblib
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


@pytest.fixture(scope="module")
def binary_data():
    """Two separable-but-overlapping 8-d gaussians, 300 per class."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (300, 8)), rng.normal(1.2, 1, (300, 8))])
    y = np.repeat([0, 1], 300)
    return X, y


@pytest.fixture(scope="module")
def multiclass_data():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c * 1.5, 1, (200, 8)) for c in range(3)])
    y = np.repeat([0, 1, 2], 200)
    return X, y


def _fast_params(model) -> dict:
    return {"max_epochs": 30, "patience": 5} if model == "mlp" else {}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_is_the_lean_four():
    assert cm.MODEL_KEYS == ("lr", "rf", "xgb", "mlp")


def test_get_spec_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        cm.get_spec("svm")


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_class_weight_accepted_everywhere(model):
    est = cm.build_estimator(model, "balanced", None)
    assert est.class_weight == "balanced"


def test_balanced_row_weights():
    y = np.repeat([0, 1], [30, 10])
    w = cm.balanced_row_weights(y, "balanced", None)
    # sklearn's n / (k * n_c): every class carries the same total weight
    np.testing.assert_allclose(w[y == 0], 40 / 60)
    np.testing.assert_allclose(w[y == 1], 40 / 20)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    sw = np.linspace(0.5, 1.5, len(y))
    np.testing.assert_allclose(cm.balanced_row_weights(y, "balanced", sw), w * sw)
    assert cm.balanced_row_weights(y, None, sw) is sw
    assert cm.balanced_row_weights(y, None, None) is None
    with pytest.raises(ValueError, match="class_weight"):
        cm.balanced_row_weights(y, "auto", None)


@pytest.mark.parametrize("model", ["xgb", "mlp"])
def test_class_weight_balanced_equals_explicit_row_weights(binary_data, model):
    """For the heads without native class_weight, 'balanced' must be exactly
    a fit with sklearn's balanced per-row weights -- and must actually change
    the model on imbalanced data."""
    from sklearn.utils.class_weight import compute_sample_weight

    X, y = binary_data
    keep = np.concatenate([np.flatnonzero(y == 0), np.flatnonzero(y == 1)[:60]])  # 300:60
    X, y = X[keep], y[keep]
    p_cw = (
        cm.build_estimator(model, "balanced", None)
        .set_params(**_fast_params(model))
        .fit(X, y)
        .predict_proba(X)
    )
    p_sw = (
        cm.build_estimator(model, None, None)
        .set_params(**_fast_params(model))
        .fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        .predict_proba(X)
    )
    p_flat = (
        cm.build_estimator(model, None, None)
        .set_params(**_fast_params(model))
        .fit(X, y)
        .predict_proba(X)
    )
    np.testing.assert_allclose(p_cw, p_sw, rtol=1e-6, atol=1e-7)
    # upweighting the minority positive class must push mean P(1) up
    assert p_cw[:, 1].mean() > p_flat[:, 1].mean()


def test_parse_models_arg():
    assert cm.parse_models_arg(None) == ["lr"]
    assert cm.parse_models_arg("all") == list(cm.MODEL_KEYS)
    assert cm.parse_models_arg("lr, xgb") == ["lr", "xgb"]
    with pytest.raises(ValueError, match="Unknown model"):
        cm.parse_models_arg("lr,bogus")
    with pytest.raises(ValueError, match="empty"):
        cm.parse_models_arg(" , ")


def test_config_key_lr_keeps_historical_names():
    assert cm.config_key("single_year", 8, "lr") == "single_year_pca8"
    assert cm.config_key("concat", None, "lr") == "concat_full"
    assert cm.config_key("concat", None, "xgb") == "concat_full_xgb"


def test_validate_model_options_fails_fast():
    cm.validate_model_options(["lr", "rf", "xgb", "mlp"], None, False)
    # every model takes per-row sample_weight (stratified HT weights)
    cm.validate_model_options(["lr", "rf", "xgb", "mlp"], None, True)
    # ... and class_weight='balanced' (xgb/mlp via per-row weights)
    cm.validate_model_options(["lr", "rf", "xgb", "mlp"], "balanced", False)


# ---------------------------------------------------------------------------
# Every model learns the synthetic problems
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_binary_fit_predict(binary_data, model):
    X, y = binary_data
    est = cm.build_estimator(model, None, None).set_params(**_fast_params(model))
    est.fit(X, y)
    proba = est.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert roc_auc_score(y, proba[:, 1]) > 0.9
    assert set(est.predict(X)) <= {0, 1}


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_multiclass_fit_predict(multiclass_data, model):
    X, y = multiclass_data
    est = cm.build_estimator(model, None, None).set_params(**_fast_params(model))
    est.fit(X, y)
    proba = est.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (est.predict(X) == y).mean() > 0.8


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_sample_weight_accepted_everywhere(binary_data, model):
    X, y = binary_data
    est = cm.build_estimator(model, None, None).set_params(**_fast_params(model))
    est.fit(X, y, sample_weight=np.ones(len(y)))


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_missing_class_in_training_fold(multiclass_data, model):
    """A grouped CV fold can lack one of the 8 multiclass labels entirely -
    every head must fit on non-contiguous observed classes (raw xgboost
    crashes on this; XGBClassifierSafe exists for exactly this case)."""
    X, y = multiclass_data
    keep = y != 1  # drop the middle class: observed labels {0, 2}... then remap to {0, 5}
    y_gappy = np.where(y[keep] == 2, 5, 0)
    est = cm.build_estimator(model, None, None).set_params(**_fast_params(model))
    est.fit(X[keep], y_gappy)
    assert list(est.classes_) == [0, 5]
    proba = est.predict_proba(X[keep])
    assert proba.shape == (int(keep.sum()), 2)
    assert set(est.predict(X[keep])) <= {0, 5}


@pytest.mark.parametrize("model", cm.MODEL_KEYS)
def test_single_row_class_in_training_fold(multiclass_data, model):
    """A grouped fold can leave a rare class with ONE row. The MLP's stratified
    early-stopping split used to raise on that; the row must instead stay on
    the training side and the fit must still know all three classes."""
    X, y = multiclass_data
    keep = np.flatnonzero(y != 2)
    keep = np.append(keep, np.flatnonzero(y == 2)[0])  # exactly one row of class 2
    est = cm.build_estimator(model, None, None).set_params(**_fast_params(model))
    est.fit(X[keep], y[keep])
    assert list(est.classes_) == [0, 1, 2]
    assert est.predict_proba(X[keep]).shape == (len(keep), 3)


def test_xgb_safe_clone_and_joblib(binary_data, tmp_path):
    from sklearn.base import clone

    X, y = binary_data
    est = cm.XGBClassifierSafe(n_estimators=20)
    assert clone(est).n_estimators == 20
    est.fit(X, y)
    p_before = est.predict_proba(X)
    joblib.dump(est, tmp_path / "xgb.joblib")
    np.testing.assert_array_equal(p_before, joblib.load(tmp_path / "xgb.joblib").predict_proba(X))


def test_rf_subsamples_each_tree(binary_data):
    X, y = binary_data
    est = cm.build_estimator("rf", None, None)
    assert est.max_samples == 0.1
    assert est.bootstrap
    est.fit(X, y)
    proba = est.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_mlp_rejects_nonfinite_input(binary_data):
    X, y = binary_data
    X_bad = X.copy()
    X_bad[3, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cm.TorchMLPClassifier(max_epochs=5).fit(X_bad, y)


def test_mlp_sample_weight_changes_the_model(binary_data):
    X, y = binary_data
    rng = np.random.default_rng(3)
    skewed = np.where(y == 1, 10.0, 0.1) * rng.uniform(0.5, 1.5, len(y))
    p_flat = cm.TorchMLPClassifier(max_epochs=15).fit(X, y).predict_proba(X)
    p_skew = cm.TorchMLPClassifier(max_epochs=15).fit(X, y, sample_weight=skewed).predict_proba(X)
    assert not np.array_equal(p_flat, p_skew)
    # upweighting the positive class must push mean P(1) up
    assert p_skew[:, 1].mean() > p_flat[:, 1].mean()


# ---------------------------------------------------------------------------
# TorchMLPClassifier specifics
# ---------------------------------------------------------------------------


def test_mlp_deterministic_across_fits(binary_data):
    X, y = binary_data
    p1 = cm.TorchMLPClassifier(max_epochs=15, random_state=7).fit(X, y).predict_proba(X)
    p2 = cm.TorchMLPClassifier(max_epochs=15, random_state=7).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(p1, p2)


def test_mlp_seed_changes_model(binary_data):
    X, y = binary_data
    p1 = cm.TorchMLPClassifier(max_epochs=15, random_state=7).fit(X, y).predict_proba(X)
    p2 = cm.TorchMLPClassifier(max_epochs=15, random_state=8).fit(X, y).predict_proba(X)
    assert not np.array_equal(p1, p2)


def test_mlp_joblib_roundtrip(binary_data, tmp_path):
    X, y = binary_data
    est = cm.TorchMLPClassifier(max_epochs=15).fit(X, y)
    p_before = est.predict_proba(X)
    path = tmp_path / "mlp.joblib"
    joblib.dump(est, path)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(p_before, loaded.predict_proba(X))
    # state dict must be CPU tensors so the file loads on CUDA-less machines
    assert all(v.device.type == "cpu" for v in loaded._state_.values())


def test_mlp_classes_preserved_with_nonzero_labels():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 1, (100, 4)), rng.normal(2, 1, (100, 4))])
    y = np.repeat([3, 7], 100)  # non-contiguous labels
    est = cm.TorchMLPClassifier(max_epochs=15).fit(X, y)
    assert list(est.classes_) == [3, 7]
    assert set(est.predict(X)) <= {3, 7}


def test_mlp_sklearn_clone_compatible():
    from sklearn.base import clone

    est = cm.TorchMLPClassifier(hidden_dim=64, random_state=5)
    cloned = clone(est)
    assert cloned.hidden_dim == 64
    assert cloned.random_state == 5


def test_mlp_default_depth_is_one_hidden_layer():
    net = cm.TorchMLPClassifier()._build_net(10, 2)
    assert [type(m).__name__ for m in net] == ["Linear", "ReLU", "Dropout", "Linear"]


def test_mlp_two_hidden_layers(binary_data):
    X, y = binary_data
    est = cm.TorchMLPClassifier(n_hidden_layers=2, hidden_dim=16, max_epochs=10).fit(X, y)
    assert sum(type(m).__name__ == "Linear" for m in est._build_net(X.shape[1], 2)) == 3
    assert est.predict_proba(X).shape == (len(X), 2)


def test_mlp_group_val_split_keeps_groups_whole(binary_data):
    X, y = binary_data
    groups = np.arange(len(y)) // 10
    split = cm.TorchMLPClassifier(val_fraction=0.2)._group_val_split(y, groups)
    assert split is not None
    tr, va = split
    assert not set(groups[tr]) & set(groups[va])
    assert len(tr) + len(va) == len(y)
    assert 0.1 <= len(va) / len(y) <= 0.35
    est = cm.TorchMLPClassifier(max_epochs=10).fit(X, y, groups=groups)
    assert est.predict_proba(X).shape == (len(X), 2)


def test_mlp_pickled_before_n_hidden_layers_still_predicts(binary_data):
    """B1 models were saved before n_hidden_layers existed; they must still load."""
    X, y = binary_data
    est = cm.TorchMLPClassifier(max_epochs=10).fit(X, y)
    p_before = est.predict_proba(X)
    state = est.__getstate__()
    del state["n_hidden_layers"]
    old = cm.TorchMLPClassifier.__new__(cm.TorchMLPClassifier)
    old.__setstate__(state)
    assert old.get_params()["n_hidden_layers"] == 1
    np.testing.assert_array_equal(p_before, old.predict_proba(X))


def test_mlp_group_val_split_falls_back_when_training_side_loses_a_class():
    """Five positives in one group: if that group goes to validation, training has one
    class, so the split must be refused and the fit must fall back to the row split."""
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(95, int), np.ones(5, int)]
    X = rng.normal(size=(100, 4)) + y[:, None]
    groups = np.r_[np.arange(95) // 5, np.full(5, 99)]
    est = cm.TorchMLPClassifier(val_fraction=0.1, max_epochs=5)
    for seed in range(50):
        est.random_state = seed
        split = est._group_val_split(y, groups)
        if split is not None:
            tr, va = split
            assert set(y[tr]) == {0, 1}
            assert set(y[va]) == {0, 1}
    est.random_state = 0
    est.fit(X, y, groups=groups)
    assert est.es_split_used_ in ("rows", "groups")
    assert cm.TorchMLPClassifier(max_epochs=5).fit(X, y).es_split_used_ == "rows"


def test_xgb_same_on_aef_int8_and_dequantised() -> None:
    """Paper Section 3.2 (AEF): XGBoost with the paper's pipeline (StandardScaler, then
    XGBClassifierSafe) gives the same predictions on the int8 values q as on the dequantised
    embedding e, because a component takes at most 255 values (-128 is nodata), fewer than
    XGBoost's default 256 histogram bins, so every value has its own bin, and the
    dequantisation is monotone. Checked on held-out rows that include values absent from
    training (gaps)."""
    from compass_common import build_pipeline
    from compass_models import aef_dequantise

    rng = np.random.default_rng(0)
    q = rng.integers(-127, 128, size=(20_000, 8)).astype(np.float32)
    q[q % 7 == 0] = 0  # skewed frequencies, and every multiple of 7 except 0 is absent
    y = (q[:, 0] + 0.5 * q[:, 1] - 0.3 * q[:, 2] + rng.normal(0, 40, len(q)) > 0).astype(int)
    w = rng.uniform(0.5, 2.0, len(q))
    t = rng.integers(-127, 128, size=(5_000, 8)).astype(np.float32)  # includes the gaps
    preds = []
    for f in (lambda x: x, aef_dequantise):
        pipe = build_pipeline(None, "balanced", "xgb")
        pipe.set_params(clf__n_estimators=50, clf__n_jobs=2)
        pipe.fit(f(q), y, clf__sample_weight=w)
        preds.append(pipe.predict_proba(f(t)))
    np.testing.assert_array_equal(preds[0], preds[1])


# ---------------------------------------------------------------------------
# Model export (booster JSON + scaler numbers) and load_model
# ---------------------------------------------------------------------------


def _xgb_pipeline(X, y, scaler: bool = True) -> object:
    import compass_common as cc
    from sklearn.pipeline import Pipeline

    if scaler:
        pipe = cc.build_pipeline(None, None, model="xgb")
    else:
        pipe = Pipeline([("clf", cm.build_estimator("xgb", None, None))])
    pipe.set_params(clf__n_estimators=30)
    return pipe.fit(X, y)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8])
@pytest.mark.parametrize("scaler", [True, False])
def test_export_xgb_json_matches_pipeline(binary_data, tmp_path, dtype, scaler):
    """The export reproduces predict_proba bit for bit: the scaler follows sklearn's dtype
    rule (float32 stays float32, other dtypes go to float64), and the booster JSON holds
    the split values exactly."""
    X, y = binary_data
    pipe = _xgb_pipeline(X, y, scaler)
    config = cm.export_xgb_json(pipe, tmp_path / "exp", {"note": "test"})
    assert config["classes"] == [0, 1]
    assert config["n_features"] == X.shape[1]
    assert config["note"] == "test"
    assert (config["scaler"] is None) is (not scaler)
    Xt = (X * 20).astype(dtype)
    want = pipe.predict_proba(Xt)
    for target in ("exp", "exp/model.json", "exp/config.json"):
        got = cm.load_model(tmp_path / target).predict_proba(Xt)
        np.testing.assert_array_equal(got, want)


def test_load_model_joblib_and_refusals(binary_data, tmp_path):
    X, y = binary_data
    pipe = _xgb_pipeline(X, y)
    joblib.dump(pipe, tmp_path / "m.joblib")
    np.testing.assert_array_equal(
        cm.load_model(tmp_path / "m.joblib").predict_proba(X), pipe.predict_proba(X)
    )
    with pytest.raises(ValueError, match="override"):
        cm.export_xgb_json(pipe, tmp_path / "e", {"classes": [1, 0]})
    assert not (tmp_path / "e").exists()  # nothing written when extra_config is refused
    cm.export_xgb_json(pipe, tmp_path / "ok")
    with pytest.raises(ValueError, match="features"):
        cm.load_model(tmp_path / "ok").predict_proba(X[:, :3])


def test_export_refuses_other_pipelines(binary_data, tmp_path):
    import compass_common as cc

    X, y = binary_data
    lr = cc.build_pipeline(None, None, model="lr").fit(X, y)
    with pytest.raises(TypeError, match="XGBClassifierSafe"):
        cm.export_xgb_json(lr, tmp_path / "lr")
    pca = cc.build_pipeline(4, None, model="xgb")
    pca.set_params(clf__n_estimators=5)
    pca.fit(X, y)
    with pytest.raises(ValueError, match="steps"):
        cm.export_xgb_json(pca, tmp_path / "pca")
    y3 = np.where(y == 1, 2, 1)  # classes [1, 2]: not the identity encoding
    pipe3 = _xgb_pipeline(X, y3)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        cm.export_xgb_json(pipe3, tmp_path / "y3")
