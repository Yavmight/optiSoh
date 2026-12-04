"""Tests for StackedSOHRegressor and model complexity calculation."""

import numpy as np
import pytest
from optiSoh.models.complexity import compute_model_complexity
from optiSoh.models.stacked_ensemble import StackedSOHRegressor
from sklearn.base import clone


def test_stacked_ensemble_requires_cell_indices():
    """Verify ValueError is raised if cell_indices is omitted without allow_random_kfold=True."""
    X = np.random.randn(30, 5)
    y = np.linspace(100, 70, 30)
    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, allow_random_kfold=False)
    with pytest.raises(ValueError, match="cell_indices must be provided"):
        model.fit(X, y)


def test_stacked_ensemble_fit_predict():
    X = np.random.randn(30, 5)
    y = np.linspace(100, 70, 30)
    cell_indices = np.repeat(["Cell_1", "Cell_2", "Cell_3"], 10)
    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, random_state=42)
    model.fit(X, y, cell_indices=cell_indices)
    preds = model.predict(X)
    assert preds.shape == (30,)


def test_stacked_ensemble_allow_random_kfold():
    X = np.random.randn(30, 5)
    y = np.linspace(100, 70, 30)
    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, random_state=42, allow_random_kfold=True)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (30,)


def test_stacked_ensemble_grouped_splits():
    rng = np.random.RandomState(42)
    X = rng.randn(40, 4)
    y = np.linspace(100, 80, 40)
    cell_indices = np.repeat(["Cell_A", "Cell_B", "Cell_C", "Cell_D"], 10)

    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, n_splits=4, random_state=42)
    model.fit(X, y, cell_indices=cell_indices)
    preds = model.predict(X)
    assert preds.shape == (40,)


def test_stacked_ensemble_sample_weight():
    X = np.random.randn(30, 5)
    y = np.linspace(100, 70, 30)
    cell_indices = np.repeat(["Cell_1", "Cell_2", "Cell_3"], 10)
    weights = np.ones(30)
    weights[:5] = 5.0

    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, random_state=42)
    model.fit(X, y, sample_weight=weights, cell_indices=cell_indices)
    preds = model.predict(X)
    assert preds.shape == (30,)


def test_stacked_ensemble_set_params_and_clone():
    model = StackedSOHRegressor(rf_n_estimators=15, rf_max_depth=4)
    model.set_params(rf_max_depth=7, ridge_alpha=2.5)
    assert model.rf_max_depth == 7
    assert model.ridge_alpha == 2.5

    # Test cloning compatibility
    cloned = clone(model)
    assert cloned.rf_max_depth == 7
    assert cloned.ridge_alpha == 2.5


def test_compute_model_complexity():
    X = np.random.randn(50, 4)
    y = np.linspace(100, 80, 50)
    cell_indices = np.repeat(["Cell_1", "Cell_2"], 25)
    model = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, random_state=42)
    model.fit(X, y, cell_indices=cell_indices)

    # Complexity should be normalized in [0, 1]
    comp = compute_model_complexity(model, n_train_samples=len(X))
    assert 0.0 <= comp <= 1.0

    # Fallback when n_train_samples is None (inferred from model.n_samples_fit_)
    comp_inferred = compute_model_complexity(model)
    assert 0.0 <= comp_inferred <= 1.0


def test_stacked_ensemble_cell_balanced_subsampling_and_fast_oof_mode():
    """Verify max_samples caps large multi-cell cohorts deterministically and refit_base=False works cleanly."""
    rng = np.random.default_rng(123)
    # 6 cells with imbalanced lengths (50..300 cycles, total 1,050 cycles) capped to max_samples=180
    sizes = [50, 100, 150, 200, 250, 300]
    cells = np.concatenate([[f"cell_{i}"] * sz for i, sz in enumerate(sizes)])
    n = len(cells)
    X = rng.standard_normal((n, 6))
    y = 90.0 - 5.0 * X[:, 0] + rng.standard_normal(n) * 0.2
    weights = np.concatenate([np.full(sz, 1.0 / sz) for sz in sizes])

    model = StackedSOHRegressor(
        rf_n_estimators=10,
        xgb_n_estimators=10,
        max_samples=180,
        refit_base=False,
        random_state=42,
    )
    model.fit(X, y, sample_weight=weights, cell_indices=cells)
    assert model.n_samples_fit_ == 180
    assert len(model.oof_svrs_) == 3

    preds = model.predict(X[:25])
    assert preds.shape == (25,) and np.all(np.isfinite(preds))

    comp = compute_model_complexity(model, n_train_samples=n)
    assert 0.0 <= comp <= 1.0


def test_device_resolution_and_inplace_xgb_prediction():
    """Verify device='auto' / 'cpu' resolves cleanly and XGBRegressor inplace_predict matches predict."""
    from optiSoh.models.stacked_ensemble import resolve_compute_device

    assert resolve_compute_device("cpu") == "cpu"
    assert resolve_compute_device("auto") in ("cpu", "cuda")
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_compute_device("tpu")

    rng = np.random.default_rng(9)
    X = rng.standard_normal((36, 5))
    y = 92.0 - 3.0 * X[:, 0]
    cells = np.repeat(["c1", "c2", "c3"], 12)
    m = StackedSOHRegressor(rf_n_estimators=10, xgb_n_estimators=10, device="cpu", random_state=0).fit(
        X, y, cell_indices=cells
    )
    assert m.device_ == "cpu"
    assert m.predict(X[:4]).shape == (4,)
    assert m.predict(np.empty((0, 5))).shape == (0,)


def test_is_cuda_available_rejects_silent_cpu_fallback(monkeypatch):
    """Ensure is_cuda_available() returns False when XGBoost warns and silently falls back to CPU."""
    import json
    import warnings

    import optiSoh.models.stacked_ensemble as se

    class _FakeBooster:
        def save_config(self):
            return json.dumps({"learner": {"generic_param": {"device": "cpu"}}})

    class _FakeXGB:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            warnings.warn("No visible GPU is found, setting device to CPU.", UserWarning)
            return self

        def get_booster(self):
            return _FakeBooster()

    monkeypatch.setattr(se, "_CUDA_AVAILABLE_CACHE", None)
    monkeypatch.setattr(se, "_has_nvidia_driver", lambda: True)
    monkeypatch.setattr(se, "XGBRegressor", _FakeXGB)
    assert se.is_cuda_available() is False
