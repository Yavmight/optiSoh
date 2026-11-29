"""Cross-dataset transfer evaluation harness (NASA <-> Oxford <-> Sandia)."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.base import clone as sklearn_clone

from optiSoh.evaluation.conformal import (
    CellGroupedConformalInterval,
    evaluate_conformal_intervals,
)
from optiSoh.evaluation.metrics import (
    compute_per_cell_metrics,
    compute_regression_metrics,
    compute_soh_band_metrics,
)
from optiSoh.features.registry import FEATURE_REGISTRY, extract_feature_matrix_bundle
from optiSoh.optimization.objectives import check_window_coverage
from optiSoh.splits.preprocessing import FoldIsolatedPreprocessor
from optiSoh.splits.weights import compute_cell_sample_weights


def _extract_cycles_and_name(bundle: Any, fallback_name: str) -> tuple[Any, str]:
    """Extract cycle collection and dataset label from a bundle or raw cycle sequence."""
    if isinstance(bundle, dict):
        cycles = bundle.get("cycles", bundle.get("data", bundle))
        name = str(bundle.get("name", bundle.get("dataset_name", fallback_name)))
        return cycles, name
    if hasattr(bundle, "cycles"):
        name = getattr(
            bundle,
            "dataset_name",
            getattr(bundle, "name", getattr(bundle, "dataset", fallback_name)),
        )
        return bundle.cycles, str(name)
    return bundle, fallback_name


def _get_fmb(
    cycles: Any,
    v_start: float,
    v_end: float,
    cache: Any | None = None,
) -> Any:
    """Retrieve a FeatureMatrixBundle from cache if available or compute directly."""
    if cache is not None and hasattr(cache, "get_or_compute_bundle"):
        return cache.get_or_compute_bundle(v_start, v_end, cycles)
    return extract_feature_matrix_bundle(cycles, v_start, v_end)


def _compute_target_coverage(
    test_cycles: Any,
    v_start: float,
    v_end: float,
) -> tuple[float, float, dict]:
    """Compute overall coverage, min per-cell coverage, and per-cell coverage dict."""
    cov_result = check_window_coverage(test_cycles, v_start, v_end)
    if isinstance(cov_result, dict):
        per_cell = dict(cov_result.get("per_cell_coverage", cov_result.get("per_cell", {})))
        overall = float(
            cov_result.get(
                "overall_coverage",
                np.mean(list(per_cell.values())) if per_cell else float("nan"),
            )
        )
        min_cell = float(
            cov_result.get(
                "min_cell_coverage",
                np.min(list(per_cell.values())) if per_cell else float("nan"),
            )
        )
        return overall, min_cell, per_cell

    if isinstance(cov_result, tuple):
        if len(cov_result) >= 3 and isinstance(cov_result[2], dict):
            per_cell = dict(cov_result[2])
            overall = float(cov_result[0])
            min_cell = float(cov_result[1])
            return overall, min_cell, per_cell
        if len(cov_result) >= 2:
            return float(cov_result[0]), float(cov_result[1]), {}

    val = float(cov_result)
    return val, val, {}


def _prepare_model(model: Any, model_kwargs: dict[str, Any] | None = None) -> Any:
    """Create an unfitted instance of the estimator without mutating caller state."""
    if isinstance(model, type):
        kwargs = dict(model_kwargs) if model_kwargs else {}
        return model(**kwargs)
    try:
        cloned = sklearn_clone(model)
    except Exception:
        cloned = deepcopy(model)
    if model_kwargs and hasattr(cloned, "set_params"):
        cloned.set_params(**model_kwargs)
    return cloned


def _fit_estimator(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    cell_indices: np.ndarray,
) -> Any:
    """Fit estimator using cell sample weights and cell_indices when supported."""
    try:
        estimator.fit(
            X_train,
            y_train,
            sample_weight=sample_weight,
            cell_indices=cell_indices,
        )
        return estimator
    except TypeError:
        pass
    try:
        estimator.fit(X_train, y_train, sample_weight=sample_weight)
        return estimator
    except TypeError:
        estimator.fit(X_train, y_train)
        return estimator


def _predict_estimator(
    estimator: Any,
    X: np.ndarray,
    cell_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Predict SOH using cell_indices when supported by the estimator."""
    if cell_indices is not None:
        try:
            return np.asarray(estimator.predict(X, cell_indices=cell_indices), dtype=float)
        except TypeError:
            pass
    return np.asarray(estimator.predict(X), dtype=float)


def _calibrate_source_conformal(
    model: Any,
    model_kwargs: dict[str, Any] | None,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    train_cells: np.ndarray,
    X_test_proc: np.ndarray,
    test_cells: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Calibrate 90% and 95% conformal intervals strictly from source out-of-fold/train data."""
    unique_cells = np.unique(train_cells)
    n_samples = len(y_train)
    oof_pred = np.full(n_samples, np.nan, dtype=float)

    if len(unique_cells) >= 2:
        for held_out_cell in unique_cells:
            tr_mask = train_cells != held_out_cell
            va_mask = train_cells == held_out_cell
            if not np.any(tr_mask) or not np.any(va_mask):
                continue
            prep = FoldIsolatedPreprocessor()
            X_tr_p = prep.fit_transform(X_train_raw[tr_mask])
            X_va_p = prep.transform(X_train_raw[va_mask])
            w_tr = compute_cell_sample_weights(train_cells[tr_mask])
            fold_est = _fit_estimator(
                _prepare_model(model, model_kwargs),
                X_tr_p,
                y_train[tr_mask],
                w_tr,
                train_cells[tr_mask],
            )
            oof_pred[va_mask] = _predict_estimator(fold_est, X_va_p, cell_indices=train_cells[va_mask])

    valid_oof = ~np.isnan(oof_pred)
    if np.sum(valid_oof) == 0:
        prep_full = FoldIsolatedPreprocessor()
        X_tr_full_p = prep_full.fit_transform(X_train_raw)
        w_full = compute_cell_sample_weights(train_cells)
        src_est = _fit_estimator(
            _prepare_model(model, model_kwargs),
            X_tr_full_p,
            y_train,
            w_full,
            train_cells,
        )
        cal_true = y_train
        cal_pred = _predict_estimator(src_est, X_tr_full_p, cell_indices=train_cells)
        cal_cells = train_cells
    else:
        cal_true = y_train[valid_oof]
        cal_pred = oof_pred[valid_oof]
        cal_cells = train_cells[valid_oof]

    prep_final = FoldIsolatedPreprocessor()
    X_tr_final = prep_final.fit_transform(X_train_raw)
    w_final = compute_cell_sample_weights(train_cells)
    final_est = _fit_estimator(
        _prepare_model(model, model_kwargs),
        X_tr_final,
        y_train,
        w_final,
        train_cells,
    )
    y_test_pred = _predict_estimator(final_est, X_test_proc, cell_indices=test_cells)

    conformal_results: dict[str, dict[str, float]] = {}
    for label, conf in (("90%", 0.90), ("95%", 0.95)):
        interval = CellGroupedConformalInterval.from_confidence(conf).calibrate(
            cal_true, cal_pred, cell_indices=cal_cells
        )
        lower, upper = interval.predict_interval(y_test_pred)
        conformal_results[label] = evaluate_conformal_intervals(y_test, lower, upper)

    return conformal_results


def evaluate_cross_dataset_transfer(
    model: Any,
    train_bundle: Any,
    test_bundle: Any,
    v_start: float = 3.70,
    v_end: float = 4.05,
    feature_mask: Sequence[bool] | np.ndarray | None = None,
    model_kwargs: dict[str, Any] | None = None,
    train_cache: Any | None = None,
    test_cache: Any | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot cross-dataset SOH transfer without target-domain leakage."""
    train_cycles, source_dataset = _extract_cycles_and_name(train_bundle, "source")
    test_cycles, target_dataset = _extract_cycles_and_name(test_bundle, "target")

    src_fmb = _get_fmb(train_cycles, v_start, v_end, cache=train_cache)
    tgt_fmb = _get_fmb(test_cycles, v_start, v_end, cache=test_cache)

    n_features = src_fmb.X.shape[1]
    if feature_mask is None:
        mask = np.ones(n_features, dtype=bool)
    else:
        mask = np.asarray(feature_mask, dtype=bool)
        if mask.shape != (n_features,):
            raise ValueError(
                f"feature_mask must have shape ({n_features},) matching "
                f"{len(FEATURE_REGISTRY)} features, got {mask.shape}."
            )

    X_train_sel = np.asarray(src_fmb.X[:, mask], dtype=float)
    X_test_sel = np.asarray(tgt_fmb.X[:, mask], dtype=float)
    y_train = np.asarray(src_fmb.y_soh, dtype=float)
    y_test = np.asarray(tgt_fmb.y_soh, dtype=float)
    train_cells = np.asarray(src_fmb.cell_indices)
    test_cells = np.asarray(tgt_fmb.cell_indices)

    target_overall_cov, target_min_cell_cov, target_per_cell_cov = _compute_target_coverage(test_cycles, v_start, v_end)

    preprocessor = FoldIsolatedPreprocessor()
    X_train_proc = preprocessor.fit_transform(X_train_sel)
    X_test_proc = preprocessor.transform(X_test_sel)

    sample_weight = compute_cell_sample_weights(train_cells)
    estimator = _fit_estimator(
        _prepare_model(model, model_kwargs),
        X_train_proc,
        y_train,
        sample_weight,
        train_cells,
    )
    y_test_pred = _predict_estimator(estimator, X_test_proc, cell_indices=test_cells)

    overall_metrics = compute_regression_metrics(y_test, y_test_pred)
    per_cell_metrics = compute_per_cell_metrics(y_test, y_test_pred, test_cells)
    soh_band_metrics = compute_soh_band_metrics(y_test, y_test_pred)

    conformal_metrics = _calibrate_source_conformal(
        model=model,
        model_kwargs=model_kwargs,
        X_train_raw=X_train_sel,
        y_train=y_train,
        train_cells=train_cells,
        X_test_proc=X_test_proc,
        test_cells=test_cells,
        y_test=y_test,
    )

    return {
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "window": (float(v_start), float(v_end)),
        "n_selected_features": int(np.sum(mask)),
        "target_overall_coverage": target_overall_cov,
        "target_min_cell_coverage": target_min_cell_cov,
        "target_per_cell_coverage": target_per_cell_cov,
        "overall_metrics": overall_metrics,
        "per_cell_metrics": per_cell_metrics,
        "soh_band_metrics": soh_band_metrics,
        "conformal_metrics": conformal_metrics,
    }
