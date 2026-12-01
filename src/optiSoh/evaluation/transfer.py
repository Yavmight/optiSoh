"""Cross-dataset transfer evaluation harness (NASA <-> Oxford <-> Sandia)."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.base import clone as sklearn_clone
from sklearn.model_selection import GroupKFold

from optiSoh.contracts.schemas import DatasetBundle, FeatureMatrixBundle, WindowQuery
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
from optiSoh.optimization.objectives import check_window_coverage, cycle_covers_window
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


def _cache_has_other_cells(cache: Any, subset_cells: set[str]) -> bool:
    """Return True if cache already holds entries containing cell IDs outside subset_cells."""
    mem = getattr(cache, "memory_cache", {})
    for val in mem.values():
        if isinstance(val, FeatureMatrixBundle):
            if not set(map(str, val.cell_indices.tolist())).issubset(subset_cells):
                return True
    cache_dir = getattr(cache, "cache_dir", None)
    if getattr(cache, "enable_disk", False) and cache_dir is not None and cache_dir.exists():
        sample_npz = next(cache_dir.glob("window_*.npz"), None)
        if sample_npz is not None:
            try:
                with np.load(sample_npz, allow_pickle=False) as data:
                    disk_cells = set(map(str, data["cell_indices"].tolist()))
                if not disk_cells.issubset(subset_cells):
                    return True
            except Exception:
                pass
    return False


def _get_fmb(
    cycles: Any,
    v_start: float,
    v_end: float,
    cache: Any | None = None,
    is_full_bundle: bool = False,
) -> FeatureMatrixBundle:
    """Retrieve a row-filtered FeatureMatrixBundle from cache without leaking or poisoning sub-cohorts."""
    cycles_list = list(cycles) if cycles is not None else []
    if cache is None:
        return extract_feature_matrix_bundle(cycles_list, v_start, v_end)

    if hasattr(cache, "quantize"):
        s_mv, e_mv = cache.quantize(v_start, v_end)
        q_vs, q_ve = s_mv / 1000.0, e_mv / 1000.0
    else:
        q_vs, q_ve = float(v_start), float(v_end)

    cached = cache.get(q_vs, q_ve) if hasattr(cache, "get") else None
    if isinstance(cached, FeatureMatrixBundle):
        expected_pairs = [
            (str(c.cell_id), int(c.cycle_index)) for c in cycles_list if cycle_covers_window(c, q_vs, q_ve)
        ]
        idx_map = {
            (str(cid), int(cidx)): idx for idx, (cid, cidx) in enumerate(zip(cached.cell_indices, cached.cycle_indices))
        }
        if all(pair in idx_map for pair in expected_pairs):
            row_idxs = np.array([idx_map[pair] for pair in expected_pairs], dtype=np.int64)
            return FeatureMatrixBundle(
                window=WindowQuery(v_start=q_vs, v_end=q_ve),
                feature_names=list(cached.feature_names),
                X=cached.X[row_idxs] if len(row_idxs) > 0 else np.empty((0, cached.X.shape[1]), dtype=np.float64),
                y_soh=cached.y_soh[row_idxs] if len(row_idxs) > 0 else np.empty((0,), dtype=np.float64),
                cell_indices=cached.cell_indices[row_idxs] if len(row_idxs) > 0 else np.empty((0,), dtype=str),
                cycle_indices=cached.cycle_indices[row_idxs] if len(row_idxs) > 0 else np.empty((0,), dtype=np.int64),
            )

    # Cache miss (or cached entry belonged to a disjoint cohort): compute strictly on cycles_list
    computed = extract_feature_matrix_bundle(cycles_list, q_vs, q_ve)
    subset_cells = {str(c.cell_id) for c in cycles_list}
    if is_full_bundle and cached is None and hasattr(cache, "put") and not _cache_has_other_cells(cache, subset_cells):
        cache.put(q_vs, q_ve, computed)
    return computed


def _compute_target_coverage(
    test_cycles: Any,
    v_start: float,
    v_end: float,
) -> tuple[float, float, dict]:
    """Compute overall cycle coverage fraction, min per-cell coverage, and per-cell coverage dict."""
    cycles_list = list(test_cycles) if test_cycles is not None else []
    n_total = len(cycles_list)
    if n_total == 0:
        return 0.0, 0.0, {}

    n_covered = sum(1 for c in cycles_list if cycle_covers_window(c, v_start, v_end))
    true_overall = float(n_covered / n_total)

    cov_result = check_window_coverage(cycles_list, v_start, v_end)
    if isinstance(cov_result, dict):
        per_cell = dict(cov_result.get("per_cell_coverage", cov_result.get("per_cell", {})))
        overall = float(cov_result.get("overall_coverage", true_overall))
        min_cell = float(
            cov_result.get(
                "min_cell_coverage",
                np.min(list(per_cell.values())) if per_cell else 0.0,
            )
        )
        return overall, min_cell, per_cell

    if isinstance(cov_result, tuple):
        # check_window_coverage returns (is_feasible: bool, min_cov: float, per_cell: dict)
        if len(cov_result) >= 3 and isinstance(cov_result[2], dict):
            per_cell = dict(cov_result[2])
            min_cell = float(cov_result[1])
            return true_overall, min_cell, per_cell
        if len(cov_result) >= 2:
            return true_overall, float(cov_result[1]), {}

    return true_overall, true_overall, {}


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
    y_test_pred: np.ndarray,
    y_test: np.ndarray,
    max_cal_folds: int = 5,
) -> dict[str, dict[str, float]]:
    """Calibrate 90% and 95% conformal intervals strictly from cell-grouped source OOF residuals."""
    unique_cells = np.unique(train_cells)
    n_samples = len(y_train)
    oof_pred = np.full(n_samples, np.nan, dtype=float)

    if len(unique_cells) >= 2:
        n_splits = min(max_cal_folds, len(unique_cells))
        gkf = GroupKFold(n_splits=n_splits)
        for tr_idx, va_idx in gkf.split(X_train_raw, y_train, groups=train_cells):
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue
            prep = FoldIsolatedPreprocessor()
            X_tr_p = prep.fit_transform(X_train_raw[tr_idx])
            X_va_p = prep.transform(X_train_raw[va_idx])
            w_tr = compute_cell_sample_weights(train_cells[tr_idx])
            fold_est = _fit_estimator(
                _prepare_model(model, model_kwargs),
                X_tr_p,
                y_train[tr_idx],
                w_tr,
                train_cells[tr_idx],
            )
            oof_pred[va_idx] = _predict_estimator(fold_est, X_va_p, cell_indices=train_cells[va_idx])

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
    src_is_full = isinstance(train_bundle, DatasetBundle)
    tgt_is_full = isinstance(test_bundle, DatasetBundle)

    src_fmb = _get_fmb(train_cycles, v_start, v_end, cache=train_cache, is_full_bundle=src_is_full)
    tgt_fmb = _get_fmb(test_cycles, v_start, v_end, cache=test_cache, is_full_bundle=tgt_is_full)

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

    if len(X_train_sel) == 0:
        raise ValueError(
            f"Source dataset '{source_dataset}' has 0 valid cycles covering window [{v_start:.2f}, {v_end:.2f}] V."
        )

    if len(X_test_sel) == 0:
        empty_arr = np.empty((0,), dtype=float)
        return {
            "source_dataset": source_dataset,
            "target_dataset": target_dataset,
            "window": (float(v_start), float(v_end)),
            "n_selected_features": int(np.sum(mask)),
            "target_overall_coverage": target_overall_cov,
            "target_min_cell_coverage": target_min_cell_cov,
            "target_per_cell_coverage": target_per_cell_cov,
            "overall_metrics": compute_regression_metrics(empty_arr, empty_arr),
            "per_cell_metrics": compute_per_cell_metrics(empty_arr, empty_arr, np.empty((0,), dtype=str)),
            "soh_band_metrics": compute_soh_band_metrics(empty_arr, empty_arr),
            "conformal_metrics": {
                "90%": evaluate_conformal_intervals(empty_arr, empty_arr, empty_arr),
                "95%": evaluate_conformal_intervals(empty_arr, empty_arr, empty_arr),
            },
        }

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
        y_test_pred=y_test_pred,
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
