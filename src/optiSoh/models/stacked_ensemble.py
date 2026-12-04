"""Stacked SOH Regressor: SVR + Random Forest + XGBoost with Ridge meta-learner."""

import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.svm import SVR
from xgboost import XGBRegressor

_CUDA_AVAILABLE_CACHE: Optional[bool] = None
_CUPY_MODULE: Any = False  # False = unchecked, None = unavailable, module = verified cupy


def _has_nvidia_driver() -> bool:
    """Fast filesystem/PATH check before attempting a CUDA context initialization."""
    if shutil.which("nvidia-smi") is not None:
        return True
    driver_paths = (
        Path("/dev/nvidia0"),
        Path("/usr/lib/wsl/lib/libcuda.so.1"),
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvcuda.dll",
    )
    return any(p.exists() for p in driver_paths)


def _get_cupy() -> Any:
    """Return CuPy module if installed and functional on an active CUDA GPU, else None."""
    global _CUPY_MODULE
    if _CUPY_MODULE is False:
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() > 0:
                _ = cp.zeros(1, dtype=cp.float32)
                _CUPY_MODULE = cp
            else:
                _CUPY_MODULE = None
        except Exception:
            _CUPY_MODULE = None
    return _CUPY_MODULE


def is_cuda_available() -> bool:
    """Probe once per process whether XGBoost truly executes hist trees on a CUDA GPU (rejects silent CPU fallback)."""
    global _CUDA_AVAILABLE_CACHE
    if _CUDA_AVAILABLE_CACHE is not None:
        return _CUDA_AVAILABLE_CACHE

    if not _has_nvidia_driver():
        _CUDA_AVAILABLE_CACHE = False
        return False

    try:
        X_tiny = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 1.5]], dtype=np.float32)
        y_tiny = np.array([0.0, 1.0, 0.5, 1.5], dtype=np.float32)
        probe = XGBRegressor(n_estimators=1, max_depth=1, tree_method="hist", device="cuda", verbosity=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probe.fit(X_tiny, y_tiny)
        fallback_warned = any(
            "no visible gpu" in str(w.message).lower() or "changed from gpu to cpu" in str(w.message).lower()
            for w in caught
        )
        cfg = json.loads(probe.get_booster().save_config())
        actual_dev = str(cfg.get("learner", {}).get("generic_param", {}).get("device", "cpu")).lower()
        _CUDA_AVAILABLE_CACHE = (not fallback_warned) and (actual_dev != "cpu")
    except Exception:
        _CUDA_AVAILABLE_CACHE = False
    return _CUDA_AVAILABLE_CACHE


def resolve_compute_device(device: str = "auto") -> str:
    """Resolve 'auto' | 'cpu' | 'cuda' to an active backend ('cpu' or 'cuda')."""
    mode = str(device).strip().lower()
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device '{device}'. Choose from 'auto', 'cpu', or 'cuda'.")
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        if not is_cuda_available():
            raise RuntimeError(
                "device='cuda' was requested, but XGBoost could not initialize a CUDA GPU. "
                "Verify NVIDIA drivers (`nvidia-smi`) or use --device auto / --device cpu."
            )
        return "cuda"
    return "cuda" if is_cuda_available() else "cpu"


def _predict_base_estimator(estimator: Any, X_arr: Any) -> np.ndarray:
    """Predict with zero device-mismatch DMatrix fallbacks for both GPU CuPy arrays and CPU NumPy arrays."""
    if len(X_arr) == 0:
        return np.empty(0, dtype=np.float64)
    if isinstance(estimator, XGBRegressor):
        cp = _get_cupy() if getattr(estimator, "device", "cpu") == "cuda" else None
        booster = estimator.get_booster()
        if cp is not None and isinstance(X_arr, cp.ndarray):
            pred = booster.inplace_predict(X_arr)
            return np.asarray(cp.asnumpy(pred), dtype=np.float64)
        X_f32 = np.ascontiguousarray(X_arr, dtype=np.float32)
        if getattr(estimator, "device", "cpu") == "cuda" and not getattr(estimator, "_cpu_predict_configured_", False):
            # Predicting small CPU arrays directly on CPU avoids XGBoost's slow DMatrix device-mismatch fallback
            booster.set_param({"device": "cpu"})
            estimator._cpu_predict_configured_ = True
        return np.asarray(booster.inplace_predict(X_f32), dtype=np.float64)
    return np.asarray(estimator.predict(X_arr), dtype=np.float64)


def _subsample_cell_balanced(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    sample_weight: Optional[np.ndarray] = None,
    cell_indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Deterministically cap sample count using chronological per-cell trajectory slices.

    Preserves every unique cell, spans each cell from initial to final cycle, and rescales
    per-cell sample_weight so each cell retains its exact original total weight share.
    """
    n_samples = len(X)
    if max_samples <= 0 or n_samples <= max_samples:
        return X, y, sample_weight, cell_indices

    if cell_indices is None:
        sel = np.round(np.linspace(0, n_samples - 1, max_samples)).astype(int)
        sw_sub = sample_weight[sel].copy() if sample_weight is not None else None
        if sw_sub is not None and np.mean(sw_sub) > 0:
            sw_sub = sw_sub / np.mean(sw_sub)
        return X[sel], y[sel], sw_sub, None

    cells_arr = np.asarray(cell_indices)
    unique_cells = np.unique(cells_arr)
    cell_rows: List[np.ndarray] = [np.flatnonzero(cells_arr == c) for c in unique_cells]
    sizes = np.array([len(ix) for ix in cell_rows], dtype=int)

    if max_samples <= len(unique_cells):
        # At least 1 midpoint cycle from as many cells as budget permits
        chosen_cells = np.round(np.linspace(0, len(unique_cells) - 1, max_samples)).astype(int)
        sel = np.sort(np.array([cell_rows[i][len(cell_rows[i]) // 2] for i in chosen_cells], dtype=int))
    else:
        quotas = np.zeros(len(sizes), dtype=int)
        remaining = int(max_samples)
        active = sizes > 0
        while remaining > 0 and np.any(active):
            share = max(1, remaining // int(np.sum(active)))
            progressed = False
            for i in np.flatnonzero(active):
                add = min(int(sizes[i] - quotas[i]), share)
                if add > 0:
                    quotas[i] += add
                    remaining -= add
                    progressed = True
                if quotas[i] >= sizes[i]:
                    active[i] = False
                if remaining == 0:
                    break
            if not progressed:
                break

        picked: List[np.ndarray] = []
        for ix, q in zip(cell_rows, quotas):
            if q <= 0:
                continue
            if q >= len(ix):
                picked.append(ix)
            else:
                pos = np.round(np.linspace(0, len(ix) - 1, int(q))).astype(int)
                picked.append(ix[pos])
        sel = np.sort(np.concatenate(picked))

    sw_sub = None
    if sample_weight is not None:
        sw_sub = np.asarray(sample_weight, dtype=np.float64)[sel].copy()
        cells_sub = cells_arr[sel]
        for c, orig_ix in zip(unique_cells, cell_rows):
            sub_mask = cells_sub == c
            if not np.any(sub_mask):
                continue
            orig_mass = float(np.sum(sample_weight[orig_ix]))
            sub_mass = float(np.sum(sw_sub[sub_mask]))
            if sub_mass > 0.0:
                sw_sub[sub_mask] *= orig_mass / sub_mass
        mean_sw = float(np.mean(sw_sub))
        if mean_sw > 0.0:
            sw_sub /= mean_sw

    return X[sel], y[sel], sw_sub, cells_arr[sel]


class StackedSOHRegressor(BaseEstimator, RegressorMixin):
    """Stacked ensemble using cell-grouped out-of-fold predictions for Ridge meta-learning."""

    def __init__(
        self,
        svr_c: float = 10.0,
        svr_gamma: float = 0.01,
        svr_epsilon: float = 0.1,
        svr_cache_size: float = 500.0,
        rf_n_estimators: int = 100,
        rf_max_depth: int = 5,
        rf_min_samples_leaf: int = 2,
        xgb_n_estimators: int = 100,
        xgb_max_depth: int = 4,
        xgb_learning_rate: float = 0.05,
        xgb_reg_lambda: float = 1.0,
        ridge_alpha: float = 1.0,
        n_splits: int = 3,
        max_samples: Optional[int] = 1500,
        refit_base: bool = True,
        n_jobs: int = 1,
        device: str = "auto",
        random_state: int = 42,
        allow_random_kfold: bool = False,
    ):
        self.svr_c = svr_c
        self.svr_gamma = svr_gamma
        self.svr_epsilon = svr_epsilon
        self.svr_cache_size = svr_cache_size
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_reg_lambda = xgb_reg_lambda
        self.ridge_alpha = ridge_alpha
        self.n_splits = n_splits
        self.max_samples = max_samples
        self.refit_base = refit_base
        self.n_jobs = n_jobs
        self.device = device
        self.random_state = random_state
        self.allow_random_kfold = allow_random_kfold

    def _resolved_device(self) -> str:
        return getattr(self, "device_", None) or resolve_compute_device(self.device)

    def _make_svr(self) -> SVR:
        return SVR(
            C=self.svr_c,
            gamma=self.svr_gamma,
            epsilon=self.svr_epsilon,
            cache_size=self.svr_cache_size,
        )

    def _make_rf(self) -> Any:
        if self._resolved_device() == "cuda":
            # Native CUDA bagged parallel-tree Random Forest (supports Pascal sm_61 GTX 1070 Ti+ without RAPIDS cuML)
            return XGBRegressor(
                n_estimators=1,
                num_parallel_tree=self.rf_n_estimators,
                max_depth=self.rf_max_depth,
                min_child_weight=float(self.rf_min_samples_leaf),
                learning_rate=1.0,
                subsample=0.8,
                colsample_bynode=0.8,
                reg_lambda=0.0,
                tree_method="hist",
                device="cuda",
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbosity=0,
            )
        return RandomForestRegressor(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            min_samples_leaf=self.rf_min_samples_leaf,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def _make_xgb(self) -> XGBRegressor:
        return XGBRegressor(
            n_estimators=self.xgb_n_estimators,
            max_depth=self.xgb_max_depth,
            learning_rate=self.xgb_learning_rate,
            reg_lambda=self.xgb_reg_lambda,
            tree_method="hist",
            device=self._resolved_device(),
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbosity=0,
        )

    def _make_meta_learner(self) -> Ridge:
        return Ridge(alpha=self.ridge_alpha, random_state=self.random_state)

    @property
    def svr(self) -> SVR:
        if hasattr(self, "svr_"):
            return self.svr_
        return self._make_svr()

    @property
    def rf(self) -> RandomForestRegressor:
        if hasattr(self, "rf_"):
            return self.rf_
        return self._make_rf()

    @property
    def xgb(self) -> XGBRegressor:
        if hasattr(self, "xgb_"):
            return self.xgb_
        return self._make_xgb()

    @property
    def meta_learner(self) -> Ridge:
        if hasattr(self, "meta_learner_"):
            return self.meta_learner_
        return self._make_meta_learner()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        cell_indices: Optional[np.ndarray] = None,
    ):
        """
        Fit base learners and meta-learner using strictly out-of-fold (OOF) predictions.
        If cell_indices are provided, GroupKFold is used so the meta-learner learns
        how base models generalize across unseen cells.
        Supports sample_weight weighting across base learners and meta-learner.
        Raises ValueError if cell_indices is None unless allow_random_kfold=True.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)

        if cell_indices is not None:
            raw_unique_cells = np.unique(cell_indices)
            if len(raw_unique_cells) < 2 and not self.allow_random_kfold:
                raise ValueError(
                    f"cell_indices contains only {len(raw_unique_cells)} unique cell(s). "
                    "At least 2 cells are required for cell-disjoint stacking. "
                    "Set allow_random_kfold=True to permit cycle-level KFold."
                )
        elif not self.allow_random_kfold:
            raise ValueError(
                "cell_indices must be provided to fit() to enforce cell-disjoint splits and prevent intra-cell "
                "cycle leakage across folds. Set allow_random_kfold=True to override for synthetic/unlabeled benchmarks."
            )

        if self.max_samples is not None and len(X) > self.max_samples:
            X, y, sample_weight, cell_indices = _subsample_cell_balanced(
                X,
                y,
                int(self.max_samples),
                sample_weight=sample_weight,
                cell_indices=cell_indices,
            )

        self.device_ = resolve_compute_device(self.device)
        n_samples = len(X)
        self.n_samples_fit_ = n_samples
        self.n_features_in_ = X.shape[1]

        oof_preds = np.zeros((n_samples, 3), dtype=np.float64)

        # 1. Determine splitting strategy (cell-disjoint if cell_indices available)
        use_groups = False
        splits = []
        if cell_indices is not None:
            unique_cells = np.unique(cell_indices)
            if len(unique_cells) >= 2:
                use_groups = True
                effective_splits = min(self.n_splits, len(unique_cells))
                cv = GroupKFold(n_splits=effective_splits)
                splits = list(cv.split(X, y, groups=cell_indices))

        if not use_groups:
            effective_splits = min(self.n_splits, n_samples)
            if effective_splits < 2:
                oof_preds[:, 0] = y
                oof_preds[:, 1] = y
                oof_preds[:, 2] = y
                splits = []
            else:
                cv = KFold(n_splits=effective_splits, shuffle=True, random_state=self.random_state)
                splits = list(cv.split(X, y))

        # 2. Generate out-of-fold predictions
        cp = _get_cupy() if self.device_ == "cuda" else None
        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        y_f32 = np.ascontiguousarray(y, dtype=np.float32)
        sw_f32 = np.ascontiguousarray(sample_weight, dtype=np.float32) if sample_weight is not None else None
        if cp is not None:
            X_gpu = cp.asarray(X_f32)
            y_gpu = cp.asarray(y_f32)
            sw_gpu = cp.asarray(sw_f32) if sw_f32 is not None else None
        else:
            X_gpu = y_gpu = sw_gpu = None

        oof_svrs: List[SVR] = []
        oof_rfs: List[Any] = []
        oof_xgbs: List[XGBRegressor] = []
        for train_idx, val_idx in splits:
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_val = X[val_idx]
            sw_tr = sample_weight[train_idx] if sample_weight is not None else None

            fold_svr = self._make_svr().fit(X_tr, y_tr, sample_weight=sw_tr)
            if X_gpu is not None:
                tr_cp = cp.asarray(train_idx)
                va_cp = cp.asarray(val_idx)
                X_tr_tree, y_tr_tree = X_gpu[tr_cp], y_gpu[tr_cp]
                X_val_tree = X_gpu[va_cp]
                sw_tr_tree = sw_gpu[tr_cp] if sw_gpu is not None else None
            else:
                X_tr_tree, y_tr_tree = X_f32[train_idx], y_f32[train_idx]
                X_val_tree = X_f32[val_idx]
                sw_tr_tree = sw_f32[train_idx] if sw_f32 is not None else None

            if self.device_ == "cuda":
                fold_rf = self._make_rf().fit(X_tr_tree, y_tr_tree, sample_weight=sw_tr_tree)
                fold_xgb = self._make_xgb().fit(X_tr_tree, y_tr_tree, sample_weight=sw_tr_tree)
                oof_preds[val_idx, 1] = _predict_base_estimator(fold_rf, X_val_tree)
                oof_preds[val_idx, 2] = _predict_base_estimator(fold_xgb, X_val_tree)
            else:
                fold_rf = self._make_rf().fit(X_tr, y_tr, sample_weight=sw_tr)
                fold_xgb = self._make_xgb().fit(X_tr_tree, y_tr_tree, sample_weight=sw_tr_tree)
                oof_preds[val_idx, 1] = _predict_base_estimator(fold_rf, X_val)
                oof_preds[val_idx, 2] = _predict_base_estimator(fold_xgb, X_val_tree)

            oof_preds[val_idx, 0] = _predict_base_estimator(fold_svr, X_val)

            if not self.refit_base:
                oof_svrs.append(fold_svr)
                oof_rfs.append(fold_rf)
                oof_xgbs.append(fold_xgb)

        # 3. Fit meta-learner strictly on out-of-fold predictions
        self.meta_learner_ = self._make_meta_learner()
        self.meta_learner_.fit(oof_preds, y, sample_weight=sample_weight)

        # 4. Refit base learners on full dataset (or retain CV-bagged OOF base learners in fast inner-CV mode)
        if self.refit_base or not oof_svrs:
            self._use_oof_bagging_ = False
            self.oof_svrs_ = []
            self.oof_rfs_ = []
            self.oof_xgbs_ = []
            self.svr_ = self._make_svr().fit(X, y, sample_weight=sample_weight)
            if self.device_ == "cuda":
                X_full_tree = X_gpu if X_gpu is not None else X_f32
                y_full_tree = y_gpu if y_gpu is not None else y_f32
                sw_full_tree = sw_gpu if X_gpu is not None else sw_f32
                self.rf_ = self._make_rf().fit(X_full_tree, y_full_tree, sample_weight=sw_full_tree)
                self.xgb_ = self._make_xgb().fit(X_full_tree, y_full_tree, sample_weight=sw_full_tree)
            else:
                self.rf_ = self._make_rf().fit(X, y, sample_weight=sample_weight)
                self.xgb_ = self._make_xgb().fit(X_f32, y_f32, sample_weight=sw_f32)
        else:
            self._use_oof_bagging_ = True
            self.oof_svrs_ = oof_svrs
            self.oof_rfs_ = oof_rfs
            self.oof_xgbs_ = oof_xgbs
            self.svr_ = oof_svrs[0]
            self.rf_ = oof_rfs[0]
            self.xgb_ = oof_xgbs[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "meta_learner_"):
            raise RuntimeError("Model has not been fitted yet.")
        X_arr = np.asarray(X)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        if getattr(self, "_use_oof_bagging_", False) and getattr(self, "oof_svrs_", None):
            svr_pred = np.mean([_predict_base_estimator(m, X_arr) for m in self.oof_svrs_], axis=0)
            rf_pred = np.mean([_predict_base_estimator(m, X_arr) for m in self.oof_rfs_], axis=0)
            xgb_pred = np.mean([_predict_base_estimator(m, X_arr) for m in self.oof_xgbs_], axis=0)
            base_preds = np.column_stack([svr_pred, rf_pred, xgb_pred])
        else:
            base_preds = np.column_stack(
                [
                    _predict_base_estimator(self.svr_, X_arr),
                    _predict_base_estimator(self.rf_, X_arr),
                    _predict_base_estimator(self.xgb_, X_arr),
                ]
            )
        return self.meta_learner_.predict(base_preds)
