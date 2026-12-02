"""Normalized model complexity metric (Objective f4)."""

from typing import Optional

import numpy as np


def compute_model_complexity(model, n_train_samples: Optional[int] = None) -> float:
    """
    Compute normalized complexity in [0, 1] across SVR support vectors and tree depths.
    Support vector count is normalized by actual training sample count rather than a hardcoded magic number.
    """
    svr = getattr(model, "svr_", getattr(model, "svr", None))

    # 1. Determine SVR support-vector fraction (accounting for OOF bagging or max_samples subsampling)
    oof_svrs = getattr(model, "oof_svrs_", None)
    if getattr(model, "_use_oof_bagging_", False) and oof_svrs:
        fracs = [
            float(len(s.support_)) / max(float(s.shape_fit_[0]), 1.0)
            for s in oof_svrs
            if hasattr(s, "support_") and hasattr(s, "shape_fit_") and s.shape_fit_[0] > 0
        ]
        svr_sv_fraction = float(np.mean(fracs)) if fracs else 0.5
    else:
        if svr is not None and hasattr(svr, "support_"):
            n_sv = float(len(svr.support_))
        elif svr is not None and hasattr(svr, "n_support_"):
            n_sv = float(np.sum(svr.n_support_))
        else:
            n_sv = 50.0

        svr_fit_n = (
            float(svr.shape_fit_[0])
            if svr is not None and hasattr(svr, "shape_fit_") and svr.shape_fit_[0] > 0
            else None
        )
        if svr_fit_n is not None and (n_train_samples is None or svr_fit_n < n_train_samples):
            denom = svr_fit_n
        elif n_train_samples is not None and n_train_samples > 0:
            denom = float(n_train_samples)
        elif hasattr(model, "n_samples_fit_") and model.n_samples_fit_ > 0:
            denom = float(model.n_samples_fit_)
        elif svr_fit_n is not None:
            denom = svr_fit_n
        else:
            denom = max(n_sv, 100.0)

        svr_sv_fraction = n_sv / max(denom, 1.0)
    rf_depth_norm = getattr(model, "rf_max_depth", 5) / 10.0
    xgb_depth_norm = getattr(model, "xgb_max_depth", 4) / 10.0

    comp = 0.4 * svr_sv_fraction + 0.3 * rf_depth_norm + 0.3 * xgb_depth_norm
    return float(np.clip(comp, 0.0, 1.0))
