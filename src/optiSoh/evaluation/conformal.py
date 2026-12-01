"""Cell-grouped split conformal prediction for calibrated SOH uncertainty intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _alpha_from_confidence(confidence: float) -> float:
    """Convert a target confidence level (e.g., 0.90 or 0.95) to miscoverage alpha."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    return round(1.0 - float(confidence), 10)


class CellGroupedConformalInterval:
    """Calibrates conformal intervals from calibration/out-of-fold residuals."""

    def __init__(self, alpha: float = 0.10, confidence: float | None = None):
        if confidence is not None:
            alpha = _alpha_from_confidence(confidence)
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.q_val = 0.0

    @classmethod
    def from_confidence(cls, confidence: float) -> CellGroupedConformalInterval:
        """Instantiate directly from target confidence level (e.g., 0.90 or 0.95)."""
        return cls(alpha=_alpha_from_confidence(confidence))

    def calibrate(
        self,
        y_true: Sequence[float] | np.ndarray,
        y_pred: Sequence[float] | np.ndarray,
        cell_indices: Sequence | np.ndarray | None = None,
    ) -> CellGroupedConformalInterval:
        """Calibrate conformal quantile using strictly calibration / inner OOF predictions."""
        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        if len(y_true_arr) != len(y_pred_arr):
            raise ValueError("y_true and y_pred must have the same length.")

        residuals = np.abs(y_true_arr - y_pred_arr)
        n = len(residuals)
        if n == 0:
            self.q_val = 0.0
            return self

        if cell_indices is not None:
            cells_arr = np.asarray(cell_indices)
            if len(cells_arr) != n:
                raise ValueError("cell_indices must match length of y_true and y_pred.")
            unique_cells, counts = np.unique(cells_arr, return_counts=True)
            if len(unique_cells) > 1:
                # Cell-balanced empirical CDF conformal quantile: each cell receives equal mass 1/G
                # (prevents high-cycle cells from dominating and avoids nested quantile-of-quantile inflation)
                inv_counts = {cid: 1.0 / cnt for cid, cnt in zip(unique_cells, counts)}
                weights = np.array([inv_counts[c] for c in cells_arr], dtype=float)
                weights /= np.sum(weights)

                n_eff = max(1.0, 1.0 / float(np.sum(weights**2)))
                p_target = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n_eff))

                order = np.argsort(residuals, kind="mergesort")
                sorted_res = residuals[order]
                cum_weights = np.cumsum(weights[order])
                idx = int(np.searchsorted(cum_weights, p_target - 1e-12, side="left"))
                idx = min(idx, n - 1)
                self.q_val = float(sorted_res[idx])
                return self

        p = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / n))
        self.q_val = float(np.quantile(residuals, p))
        return self

    def predict_interval(self, y_pred: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) prediction intervals for target/test predictions."""
        y_pred_arr = np.asarray(y_pred, dtype=float)
        return y_pred_arr - self.q_val, y_pred_arr + self.q_val


def evaluate_conformal_intervals(
    y_true: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
) -> dict:
    """Evaluate empirical coverage fraction and mean interval width."""
    y_true_arr = np.asarray(y_true, dtype=float)
    lower_arr = np.asarray(lower, dtype=float)
    upper_arr = np.asarray(upper, dtype=float)

    if not (len(y_true_arr) == len(lower_arr) == len(upper_arr)):
        raise ValueError("y_true, lower, and upper must have the same length.")
    if y_true_arr.size == 0:
        return {
            "coverage": float("nan"),
            "mean_width": float("nan"),
        }

    covered = (y_true_arr >= lower_arr) & (y_true_arr <= upper_arr)
    widths = upper_arr - lower_arr
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
    }
