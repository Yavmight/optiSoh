"""Per-cell and banded evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute overall RMSE, MAE, and max absolute error."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "max_err": float("nan"),
        }
    err = y_pred_arr - y_true_arr
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "max_err": float(np.max(np.abs(err))),
    }


def compute_per_cell_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    cell_indices: Sequence | np.ndarray,
) -> dict:
    """Group predictions by cell and compute per-cell plus across-cell summary metrics."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    cells_arr = np.asarray(cell_indices)

    if not (len(y_true_arr) == len(y_pred_arr) == len(cells_arr)):
        raise ValueError("y_true, y_pred, and cell_indices must have the same length.")

    unique_cells = np.unique(cells_arr)
    per_cell: dict = {}
    cell_rmses: list[float] = []

    for cell in unique_cells:
        mask = cells_arr == cell
        cell_metrics = compute_regression_metrics(y_true_arr[mask], y_pred_arr[mask])
        cell_metrics["n_cycles"] = int(np.sum(mask))
        key = cell.item() if hasattr(cell, "item") else cell
        per_cell[key] = cell_metrics
        cell_rmses.append(cell_metrics["rmse"])

    rmse_arr = np.asarray(cell_rmses, dtype=float)
    if rmse_arr.size == 0:
        summary = {
            "mean_cell_rmse": float("nan"),
            "std_cell_rmse": float("nan"),
            "median_cell_rmse": float("nan"),
            "iqr_cell_rmse": float("nan"),
            "worst_cell_rmse": float("nan"),
        }
    else:
        q75, q25 = np.percentile(rmse_arr, [75, 25])
        summary = {
            "mean_cell_rmse": float(np.mean(rmse_arr)),
            "std_cell_rmse": float(np.std(rmse_arr, ddof=0)),
            "median_cell_rmse": float(np.median(rmse_arr)),
            "iqr_cell_rmse": float(q75 - q25),
            "worst_cell_rmse": float(np.max(rmse_arr)),
        }

    return {
        "per_cell": per_cell,
        **summary,
    }


def compute_soh_band_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    eol_threshold: float = 80.0,
) -> dict:
    """Compute SOH metrics across >90%, 80-90% (up to threshold), and <threshold bands."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must have the same length.")

    eol_int = int(round(float(eol_threshold)))
    band_masks = {
        ">90%": y_true_arr > 90.0,
        f"{eol_int}-90%": (y_true_arr >= eol_threshold) & (y_true_arr <= 90.0),
        f"<{eol_int}%": y_true_arr < eol_threshold,
    }

    bands: dict = {}
    for band_name, mask in band_masks.items():
        n_cycles = int(np.sum(mask))
        if n_cycles == 0:
            bands[band_name] = {
                "rmse": float("nan"),
                "mae": float("nan"),
                "max_err": float("nan"),
                "n_cycles": 0,
            }
        else:
            band_metrics = compute_regression_metrics(y_true_arr[mask], y_pred_arr[mask])
            band_metrics["n_cycles"] = n_cycles
            bands[band_name] = band_metrics

    return bands
