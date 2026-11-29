"""Non-parametric statistics: paired Wilcoxon, Holm correction, Friedman test."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats


def _rank_biserial_from_diffs(diffs: np.ndarray) -> float:
    """Compute matched-pairs rank-biserial correlation r_rb in [-1, 1].

    Positive values indicate `diffs` tend to be negative (first error < second error)
    or follow the signed rank order cleanly without division by zero on zero diffs.
    """
    nonzero = diffs[~np.isclose(diffs, 0.0, atol=1e-15)]
    n_nz = len(nonzero)
    if n_nz == 0:
        return 0.0

    ranks = stats.rankdata(np.abs(nonzero))
    # Sum of positive vs negative ranks: negative diff means method 1 beats method 2
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    total = w_neg + w_pos
    if total == 0.0:
        return 0.0
    return float((w_neg - w_pos) / total)


def _run_wilcoxon(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    alternative: str,
) -> tuple[float, float]:
    """Run paired Wilcoxon signed-rank test with safe edge-case handling."""
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired error arrays must have identical shapes, got {arr_a.shape} vs {arr_b.shape}.")
    if arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError("Paired error arrays must be non-empty 1D arrays.")

    diffs = arr_a - arr_b
    if np.allclose(diffs, 0.0, atol=1e-15):
        return 0.0, 1.0

    nonzero_count = int(np.sum(~np.isclose(diffs, 0.0, atol=1e-15)))
    kwargs: dict[str, Any] = {
        "alternative": alternative,
        "zero_method": "wilcox",
    }
    if nonzero_count <= 25:
        kwargs["method"] = "exact"

    try:
        res = stats.wilcoxon(arr_a, arr_b, **kwargs)
    except ValueError:
        kwargs.pop("method", None)
        res = stats.wilcoxon(arr_a, arr_b, **kwargs)

    stat_val = float(res.statistic) if res.statistic is not None else 0.0
    p_val = float(res.pvalue) if res.pvalue is not None else 1.0
    if np.isnan(p_val):
        p_val = 1.0
    return stat_val, float(np.clip(p_val, 0.0, 1.0))


def evaluate_confirmatory_h1(
    coopt_cell_rmses: Sequence[float] | np.ndarray,
    baseline_cell_rmses: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Test H1: co-optimizer achieves lower per-cell RMSE than best baseline (one-sided)."""
    coopt = np.asarray(coopt_cell_rmses, dtype=float)
    baseline = np.asarray(baseline_cell_rmses, dtype=float)

    statistic, p_value = _run_wilcoxon(coopt, baseline, alternative="less")
    diffs = coopt - baseline
    median_improvement = float(np.median(baseline - coopt))
    effect_size = _rank_biserial_from_diffs(diffs)

    return {
        "hypothesis": "H1: coopt_cell_rmses < baseline_cell_rmses",
        "alpha": float(alpha),
        "statistic": statistic,
        "p_value": p_value,
        "significant": bool(p_value < alpha),
        "effect_size": effect_size,
        "median_improvement": median_improvement,
        "n_cells": int(coopt.size),
    }


def paired_wilcoxon_with_holm(
    method_errors: Sequence[float] | np.ndarray | Mapping[str, Sequence[float] | np.ndarray],
    baseline_errors: Mapping[str, Sequence[float] | np.ndarray],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> dict[str, dict[str, Any]]:
    """Compute paired Wilcoxon tests against baselines and apply Holm step-down correction."""
    if isinstance(method_errors, Mapping):
        if len(method_errors) != 1:
            raise ValueError("Pass a 1D array or a single-entry mapping for method_errors.")
        only_arr = next(iter(method_errors.values()))
        method_arr = np.asarray(only_arr, dtype=float)
    else:
        method_arr = np.asarray(method_errors, dtype=float)

    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"Unsupported alternative '{alternative}'.")

    baseline_names = list(baseline_errors.keys())
    m = len(baseline_names)
    if m == 0:
        return {}

    raw_records: list[dict[str, Any]] = []
    for name in baseline_names:
        base_arr = np.asarray(baseline_errors[name], dtype=float)
        stat_val, p_raw = _run_wilcoxon(method_arr, base_arr, alternative=alternative)
        median_diff = float(np.median(base_arr - method_arr))
        effect_size = _rank_biserial_from_diffs(method_arr - base_arr)
        raw_records.append(
            {
                "baseline": name,
                "statistic": stat_val,
                "p_raw": p_raw,
                "median_diff": median_diff,
                "effect_size": effect_size,
            }
        )

    # Sort ascending by raw p-value and apply Holm step-down with cumulative max
    order = np.argsort([rec["p_raw"] for rec in raw_records], kind="mergesort")
    holm_adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        multiplier = m - rank_idx
        scaled = multiplier * raw_records[orig_idx]["p_raw"]
        running_max = max(running_max, min(1.0, float(scaled)))
        holm_adjusted[orig_idx] = min(1.0, running_max)

    results: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(raw_records):
        p_holm = float(holm_adjusted[idx])
        results[rec["baseline"]] = {
            "statistic": rec["statistic"],
            "p_raw": rec["p_raw"],
            "p_holm": p_holm,
            "significant": bool(p_holm < alpha),
            "median_diff": rec["median_diff"],
            "effect_size": rec["effect_size"],
        }

    return results


def friedman_omnibus_test(
    errors_by_method: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, Any]:
    """Compute Friedman omnibus test, Iman-Davenport F_F, and per-method mean ranks."""
    method_names = list(errors_by_method.keys())
    k = len(method_names)
    if k < 2:
        raise ValueError("friedman_omnibus_test requires at least 2 methods.")

    arrays = [np.asarray(errors_by_method[name], dtype=float) for name in method_names]
    n_cells = len(arrays[0])
    if n_cells == 0 or any(len(arr) != n_cells for arr in arrays):
        raise ValueError("All methods must provide non-empty error arrays of equal length.")

    # Shape (n_cells, k): each row is a cell, each column is a method; lower error -> rank 1
    error_matrix = np.column_stack(arrays)
    ranks_matrix = stats.rankdata(error_matrix, axis=1, method="average")
    mean_ranks = {name: float(np.mean(ranks_matrix[:, col_idx])) for col_idx, name in enumerate(method_names)}

    chi2_res = stats.friedmanchisquare(*[error_matrix[:, col_idx] for col_idx in range(k)])
    chi2_f = float(chi2_res.statistic)
    p_value = float(chi2_res.pvalue)

    denom = float(n_cells * (k - 1) - chi2_f)
    if denom > 0.0:
        f_f = float(((n_cells - 1) * chi2_f) / denom)
    else:
        f_f = float("inf") if chi2_f > 0.0 else 0.0

    return {
        "n_cells": int(n_cells),
        "n_methods": int(k),
        "mean_ranks": mean_ranks,
        "ranks_matrix": ranks_matrix,
        "chi2_f": chi2_f,
        "f_f": f_f,
        "p_value": p_value,
    }


run_confirmatory_h1 = evaluate_confirmatory_h1
