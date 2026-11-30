"""Job runner with checkpoint and resume support."""

from __future__ import annotations

from typing import Any, Callable, Dict, Sequence

import numpy as np

from optiSoh.contracts.constants import WINDOW_END_MAX, WINDOW_MIN_WIDTH
from optiSoh.models.complexity import compute_model_complexity
from optiSoh.models.stacked_ensemble import StackedSOHRegressor
from optiSoh.optimization.objectives import (
    DEFAULT_MIN_CELL_COVERAGE,
    check_window_coverage,
    compute_objectives,
    penalized_infeasible_objectives,
)
from optiSoh.splits.preprocessing import FoldIsolatedPreprocessor
from optiSoh.splits.splitters import InnerCellDisjointSplitter
from optiSoh.splits.weights import compute_cell_sample_weights


def snap_window(cache, v_start: float, v_end: float) -> tuple[float, float]:
    """Snap a window to the cache's 10 mV grid, keeping the minimum width."""
    s_mv, e_mv = cache.quantize(v_start, v_end)
    step = cache.step_mv
    min_w_mv = int(round(WINDOW_MIN_WIDTH * 1000))
    end_max_mv = int(round(WINDOW_END_MAX * 1000))
    while e_mv - s_mv < min_w_mv:  # rounding both ends can shave up to one step off the width
        if e_mv + step <= end_max_mv:
            e_mv += step
        else:
            s_mv -= step
    return s_mv / 1000.0, e_mv / 1000.0


def fit_candidate_pipeline(X, y, cell_labels, feature_mask, hyperparams: Dict[str, Any], seed: int):
    """Mask features, fit the preprocessor on this data only, then fit the stacked model.

    Returns (preprocessor, model). Shared by the inner fitness function and the final outer-fold fit.
    """
    mask = np.asarray(feature_mask, dtype=bool)
    X_sel = np.asarray(X)[:, mask]
    pre = FoldIsolatedPreprocessor().fit(X_sel)
    model = StackedSOHRegressor(random_state=seed, **hyperparams)
    model.fit(
        pre.transform(X_sel),
        np.asarray(y),
        sample_weight=compute_cell_sample_weights(cell_labels),
        cell_indices=cell_labels,
    )
    return pre, model


def make_inner_fitness_fn(
    cycles: Sequence,
    train_cells: Sequence[str],
    cache,
    seed: int = 42,
    n_inner_splits: int = 4,
    min_cell_coverage: float = DEFAULT_MIN_CELL_COVERAGE,
) -> Callable[[dict], np.ndarray]:
    """Build fitness_fn(candidate) -> 4 minimized objectives using cell-disjoint inner CV on training cells only."""
    train_cells = np.asarray(train_cells).astype(str)
    # Created ONCE so every candidate is scored on identical inner folds
    inner_folds = list(
        InnerCellDisjointSplitter(train_cells, n_splits=n_inner_splits, shuffle=True, random_state=seed).split()
    )
    coverage_memo: Dict[tuple, float] = {}

    def fitness_fn(candidate: dict) -> np.ndarray:
        mask = np.asarray(candidate["feature_mask"], dtype=bool)
        v_start, v_end = snap_window(cache, candidate["v_start"], candidate["v_end"])

        # 1. Coverage guard first: cheap, and spares a full training run on unusable windows
        key = (v_start, v_end)
        if key not in coverage_memo:
            _, min_cov, _ = check_window_coverage(
                cycles, v_start, v_end, min_cell_coverage=min_cell_coverage, cell_ids=list(train_cells)
            )
            coverage_memo[key] = float(min_cov)
        min_cov = coverage_memo[key]
        if min_cov + 1e-12 < min_cell_coverage:
            return penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)

        # 2. Cached features for ALL cycles of the dataset, then pick rows by cell
        bundle = cache.get_or_compute_bundle(v_start, v_end, cycles)
        X, y = np.asarray(bundle.X), np.asarray(bundle.y_soh)
        cells = np.asarray(bundle.cell_indices).astype(str)

        # 3. Inner CV: every training cell is predicted exactly once, by a model that never saw it
        cell_rmses: Dict[str, float] = {}
        complexities = []
        for fold_train_cells, fold_val_cells in inner_folds:
            tr = np.isin(cells, fold_train_cells)
            va = np.isin(cells, fold_val_cells)
            if not tr.any() or not va.any():
                return penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)

            pre, model = fit_candidate_pipeline(X[tr], y[tr], cells[tr], mask, candidate["hyperparams"], seed)
            pred = model.predict(pre.transform(X[va][:, mask]))
            y_va, cells_va = y[va], cells[va]
            for c in np.unique(cells_va):
                m = cells_va == c
                cell_rmses[str(c)] = float(np.sqrt(np.mean((pred[m] - y_va[m]) ** 2)))
            complexities.append(compute_model_complexity(model, n_train_samples=int(tr.sum())))

        if not cell_rmses:
            return penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)

        costs = compute_objectives(
            cell_rmses,
            mask,
            float(np.mean(complexities)),
            min_cell_coverage=min_cov,
            target_coverage=min_cell_coverage,
        )
        if not np.all(np.isfinite(costs)):
            return penalized_infeasible_objectives(0.0, target_coverage=min_cell_coverage, feature_mask=mask)
        return costs

    return fitness_fn


class ExperimentRunner:
    def run_all(self):
        pass
