"""Job runner with checkpoint and resume support."""

from __future__ import annotations

import json
import time
from itertools import islice
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from optiSoh.baselines.fixed_default import run_fixed_default_baseline
from optiSoh.baselines.hyperparam_tuning import tune_hyperparameters
from optiSoh.baselines.lasso_tuned import create_lasso_baseline
from optiSoh.baselines.mi_tuned import create_mi_baseline
from optiSoh.baselines.optuna_tpe import OptunaTPEOptimizer
from optiSoh.baselines.random_search import RandomSearchOptimizer
from optiSoh.baselines.shap_rfe_tuned import create_shap_baseline
from optiSoh.contracts.constants import WINDOW_END_MAX, WINDOW_MIN_WIDTH
from optiSoh.evaluation.conformal import CellGroupedConformalInterval, evaluate_conformal_intervals
from optiSoh.evaluation.metrics import compute_per_cell_metrics
from optiSoh.models.complexity import compute_model_complexity
from optiSoh.models.stacked_ensemble import StackedSOHRegressor
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.optimization.indicators import compute_hypervolume
from optiSoh.optimization.knee import select_guarded_knee_point
from optiSoh.optimization.nsga2 import NSGA2Runner
from optiSoh.optimization.objectives import (
    DEFAULT_MIN_CELL_COVERAGE,
    INFEASIBLE_BASE_PENALTY,
    check_window_coverage,
    compute_objectives,
    penalized_infeasible_objectives,
)
from optiSoh.orchestration.results_store import ResultsStore
from optiSoh.splits.preprocessing import FoldIsolatedPreprocessor
from optiSoh.splits.splitters import GroupedOuterKFoldSplitter, InnerCellDisjointSplitter, OuterLOCOSplitter
from optiSoh.splits.weights import compute_cell_sample_weights
from optiSoh.utils.logging import setup_logger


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


N_FEATURES = 42
HV_REF_POINT = np.array([15.0, 25.0, 1.0, 1.0])  # RMSE is in SOH percentage points
KNEE_GUARD_FACTOR = 1.25
TWO_STAGE_FEATURES = 12  # features kept by the stage-1 selector

JOINT_OPTIMIZERS = {"nsga2": NSGA2Runner, "optuna_tpe": OptunaTPEOptimizer, "random_search": RandomSearchOptimizer}
TWO_STAGE_FACTORIES = {
    "lasso_tuned": create_lasso_baseline,
    "mi_tuned": create_mi_baseline,
    "shap_rfe_tuned": create_shap_baseline,
}
SUPPORTED_METHODS = (*JOINT_OPTIMIZERS, *TWO_STAGE_FACTORIES, "fixed_default")


def soh_band_labels(y) -> np.ndarray:
    """SOH band per cycle, with the same cut-offs and labels as evaluation/metrics.py."""
    y = np.asarray(y, dtype=float)
    return np.where(y > 90.0, ">90%", np.where(y >= 80.0, "80-90%", "<80%"))


def summarize_pareto(history, guard_factor: float = KNEE_GUARD_FACTOR):
    """Feasible non-dominated front from an optimizer history plus its guarded knee candidate.

    Applied identically to NSGA-II, Optuna and random search so the knee rule is the same for all three.
    """
    costs = np.array([h["costs"] for h in history], dtype=float)
    feasible = costs[:, 0] < INFEASIBLE_BASE_PENALTY
    pool = np.where(feasible)[0] if feasible.any() else np.arange(len(costs))
    nd = NonDominatedSorting().do(costs[pool], only_non_dominated_front=True)
    front_idx = pool[np.asarray(nd, dtype=int)]
    front = costs[front_idx]
    knee = select_guarded_knee_point(front, guard_factor=guard_factor)
    return history[int(front_idx[knee])]["candidate"], front


def inner_oof_predictions(X, y, cells, feature_mask, hyperparams, seed, n_inner_splits: int = 4):
    """Out-of-fold predictions on training cells (cell-disjoint folds), used to calibrate conformal intervals."""
    mask = np.asarray(feature_mask, dtype=bool)
    splitter = InnerCellDisjointSplitter(np.unique(cells), n_splits=n_inner_splits, shuffle=True, random_state=seed)
    ys, preds, cs = [], [], []
    for fold_train_cells, fold_val_cells in splitter.split():
        tr, va = np.isin(cells, fold_train_cells), np.isin(cells, fold_val_cells)
        if not tr.any() or not va.any():
            continue
        pre, model = fit_candidate_pipeline(X[tr], y[tr], cells[tr], mask, hyperparams, seed)
        preds.append(model.predict(pre.transform(X[va][:, mask])))
        ys.append(y[va])
        cs.append(cells[va])
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(cs)


class ExperimentRunner:
    """Runs every (outer fold x seed x method) job for one dataset, saving after each job."""

    def __init__(
        self,
        dataset_name: str,
        cycles: Sequence,
        cache,
        store: ResultsStore,
        methods: Sequence[str],
        seeds: Sequence[int],
        budget: int,
        pop_size: int = 40,
        max_folds: Optional[int] = None,
        n_inner_splits: int = 4,
    ):
        if budget < 1:
            raise ValueError("budget must be >= 1")
        self.dataset_name = dataset_name
        self.cycles = list(cycles)
        self.cache = cache
        self.store = store
        self.methods = list(methods)
        self.seeds = [int(s) for s in seeds]
        self.budget = int(budget)
        self.pop_size = pop_size
        self.max_folds = max_folds
        self.n_inner_splits = n_inner_splits
        self.cell_ids = sorted({c.cell_id for c in self.cycles})
        self.logger = setup_logger("runner")

    # ---- planning ------------------------------------------------------
    def _outer_folds(self):
        if self.dataset_name == "sandia":  # many cells: 5 fixed cohorts, identical for every seed and method
            folds = (
                (tr, te, str(k))
                for tr, te, k in GroupedOuterKFoldSplitter(self.cell_ids, n_splits=5, random_state=42).split()
            )
        else:  # NASA, Oxford, synthetic: leave-one-cell-out
            folds = OuterLOCOSplitter(self.cell_ids).split()
        return islice(folds, self.max_folds) if self.max_folds else folds

    def _validated_methods(self) -> List[str]:
        skipped = [m for m in self.methods if m not in SUPPORTED_METHODS]
        if skipped:
            self.logger.warning(f"Skipping methods that are not implemented: {skipped}")
        return [m for m in self.methods if m in SUPPORTED_METHODS]

    # ---- main loop -----------------------------------------------------
    def run_all(self) -> None:
        methods = self._validated_methods()
        for train_cells, test_cells, fold_id in self._outer_folds():
            for seed in self.seeds:
                pending = [m for m in methods if not self.store.is_completed(self.dataset_name, m, seed, fold_id)]
                if not pending:
                    self.logger.info(f"[{self.dataset_name}] fold {fold_id} seed {seed}: already complete, skipping")
                    continue
                # One fitness function per (fold, seed), shared by every method => identical inner folds
                fitness_fn = make_inner_fitness_fn(
                    self.cycles, train_cells, self.cache, seed=seed, n_inner_splits=self.n_inner_splits
                )
                for method in pending:
                    self._run_job(method, seed, fold_id, train_cells, test_cells, fitness_fn)

    def _run_job(self, method, seed, fold_id, train_cells, test_cells, fitness_fn) -> None:
        t0 = time.perf_counter()
        config = self._select_configuration(method, seed, train_cells, fitness_fn)
        preds, summary = self._evaluate_on_test(config, seed, train_cells, test_cells)
        summary["hypervolume"] = config["hypervolume"]
        summary["n_evaluations"] = config["n_evaluations"]
        summary["wall_time_sec"] = time.perf_counter() - t0
        self.store.save_fold(self.dataset_name, method, seed, fold_id, preds, summary)
        self.logger.info(
            f"[{self.dataset_name}] fold {fold_id} seed {seed} {method}: "
            f"RMSE={summary['mean_test_rmse']:.3f} window=[{summary['v_start']:.2f}, {summary['v_end']:.2f}] "
            f"features={summary['n_selected_features']} ({summary['wall_time_sec']:.0f}s)"
        )

    # ---- stage A: choose (window, mask, hyperparameters) using TRAINING cells only ----
    def _select_configuration(self, method, seed, train_cells, fitness_fn) -> Dict[str, Any]:
        if method in JOINT_OPTIMIZERS:
            counter = EvaluationBudgetCounter(self.budget)
            if method == "nsga2":
                optimizer = NSGA2Runner(counter, n_features=N_FEATURES, seed=seed, pop_size=self.pop_size)
            else:
                optimizer = JOINT_OPTIMIZERS[method](counter, n_features=N_FEATURES, seed=seed)
            result = optimizer.optimize(fitness_fn)
            best, front = summarize_pareto(result["history"])
            return {
                "v_start": best["v_start"],
                "v_end": best["v_end"],
                "feature_mask": np.asarray(best["feature_mask"], dtype=bool),
                "hyperparams": best["hyperparams"],
                "n_evaluations": int(result["evaluations"]),
                "hypervolume": compute_hypervolume(front, HV_REF_POINT),
            }

        # fixed_default and the two-stage baselines share the training-derived reference window
        train_set = set(map(str, train_cells))
        train_cycles = [c for c in self.cycles if c.cell_id in train_set]
        ref_start, ref_end, _ = run_fixed_default_baseline(train_cycles)
        v_start, v_end = snap_window(self.cache, ref_start, ref_end)

        if method == "fixed_default":
            return {
                "v_start": v_start,
                "v_end": v_end,
                "feature_mask": np.ones(N_FEATURES, dtype=bool),
                "hyperparams": {},
                "n_evaluations": 0,
                "hypervolume": float("nan"),
            }

        mask = self._select_two_stage_features(method, seed, train_cells, v_start, v_end)

        def scalar_objective(hyperparams: Dict[str, Any]) -> float:
            candidate = {"v_start": v_start, "v_end": v_end, "feature_mask": mask, "hyperparams": hyperparams}
            return float(fitness_fn(candidate)[0])  # mean inner-CV RMSE

        counter = EvaluationBudgetCounter(self.budget)
        best_hp, n_evals = tune_hyperparameters(scalar_objective, counter, seed=seed)
        return {
            "v_start": v_start,
            "v_end": v_end,
            "feature_mask": mask,
            "hyperparams": best_hp,
            "n_evaluations": n_evals,
            "hypervolume": float("nan"),
        }

    def _select_two_stage_features(self, method, seed, train_cells, v_start, v_end) -> np.ndarray:
        bundle = self.cache.get_or_compute_bundle(v_start, v_end, self.cycles)
        cells = np.asarray(bundle.cell_indices).astype(str)
        tr = np.isin(cells, train_cells)
        X_tr, y_tr, c_tr = np.asarray(bundle.X)[tr], np.asarray(bundle.y_soh)[tr], cells[tr]
        X_scaled = FoldIsolatedPreprocessor().fit(X_tr).transform(X_tr)  # scaled on training rows only
        selector = TWO_STAGE_FACTORIES[method](n_features=TWO_STAGE_FEATURES, random_state=seed)
        idx = selector.select_features(
            X_scaled, y_tr, cell_indices=c_tr, sample_weight=compute_cell_sample_weights(c_tr)
        )
        mask = np.zeros(X_tr.shape[1], dtype=bool)
        mask[np.asarray(idx, dtype=int)] = True
        return mask

    # ---- stage B: refit on all training cells, predict the held-out cells once ----
    def _evaluate_on_test(self, config, seed, train_cells, test_cells):
        v_start, v_end = snap_window(self.cache, config["v_start"], config["v_end"])
        mask = np.asarray(config["feature_mask"], dtype=bool)
        bundle = self.cache.get_or_compute_bundle(v_start, v_end, self.cycles)
        X, y = np.asarray(bundle.X), np.asarray(bundle.y_soh)
        cells = np.asarray(bundle.cell_indices).astype(str)
        cycle_idx = np.asarray(bundle.cycle_indices)
        tr, te = np.isin(cells, train_cells), np.isin(cells, test_cells)

        pre, model = fit_candidate_pipeline(X[tr], y[tr], cells[tr], mask, config["hyperparams"], seed)

        # Conformal intervals are calibrated on inner out-of-fold residuals of the TRAINING cells only
        oof_y, oof_pred, oof_cells = inner_oof_predictions(
            X[tr], y[tr], cells[tr], mask, config["hyperparams"], seed, self.n_inner_splits
        )
        ci90 = CellGroupedConformalInterval(alpha=0.10).calibrate(oof_y, oof_pred, oof_cells)
        ci95 = CellGroupedConformalInterval(alpha=0.05).calibrate(oof_y, oof_pred, oof_cells)

        # Test cycles without full window coverage are absent from `bundle` already: skipped, never extrapolated
        y_te, cells_te = y[te], cells[te]
        pred_te = model.predict(pre.transform(X[te][:, mask])) if te.any() else np.empty(0)
        lo90, hi90 = ci90.predict_interval(pred_te)
        lo95, hi95 = ci95.predict_interval(pred_te)

        preds = pd.DataFrame(
            {
                "cell_id": cells_te,
                "cycle_index": cycle_idx[te],
                "soh_true": y_te,
                "soh_pred": pred_te,
                "soh_lower_90": lo90,
                "soh_upper_90": hi90,
                "soh_lower_95": lo95,
                "soh_upper_95": hi95,
                "soh_band": soh_band_labels(y_te),
            }
        )

        per_cell = compute_per_cell_metrics(y_te, pred_te, cells_te)
        test_set = set(map(str, test_cells))
        n_test_total = sum(1 for c in self.cycles if c.cell_id in test_set)
        used_hp = {
            "svr_c": float(model.svr_c),
            "rf_n_estimators": int(model.rf_n_estimators),
            "rf_max_depth": int(model.rf_max_depth),
            "xgb_learning_rate": float(model.xgb_learning_rate),
        }
        summary = {
            "v_start": v_start,
            "v_end": v_end,
            "n_selected_features": int(mask.sum()),
            "selected_features_json": json.dumps([bundle.feature_names[i] for i in np.flatnonzero(mask)]),
            "hyperparams_json": json.dumps(used_hp),
            "mean_test_rmse": per_cell["mean_cell_rmse"],
            "worst_test_rmse": per_cell["worst_cell_rmse"],
            "n_test_cycles": int(te.sum()),
            "n_skipped_test_cycles": int(n_test_total - te.sum()),
            "conformal_coverage_90": evaluate_conformal_intervals(y_te, lo90, hi90)["coverage"],
            "conformal_coverage_95": evaluate_conformal_intervals(y_te, lo95, hi95)["coverage"],
        }
        return preds, summary
