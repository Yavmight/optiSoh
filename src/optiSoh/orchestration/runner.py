"""Job runner with checkpoint and resume support."""

from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import islice
from pathlib import Path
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
from optiSoh.contracts.synthetic import generate_synthetic_battery_dataset
from optiSoh.evaluation.conformal import CellGroupedConformalInterval, evaluate_conformal_intervals
from optiSoh.evaluation.metrics import compute_per_cell_metrics
from optiSoh.evaluation.transfer import evaluate_cross_dataset_transfer
from optiSoh.features.registry import FEATURE_REGISTRY
from optiSoh.features.window_cache import WindowFeatureCache
from optiSoh.models.complexity import compute_model_complexity
from optiSoh.models.stacked_ensemble import StackedSOHRegressor, resolve_compute_device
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


def fit_candidate_pipeline(
    X,
    y,
    cell_labels,
    feature_mask,
    hyperparams: Dict[str, Any],
    seed: int,
    refit_base: bool = True,
    device: str = "auto",
):
    """Mask features, fit the preprocessor on this data only, then fit the stacked model.

    Returns (preprocessor, model). Shared by the inner fitness function and the final outer-fold fit.
    """
    mask = np.asarray(feature_mask, dtype=bool)
    X_sel = np.asarray(X)[:, mask]
    pre = FoldIsolatedPreprocessor().fit(X_sel)
    model = StackedSOHRegressor(random_state=seed, refit_base=refit_base, device=device, **hyperparams)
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
    device: str = "auto",
    progress_label: Optional[str] = None,
    log_every: int = 100,
) -> Callable[[dict], np.ndarray]:
    """Build fitness_fn(candidate) -> 4 minimized objectives using cell-disjoint inner CV on training cells only."""
    train_cells = np.asarray(train_cells).astype(str)
    # Created ONCE so every candidate is scored on identical inner folds
    inner_folds = list(
        InnerCellDisjointSplitter(train_cells, n_splits=n_inner_splits, shuffle=True, random_state=seed).split()
    )
    coverage_memo: Dict[tuple, float] = {}
    eval_memo: Dict[tuple, np.ndarray] = {}
    progress_logger = setup_logger("runner") if progress_label else None
    t_start = time.perf_counter()
    stats = {"calls": 0, "memo": 0, "infeas": 0}

    def _tick_progress() -> None:
        stats["calls"] += 1
        if progress_logger is not None and log_every > 0 and stats["calls"] % log_every == 0:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            rate = stats["calls"] / elapsed
            progress_logger.info(
                f"[{progress_label}] evals={stats['calls']} | {elapsed:.1f}s ({rate:.1f} eval/s, "
                f"memo={stats['memo']}, infeas={stats['infeas']})"
            )

    def fitness_fn(candidate: dict) -> np.ndarray:
        mask = np.asarray(candidate["feature_mask"], dtype=bool)
        v_start, v_end = snap_window(cache, candidate["v_start"], candidate["v_end"])
        hp = candidate.get("hyperparams", {})
        eval_key = (
            round(float(v_start), 4),
            round(float(v_end), 4),
            mask.tobytes(),
            round(float(hp.get("svr_c", 10.0)), 6),
            int(hp.get("rf_n_estimators", 100)),
            int(hp.get("rf_max_depth", 5)),
            round(float(hp.get("xgb_learning_rate", 0.05)), 6),
        )
        if eval_key in eval_memo:
            stats["memo"] += 1
            _tick_progress()
            return eval_memo[eval_key].copy()

        # 1. Coverage guard first: cheap, and spares a full training run on unusable windows
        key = (v_start, v_end)
        if key not in coverage_memo:
            _, min_cov, _ = check_window_coverage(
                cycles, v_start, v_end, min_cell_coverage=min_cell_coverage, cell_ids=list(train_cells)
            )
            coverage_memo[key] = float(min_cov)
        min_cov = coverage_memo[key]
        if min_cov + 1e-12 < min_cell_coverage:
            pen = penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)
            eval_memo[eval_key] = pen.copy()
            stats["infeas"] += 1
            _tick_progress()
            return pen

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
                pen = penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)
                eval_memo[eval_key] = pen.copy()
                stats["infeas"] += 1
                _tick_progress()
                return pen

            pre, model = fit_candidate_pipeline(
                X[tr], y[tr], cells[tr], mask, candidate["hyperparams"], seed, refit_base=False, device=device
            )
            pred = model.predict(pre.transform(X[va][:, mask]))
            y_va, cells_va = y[va], cells[va]
            for c in np.unique(cells_va):
                m = cells_va == c
                cell_rmses[str(c)] = float(np.sqrt(np.mean((pred[m] - y_va[m]) ** 2)))
            complexities.append(compute_model_complexity(model, n_train_samples=int(tr.sum())))

        if not cell_rmses:
            pen = penalized_infeasible_objectives(min_cov, target_coverage=min_cell_coverage, feature_mask=mask)
            eval_memo[eval_key] = pen.copy()
            stats["infeas"] += 1
            _tick_progress()
            return pen

        costs = compute_objectives(
            cell_rmses,
            mask,
            float(np.mean(complexities)),
            min_cell_coverage=min_cov,
            target_coverage=min_cell_coverage,
        )
        if not np.all(np.isfinite(costs)):
            pen = penalized_infeasible_objectives(0.0, target_coverage=min_cell_coverage, feature_mask=mask)
            eval_memo[eval_key] = pen.copy()
            stats["infeas"] += 1
            _tick_progress()
            return pen
        eval_memo[eval_key] = costs.copy()
        _tick_progress()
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


def select_two_stage_mask(
    method: str,
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    c_tr: np.ndarray,
) -> np.ndarray:
    """Fit FoldIsolatedPreprocessor + Stage-1 selector strictly on the provided training rows."""
    X_scaled = FoldIsolatedPreprocessor().fit(X_tr).transform(X_tr)
    selector = TWO_STAGE_FACTORIES[method](n_features=TWO_STAGE_FEATURES, random_state=seed)
    idx = selector.select_features(X_scaled, y_tr, cell_indices=c_tr, sample_weight=compute_cell_sample_weights(c_tr))
    mask = np.zeros(X_tr.shape[1], dtype=bool)
    mask[np.asarray(idx, dtype=int)] = True
    return mask


def inner_oof_predictions(
    X,
    y,
    cells,
    feature_mask,
    hyperparams,
    seed,
    n_inner_splits: int = 4,
    fold_mask_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
    device: str = "auto",
):
    """Out-of-fold predictions on training cells (cell-disjoint folds), used to calibrate conformal intervals."""
    default_mask = np.asarray(feature_mask, dtype=bool)
    splitter = InnerCellDisjointSplitter(np.unique(cells), n_splits=n_inner_splits, shuffle=True, random_state=seed)
    ys, preds, cs = [], [], []
    for fold_train_cells, fold_val_cells in splitter.split():
        tr, va = np.isin(cells, fold_train_cells), np.isin(cells, fold_val_cells)
        if not tr.any() or not va.any():
            continue
        if fold_mask_fn is not None and len(np.unique(cells[tr])) >= 2:
            fold_mask = np.asarray(fold_mask_fn(X[tr], y[tr], cells[tr]), dtype=bool)
        else:
            fold_mask = default_mask
        pre, model = fit_candidate_pipeline(X[tr], y[tr], cells[tr], fold_mask, hyperparams, seed, device=device)
        preds.append(model.predict(pre.transform(X[va][:, fold_mask])))
        ys.append(y[va])
        cs.append(cells[va])
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(cs)


def load_synthetic_cycles(n_cells: int = 4, cycles_per_cell: int = 30):
    """Picklable loader for smoke runs."""
    return generate_synthetic_battery_dataset(n_cells=n_cells, cycles_per_cell=cycles_per_cell).cycles


def load_processed_cycles(pkl_path: str):
    """Picklable loader for a processed DatasetBundle (.pkl)."""
    with open(pkl_path, "rb") as f:
        return pickle.load(f).cycles


# Per-worker-process cache: each worker loads a dataset once, however many jobs it runs
_WORKER_CONTEXTS: Dict[tuple, tuple] = {}
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _init_worker_threads() -> None:
    """Pin BLAS, OpenMP, and native numerical threadpools to 1 thread inside each worker."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _worker_context(dataset_name, cycles_loader, cache_dir):
    key = (dataset_name, cache_dir)
    if key not in _WORKER_CONTEXTS:
        cycles = list(cycles_loader())
        cache = WindowFeatureCache(cache_dir=Path(cache_dir) if cache_dir else None, enable_disk=cache_dir is not None)
        _WORKER_CONTEXTS[key] = (cycles, cache)
    return _WORKER_CONTEXTS[key]


def _compute_job_in_worker(payload: dict):
    """Entry point executed inside a worker process. Returns (predictions_df, summary_dict)."""
    cycles, cache = _worker_context(payload["dataset_name"], payload["cycles_loader"], payload["cache_dir"])
    runner = ExperimentRunner(
        payload["dataset_name"],
        cycles,
        cache,
        store=None,
        methods=[payload["method"]],
        seeds=[payload["seed"]],
        budget=payload["budget"],
        pop_size=payload["pop_size"],
        n_inner_splits=payload["n_inner_splits"],
        device=payload.get("device", "auto"),
    )
    fold_id = payload.get("fold_id", "?")
    runner.logger.info(f"[{payload['dataset_name']}] START fold {fold_id} seed {payload['seed']} {payload['method']}")
    fitness_fn = make_inner_fitness_fn(
        cycles,
        payload["train_cells"],
        cache,
        seed=payload["seed"],
        n_inner_splits=payload["n_inner_splits"],
        device=runner.device,
        progress_label=f"{payload['dataset_name']} fold={fold_id} seed={payload['seed']} {payload['method']}",
    )
    return runner.compute_job(
        payload["method"], payload["seed"], payload["train_cells"], payload["test_cells"], fitness_fn=fitness_fn
    )


class ExperimentRunner:
    """Runs every (outer fold x seed x method) job for one dataset, saving after each job."""

    def __init__(
        self,
        dataset_name: str,
        cycles: Sequence,
        cache,
        store: Optional[ResultsStore],
        methods: Sequence[str],
        seeds: Sequence[int],
        budget: int,
        pop_size: int = 40,
        max_folds: Optional[int] = None,
        n_inner_splits: int = 4,
        n_jobs: int = 1,
        cycles_loader: Optional[Callable[[], Sequence]] = None,
        cache_dir: Optional[str] = None,
        device: str = "auto",
    ):
        if budget < 1:
            raise ValueError("budget must be >= 1")
        if n_jobs != 1 and cycles_loader is None:
            raise ValueError("n_jobs != 1 requires a picklable cycles_loader (workers load the dataset themselves)")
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
        self.n_jobs = n_jobs
        self.cycles_loader = cycles_loader
        self.cache_dir = cache_dir
        self.device = resolve_compute_device(device)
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
        jobs = self._pending_jobs(methods)
        if not jobs:
            self.logger.info(f"[{self.dataset_name}] nothing to run: all jobs are already complete")
            return

        if self.n_jobs < 0:
            n_cpu = max(1, (os.cpu_count() or 1) + 1 + self.n_jobs)  # -1 = all cores, -2 = all but one, ...
            if self.device == "cuda":
                # 4 concurrent CUDA worker streams saturate a single GPU (e.g. 8 GB GTX 1070 Ti) without VRAM/context contention
                n_cpu = min(n_cpu, 4)
        else:
            n_cpu = self.n_jobs

        workers = max(1, min(n_cpu, len(jobs)))
        self.logger.info(
            f"[{self.dataset_name}] {len(jobs)} job(s) to run on {workers} worker(s) [device={self.device}]"
        )
        if workers == 1:
            self._run_sequential(jobs)
        else:
            self._run_parallel(jobs, workers)

    def _pending_jobs(self, methods: List[str]) -> List[Dict[str, Any]]:
        done_keys = self.store.completed_keys() if self.store is not None else set()
        jobs = []
        for train_cells, test_cells, fold_id in self._outer_folds():
            for seed in self.seeds:
                for method in methods:
                    if (str(self.dataset_name), str(method), int(seed), str(fold_id)) in done_keys:
                        continue
                    jobs.append(
                        {
                            "method": method,
                            "seed": seed,
                            "fold_id": fold_id,
                            "train_cells": train_cells,
                            "test_cells": test_cells,
                        }
                    )
        return jobs

    def _run_sequential(self, jobs) -> None:
        fitness_key, fitness_fn = None, None
        for idx, job in enumerate(jobs, start=1):
            key = (job["fold_id"], job["seed"])
            if key != fitness_key:  # jobs are ordered fold -> seed -> method, so this is built once per (fold, seed)
                fitness_fn = make_inner_fitness_fn(
                    self.cycles,
                    job["train_cells"],
                    self.cache,
                    seed=job["seed"],
                    n_inner_splits=self.n_inner_splits,
                    device=self.device,
                    progress_label=f"{self.dataset_name} fold={job['fold_id']} seed={job['seed']}",
                )
                fitness_key = key
            self.logger.info(
                f"[{self.dataset_name}] START ({idx}/{len(jobs)}) fold {job['fold_id']} "
                f"seed {job['seed']} {job['method']}"
            )
            preds, summary = self.compute_job(
                job["method"], job["seed"], job["train_cells"], job["test_cells"], fitness_fn
            )
            self._save_job(job, preds, summary)

    def _run_parallel(self, jobs, workers: int) -> None:
        for var in _THREAD_ENV_VARS:
            os.environ[var] = "1"  # inherited by spawned workers AND reinforced via initializer
        failures = []
        pool_kwargs: Dict[str, Any] = {"max_workers": workers, "initializer": _init_worker_threads}
        if self.device == "cuda":
            # Linux defaults to 'fork', which crashes CUDA if initialized in parent; 'spawn' creates clean CUDA contexts
            pool_kwargs["mp_context"] = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(**pool_kwargs) as pool:
            futures = {pool.submit(_compute_job_in_worker, self._payload(job)): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    preds, summary = future.result()
                    self._save_job(job, preds, summary)  # only the parent process writes results
                except Exception as exc:  # keep the long run alive; this job is retried on the next run
                    self.logger.error(
                        f"[{self.dataset_name}] FAILED fold {job['fold_id']} seed {job['seed']} {job['method']}: {exc!r}"
                    )
                    failures.append(job)
        if failures:
            raise RuntimeError(f"{len(failures)} job(s) failed; re-run the same command to retry only those.")

    def _payload(self, job) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "cycles_loader": self.cycles_loader,
            "cache_dir": self.cache_dir,
            "budget": self.budget,
            "pop_size": self.pop_size,
            "n_inner_splits": self.n_inner_splits,
            "device": self.device,
            "fold_id": job["fold_id"],
            "method": job["method"],
            "seed": job["seed"],
            "train_cells": job["train_cells"],
            "test_cells": job["test_cells"],
        }

    def compute_job(self, method, seed, train_cells, test_cells, fitness_fn=None):
        """Pure computation for one job (no saving): returns (predictions_df, summary_dict)."""
        t0 = time.perf_counter()
        if fitness_fn is None:
            fitness_fn = make_inner_fitness_fn(
                self.cycles,
                train_cells,
                self.cache,
                seed=seed,
                n_inner_splits=self.n_inner_splits,
                device=self.device,
            )
        config = self._select_configuration(method, seed, train_cells, fitness_fn)
        preds, summary = self._evaluate_on_test(config, seed, train_cells, test_cells)
        summary["hypervolume"] = config["hypervolume"]
        summary["n_evaluations"] = config["n_evaluations"]
        summary["wall_time_sec"] = time.perf_counter() - t0
        return preds, summary

    def _save_job(self, job, preds, summary) -> None:
        self.store.save_fold(self.dataset_name, job["method"], job["seed"], job["fold_id"], preds, summary)
        self.logger.info(
            f"[{self.dataset_name}] fold {job['fold_id']} seed {job['seed']} {job['method']}: "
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

        # Precompute fold-isolated Stage-1 masks strictly on each inner training split (zero val-label leakage)
        bundle = self.cache.get_or_compute_bundle(v_start, v_end, self.cycles)
        X_all, y_all = np.asarray(bundle.X), np.asarray(bundle.y_soh)
        cells_all = np.asarray(bundle.cell_indices).astype(str)
        train_cells_arr = np.asarray(train_cells).astype(str)
        inner_splits = list(
            InnerCellDisjointSplitter(
                train_cells_arr, n_splits=self.n_inner_splits, shuffle=True, random_state=seed
            ).split()
        )
        fold_slices = []
        for fold_tr_cells, fold_va_cells in inner_splits:
            f_tr = np.isin(cells_all, fold_tr_cells)
            f_va = np.isin(cells_all, fold_va_cells)
            if not f_tr.any() or not f_va.any():
                continue
            f_mask = (
                select_two_stage_mask(method, seed, X_all[f_tr], y_all[f_tr], cells_all[f_tr])
                if len(np.unique(cells_all[f_tr])) >= 2
                else mask
            )
            fold_slices.append((f_tr, f_va, f_mask))

        hp_memo: Dict[tuple, float] = {}

        def scalar_objective(hyperparams: Dict[str, Any]) -> float:
            if not fold_slices:
                return float(INFEASIBLE_BASE_PENALTY)
            hp_key = (
                round(float(hyperparams.get("svr_c", 10.0)), 6),
                int(hyperparams.get("rf_n_estimators", 100)),
                int(hyperparams.get("rf_max_depth", 5)),
                round(float(hyperparams.get("xgb_learning_rate", 0.05)), 6),
            )
            if hp_key in hp_memo:
                return hp_memo[hp_key]
            cell_rmses: List[float] = []
            for f_tr, f_va, f_mask in fold_slices:
                pre, model = fit_candidate_pipeline(
                    X_all[f_tr],
                    y_all[f_tr],
                    cells_all[f_tr],
                    f_mask,
                    hyperparams,
                    seed,
                    refit_base=False,
                    device=self.device,
                )
                pred = model.predict(pre.transform(X_all[f_va][:, f_mask]))
                y_va, c_va = y_all[f_va], cells_all[f_va]
                for c in np.unique(c_va):
                    m = c_va == c
                    cell_rmses.append(float(np.sqrt(np.mean((pred[m] - y_va[m]) ** 2))))
            val = float(np.mean(cell_rmses)) if cell_rmses else float(INFEASIBLE_BASE_PENALTY)
            hp_memo[hp_key] = val
            return val

        counter = EvaluationBudgetCounter(self.budget)
        best_hp, n_evals = tune_hyperparameters(scalar_objective, counter, seed=seed)
        return {
            "v_start": v_start,
            "v_end": v_end,
            "feature_mask": mask,
            "hyperparams": best_hp,
            "n_evaluations": n_evals,
            "hypervolume": float("nan"),
            "fold_mask_fn": lambda x_f, y_f, c_f: select_two_stage_mask(method, seed, x_f, y_f, c_f),
        }

    def _select_two_stage_features(self, method, seed, train_cells, v_start, v_end) -> np.ndarray:
        bundle = self.cache.get_or_compute_bundle(v_start, v_end, self.cycles)
        cells = np.asarray(bundle.cell_indices).astype(str)
        tr = np.isin(cells, train_cells)
        return select_two_stage_mask(method, seed, np.asarray(bundle.X)[tr], np.asarray(bundle.y_soh)[tr], cells[tr])

    # ---- stage B: refit on all training cells, predict the held-out cells once ----
    def _evaluate_on_test(self, config, seed, train_cells, test_cells):
        v_start, v_end = snap_window(self.cache, config["v_start"], config["v_end"])
        mask = np.asarray(config["feature_mask"], dtype=bool)
        bundle = self.cache.get_or_compute_bundle(v_start, v_end, self.cycles)
        X, y = np.asarray(bundle.X), np.asarray(bundle.y_soh)
        cells = np.asarray(bundle.cell_indices).astype(str)
        cycle_idx = np.asarray(bundle.cycle_indices)
        tr, te = np.isin(cells, train_cells), np.isin(cells, test_cells)

        pre, model = fit_candidate_pipeline(
            X[tr], y[tr], cells[tr], mask, config["hyperparams"], seed, device=self.device
        )

        # Conformal intervals are calibrated on inner out-of-fold residuals of the TRAINING cells only
        oof_y, oof_pred, oof_cells = inner_oof_predictions(
            X[tr],
            y[tr],
            cells[tr],
            mask,
            config["hyperparams"],
            seed,
            self.n_inner_splits,
            fold_mask_fn=config.get("fold_mask_fn"),
            device=self.device,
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


def _resolve_transfer_cohort(
    cohort_name: str,
    processed_dir: Path,
    cache_dir: Optional[Path],
    loaded_bundles: Dict[str, Any],
    loaded_caches: Dict[str, WindowFeatureCache],
    bundle_registry: Optional[Dict[str, Any]] = None,
) -> tuple[Any, Sequence, WindowFeatureCache]:
    """Resolve full datasets ('nasa', 'oxford', 'sandia') or Sandia chemistry sub-cohorts ('sandia_nca', 'sandia_nmc')."""
    if bundle_registry is not None and cohort_name in bundle_registry:
        obj = bundle_registry[cohort_name]
        cycles = obj.cycles if hasattr(obj, "cycles") else obj["cycles"]
        if cohort_name not in loaded_caches:
            loaded_caches[cohort_name] = WindowFeatureCache(enable_disk=False)
        return obj, cycles, loaded_caches[cohort_name]

    if cohort_name in ("sandia_nca", "sandia_nmc"):
        base_name = "sandia"
        chem_tag = "NCA" if cohort_name == "sandia_nca" else "NMC"
    else:
        base_name = cohort_name
        chem_tag = None

    if base_name not in loaded_bundles:
        pkl_path = Path(processed_dir) / f"{base_name}.pkl"
        with open(pkl_path, "rb") as f:
            loaded_bundles[base_name] = pickle.load(f)
    if base_name not in loaded_caches:
        cdir = Path(cache_dir) / base_name if cache_dir is not None else None
        loaded_caches[base_name] = WindowFeatureCache(cache_dir=cdir, enable_disk=cdir is not None)

    base_bundle = loaded_bundles[base_name]
    cache = loaded_caches[base_name]
    if chem_tag is None:
        return base_bundle, base_bundle.cycles, cache

    sub_cycles = [c for c in base_bundle.cycles if chem_tag in str(c.cell_id)]
    return {"name": cohort_name, "cycles": sub_cycles}, sub_cycles, cache


def _config_from_fold_summary(fold_df: Optional[pd.DataFrame], source_name: str, method: str, seed: int):
    """Extract the lowest-RMSE fold configuration strictly matching (source_name, method, seed) if saved."""
    if fold_df is None or len(fold_df) == 0:
        return None
    sub = fold_df[
        (fold_df["dataset"] == str(source_name)) & (fold_df["method"] == str(method)) & (fold_df["seed"] == int(seed))
    ]
    sub = sub[sub["mean_test_rmse"].notna()]
    if len(sub) == 0:
        return None
    best_row = sub.sort_values("mean_test_rmse", ascending=True, kind="mergesort").iloc[0]
    feat_list = json.loads(str(best_row["selected_features_json"]))
    name_to_idx = {name: idx for idx, name in enumerate(FEATURE_REGISTRY)}
    mask = np.zeros(len(FEATURE_REGISTRY), dtype=bool)
    for item in feat_list:
        if isinstance(item, int) and 0 <= item < len(mask):
            mask[item] = True
        elif str(item) in name_to_idx:
            mask[name_to_idx[str(item)]] = True
    if not mask.any():
        mask[:] = True
    hp = json.loads(str(best_row["hyperparams_json"])) if best_row["hyperparams_json"] else {}
    return {
        "v_start": float(best_row["v_start"]),
        "v_end": float(best_row["v_end"]),
        "feature_mask": mask,
        "hyperparams": hp,
    }


def run_transfer_experiments(
    pairs: Sequence[Dict[str, str]],
    store: ResultsStore,
    processed_dir: Path = Path("data/processed"),
    cache_dir: Optional[Path] = Path("data/cache"),
    methods: Sequence[str] = SUPPORTED_METHODS,
    seeds: Sequence[int] = (42, 123, 999),
    budget: int = 1000,
    pop_size: int = 40,
    n_inner_splits: int = 4,
    device: str = "auto",
    bundle_registry: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Execute zero-shot cross-dataset / cross-chemistry transfer pairs with checkpoint resume."""
    logger = setup_logger("runner")
    resolved_dev = resolve_compute_device(device)
    valid_methods = [m for m in methods if m in SUPPORTED_METHODS]
    done_keys = store.completed_transfer_keys()
    fold_df = store.load_fold_summary() if store.fold_summary_path.exists() else None

    loaded_bundles: Dict[str, Any] = {}
    loaded_caches: Dict[str, WindowFeatureCache] = {}
    selected_source_configs: Dict[tuple, Dict[str, Any]] = {}

    for pair in pairs:
        src_name = str(pair["train"])
        tgt_name = str(pair["test"])
        for seed in [int(s) for s in seeds]:
            for method in valid_methods:
                if (src_name, tgt_name, method, seed) in done_keys:
                    continue

                t0 = time.perf_counter()
                src_bundle, src_cycles, src_cache = _resolve_transfer_cohort(
                    src_name, processed_dir, cache_dir, loaded_bundles, loaded_caches, bundle_registry
                )
                tgt_bundle, _, tgt_cache = _resolve_transfer_cohort(
                    tgt_name, processed_dir, cache_dir, loaded_bundles, loaded_caches, bundle_registry
                )

                cfg_key = (src_name, method, seed)
                if cfg_key not in selected_source_configs:
                    saved_cfg = _config_from_fold_summary(fold_df, src_name, method, seed)
                    if saved_cfg is not None:
                        selected_source_configs[cfg_key] = saved_cfg
                    else:
                        src_cells = sorted({str(c.cell_id) for c in src_cycles})
                        src_runner = ExperimentRunner(
                            src_name,
                            src_cycles,
                            src_cache,
                            store=None,
                            methods=[method],
                            seeds=[seed],
                            budget=budget,
                            pop_size=pop_size,
                            n_inner_splits=n_inner_splits,
                            device=resolved_dev,
                        )
                        fn = make_inner_fitness_fn(
                            src_cycles,
                            src_cells,
                            src_cache,
                            seed=seed,
                            n_inner_splits=n_inner_splits,
                            device=resolved_dev,
                        )
                        selected_source_configs[cfg_key] = src_runner._select_configuration(method, seed, src_cells, fn)

                cfg = selected_source_configs[cfg_key]
                res = evaluate_cross_dataset_transfer(
                    model=StackedSOHRegressor,
                    train_bundle=src_bundle,
                    test_bundle=tgt_bundle,
                    v_start=float(cfg["v_start"]),
                    v_end=float(cfg["v_end"]),
                    feature_mask=cfg["feature_mask"],
                    model_kwargs={"random_state": seed, "device": resolved_dev, **dict(cfg["hyperparams"])},
                    train_cache=src_cache,
                    test_cache=tgt_cache,
                )
                bands = res["soh_band_metrics"]
                conf = res["conformal_metrics"]
                row = {
                    "v_start": float(res["window"][0]),
                    "v_end": float(res["window"][1]),
                    "n_selected_features": int(res["n_selected_features"]),
                    "target_overall_coverage": float(res["target_overall_coverage"]),
                    "target_min_cell_coverage": float(res["target_min_cell_coverage"]),
                    "rmse": float(res["overall_metrics"]["rmse"]),
                    "mae": float(res["overall_metrics"]["mae"]),
                    "max_err": float(res["overall_metrics"]["max_err"]),
                    "mean_cell_rmse": float(res["per_cell_metrics"]["mean_cell_rmse"]),
                    "worst_cell_rmse": float(res["per_cell_metrics"]["worst_cell_rmse"]),
                    "rmse_gt_90": float(bands.get(">90%", {}).get("rmse", float("nan"))),
                    "rmse_80_90": float(bands.get("80-90%", {}).get("rmse", float("nan"))),
                    "rmse_lt_80": float(bands.get("<80%", {}).get("rmse", float("nan"))),
                    "conformal_cov_90": float(conf["90%"]["coverage"]),
                    "conformal_width_90": float(conf["90%"]["mean_width"]),
                    "conformal_cov_95": float(conf["95%"]["coverage"]),
                    "conformal_width_95": float(conf["95%"]["mean_width"]),
                    "wall_time_sec": time.perf_counter() - t0,
                }
                store.save_transfer(src_name, tgt_name, method, seed, row)
                done_keys.add((src_name, tgt_name, method, seed))
                logger.info(
                    f"[transfer {src_name}->{tgt_name}] seed {seed} {method}: "
                    f"RMSE={row['mean_cell_rmse']:.3f} min_cov={100 * row['target_min_cell_coverage']:.1f}% "
                    f"({row['wall_time_sec']:.1f}s)"
                )

    return store.load_transfer_summary() if store.transfer_summary_path.exists() else pd.DataFrame()
