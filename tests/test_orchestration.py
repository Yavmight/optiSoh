"""Tests for the orchestration layer: ResultsStore and the inner-CV fitness function."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from optiSoh.baselines.random_search import RandomSearchOptimizer
from optiSoh.contracts.synthetic import generate_synthetic_battery_dataset
from optiSoh.features.window_cache import WindowFeatureCache
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.orchestration.results_store import ResultsStore
from optiSoh.orchestration.runner import (
    ExperimentRunner,
    load_synthetic_cycles,
    make_inner_fitness_fn,
    snap_window,
    soh_band_labels,
    summarize_pareto,
)


def _preds(n=5):
    return pd.DataFrame(
        {
            "cell_id": ["c1"] * n,
            "cycle_index": range(n),
            "soh_true": np.linspace(100.0, 90.0, n),
            "soh_pred": np.linspace(99.0, 91.0, n),
            "soh_lower_90": np.linspace(98.0, 88.0, n),
            "soh_upper_90": np.linspace(102.0, 92.0, n),
            "soh_lower_95": np.linspace(97.0, 87.0, n),
            "soh_upper_95": np.linspace(103.0, 93.0, n),
            "soh_band": [">90%"] * n,
        }
    )


def _summary(rmse=2.0):
    return {
        "v_start": 3.7,
        "v_end": 4.0,
        "n_selected_features": 12,
        "selected_features_json": "[0, 1, 2]",
        "hyperparams_json": "{}",
        "mean_test_rmse": rmse,
        "worst_test_rmse": rmse + 1.0,
        "hypervolume": float("nan"),
        "n_evaluations": 16,
        "wall_time_sec": 1.5,
    }


def test_results_store_round_trip_and_resume(tmp_path):
    store = ResultsStore(tmp_path)
    assert not store.is_completed("oxford", "nsga2", 42, "cell_1")

    store.save_fold("oxford", "nsga2", 42, "cell_1", _preds(), _summary())

    assert store.is_completed("oxford", "nsga2", 42, "cell_1")
    assert not store.is_completed("oxford", "nsga2", 123, "cell_1")  # other seed
    assert not store.is_completed("oxford", "random_search", 42, "cell_1")  # other method

    preds, summ = store.load_predictions(), store.load_fold_summary()
    assert len(preds) == 5 and len(summ) == 1
    assert (preds["v_start"] == 3.7).all()  # copied from the summary
    assert summ.loc[0, "mean_test_rmse"] == 2.0


def test_results_store_overwrites_instead_of_duplicating(tmp_path):
    store = ResultsStore(tmp_path)
    for rmse in (5.0, 3.0):
        store.save_fold("oxford", "nsga2", 42, "cell_1", _preds(), _summary(rmse))
    assert len(store.load_fold_summary()) == 1
    assert len(store.load_predictions()) == 5
    assert store.load_fold_summary().loc[0, "mean_test_rmse"] == 3.0


def test_results_store_rejects_missing_columns(tmp_path):
    store = ResultsStore(tmp_path)
    with pytest.raises(ValueError):
        store.save_fold("oxford", "nsga2", 42, "cell_1", _preds().drop(columns=["soh_pred"]), _summary())


@pytest.fixture(scope="module")
def synthetic_setup():
    cycles = generate_synthetic_battery_dataset(n_cells=6, cycles_per_cell=40).cycles
    all_cells = sorted({c.cell_id for c in cycles})
    cache = WindowFeatureCache(enable_disk=False)
    return cycles, all_cells[:4], cache  # first 4 cells act as the training cells


def _candidate(n_selected=42):
    mask = np.zeros(42, dtype=bool)
    mask[:n_selected] = True
    return {
        "v_start": 3.70,
        "v_end": 4.00,
        "feature_mask": mask,
        "hyperparams": {"svr_c": 10.0, "rf_n_estimators": 50, "rf_max_depth": 4, "xgb_learning_rate": 0.05},
    }


def test_fitness_returns_four_finite_valid_objectives(synthetic_setup):
    cycles, train_cells, cache = synthetic_setup
    fn = make_inner_fitness_fn(cycles, train_cells, cache, seed=0, n_inner_splits=3)
    costs = np.asarray(fn(_candidate()))
    assert costs.shape == (4,) and np.all(np.isfinite(costs))
    assert costs[1] >= costs[0] > 0.0  # worst-cell RMSE >= mean RMSE
    assert 0.0 < costs[2] <= 1.0
    assert 0.0 <= costs[3] <= 1.0


def test_fitness_feature_fraction_matches_mask(synthetic_setup):
    cycles, train_cells, cache = synthetic_setup
    fn = make_inner_fitness_fn(cycles, train_cells, cache, seed=0, n_inner_splits=3)
    costs = np.asarray(fn(_candidate(n_selected=10)))
    assert costs[2] == pytest.approx(10 / 42)


def test_fitness_is_deterministic_for_same_seed_and_candidate(synthetic_setup):
    cycles, train_cells, cache = synthetic_setup
    fn = make_inner_fitness_fn(cycles, train_cells, cache, seed=0, n_inner_splits=3)
    assert np.allclose(fn(_candidate()), fn(_candidate()))


def test_fitness_penalizes_infeasible_coverage(synthetic_setup):
    cycles, train_cells, cache = synthetic_setup
    fn = make_inner_fitness_fn(cycles, train_cells, cache, seed=0, n_inner_splits=3, min_cell_coverage=1.01)
    costs = np.asarray(fn(_candidate()))
    assert costs[0] >= 100.0 and costs[1] >= 100.0
    assert costs[2] > 1.0 and costs[3] > 1.0  # strictly dominated by any feasible vector


@pytest.mark.parametrize("v_start,v_end", [(3.6049, 3.7551), (3.71, 3.86), (3.9, 4.05)])
def test_snap_window_is_on_grid_and_respects_min_width(synthetic_setup, v_start, v_end):
    _, _, cache = synthetic_setup
    s, e = snap_window(cache, v_start, v_end)
    assert (s * 1000) % cache.step_mv == pytest.approx(0.0, abs=1e-6) or (s * 1000) % cache.step_mv == pytest.approx(
        cache.step_mv, abs=1e-6
    )
    assert e - s >= 0.15 - 1e-9
    assert snap_window(cache, s, e) == (s, e)  # idempotent


def test_fitness_works_as_optimizer_callback_within_budget(synthetic_setup):
    cycles, train_cells, cache = synthetic_setup
    fn = make_inner_fitness_fn(cycles, train_cells, cache, seed=0, n_inner_splits=3)
    result = RandomSearchOptimizer(EvaluationBudgetCounter(3), n_features=42, seed=0).optimize(fn)
    assert result["evaluations"] == 3 and len(result["history"]) == 3
    for item in result["history"]:
        assert np.asarray(item["costs"]).shape == (4,)


_METHODS = ["nsga2", "random_search", "lasso_tuned", "fixed_default"]
_REQUIRED_SUMMARY = [
    "dataset",
    "method",
    "seed",
    "outer_fold",
    "v_start",
    "v_end",
    "n_selected_features",
    "selected_features_json",
    "hyperparams_json",
    "mean_test_rmse",
    "worst_test_rmse",
    "hypervolume",
    "n_evaluations",
    "wall_time_sec",
]


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    cycles = generate_synthetic_battery_dataset(n_cells=4, cycles_per_cell=20).cycles
    store = ResultsStore(tmp_path_factory.mktemp("run"))
    runner = ExperimentRunner(
        "synthetic",
        cycles,
        WindowFeatureCache(enable_disk=False),
        store,
        methods=_METHODS,
        seeds=[0],
        budget=4,
        pop_size=4,
        max_folds=1,
    )
    runner.run_all()
    return runner, store


def test_runner_saves_one_summary_row_per_method(small_run):
    _, store = small_run
    summ = store.load_fold_summary()
    assert sorted(summ["method"]) == sorted(_METHODS)
    for col in _REQUIRED_SUMMARY:
        assert col in summ.columns
    assert (summ["v_end"] - summ["v_start"] >= 0.15 - 1e-9).all()
    assert summ["n_selected_features"].between(1, 42).all()
    assert (summ["n_evaluations"] <= 4).all()


def test_runner_method_specific_summary_fields(small_run):
    _, store = small_run
    summ = store.load_fold_summary().set_index("method")
    assert summ.loc["fixed_default", "n_selected_features"] == 42
    assert summ.loc["fixed_default", "n_evaluations"] == 0
    assert np.isnan(summ.loc["fixed_default", "hypervolume"])
    assert np.isnan(summ.loc["lasso_tuned", "hypervolume"])
    assert summ.loc["nsga2", "hypervolume"] >= 0.0


def test_runner_predictions_are_complete_and_intervals_nest(small_run):
    _, store = small_run
    preds = store.load_predictions()
    assert set(preds["method"]) == set(_METHODS)
    assert preds[["soh_true", "soh_pred", "soh_lower_90", "soh_upper_95"]].notna().all().all()
    assert (preds["soh_lower_90"] <= preds["soh_pred"]).all() and (preds["soh_pred"] <= preds["soh_upper_90"]).all()
    assert (
        (preds["soh_upper_95"] - preds["soh_lower_95"]) >= (preds["soh_upper_90"] - preds["soh_lower_90"]) - 1e-9
    ).all()
    assert set(preds["soh_band"]) <= {">90%", "80-90%", "<80%"}
    # one held-out cell per method in leave-one-cell-out
    assert preds.groupby("method")["cell_id"].nunique().eq(1).all()


def test_runner_resumes_without_recomputing(small_run):
    runner, store = small_run
    before = store.load_fold_summary().sort_values("method").reset_index(drop=True)
    runner.run_all()  # every job is already complete
    after = store.load_fold_summary().sort_values("method").reset_index(drop=True)
    assert len(after) == len(before)
    assert np.array_equal(before["wall_time_sec"].to_numpy(), after["wall_time_sec"].to_numpy())


def test_runner_skips_unimplemented_methods(tmp_path):
    cycles = generate_synthetic_battery_dataset(n_cells=4, cycles_per_cell=20).cycles
    store = ResultsStore(tmp_path)
    ExperimentRunner(
        "synthetic",
        cycles,
        WindowFeatureCache(enable_disk=False),
        store,
        methods=["nsga3", "fixed_default"],
        seeds=[0],
        budget=2,
        max_folds=1,
    ).run_all()
    assert list(store.load_fold_summary()["method"]) == ["fixed_default"]


def test_soh_band_labels_cutoffs():
    assert list(soh_band_labels([95.0, 90.0, 85.0, 80.0, 79.9])) == [">90%", "80-90%", "80-90%", "80-90%", "<80%"]


def test_summarize_pareto_returns_feasible_non_dominated_front_and_a_history_candidate():
    history = [
        {"candidate": {"id": 0}, "costs": np.array([3.0, 4.0, 0.5, 0.5])},
        {"candidate": {"id": 1}, "costs": np.array([2.0, 3.0, 0.6, 0.4])},
        {"candidate": {"id": 2}, "costs": np.array([4.0, 5.0, 0.9, 0.9])},  # dominated
        {"candidate": {"id": 3}, "costs": np.array([100.0, 100.0, 1.2, 1.2])},  # infeasible penalty
    ]
    best, front = summarize_pareto(history)
    assert best["id"] in (0, 1)
    assert front.shape[1] == 4 and np.all(front[:, 0] < 100.0)
    assert not any(np.array_equal(row, history[2]["costs"]) for row in front)


def test_parallel_runner_matches_sequential_results(tmp_path):
    loader = partial(load_synthetic_cycles, 4, 20)

    def run(n_jobs, name):
        store = ResultsStore(tmp_path / name)
        ExperimentRunner(
            "synthetic",
            loader(),
            WindowFeatureCache(enable_disk=False),
            store,
            methods=["fixed_default", "random_search"],
            seeds=[0, 1],
            budget=2,
            pop_size=4,
            max_folds=1,
            n_jobs=n_jobs,
            cycles_loader=loader,
        ).run_all()
        return store.load_fold_summary().sort_values(["method", "seed"]).reset_index(drop=True)

    seq, par = run(1, "seq"), run(2, "par")
    assert len(par) == 4
    assert list(par["method"]) == list(seq["method"]) and list(par["seed"]) == list(seq["seed"])
    assert par["mean_test_rmse"].to_numpy() == pytest.approx(seq["mean_test_rmse"].to_numpy(), rel=1e-4, abs=1e-6)


def test_parallel_runner_requires_a_picklable_loader(tmp_path):
    cycles = generate_synthetic_battery_dataset(n_cells=4, cycles_per_cell=20).cycles
    with pytest.raises(ValueError):
        ExperimentRunner(
            "synthetic",
            cycles,
            WindowFeatureCache(enable_disk=False),
            ResultsStore(tmp_path),
            methods=["fixed_default"],
            seeds=[0],
            budget=2,
            n_jobs=2,
        )
