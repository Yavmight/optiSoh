"""Tests for the orchestration layer: ResultsStore and the inner-CV fitness function."""

import numpy as np
import pandas as pd
import pytest
from optiSoh.baselines.random_search import RandomSearchOptimizer
from optiSoh.contracts.synthetic import generate_synthetic_battery_dataset
from optiSoh.features.window_cache import WindowFeatureCache
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.orchestration.results_store import ResultsStore
from optiSoh.orchestration.runner import make_inner_fitness_fn, snap_window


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
