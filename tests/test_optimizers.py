"""Tests for Pareto knee selection, coverage guards, and optimizers."""

import numpy as np
import pytest
from optiSoh.baselines.random_search import RandomSearchOptimizer
from optiSoh.contracts.synthetic import generate_synthetic_battery_dataset
from optiSoh.features.window_cache import WindowFeatureCache
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.optimization.indicators import (
    compute_hypervolume,
    compute_pareto_spread,
)
from optiSoh.optimization.knee import select_guarded_knee_point
from optiSoh.optimization.objectives import (
    check_window_coverage,
    compute_objectives,
    penalized_infeasible_objectives,
)
from optiSoh.orchestration.runner import make_inner_fitness_fn, snap_window


def test_knee_selection():
    pareto_costs = np.array(
        [
            [1.0, 2.0, 0.1, 0.2],
            [0.8, 1.5, 0.3, 0.4],
            [0.7, 1.2, 0.8, 0.9],
        ]
    )
    idx = select_guarded_knee_point(pareto_costs)
    assert 0 <= idx < 3


def test_compute_objectives_coverage_guard_and_pareto_dominance():
    mask_many = np.ones(10, dtype=bool)
    mask_one = np.zeros(10, dtype=bool)
    mask_one[0] = True

    feasible = compute_objectives({"C1": 1.2, "C2": 2.1}, mask_many, model_complexity=0.8, min_cell_coverage=0.98)
    infeasible_small_mask = compute_objectives(
        {"C1": 0.1, "C2": 0.2}, mask_one, model_complexity=0.05, min_cell_coverage=0.50
    )
    # Every feasible solution must strictly dominate an infeasible low-coverage solution across all 4 objectives
    assert np.all(feasible < infeasible_small_mask)

    # Smooth gradient: higher-coverage infeasible window strictly dominates lower-coverage infeasible window
    pen_80 = penalized_infeasible_objectives(min_cell_coverage=0.80, target_coverage=0.95, feature_mask=mask_one)
    pen_30 = penalized_infeasible_objectives(min_cell_coverage=0.30, target_coverage=0.95, feature_mask=mask_one)
    assert np.all(pen_80 < pen_30)


def test_check_window_coverage_rejects_ohmic_rebound_window(synthetic_bundle):
    # Simulate aged-cell ohmic rebound on cell 1: half its cycles lack data below 3.85 V
    target_cid = synthetic_bundle.cell_ids[0]
    cell_cycles = [c for c in synthetic_bundle.cycles if c.cell_id == target_cid]
    for c in cell_cycles[len(cell_cycles) // 2 :]:
        low_mask = c.v_grid < 3.85
        c.q_norm[low_mask] = np.nan
        c.dq_dv[low_mask] = np.nan

    ok_360, min_360, _ = check_window_coverage(synthetic_bundle.cycles, 3.60, 4.10, min_cell_coverage=0.95)
    ok_390, min_390, _ = check_window_coverage(synthetic_bundle.cycles, 3.90, 4.10, min_cell_coverage=0.95)
    assert ok_360 is False
    assert min_360 < 0.60
    assert ok_390 is True
    assert min_390 == 1.0

    # Hypervolume tests


REF = np.array([15.0, 25.0, 1.0, 1.0])


def test_hypervolume_zero_on_infeasible_only_front():
    penalty_front = np.array([[100.0, 100.0, 1.2, 1.2]])
    assert compute_hypervolume(penalty_front, REF) == 0.0
    assert compute_hypervolume(np.empty((0, 4)), REF) == 0.0


def test_hypervolume_increases_with_dominating_point():
    base = np.array([[5.0, 8.0, 0.5, 0.5]])
    better = np.vstack([base, [4.0, 7.0, 0.4, 0.4]])  # dominates `base`
    assert compute_hypervolume(better, REF) > compute_hypervolume(base, REF) > 0.0


def test_hypervolume_ignores_penalty_rows_in_mixed_front():
    good = np.array([[5.0, 8.0, 0.5, 0.5]])
    mixed = np.vstack([good, [100.0, 100.0, 1.2, 1.2]])
    assert compute_hypervolume(mixed, REF) == compute_hypervolume(good, REF)

    # Pareto Spread Tests


def test_pareto_spread_basic():
    assert compute_pareto_spread(np.array([[1.0, 2.0, 0.1, 0.1]])) == 0.0
    assert compute_pareto_spread(np.array([[1.0, 2.0, 0.1, 0.1], [2.0, 1.0, 0.2, 0.3]])) > 0.0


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
