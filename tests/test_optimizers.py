"""Tests for Pareto knee selection, coverage guards, and optimizers."""

import numpy as np
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.optimization.indicators import (
    compute_hypervolume,
    compute_pareto_spread,
)
from optiSoh.optimization.knee import select_guarded_knee_point
from optiSoh.optimization.nsga2 import NSGA2Runner
from optiSoh.optimization.objectives import (
    check_window_coverage,
    compute_objectives,
    penalized_infeasible_objectives,
)
from optiSoh.optimization.search_space import (
    RF_MAX_DEPTH_BOUNDS,
    RF_N_ESTIMATORS_CHOICES,
    SVR_C_BOUNDS,
    XGB_LR_BOUNDS,
)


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


def _fake_fitness(candidate):
    mask = np.asarray(candidate["feature_mask"], dtype=bool)
    f1 = 1.0 + 10.0 * abs(candidate["v_start"] - 3.8) + 2.0 / (1 + mask.sum())
    return np.array([f1, 1.5 * f1, mask.mean(), candidate["hyperparams"]["rf_max_depth"] / 10.0])


def _dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


def test_nsga2_never_exceeds_budget_and_is_exact():
    calls = []

    def counting_fn(candidate):
        calls.append(1)
        return _fake_fitness(candidate)

    counter = EvaluationBudgetCounter(16)
    result = NSGA2Runner(counter, n_features=42, seed=0, pop_size=8).optimize(counting_fn)
    assert len(calls) == 16 and result["evaluations"] == 16 and len(result["history"]) == 16


def test_nsga2_exact_budget_when_not_multiple_of_population():
    counter = EvaluationBudgetCounter(13)
    result = NSGA2Runner(counter, n_features=42, seed=0, pop_size=4).optimize(_fake_fitness)
    assert result["evaluations"] == 13 and len(result["history"]) == 13


def test_nsga2_best_candidate_is_valid():
    result = NSGA2Runner(EvaluationBudgetCounter(24), n_features=42, seed=1, pop_size=8).optimize(_fake_fitness)
    best = result["best_candidate"]
    assert 3.60 <= best["v_start"] <= 3.95 and 3.75 <= best["v_end"] <= 4.10
    assert best["v_end"] - best["v_start"] >= 0.15 - 1e-9
    mask = np.asarray(best["feature_mask"])
    assert mask.dtype == bool and mask.shape == (42,) and mask.any()
    hp = best["hyperparams"]
    assert SVR_C_BOUNDS[0] <= hp["svr_c"] <= SVR_C_BOUNDS[1]
    assert hp["rf_n_estimators"] in RF_N_ESTIMATORS_CHOICES
    assert RF_MAX_DEPTH_BOUNDS[0] <= hp["rf_max_depth"] <= RF_MAX_DEPTH_BOUNDS[1]
    assert XGB_LR_BOUNDS[0] <= hp["xgb_learning_rate"] <= XGB_LR_BOUNDS[1]


def test_nsga2_pareto_output_is_consistent_and_non_dominated():
    result = NSGA2Runner(EvaluationBudgetCounter(40), n_features=42, seed=2, pop_size=8).optimize(_fake_fitness)
    front = np.asarray(result["pareto_costs"])
    assert front.ndim == 2 and front.shape[1] == 4 and len(front) >= 1
    assert len(result["pareto_candidates"]) == len(front)
    assert np.all(front[:, 0] < 100.0)  # feasible points only when any exist
    for i in range(len(front)):
        for j in range(len(front)):
            if i != j:
                assert not _dominates(front[i], front[j])


def test_nsga2_falls_back_to_full_front_when_nothing_is_feasible():
    penalty = np.array([100.0, 100.0, 1.2, 1.2])
    result = NSGA2Runner(EvaluationBudgetCounter(8), n_features=42, seed=0, pop_size=4).optimize(lambda c: penalty)
    assert len(result["pareto_costs"]) >= 1 and result["best_candidate"] is not None


def test_nsga2_is_reproducible_for_a_given_seed():
    def run(seed):
        r = NSGA2Runner(EvaluationBudgetCounter(24), n_features=42, seed=seed, pop_size=8).optimize(_fake_fitness)
        return np.array([h["costs"] for h in r["history"]])

    assert np.allclose(run(5), run(5))
    assert not np.allclose(run(5), run(6))
