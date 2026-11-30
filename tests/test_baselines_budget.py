"""Tests verifying strict evaluation budget parity across methods and baseline models."""

import numpy as np
import pandas as pd
import pytest
from optiSoh.baselines.fixed_default import filter_cycles_for_window, select_reference_window
from optiSoh.baselines.optuna_tpe import OptunaTPEOptimizer
from optiSoh.baselines.random_search import RandomSearchOptimizer
from optiSoh.baselines.two_stage import TwoStageFeatureSelectionBaseline
from optiSoh.optimization.base import EvaluationBudgetCounter
from optiSoh.optimization.search_space import RF_MAX_DEPTH_BOUNDS, sample_random_hyperparams
from optiSoh.orchestration.results_store import ResultsStore


def test_budget_counter():
    counter = EvaluationBudgetCounter(max_evaluations=100)
    assert counter.step(50) is True
    assert counter.step(51) is False
    assert counter.remaining == 50


def test_random_search_budget_enforcement():
    counter = EvaluationBudgetCounter(max_evaluations=10)
    opt = RandomSearchOptimizer(budget_counter=counter, n_features=5, seed=42)

    def dummy_fitness(cand):
        return np.array([0.5, 0.6, 0.2, 0.1])

    res = opt.optimize(dummy_fitness)
    assert res["evaluations"] == 10
    assert len(res["history"]) == 10
    assert counter.remaining == 0


def test_optuna_tpe_budget_enforcement():
    counter = EvaluationBudgetCounter(max_evaluations=8)
    opt = OptunaTPEOptimizer(budget_counter=counter, n_features=5, seed=42)

    def dummy_fitness(cand):
        return [0.5, 0.6, 0.2, 0.1]

    res = opt.optimize(dummy_fitness)
    assert res["evaluations"] == 8
    assert len(res["history"]) == 8
    assert counter.remaining == 0


def test_two_stage_baseline():
    rng = np.random.RandomState(42)
    X = rng.randn(30, 10)
    y = np.linspace(100, 75, 30)
    cells = np.repeat(["C1", "C2", "C3"], 10)

    # Strict default: omitting cell_indices must raise ValueError
    with pytest.raises(ValueError, match="cell_indices"):
        TwoStageFeatureSelectionBaseline(selector="lasso", n_features_to_select=4).fit(X, y)

    for selector in ["lasso", "mi", "shap"]:
        baseline = TwoStageFeatureSelectionBaseline(selector=selector, n_features_to_select=4, random_state=42)
        baseline.fit(X, y, cell_indices=cells)
        preds = baseline.predict(X)
        assert preds.shape == (30,)
        assert len(baseline.selected_indices_) == 4


def test_hyperparam_search_space_inclusive_rf_max_depth():
    rng = np.random.default_rng(42)
    depths = {sample_random_hyperparams(rng)["rf_max_depth"] for _ in range(300)}
    lo, hi = RF_MAX_DEPTH_BOUNDS
    assert lo in depths and hi in depths
    assert min(depths) == lo and max(depths) == hi


def test_select_reference_window_training_only(synthetic_bundle):
    # Full coverage case -> widest window [3.60, 4.10] V
    vs, ve, covs = select_reference_window(synthetic_bundle.cycles, min_cell_coverage=0.95)
    assert (vs, ve) == (3.60, 4.10)
    assert all(v == 1.0 for v in covs.values())

    # Simulate aged-cell ohmic rebound on first training cell (missing < 3.84 V on 40% of cycles)
    target_cid = synthetic_bundle.cell_ids[0]
    cell_cycles = [c for c in synthetic_bundle.cycles if c.cell_id == target_cid]
    for c in cell_cycles[int(0.6 * len(cell_cycles)) :]:
        low_mask = c.v_grid < 3.84 - 1e-6
        c.q_norm[low_mask] = np.nan
        c.dq_dv[low_mask] = np.nan

    vs2, ve2, covs2 = select_reference_window(synthetic_bundle.cycles, min_cell_coverage=0.95)
    assert (vs2, ve2) == (3.84, 4.10)
    assert min(covs2.values()) >= 0.95
    kept = filter_cycles_for_window(synthetic_bundle.cycles, vs2, ve2)
    assert len(kept) == len(synthetic_bundle.cycles)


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
