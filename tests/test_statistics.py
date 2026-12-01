"""Tests for evaluation metrics, conformal intervals, transfer, and statistical tests."""

import numpy as np
import pytest
from optiSoh.contracts.synthetic import generate_synthetic_battery_dataset
from optiSoh.evaluation.cd_diagram import compute_nemenyi_cd, plot_cd_diagram
from optiSoh.evaluation.conformal import (
    CellGroupedConformalInterval,
    evaluate_conformal_intervals,
)
from optiSoh.evaluation.metrics import (
    compute_per_cell_metrics,
    compute_regression_metrics,
    compute_soh_band_metrics,
)
from optiSoh.evaluation.statistics import (
    evaluate_confirmatory_h1,
    friedman_omnibus_test,
    paired_wilcoxon_with_holm,
)
from optiSoh.evaluation.transfer import evaluate_cross_dataset_transfer
from optiSoh.features.window_cache import WindowFeatureCache
from sklearn.linear_model import Ridge


def test_metrics():
    y_true = np.array([100.0, 90.0, 80.0])
    y_pred = np.array([99.0, 91.0, 80.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert "rmse" in m
    assert m["rmse"] < 1.0


def test_per_cell_and_soh_band_metrics():
    y_true = np.array([96.0, 92.0, 85.0, 82.0])
    y_pred = np.array([95.0, 91.0, 86.0, 80.0])
    cells = np.array(["cell_a", "cell_a", "cell_b", "cell_b"])

    per_cell = compute_per_cell_metrics(y_true, y_pred, cells)
    assert set(per_cell["per_cell"].keys()) == {"cell_a", "cell_b"}
    assert per_cell["per_cell"]["cell_a"]["n_cycles"] == 2
    assert per_cell["worst_cell_rmse"] >= per_cell["mean_cell_rmse"]
    assert per_cell["iqr_cell_rmse"] >= 0.0

    bands = compute_soh_band_metrics(y_true, y_pred, eol_threshold=80.0)
    assert bands[">90%"]["n_cycles"] == 2
    assert bands["80-90%"]["n_cycles"] == 2
    assert bands["<80%"]["n_cycles"] == 0
    assert np.isnan(bands["<80%"]["rmse"])

    bands_75 = compute_soh_band_metrics(y_true, y_pred, eol_threshold=75.0)
    assert "75-90%" in bands_75 and "<75%" in bands_75


def test_conformal_intervals_and_evaluation():
    y_cal_true = np.linspace(80.0, 100.0, 40)
    y_cal_pred = y_cal_true + np.sin(np.linspace(0.0, 6.0, 40)) * 0.5
    cal_cells = np.repeat([f"c_{i}" for i in range(8)], 5)

    interval90 = CellGroupedConformalInterval.from_confidence(0.90).calibrate(
        y_cal_true, y_cal_pred, cell_indices=cal_cells
    )
    interval95 = CellGroupedConformalInterval.from_confidence(0.95).calibrate(
        y_cal_true, y_cal_pred, cell_indices=cal_cells
    )
    assert interval95.q_val >= interval90.q_val

    y_test_true = np.array([95.0, 88.0, 81.0, 91.0])
    y_test_pred = np.array([94.8, 88.3, 80.7, 91.2])
    lower, upper = interval90.predict_interval(y_test_pred)
    eval_res = evaluate_conformal_intervals(y_test_true, lower, upper)
    assert 0.0 <= eval_res["coverage"] <= 1.0
    assert eval_res["mean_width"] >= 0.0

    # Verify cell-balance invariance & absence of double-quantile tail inflation on Gaussian errors
    rng = np.random.default_rng(123)
    errs = rng.standard_normal(2000)  # true 90% |Z| quantile ~= 1.645
    y_g_true = np.zeros(2000)
    g_cells = np.repeat([f"cell_{i}" for i in range(20)], 100)
    cal90 = CellGroupedConformalInterval.from_confidence(0.90).calibrate(y_g_true, errs, cell_indices=g_cells)
    assert 1.45 <= cal90.q_val <= 1.85  # well-calibrated around 1.645 (old double-quantile inflated > 1.9)


def test_evaluate_cross_dataset_transfer_synthetic():
    src_bundle = generate_synthetic_battery_dataset(n_cells=3, cycles_per_cell=12, seed=101)
    tgt_bundle = generate_synthetic_battery_dataset(n_cells=3, cycles_per_cell=12, seed=202)

    result = evaluate_cross_dataset_transfer(
        model=Ridge(alpha=1.0),
        train_bundle=src_bundle,
        test_bundle=tgt_bundle,
        v_start=3.70,
        v_end=4.05,
    )

    assert "overall_metrics" in result
    assert "per_cell_metrics" in result
    assert "soh_band_metrics" in result
    assert "conformal_metrics" in result
    assert "90%" in result["conformal_metrics"]
    assert "95%" in result["conformal_metrics"]
    assert "target_overall_coverage" in result
    assert "target_min_cell_coverage" in result
    assert np.isclose(result["target_overall_coverage"], 1.0)

    # Partial target coverage (infeasible <95% on cell 0, 100% on cells 1-2 -> overall must be exact cycle fraction, not 0.0)
    first_cid = tgt_bundle.cell_ids[0]
    dropped = 0
    for c in tgt_bundle.cycles:
        if c.cell_id == first_cid and dropped < 6:
            c.q_norm[c.v_grid < 3.80] = np.nan
            c.dq_dv[c.v_grid < 3.80] = np.nan
            dropped += 1

    partial_res = evaluate_cross_dataset_transfer(
        model=Ridge(alpha=1.0),
        train_bundle=src_bundle,
        test_bundle=tgt_bundle,
        v_start=3.70,
        v_end=4.05,
    )
    expected_overall = (len(tgt_bundle.cycles) - 6) / len(tgt_bundle.cycles)
    assert np.isclose(partial_res["target_overall_coverage"], expected_overall)
    assert np.isclose(partial_res["target_min_cell_coverage"], 0.5)


def test_subcohort_transfer_with_shared_cache_no_leakage_or_poisoning(tmp_path):
    """Verify sub-cohort transfer slices shared cache cleanly without leaking target cells or poisoning disk cache."""
    full_bundle = generate_synthetic_battery_dataset(n_cells=6, cycles_per_cell=10, seed=303)
    src_ids = set(full_bundle.cell_ids[:3])
    tgt_ids = set(full_bundle.cell_ids[3:])
    src_sub = [c for c in full_bundle.cycles if c.cell_id in src_ids]
    tgt_sub = [c for c in full_bundle.cycles if c.cell_id in tgt_ids]

    # 1. Empty shared cache: sub-cohort transfer must NOT poison disk cache with only 3 cells
    shared_cache = WindowFeatureCache(cache_dir=tmp_path / "shared_cache", enable_disk=True)
    res_cold = evaluate_cross_dataset_transfer(
        model=Ridge(alpha=1.0),
        train_bundle=src_sub,
        test_bundle=tgt_sub,
        v_start=3.70,
        v_end=4.05,
        train_cache=shared_cache,
        test_cache=shared_cache,
    )
    assert set(res_cold["per_cell_metrics"]["per_cell"].keys()) == tgt_ids
    full_fmb = shared_cache.get_or_compute_bundle(3.70, 4.05, full_bundle.cycles)
    assert set(full_fmb.cell_indices.tolist()) == set(full_bundle.cell_ids)

    # 2. Prepopulated 6-cell cache: sub-cohort transfer must slice strictly src_ids / tgt_ids (zero leakage)
    res_warm = evaluate_cross_dataset_transfer(
        model=Ridge(alpha=1.0),
        train_bundle=src_sub,
        test_bundle=tgt_sub,
        v_start=3.70,
        v_end=4.05,
        train_cache=shared_cache,
        test_cache=shared_cache,
    )
    assert set(res_warm["per_cell_metrics"]["per_cell"].keys()) == tgt_ids
    assert np.isclose(res_warm["overall_metrics"]["rmse"], res_cold["overall_metrics"]["rmse"])


def test_transfer_zero_covered_cycles_handled_cleanly():
    """Verify 0 covered target cycles returns NaN metrics cleanly and 0 source cycles raises ValueError."""
    src_bundle = generate_synthetic_battery_dataset(n_cells=3, cycles_per_cell=8, seed=401)
    tgt_uncovered = generate_synthetic_battery_dataset(n_cells=2, cycles_per_cell=6, seed=402)
    for c in tgt_uncovered.cycles:
        c.q_norm[c.v_grid < 3.80] = np.nan
        c.dq_dv[c.v_grid < 3.80] = np.nan

    res_zero = evaluate_cross_dataset_transfer(
        model=Ridge(alpha=1.0),
        train_bundle=src_bundle,
        test_bundle=tgt_uncovered,
        v_start=3.60,
        v_end=3.75,
    )
    assert res_zero["target_overall_coverage"] == 0.0
    assert res_zero["target_min_cell_coverage"] == 0.0
    assert np.isnan(res_zero["overall_metrics"]["rmse"])
    assert np.isnan(res_zero["conformal_metrics"]["90%"]["coverage"])
    assert np.isnan(res_zero["conformal_metrics"]["95%"]["coverage"])

    with pytest.raises(ValueError, match="0 valid cycles"):
        evaluate_cross_dataset_transfer(
            model=Ridge(alpha=1.0),
            train_bundle=tgt_uncovered,
            test_bundle=src_bundle,
            v_start=3.60,
            v_end=3.75,
        )


def test_transfer_caps_conformal_calibration_folds_and_avoids_duplicate_refit():
    """Verify 10-cell source fits 1 main model + at most 5 GroupKFold conformal models (= 6 total, not 12)."""
    fit_counter = [0]

    class CountingRidge(Ridge):
        def fit(self, X, y, sample_weight=None):
            fit_counter[0] += 1
            return super().fit(X, y, sample_weight=sample_weight)

    src_10 = generate_synthetic_battery_dataset(n_cells=10, cycles_per_cell=6, seed=501)
    tgt_2 = generate_synthetic_battery_dataset(n_cells=2, cycles_per_cell=6, seed=502)

    res = evaluate_cross_dataset_transfer(
        model=CountingRidge(alpha=1.0),
        train_bundle=src_10,
        test_bundle=tgt_2,
        v_start=3.70,
        v_end=4.05,
    )
    assert fit_counter[0] == 6  # 1 full source fit + 5 grouped conformal OOF folds (previously 12!)
    assert 0.0 <= res["conformal_metrics"]["90%"]["coverage"] <= 1.0


def test_confirmatory_h1_holm_and_friedman():
    coopt_rmse = np.array([0.8, 1.1, 0.9, 1.2, 0.7, 1.0, 0.85, 1.05])
    base_a = np.array([1.5, 1.8, 1.6, 1.9, 1.4, 1.7, 1.55, 1.75])
    base_b = np.array([2.0, 2.2, 2.1, 2.3, 1.9, 2.1, 2.05, 2.25])

    h1 = evaluate_confirmatory_h1(coopt_rmse, base_a, alpha=0.05)
    assert h1["significant"] is True
    assert 0.0 <= h1["p_value"] <= 1.0

    holm_res = paired_wilcoxon_with_holm(
        coopt_rmse,
        {"base_a": base_a, "base_b": base_b},
        alpha=0.05,
        alternative="less",
    )
    assert set(holm_res.keys()) == {"base_a", "base_b"}
    for info in holm_res.values():
        assert info["p_holm"] >= info["p_raw"]
        assert info["p_holm"] <= 1.0

    friedman_res = friedman_omnibus_test(
        {
            "coopt": coopt_rmse,
            "base_a": base_a,
            "base_b": base_b,
        }
    )
    assert friedman_res["n_cells"] == 8
    assert friedman_res["n_methods"] == 3
    assert friedman_res["mean_ranks"]["coopt"] < friedman_res["mean_ranks"]["base_b"]
    assert 0.0 <= friedman_res["p_value"] <= 1.0


def test_plot_cd_diagram(tmp_path):
    errors = {
        "MethodA": np.array([1.0, 1.2, 0.9, 1.1, 1.0, 1.3]),
        "MethodB": np.array([1.8, 2.0, 1.9, 2.1, 1.7, 2.2]),
        "MethodC": np.array([2.5, 2.7, 2.6, 2.8, 2.4, 2.9]),
    }
    cd = compute_nemenyi_cd(k=3, n_cells=6, alpha=0.05)
    assert cd > 0.0

    out_png = tmp_path / "cd_diagram.png"
    plot_cd_diagram(errors, out_png, alpha=0.05, title="Test CD Diagram")
    assert out_png.exists()
    assert out_png.stat().st_size > 0
