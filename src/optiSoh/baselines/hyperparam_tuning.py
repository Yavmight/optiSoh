"""Budget-gated hyperparameter tuning: stage 2 of the two-stage baselines."""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import optuna

from ..optimization.base import EvaluationBudgetCounter
from ..optimization.search_space import suggest_optuna_hyperparams

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_hyperparameters(
    objective_fn: Callable[[Dict[str, Any]], float],
    budget_counter: EvaluationBudgetCounter,
    seed: int = 42,
) -> Tuple[Dict[str, Any], int]:
    """Minimize a scalar objective over the 4 shared hyperparameters with Optuna TPE.

    Returns (best_hyperparams, evaluations_used). Returns ({}, 0) if the budget is empty,
    which means "use the StackedSOHRegressor defaults".
    """
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        if not budget_counter.step(1):
            raise optuna.exceptions.TrialPruned()
        return float(objective_fn(suggest_optuna_hyperparams(trial)))

    study.optimize(objective, n_trials=budget_counter.remaining)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return {}, 0
    p = study.best_trial.params
    best = {
        "svr_c": float(p["svr_c"]),
        "rf_n_estimators": int(p["rf_n_estimators"]),
        "rf_max_depth": int(p["rf_max_depth"]),
        "xgb_learning_rate": float(p["xgb_learning_rate"]),
    }
    return best, len(completed)
