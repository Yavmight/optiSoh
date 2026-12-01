"""NSGA-II implementation using pymoo."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.evaluator import Evaluator
from pymoo.core.problem import Problem
from pymoo.problems.static import StaticProblem
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from ..contracts.constants import WINDOW_END_MAX, WINDOW_END_MIN, WINDOW_START_MAX, WINDOW_START_MIN
from .base import BaseOptimizer, EvaluationBudgetCounter
from .knee import select_guarded_knee_point
from .objectives import INFEASIBLE_BASE_PENALTY
from .search_space import (
    RF_MAX_DEPTH_BOUNDS,
    RF_N_ESTIMATORS_CHOICES,
    SVR_C_BOUNDS,
    XGB_LR_BOUNDS,
    repair_decision_vector,
)


class NSGA2Runner(BaseOptimizer):
    """NSGA-II over [v_start, v_end, feature mask (D), log10 svr_c, rf_n idx, rf_depth, xgb_lr]."""

    def __init__(
        self,
        budget_counter: EvaluationBudgetCounter,
        n_features: int = 42,
        seed: int = 42,
        pop_size: int = 40,
        guard_factor: float = 1.25,
    ):
        super().__init__(budget_counter, seed)
        self.n_features = n_features
        self.pop_size = pop_size
        self.guard_factor = guard_factor

    # ---- encoding ------------------------------------------------------
    def _bounds(self):
        n = self.n_features
        xl = np.concatenate(
            [
                [WINDOW_START_MIN, WINDOW_END_MIN],
                np.zeros(n),
                [np.log10(SVR_C_BOUNDS[0]), 0.0, RF_MAX_DEPTH_BOUNDS[0] - 0.5, XGB_LR_BOUNDS[0]],
            ]
        )
        xu = np.concatenate(
            [
                [WINDOW_START_MAX, WINDOW_END_MAX],
                np.ones(n),
                [
                    np.log10(SVR_C_BOUNDS[1]),
                    len(RF_N_ESTIMATORS_CHOICES) - 1e-9,
                    RF_MAX_DEPTH_BOUNDS[1] + 0.5,
                    XGB_LR_BOUNDS[1],
                ],
            ]
        )
        return xl, xu

    def _decode(self, x: np.ndarray) -> Dict[str, Any]:
        n = self.n_features
        mask = np.asarray(x[2 : 2 + n]) > 0.5
        v_start, v_end, mask = repair_decision_vector(float(x[0]), float(x[1]), mask)
        rf_idx = int(np.clip(np.floor(x[-3]), 0, len(RF_N_ESTIMATORS_CHOICES) - 1))
        hyperparams = {
            "svr_c": float(10.0 ** x[-4]),
            "rf_n_estimators": int(RF_N_ESTIMATORS_CHOICES[rf_idx]),
            "rf_max_depth": int(np.clip(np.rint(x[-2]), RF_MAX_DEPTH_BOUNDS[0], RF_MAX_DEPTH_BOUNDS[1])),
            "xgb_learning_rate": float(np.clip(x[-1], XGB_LR_BOUNDS[0], XGB_LR_BOUNDS[1])),
        }
        return {"v_start": v_start, "v_end": v_end, "feature_mask": mask, "hyperparams": hyperparams}

    # ---- main loop -----------------------------------------------------
    def optimize(self, fitness_fn: Callable) -> Dict[str, Any]:
        history: List[Dict[str, Any]] = []
        if self.budget_counter.remaining <= 0:
            return self._package(history)

        # Tiny budgets
        pop_size = int(min(self.pop_size, max(4, self.budget_counter.remaining // 2)))
        xl, xu = self._bounds()
        problem = Problem(n_var=len(xl), n_obj=4, xl=xl, xu=xu)
        algorithm = NSGA2(pop_size=pop_size)
        algorithm.setup(problem, termination=get_termination("n_gen", 100_000), seed=self.seed, verbose=False)

        while algorithm.has_next() and self.budget_counter.remaining > 0:
            infills = algorithm.ask()
            X = infills.get("X")
            F = np.full((len(X), 4), np.nan)

            n_done = 0
            for i, x in enumerate(X):
                if not self.budget_counter.step(1):
                    break
                candidate = self._decode(x)
                costs = np.asarray(fitness_fn(candidate), dtype=float)
                F[i] = costs
                history.append({"candidate": candidate, "costs": costs})
                n_done += 1

            if n_done < len(X):
                break  # budget ran out mid-generation

            Evaluator().eval(StaticProblem(problem, F=F), infills)
            algorithm.tell(infills=infills)

        return self._package(history)

    # ---- result extraction --------------------------------------------
    def _package(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        evaluations = self.budget_counter.current_count
        if not history:
            return {
                "best_candidate": None,
                "pareto_candidates": [],
                "pareto_costs": np.empty((0, 4)),
                "history": history,
                "evaluations": evaluations,
            }

        costs = np.array([h["costs"] for h in history], dtype=float)
        feasible = costs[:, 0] < INFEASIBLE_BASE_PENALTY
        pool = np.where(feasible)[0] if feasible.any() else np.arange(len(costs))  # fallback for tiny budgets

        nd = NonDominatedSorting().do(costs[pool], only_non_dominated_front=True)
        front_idx = pool[np.asarray(nd, dtype=int)]
        pareto_costs = costs[front_idx]
        knee = select_guarded_knee_point(pareto_costs, guard_factor=self.guard_factor)

        return {
            "best_candidate": history[int(front_idx[knee])]["candidate"],
            "pareto_candidates": [history[int(i)]["candidate"] for i in front_idx],
            "pareto_costs": pareto_costs,
            "history": history,
            "evaluations": evaluations,
        }
