"""Multi-objective quality indicators: Hypervolume (HV) and spread."""

import numpy as np
from pymoo.indicators.hv import HV


def compute_hypervolume(front, ref_point):
    """Exact hypervolume of the feasible part of `front`, bounded by `ref_point`."""
    ref = np.asarray(ref_point, dtype=float)
    front = np.asarray(front, dtype=float)
    if front.size == 0:
        return 0.0
    front = np.atleast_2d(front)

    # Keep only finite rows
    inside = np.all(np.isfinite(front), axis=1) & np.all(front < ref, axis=1)
    if not inside.any():
        return 0.0
    return float(HV(ref_point=ref)(front[inside]))


def compute_pareto_spread(front):
    """the norm of (max - min) per objective."""
    front = np.asarray(front, dtype=float)
    if front.ndim != 2 or len(front) < 2:
        return 0.0
    return float(np.linalg.norm(front.max(axis=0) - front.min(axis=0)))
