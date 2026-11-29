"""Demšar Critical Difference (CD) diagram generator (Nemenyi post-hoc)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def _nemenyi_critical_value(k: int, alpha: float = 0.05) -> float:
    """Return Nemenyi q_alpha critical value for k treatments (q_alpha / sqrt(2) scale)."""
    if k < 2:
        return 0.0
    try:
        # Nemenyi critical value is q_{alpha, inf, k} / sqrt(2)
        q_val = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf))
        return q_val / np.sqrt(2.0)
    except Exception:
        fallback_05 = {
            2: 1.960,
            3: 2.343,
            4: 2.569,
            5: 2.728,
            6: 2.850,
            7: 2.949,
            8: 3.031,
            9: 3.102,
            10: 3.164,
        }
        return fallback_05.get(k, 2.569 + 0.12 * max(0, k - 4))


def compute_nemenyi_cd(k: int, n_cells: int, alpha: float = 0.05) -> float:
    """Compute Nemenyi Critical Difference CD = q_alpha * sqrt(k * (k + 1) / (6 * N))."""
    if k < 2 or n_cells <= 0:
        return 0.0
    q_alpha = _nemenyi_critical_value(k, alpha=alpha)
    return float(q_alpha * np.sqrt((k * (k + 1)) / (6.0 * n_cells)))


def _resolve_ranks_and_n(
    errors_or_ranks: Any,
    n_cells: int | None = None,
) -> tuple[dict[str, float], int]:
    """Normalize input into (mean_ranks_dict, n_cells)."""
    if (
        isinstance(errors_or_ranks, tuple)
        and len(errors_or_ranks) == 2
        and isinstance(errors_or_ranks[0], Mapping)
        and isinstance(errors_or_ranks[1], (int, np.integer))
    ):
        ranks_map = {str(k): float(v) for k, v in errors_or_ranks[0].items()}
        return ranks_map, int(errors_or_ranks[1])

    if hasattr(errors_or_ranks, "to_dict") and hasattr(errors_or_ranks, "columns"):
        # pandas DataFrame where columns are methods and rows are cells
        col_arrays = {
            str(col): np.asarray(errors_or_ranks[col].to_numpy(), dtype=float) for col in errors_or_ranks.columns
        }
        resolved_n = int(len(next(iter(col_arrays.values())))) if n_cells is None else int(n_cells)
        matrix = np.column_stack(list(col_arrays.values()))
        ranked = stats.rankdata(matrix, axis=1, method="average")
        mean_ranks = {name: float(np.mean(ranked[:, idx])) for idx, name in enumerate(col_arrays.keys())}
        return mean_ranks, resolved_n

    if not isinstance(errors_or_ranks, Mapping) or len(errors_by_method := errors_or_ranks) == 0:
        raise ValueError("errors_or_ranks must be a non-empty mapping, DataFrame, or (ranks, N).")

    first_val = next(iter(errors_by_method.values()))
    arr_first = np.asarray(first_val)
    if arr_first.ndim == 0:
        # Already a mapping of {method_name: mean_rank}
        if n_cells is None or n_cells <= 0:
            raise ValueError("n_cells must be provided when passing precomputed mean ranks.")
        ranks_map = {str(name): float(val) for name, val in errors_by_method.items()}
        return ranks_map, int(n_cells)

    # Mapping of {method_name: per_cell_error_sequence}
    names = [str(name) for name in errors_by_method.keys()]
    arrays = [np.asarray(errors_by_method[name], dtype=float) for name in errors_by_method.keys()]
    resolved_n = int(len(arrays[0])) if n_cells is None else int(n_cells)
    if resolved_n <= 0 or any(len(a) != resolved_n for a in arrays):
        raise ValueError("All method error arrays must have matching positive length.")

    matrix = np.column_stack(arrays)
    ranked = stats.rankdata(matrix, axis=1, method="average")
    mean_ranks = {name: float(np.mean(ranked[:, idx])) for idx, name in enumerate(names)}
    return mean_ranks, resolved_n


def _find_cliques(
    sorted_methods: list[tuple[str, float]],
    cd: float,
) -> list[tuple[int, int]]:
    """Find maximal contiguous cliques of methods whose mean ranks differ by less than CD."""
    m = len(sorted_methods)
    if m < 2 or cd <= 0.0:
        return []

    ranks_sorted = [r for _, r in sorted_methods]
    cliques: list[tuple[int, int]] = []
    for i in range(m):
        for j in range(m - 1, i, -1):
            if abs(ranks_sorted[j] - ranks_sorted[i]) < cd:
                # Check if already subsumed by an existing clique
                subsumed = any(start <= i and j <= end for start, end in cliques)
                if not subsumed:
                    cliques.append((i, j))
                break
    return cliques


def plot_cd_diagram(
    errors_or_ranks: Any,
    output_path: str | Path,
    alpha: float = 0.05,
    title: str | None = None,
    n_cells: int | None = None,
) -> plt.Figure:
    """Render and save a Demšar Critical Difference (CD) diagram."""
    mean_ranks, resolved_n = _resolve_ranks_and_n(errors_or_ranks, n_cells=n_cells)
    k = len(mean_ranks)
    cd = compute_nemenyi_cd(k=k, n_cells=resolved_n, alpha=alpha)

    # Sort from best (lowest rank) to worst (highest rank)
    sorted_items = sorted(mean_ranks.items(), key=lambda item: item[1])
    min_rank = 1.0
    max_rank = float(max(k, np.ceil(max(r for _, r in sorted_items))))

    fig, ax = plt.subplots(figsize=(8.5, max(3.2, 0.55 * k + 1.8)))

    axis_y = 0.78
    ax.set_xlim(min_rank - 0.35, max_rank + 0.35)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top rank axis line and ticks
    ax.plot([min_rank, max_rank], [axis_y, axis_y], color="black", linewidth=1.5)
    tick_vals = np.arange(int(np.floor(min_rank)), int(np.ceil(max_rank)) + 1)
    for t in tick_vals:
        ax.plot([t, t], [axis_y, axis_y + 0.025], color="black", linewidth=1.2)
        ax.text(t, axis_y + 0.04, str(t), ha="center", va="bottom", fontsize=9)

    ax.text(
        min_rank,
        axis_y + 0.11,
        "Best (Rank 1)",
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
    ax.text(
        max_rank,
        axis_y + 0.11,
        f"CD = {cd:.3f} (N={resolved_n}, α={alpha})",
        ha="right",
        va="bottom",
        fontsize=9,
    )

    if title:
        ax.text(
            0.5 * (min_rank + max_rank),
            0.96,
            title,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )

    # Split methods into left (better half) and right (worse half) callouts
    mid = (k + 1) // 2
    left_items = sorted_items[:mid]
    right_items = list(reversed(sorted_items[mid:]))

    left_y_positions = np.linspace(axis_y - 0.14, 0.12, max(len(left_items), 1))
    right_y_positions = np.linspace(axis_y - 0.14, 0.12, max(len(right_items), 1))

    for idx, (name, r_val) in enumerate(left_items):
        y_pos = float(left_y_positions[idx])
        ax.scatter([r_val], [axis_y], color="black", s=30, zorder=4)
        ax.plot([r_val, r_val], [axis_y, y_pos], color="black", linewidth=1.0)
        label_x = min_rank - 0.05
        ax.plot([r_val, label_x], [y_pos, y_pos], color="black", linewidth=1.0)
        ax.text(
            label_x - 0.03,
            y_pos,
            f"{name} ({r_val:.2f})",
            ha="right",
            va="center",
            fontsize=8.5,
        )

    for idx, (name, r_val) in enumerate(right_items):
        y_pos = float(right_y_positions[idx])
        ax.scatter([r_val], [axis_y], color="black", s=30, zorder=4)
        ax.plot([r_val, r_val], [axis_y, y_pos], color="black", linewidth=1.0)
        label_x = max_rank + 0.05
        ax.plot([r_val, label_x], [y_pos, y_pos], color="black", linewidth=1.0)
        ax.text(
            label_x + 0.03,
            y_pos,
            f"{name} ({r_val:.2f})",
            ha="left",
            va="center",
            fontsize=8.5,
        )

    # Draw thick horizontal clique bars for non-significant differences (|rank diff| < CD)
    cliques = _find_cliques(sorted_items, cd=cd)
    for clique_idx, (start_i, end_i) in enumerate(cliques):
        x_start = sorted_items[start_i][1]
        x_end = sorted_items[end_i][1]
        bar_y = axis_y - 0.05 - clique_idx * 0.035
        ax.plot([x_start, x_end], [bar_y, bar_y], color="black", linewidth=3.2, zorder=5)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return fig
