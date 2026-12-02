"""Precomputes 10 mV quantized FeatureMatrixBundle window caches for NASA, Oxford, and Sandia."""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from optiSoh.contracts.constants import (
    WINDOW_MIN_WIDTH,
    WINDOW_QUANTIZATION_STEP_MV,
    WINDOW_V_MAX,
    WINDOW_V_MIN,
)
from optiSoh.features.registry import extract_feature_matrix_bundle
from optiSoh.features.window_cache import WindowFeatureCache, enumerate_quantized_windows
from optiSoh.optimization.objectives import DEFAULT_MIN_CELL_COVERAGE
from optiSoh.splits.splitters import GroupedOuterKFoldSplitter, OuterLOCOSplitter

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][build_cache][%(levelname)s] %(message)s")
logger = logging.getLogger("build_cache")

# Per-worker cache so large .pkl bundles (e.g. 382 MB sandia.pkl) load once per worker instead of 666x IPC
_WORKER_BUNDLES: Dict[str, list] = {}


def _init_cache_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _worker_cycles(pkl_path_str: str) -> list:
    if pkl_path_str not in _WORKER_BUNDLES:
        with open(pkl_path_str, "rb") as f:
            _WORKER_BUNDLES[pkl_path_str] = list(pickle.load(f).cycles)
    return _WORKER_BUNDLES[pkl_path_str]


def _compute_and_store_window(
    pkl_path_str: str,
    cache_dir_str: str,
    step_mv: int,
    v_start: float,
    v_end: float,
) -> Tuple[int, int]:
    """Worker computing one quantized FeatureMatrixBundle and persisting it atomically to disk."""
    cycles = _worker_cycles(pkl_path_str)
    bundle = extract_feature_matrix_bundle(cycles, v_start, v_end)
    cache = WindowFeatureCache(cache_dir=Path(cache_dir_str), step_mv=step_mv, enable_disk=True)
    cache.put(v_start, v_end, bundle)
    return int(bundle.X.shape[0]), int(bundle.X.shape[1])


def filter_feasible_windows(
    dataset_name: str,
    cycles: Sequence,
    cell_ids: Sequence[str],
    windows: Sequence[Tuple[float, float]],
    min_cell_coverage: float = DEFAULT_MIN_CELL_COVERAGE,
) -> List[Tuple[float, float]]:
    """Keep windows reaching >= min_cell_coverage on the full cohort, any outer train fold, or NCA/NMC subcohort."""
    if not cycles:
        return list(windows)

    ref_grid = cycles[0].v_grid
    by_cell: Dict[str, List[np.ndarray]] = {}
    for c in cycles:
        fin = (
            np.isfinite(c.q_norm)
            & np.isfinite(c.dq_dv)
            & np.isfinite(c.delta_t)
            & np.isfinite(c.dt_dv)
            & np.isfinite(c.tau)
        )
        by_cell.setdefault(str(c.cell_id), []).append(fin)
    mats = {cid: np.vstack(rows) for cid, rows in by_cell.items()}

    sorted_cells = sorted(mats.keys())
    if dataset_name == "sandia" and len(sorted_cells) >= 5:
        outer_train_sets = [
            list(tr) for tr, _, _ in GroupedOuterKFoldSplitter(sorted_cells, n_splits=5, random_state=42).split()
        ]
    elif len(sorted_cells) >= 2:
        outer_train_sets = [list(tr) for tr, _, _ in OuterLOCOSplitter(sorted_cells).split()]
    else:
        outer_train_sets = [sorted_cells]

    subcohorts: List[List[str]] = [sorted_cells, *outer_train_sets]
    if dataset_name == "sandia":
        nca_cells = [cid for cid in sorted_cells if "NCA" in cid]
        if nca_cells:
            subcohorts.append(nca_cells)

    kept: List[Tuple[float, float]] = []
    for vs, ve in windows:
        gm = (ref_grid >= vs - 1e-6) & (ref_grid <= ve + 1e-6)
        if not np.any(gm):
            continue
        covs = {cid: float(np.mean(np.all(mat[:, gm], axis=1))) for cid, mat in mats.items()}
        if any(min(covs[c] for c in group) + 1e-12 >= min_cell_coverage for group in subcohorts if group):
            kept.append((vs, ve))
    return kept


def build_dataset_cache(
    dataset_name: str,
    processed_dir: Path,
    cache_root: Path,
    step_mv: int = WINDOW_QUANTIZATION_STEP_MV,
    v_min: float = WINDOW_V_MIN,
    v_max: float = WINDOW_V_MAX,
    min_width: float = WINDOW_MIN_WIDTH,
    n_jobs: int = -1,
    force: bool = False,
    feasible_only: bool = False,
    min_coverage: float = DEFAULT_MIN_CELL_COVERAGE,
) -> int:
    """Build quantized FeatureMatrixBundle .npz files for one processed dataset bundle."""
    pkl_path = Path(processed_dir) / f"{dataset_name}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Missing processed dataset {pkl_path}. Run: python scripts/build_processed.py --dataset {dataset_name}"
        )

    with open(pkl_path, "rb") as f:
        dataset_bundle = pickle.load(f)

    ds_cache_dir = Path(cache_root) / dataset_name
    cache = WindowFeatureCache(cache_dir=ds_cache_dir, step_mv=step_mv, enable_disk=True)
    if force:
        cache.clear(clear_disk=True)

    all_windows = enumerate_quantized_windows(v_min=v_min, v_max=v_max, min_width=min_width, step_mv=step_mv)
    target_windows = (
        filter_feasible_windows(
            dataset_name,
            dataset_bundle.cycles,
            dataset_bundle.cell_ids,
            all_windows,
            min_cell_coverage=min_coverage,
        )
        if feasible_only
        else all_windows
    )
    pending: List[Tuple[float, float]] = [
        (vs, ve) for (vs, ve) in target_windows if force or not cache.contains(vs, ve)
    ]

    logger.info(
        f"[{dataset_name}] {len(dataset_bundle.cycles)} cycles across {len(dataset_bundle.cell_ids)} cells | "
        f"{len(pending)}/{len(target_windows)} target windows to compute "
        f"(total grid={len(all_windows)}, feasible_only={feasible_only}) -> {ds_cache_dir}"
    )
    if not pending:
        logger.info(f"[{dataset_name}] Target cache already complete ({len(target_windows)} windows).")
        return 0

    if n_jobs < 0:
        workers = max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    else:
        workers = max(1, n_jobs)
    workers = min(workers, len(pending))

    t0 = time.perf_counter()
    pkl_str = str(pkl_path.resolve())
    cache_str = str(ds_cache_dir.resolve())

    # Release parent copy before spawning workers to minimize peak RAM on Sandia
    del dataset_bundle

    counts: List[Tuple[int, int]] = []
    if workers == 1 or len(pending) <= 2:
        counts = [_compute_and_store_window(pkl_str, cache_str, step_mv, vs, ve) for vs, ve in pending]
    else:
        done_cnt = 0
        log_every = max(1, len(pending) // 10)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_cache_worker) as pool:
            futures = [
                pool.submit(_compute_and_store_window, pkl_str, cache_str, step_mv, vs, ve) for vs, ve in pending
            ]
            for fut in as_completed(futures):
                counts.append(fut.result())
                done_cnt += 1
                if done_cnt % log_every == 0 or done_cnt == len(pending):
                    logger.info(
                        f"[{dataset_name}] Progress: {done_cnt}/{len(pending)} windows "
                        f"({time.perf_counter() - t0:.1f}s elapsed)"
                    )

    elapsed = time.perf_counter() - t0
    non_empty = sum(1 for n_rows, _ in counts if n_rows > 0)
    logger.info(
        f"[{dataset_name}] Cached {len(pending)} windows ({non_empty} non-empty) in {elapsed:.1f}s -> {ds_cache_dir}"
    )
    return len(pending)


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute 10 mV quantized FeatureMatrixBundle window caches.")
    parser.add_argument("--dataset", choices=["nasa", "oxford", "sandia", "all"], default="all")
    parser.add_argument(
        "--processed-dir", default="data/processed", help="Directory containing processed .pkl bundles."
    )
    parser.add_argument("--cache-dir", default="data/cache", help="Root directory for persisted .npz window caches.")
    parser.add_argument("--step-mv", type=int, default=WINDOW_QUANTIZATION_STEP_MV, help="Quantization step in mV.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel worker count (-1 uses all CPU cores).")
    parser.add_argument(
        "--feasible-only",
        action="store_true",
        help="Only precompute windows achieving >= --min-coverage on any outer fold / subcohort (cuts Sandia 666 -> 210 windows).",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=DEFAULT_MIN_CELL_COVERAGE,
        help="Per-cell coverage threshold used when --feasible-only is enabled (default: 0.95).",
    )
    parser.add_argument("--force", action="store_true", help="Recompute and overwrite existing cached windows.")
    args = parser.parse_args()

    targets = ["nasa", "oxford", "sandia"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        build_dataset_cache(
            dataset_name=ds,
            processed_dir=Path(args.processed_dir),
            cache_root=Path(args.cache_dir),
            step_mv=args.step_mv,
            n_jobs=args.n_jobs,
            force=args.force,
            feasible_only=args.feasible_only,
            min_coverage=args.min_coverage,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
