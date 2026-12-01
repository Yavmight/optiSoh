"""CLI entrypoint for running smoke, loco, and transfer experiments."""

import argparse
from functools import partial
from pathlib import Path

from optiSoh.features.window_cache import WindowFeatureCache
from optiSoh.orchestration.results_store import ResultsStore
from optiSoh.orchestration.runner import (
    SUPPORTED_METHODS,
    ExperimentRunner,
    load_processed_cycles,
    load_synthetic_cycles,
)
from optiSoh.utils.config import load_experiment_config
from optiSoh.utils.logging import setup_logger

ROOT = Path(__file__).resolve().parents[1]
logger = setup_logger("runner")


def _first(*values):
    """First value that is not None."""
    return next((v for v in values if v is not None), None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run optiSoh experiments.")
    parser.add_argument("--mode", choices=["smoke", "loco", "transfer"], default="smoke")
    parser.add_argument("--dataset", nargs="+", default=None, help="nasa oxford sandia (loco mode)")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="e.g. --seeds 42 123 999")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--pop-size", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=1, help="worker processes (-1 = all cores, -2 = all but one)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args()

    if args.mode == "transfer":
        logger.error("--mode transfer is added in a later step.")
        return 2

    cfg_name = "smoke.yaml" if args.mode == "smoke" else "loco.yaml"
    cfg = load_experiment_config(ROOT / "configs" / "experiments" / cfg_name)
    budget = _first(args.budget, cfg.get("budget"), cfg["optimization"]["budget"])
    seeds = _first(args.seeds, cfg.get("seeds"), cfg["evaluation"]["seeds"])
    pop_size = _first(args.pop_size, cfg.get("population_size"), cfg["optimization"]["population_size"])
    methods = _first(args.methods, cfg.get("methods"), list(SUPPORTED_METHODS))

    logger.info(
        f"mode={args.mode} budget={budget} seeds={seeds} pop_size={pop_size} n_jobs={args.n_jobs} methods={methods}"
    )

    if args.mode == "smoke":
        loader = partial(load_synthetic_cycles, cfg["n_cells"], cfg["cycles_per_cell"])
        store = ResultsStore(Path(_first(args.out_dir, "outputs/smoke")))  # never mixes with real results
        ExperimentRunner(
            "synthetic",
            loader(),
            WindowFeatureCache(enable_disk=False),
            store,
            methods,
            seeds,
            budget,
            pop_size=pop_size,
            max_folds=_first(args.max_folds, 1),
            n_jobs=args.n_jobs,
            cycles_loader=loader,
        ).run_all()
        logger.info("Smoke run finished.")
        return 0

    store = ResultsStore(Path(_first(args.out_dir, "outputs")))
    for name in _first(args.dataset, cfg["datasets"]):
        loader = partial(load_processed_cycles, str(Path(args.processed_dir) / f"{name}.pkl"))
        cache_dir = Path(args.cache_dir) / name
        ExperimentRunner(
            name,
            loader(),
            WindowFeatureCache(cache_dir=cache_dir, enable_disk=True),
            store,
            methods,
            seeds,
            budget,
            pop_size=pop_size,
            max_folds=args.max_folds,
            n_jobs=args.n_jobs,
            cycles_loader=loader,
            cache_dir=str(cache_dir),
        ).run_all()
    logger.info("LOCO run finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
