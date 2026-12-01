"""Parquet-backed results store with per-fold checkpointing (resumable runs)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

KEY_COLS = ["dataset", "method", "seed", "outer_fold"]

PREDICTION_COLUMNS = KEY_COLS + [
    "cell_id",
    "cycle_index",
    "soh_true",
    "soh_pred",
    "soh_lower_90",
    "soh_upper_90",
    "soh_lower_95",
    "soh_upper_95",
    "soh_band",
    "v_start",
    "v_end",
    "n_selected_features",
]
SUMMARY_COLUMNS = KEY_COLS + [
    "v_start",
    "v_end",
    "n_selected_features",
    "selected_features_json",
    "hyperparams_json",
    "mean_test_rmse",
    "worst_test_rmse",
    "hypervolume",
    "n_evaluations",
    "wall_time_sec",
]
# Per-fold values that are repeated on every prediction row for easy plotting later
_COPY_FROM_SUMMARY = ("v_start", "v_end", "n_selected_features")


class ResultsStore:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_path = self.out_dir / "predictions.parquet"
        self.fold_summary_path = self.out_dir / "fold_summary.parquet"

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _key(dataset, method, seed, outer_fold) -> dict:
        # outer_fold is always a string: LOCO folds are cell names, Sandia folds are numbers
        return {"dataset": str(dataset), "method": str(method), "seed": int(seed), "outer_fold": str(outer_fold)}

    @staticmethod
    def _key_mask(df: pd.DataFrame, key: dict) -> pd.Series:
        mask = pd.Series(True, index=df.index)
        for col in KEY_COLS:
            mask &= df[col] == key[col]
        return mask

    @staticmethod
    def _check_columns(df: pd.DataFrame, required: list[str], table: str) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{table} is missing required columns: {missing}")

    def _upsert(self, path: Path, new_df: pd.DataFrame, key: dict) -> None:
        """Drop any old rows with this key, append the new ones, write atomically."""
        if path.exists():
            old = pd.read_parquet(path)
            old = old[~self._key_mask(old, key)]
            df = pd.concat([old, new_df], ignore_index=True)
        else:
            df = new_df.reset_index(drop=True)
        tmp = path.with_name(path.name + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)  # atomic swap, crash resistance

    # ---- public API ----------------------------------------------------
    def save_fold(self, dataset, method, seed, outer_fold, predictions: pd.DataFrame, summary: dict) -> None:
        key = self._key(dataset, method, seed, outer_fold)

        preds = predictions.copy()
        for col in _COPY_FROM_SUMMARY:
            if col not in preds.columns and col in summary:
                preds[col] = summary[col]
        preds = preds.assign(**key)
        summ = pd.DataFrame([{**summary, **key}])

        self._check_columns(preds, PREDICTION_COLUMNS, "predictions")
        self._check_columns(summ, SUMMARY_COLUMNS, "fold_summary")

        # the summary row is the "completed" marker,
        # so a crash between the two writes means the fold simply gets redone.
        self._upsert(self.predictions_path, preds, key)
        self._upsert(self.fold_summary_path, summ, key)

    def is_completed(self, dataset, method, seed, outer_fold) -> bool:
        if not self.fold_summary_path.exists():
            return False
        key = self._key(dataset, method, seed, outer_fold)
        df = pd.read_parquet(self.fold_summary_path, columns=KEY_COLS)
        return bool(self._key_mask(df, key).any())

    def load_predictions(self) -> pd.DataFrame:
        return pd.read_parquet(self.predictions_path)

    def load_fold_summary(self) -> pd.DataFrame:
        return pd.read_parquet(self.fold_summary_path)
