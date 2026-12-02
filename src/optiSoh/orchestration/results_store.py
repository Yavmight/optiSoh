"""Parquet-backed results store with per-fold checkpointing (resumable runs)."""

from __future__ import annotations

import os
import time
import uuid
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
TRANSFER_KEY_COLS = ["source_dataset", "target_dataset", "method", "seed"]
TRANSFER_COLUMNS = TRANSFER_KEY_COLS + [
    "v_start",
    "v_end",
    "n_selected_features",
    "target_overall_coverage",
    "target_min_cell_coverage",
    "rmse",
    "mae",
    "max_err",
    "mean_cell_rmse",
    "worst_cell_rmse",
    "rmse_gt_90",
    "rmse_80_90",
    "rmse_lt_80",
    "conformal_cov_90",
    "conformal_width_90",
    "conformal_cov_95",
    "conformal_width_95",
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
        self.transfer_summary_path = self.out_dir / "transfer_summary.parquet"

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _key(dataset, method, seed, outer_fold) -> dict:
        # outer_fold is always a string: LOCO folds are cell names, Sandia folds are numbers
        return {"dataset": str(dataset), "method": str(method), "seed": int(seed), "outer_fold": str(outer_fold)}

    @staticmethod
    def _key_mask(df: pd.DataFrame, key: dict, key_cols: list[str] = KEY_COLS) -> pd.Series:
        mask = pd.Series(True, index=df.index)
        for col in key_cols:
            mask &= df[col] == key[col]
        return mask

    @staticmethod
    def _check_columns(df: pd.DataFrame, required: list[str], table: str) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{table} is missing required columns: {missing}")

    @staticmethod
    def _read_parquet_with_retry(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                return pd.read_parquet(path, columns=columns)
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (attempt + 1))
        assert last_err is not None
        raise last_err

    def _upsert(self, path: Path, new_df: pd.DataFrame, key: dict, key_cols: list[str] = KEY_COLS) -> None:
        """Drop any old rows with this key, append the new ones, write atomically with Windows lock retries."""
        if path.exists():
            old = self._read_parquet_with_retry(path)
            old = old[~self._key_mask(old, key, key_cols=key_cols)]
            if len(old) == 0:
                df = new_df.reset_index(drop=True)
            elif len(new_df) == 0:
                df = old.reset_index(drop=True)
            else:
                df = pd.concat([old, new_df], ignore_index=True)
        else:
            df = new_df.reset_index(drop=True)

        tmp = path.with_name(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{path.name}")
        try:
            df.to_parquet(tmp, index=False)
            last_err: Exception | None = None
            for attempt in range(6):
                try:
                    os.replace(tmp, path)  # atomic swap, crash resistance
                    last_err = None
                    break
                except PermissionError as exc:
                    last_err = exc
                    time.sleep(0.03 * (attempt + 1))
            if last_err is not None:
                raise last_err
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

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

    def completed_keys(self) -> set[tuple[str, str, int, str]]:
        """Return all completed (dataset, method, seed, outer_fold) keys in a single Parquet read."""
        if not self.fold_summary_path.exists():
            return set()
        df = self._read_parquet_with_retry(self.fold_summary_path, columns=KEY_COLS)
        return {
            (str(d), str(m), int(s), str(f))
            for d, m, s, f in zip(df["dataset"], df["method"], df["seed"], df["outer_fold"])
        }

    def is_completed(self, dataset, method, seed, outer_fold) -> bool:
        if not self.fold_summary_path.exists():
            return False
        key = self._key(dataset, method, seed, outer_fold)
        df = self._read_parquet_with_retry(self.fold_summary_path, columns=KEY_COLS)
        return bool(self._key_mask(df, key).any())

    def load_predictions(self) -> pd.DataFrame:
        return self._read_parquet_with_retry(self.predictions_path)

    def load_fold_summary(self) -> pd.DataFrame:
        return self._read_parquet_with_retry(self.fold_summary_path)

    def save_transfer(
        self,
        source_dataset: str,
        target_dataset: str,
        method: str,
        seed: int,
        summary: dict,
    ) -> None:
        key = {
            "source_dataset": str(source_dataset),
            "target_dataset": str(target_dataset),
            "method": str(method),
            "seed": int(seed),
        }
        row = pd.DataFrame([{**summary, **key}])
        self._check_columns(row, TRANSFER_COLUMNS, "transfer_summary")
        self._upsert(self.transfer_summary_path, row, key, key_cols=TRANSFER_KEY_COLS)

    def completed_transfer_keys(self) -> set[tuple[str, str, str, int]]:
        """Return completed (source_dataset, target_dataset, method, seed) keys."""
        if not self.transfer_summary_path.exists():
            return set()
        df = self._read_parquet_with_retry(self.transfer_summary_path, columns=TRANSFER_KEY_COLS)
        return {
            (str(src), str(tgt), str(m), int(s))
            for src, tgt, m, s in zip(df["source_dataset"], df["target_dataset"], df["method"], df["seed"])
        }

    def load_transfer_summary(self) -> pd.DataFrame:
        return self._read_parquet_with_retry(self.transfer_summary_path)
