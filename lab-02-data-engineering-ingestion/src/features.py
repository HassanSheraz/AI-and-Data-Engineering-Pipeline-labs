"""Reusable preprocessing and feature engineering helpers for the fraud lab."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split


def load_transaction_data(path: str | Path) -> pd.DataFrame:
    """Load a transaction dataset from CSV."""
    return pd.read_csv(path)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized column names."""
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return cleaned


def add_time_features(df: pd.DataFrame, timestamp_column: str) -> pd.DataFrame:
    """Add simple calendar features derived from a timestamp column."""
    engineered = df.copy()
    engineered[timestamp_column] = pd.to_datetime(engineered[timestamp_column], errors="coerce")
    engineered[f"{timestamp_column}_hour"] = engineered[timestamp_column].dt.hour
    engineered[f"{timestamp_column}_dayofweek"] = engineered[timestamp_column].dt.dayofweek
    engineered[f"{timestamp_column}_month"] = engineered[timestamp_column].dt.month
    return engineered


def split_stratified(
    df: pd.DataFrame,
    target_column: str,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 42,
):
    """Create stratified train/validation/test splits and return them."""
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataframe.")

    features = df.drop(columns=[target_column])
    target = df[target_column]

    features_train, features_holdout, target_train, target_holdout = train_test_split(
        features,
        target,
        test_size=test_size + validation_size,
        stratify=target,
        random_state=random_state,
    )

    relative_validation_size = validation_size / (test_size + validation_size)
    features_validation, features_test, target_validation, target_test = train_test_split(
        features_holdout,
        target_holdout,
        test_size=1 - relative_validation_size,
        stratify=target_holdout,
        random_state=random_state,
    )

    return {
        "X_train": features_train,
        "X_val": features_validation,
        "X_test": features_test,
        "y_train": target_train,
        "y_val": target_validation,
        "y_test": target_test,
    }


def save_split_indices(splits: dict, output_dir: str | Path) -> None:
    """Persist split indices for reproducible downstream experiments."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for split_name, frame in splits.items():
        if isinstance(frame, pd.DataFrame) or isinstance(frame, pd.Series):
            index_frame = pd.DataFrame({"index": frame.index})
            index_frame.to_csv(output_path / f"{split_name}_indices.csv", index=False)
