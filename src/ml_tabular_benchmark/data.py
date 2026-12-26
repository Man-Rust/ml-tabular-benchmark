from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_credit_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the German Credit Risk dataset (OpenML ID 31).

    Target mapping:
        1 = 'bad' credit risk (default / positive class, ~30%)
        0 = 'good' credit risk (~70%)
    """
    dataset = fetch_openml(data_id=31, as_frame=True, parser="pandas")
    X: pd.DataFrame = dataset.data.copy()
    y_raw: pd.Series = dataset.target

    # Convert categorical/string columns to plain object dtype so unseen values
    # or injected NaNs in production/tests work smoothly with sklearn imputers.
    cat_cols = X.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        X[col] = X[col].astype("object")

    y = (y_raw.astype(str) == "bad").astype(int)
    y.name = "default"
    return X, y


def get_feature_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical feature names."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return num_cols, cat_cols


def make_stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data while preserving the exact class ratio in train and test."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
