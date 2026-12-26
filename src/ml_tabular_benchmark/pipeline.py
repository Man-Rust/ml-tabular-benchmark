from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for mixed tabular data."""
    num_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def build_model_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    model: BaseEstimator | None = None,
    scale_numeric: bool = True,
) -> Pipeline:
    """Attach a leak-free preprocessor directly to an ML estimator."""
    if model is None:
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )

    preprocessor = build_preprocessor(
        num_cols=num_cols,
        cat_cols=cat_cols,
        scale_numeric=scale_numeric,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
