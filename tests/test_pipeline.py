import numpy as np
import pandas as pd

from ml_tabular_benchmark.data import (
    get_feature_columns,
    load_credit_data,
    make_stratified_split,
)
from ml_tabular_benchmark.pipeline import build_model_pipeline


def _make_mini_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Fast deterministic synthetic dataset with mixed types for unit tests."""
    rng = np.random.default_rng(42)
    n = 200
    X = pd.DataFrame(
        {
            "age": rng.integers(20, 70, size=n).astype(float),
            "credit_amount": rng.uniform(500, 15000, size=n),
            "job": rng.choice(["skilled", "unskilled", "management"], size=n).astype("object"),
            "housing": rng.choice(["own", "rent", "free"], size=n).astype("object"),
        }
    )
    logits = -1.5 + 0.00015 * X["credit_amount"] - 0.02 * X["age"]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.uniform(size=n) < probs).astype(int), name="default")
    return X, y


def test_stratified_split_preserves_class_ratio() -> None:
    X, y = _make_mini_dataset()
    _, _, y_train, y_test = make_stratified_split(X, y, test_size=0.2, random_state=42)
    assert abs(y_train.mean() - y_test.mean()) < 0.03


def test_pipeline_has_zero_test_set_leakage() -> None:
    X, y = _make_mini_dataset()
    num_cols, cat_cols = get_feature_columns(X)
    X_train, X_test, y_train, _ = make_stratified_split(X, y)

    pipe = build_model_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)

    probs_clean = pipe.predict_proba(X_test)[:, 1]

    # Corrupt row 0 of X_test with a massive outlier.
    # A leak-free pipeline uses ONLY training mean/std, so rows 1..N must be identical.
    X_test_corrupted = X_test.copy()
    X_test_corrupted.iloc[0, X_test_corrupted.columns.get_loc("credit_amount")] = 1e9
    probs_after_corruption = pipe.predict_proba(X_test_corrupted)[:, 1]

    np.testing.assert_allclose(probs_clean[1:], probs_after_corruption[1:], rtol=0, atol=1e-12)


def test_pipeline_handles_nans_and_unseen_categories() -> None:
    X, y = _make_mini_dataset()
    num_cols, cat_cols = get_feature_columns(X)
    X_train, X_test, y_train, _ = make_stratified_split(X, y)

    pipe = build_model_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)

    X_messy = X_test.copy()
    X_messy.iloc[0, X_messy.columns.get_loc("age")] = np.nan
    X_messy.iloc[1, X_messy.columns.get_loc("job")] = np.nan
    X_messy.iloc[2, X_messy.columns.get_loc("job")] = "CRYPTO_TRADER"

    probs = pipe.predict_proba(X_messy)[:, 1]
    assert probs.shape == (len(X_messy),)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_real_credit_dataset_loads_cleanly() -> None:
    X, y = load_credit_data()
    assert X.shape == (1000, 20)
    assert set(y.unique()) == {0, 1}
    assert abs(y.mean() - 0.30) < 0.01
