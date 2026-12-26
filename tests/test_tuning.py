from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from ml_tabular_benchmark.data import get_feature_columns, make_stratified_split
from ml_tabular_benchmark.pipeline import build_model_pipeline
from ml_tabular_benchmark.tuning import (
    calibrate_pipeline,
    explain_tree_pipeline_shap,
    tune_xgboost_cv,
)


def _make_mini_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(7)
    n = 150
    X = pd.DataFrame(
        {
            "amount": rng.uniform(500, 10000, size=n),
            "duration": rng.integers(6, 48, size=n).astype(float),
            # Include '<0' category to guard against XGBoost DMatrix name bug
            "status": rng.choice(["<0", "0<=X<200", "high"], size=n).astype("object"),
        }
    )
    logits = -1.2 + 0.0002 * X["amount"] + 0.02 * X["duration"]
    y = pd.Series((rng.uniform(size=n) < 1 / (1 + np.exp(-logits))).astype(int))
    return X, y


def test_optuna_tuning_calibration_and_shap_smoke(tmp_path: Path) -> None:
    X, y = _make_mini_data()
    num_cols, cat_cols = get_feature_columns(X)
    X_train, X_test, y_train, _ = make_stratified_split(X, y)

    best_params, best_score = tune_xgboost_cv(
        X_train, y_train, num_cols, cat_cols, n_trials=2, n_splits=3
    )
    assert "max_depth" in best_params
    assert 0.0 <= best_score <= 1.0

    xgb_pipe = build_model_pipeline(
        num_cols,
        cat_cols,
        model=XGBClassifier(n_estimators=20, max_depth=2, eval_metric="logloss", random_state=42),
        scale_numeric=False,
    )
    xgb_pipe.fit(X_train, y_train)

    cal_pipe = calibrate_pipeline(xgb_pipe, X_train, y_train, method="sigmoid", cv_folds=3)
    probs = cal_pipe.predict_proba(X_test)[:, 1]
    assert probs.shape == (len(X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    shap_out = tmp_path / "shap_test.png"
    imp = explain_tree_pipeline_shap(xgb_pipe, X_test, shap_out, max_display=5)
    assert shap_out.exists()
    assert len(imp) > 0
    assert (imp["mean_abs_shap"] >= 0).all()
