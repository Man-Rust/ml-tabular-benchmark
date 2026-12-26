from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from ml_tabular_benchmark.pipeline import build_model_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_xgboost_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    n_trials: int = 25,
    n_splits: int = 5,
) -> tuple[dict, float]:
    """Tune XGBoost hyperparameters strictly inside Stratified K-Fold CV."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    base_weight = neg_count / max(pos_count, 1)
    low_weight = min(1.0, base_weight)
    high_weight = max(1.5, base_weight * 1.2)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 15),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", low_weight, high_weight
            ),
        }

        fold_pr_aucs = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            model = XGBClassifier(
                **params,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
            pipe = build_model_pipeline(
                num_cols=num_cols,
                cat_cols=cat_cols,
                model=model,
                scale_numeric=False,
            )
            pipe.fit(X_tr, y_tr)
            val_probs = pipe.predict_proba(X_val)[:, 1]
            fold_pr_aucs.append(average_precision_score(y_val, val_probs))

        return float(np.mean(fold_pr_aucs))

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def calibrate_pipeline(
    pipe,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "sigmoid",
    cv_folds: int = 5,
) -> CalibratedClassifierCV:
    """Wrap a pipeline in Platt scaling (sigmoid) using CV on train data only."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    calibrated = CalibratedClassifierCV(estimator=pipe, method=method, cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated


def plot_calibration_comparison(
    y_true: pd.Series | np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    output_path: Path,
) -> tuple[float, float]:
    """Plot uncalibrated vs calibrated reliability curves and return Brier scores."""
    plt.switch_backend("Agg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    brier_raw = float(brier_score_loss(y_true, probs_raw))
    brier_cal = float(brier_score_loss(y_true, probs_cal))

    frac_raw, mean_raw = calibration_curve(y_true, probs_raw, n_bins=8, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_true, probs_cal, n_bins=8, strategy="quantile")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    ax.plot(
        mean_raw,
        frac_raw,
        "o-",
        color="#ef4444",
        label=f"Uncalibrated XGBoost (Brier = {brier_raw:.4f})",
    )
    ax.plot(
        mean_cal,
        frac_cal,
        "s-",
        color="#2563eb",
        label=f"Sigmoid Calibrated (Brier = {brier_cal:.4f})",
    )

    ax.set_xlabel("Mean Predicted Default Probability")
    ax.set_ylabel("Actual Fraction of Defaults")
    ax.set_title("Probability Calibration Curve (German Credit Test Set)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return brier_raw, brier_cal


def _extract_positive_shap(shap_values) -> np.ndarray:
    """Normalize SHAP output across versions/tree types to (n_samples, n_features)."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def explain_tree_pipeline_shap(
    fitted_pipe,
    X_eval: pd.DataFrame,
    output_path: Path,
    max_display: int = 12,
) -> pd.DataFrame:
    """Generate a SHAP beeswarm plot and return top features by mean |SHAP|."""
    plt.switch_backend("Agg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preprocessor = fitted_pipe.named_steps["preprocessor"]
    model = fitted_pipe.named_steps["model"]

    X_trans = np.asarray(preprocessor.transform(X_eval), dtype=np.float32)
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]
    X_trans_df = pd.DataFrame(X_trans, columns=feature_names)

    # Pass raw numpy array to TreeExplainer so categories containing '<', '[', ']'
    # (like checking_status_<0) never trigger XGBoost DMatrix name validation errors.
    explainer = shap.TreeExplainer(model)
    shap_pos = _extract_positive_shap(explainer.shap_values(X_trans))

    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_pos,
        X_trans_df,
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Feature Impact on Default Risk (Positive = Higher Risk)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_pos).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return importance
