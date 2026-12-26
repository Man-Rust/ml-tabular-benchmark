from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from ml_tabular_benchmark.metrics import evaluate_predictions
from ml_tabular_benchmark.pipeline import build_model_pipeline


def get_candidate_models(scale_pos_weight: float) -> dict[str, tuple[object, bool]]:
    """Return {name: (estimator, scale_numeric)} for tabular benchmarking."""
    return {
        "LogReg (unbalanced)": (
            LogisticRegression(max_iter=1000, random_state=42),
            True,
        ),
        "LogReg (balanced)": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
            True,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=20,
                class_weight="balanced",
                random_state=42,
                verbosity=-1,
                n_jobs=-1,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
    }


def run_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
) -> pd.DataFrame:
    """Evaluate all models with leak-free Stratified K-Fold CV."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    rows = []
    for name, (estimator, scale_numeric) in get_candidate_models(
        scale_pos_weight
    ).items():
        fold_metrics = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

            pipe = build_model_pipeline(
                num_cols=num_cols,
                cat_cols=cat_cols,
                model=estimator,
                scale_numeric=scale_numeric,
            )
            pipe.fit(X_tr, y_tr)
            val_probs = pipe.predict_proba(X_val)[:, 1]
            fold_metrics.append(evaluate_predictions(y_val, val_probs, threshold=0.5))

        rows.append(
            {
                "model": name,
                "pr_auc_mean": float(np.mean([m["pr_auc"] for m in fold_metrics])),
                "pr_auc_std": float(np.std([m["pr_auc"] for m in fold_metrics])),
                "roc_auc_mean": float(np.mean([m["roc_auc"] for m in fold_metrics])),
                "roc_auc_std": float(np.std([m["roc_auc"] for m in fold_metrics])),
                "f1_mean": float(np.mean([m["f1"] for m in fold_metrics])),
                "cost_mean": float(np.mean([m["bank_cost"] for m in fold_metrics])),
            }
        )

    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(
        drop=True
    )


def plot_cv_benchmark(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save a clean PR-AUC & ROC-AUC comparison chart with CV error bars."""
    plt.switch_backend("Agg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = results_df.iloc[::-1]  # Put best model at top of horizontal chart
    y_pos = np.arange(len(df))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(
        y_pos + height / 2,
        df["pr_auc_mean"],
        height=height,
        xerr=df["pr_auc_std"],
        capsize=4,
        label="PR-AUC (Primary)",
        color="#2563eb",
    )
    ax.barh(
        y_pos - height / 2,
        df["roc_auc_mean"],
        height=height,
        xerr=df["roc_auc_std"],
        capsize=4,
        label="ROC-AUC",
        color="#10b981",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"])
    ax.set_xlim(0.4, 0.9)
    ax.set_xlabel("5-Fold Stratified CV Score (mean ± std)")
    ax.set_title("German Credit Risk — Model Family Benchmark (Leak-Free CV)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
