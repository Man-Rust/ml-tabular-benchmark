from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from ml_tabular_benchmark.data import (
    get_feature_columns,
    load_credit_data,
    make_stratified_split,
)
from ml_tabular_benchmark.metrics import evaluate_predictions, find_best_threshold
from ml_tabular_benchmark.pipeline import build_model_pipeline
from ml_tabular_benchmark.tuning import (
    calibrate_pipeline,
    explain_tree_pipeline_shap,
    plot_calibration_comparison,
    tune_xgboost_cv,
)


def print_row(label: str, m: dict) -> None:
    print(
        f"{label:<36} | PR-AUC: {m['pr_auc']:.3f} | ROC-AUC: {m['roc_auc']:.3f} "
        f"| Rec: {m['recall']:.3f} | F1: {m['f1']:.3f} "
        f"| Cost: {m['bank_cost']:5.0f} (FP={m['fp']}, FN={m['fn']})"
    )


def main() -> None:
    X, y = load_credit_data()
    num_cols, cat_cols = get_feature_columns(X)
    X_train, X_test, y_train, y_test = make_stratified_split(X, y)

    print("1) Running Optuna Bayesian Tuning for XGBoost (25 trials x 5-fold CV)...")
    best_params, best_cv_pr_auc = tune_xgboost_cv(
        X_train, y_train, num_cols, cat_cols, n_trials=25, n_splits=5
    )
    print(f"   Best 5-Fold CV PR-AUC: {best_cv_pr_auc:.4f} (was 0.6130 untuned)")
    print("   Best Hyperparameters:")
    for k, v in best_params.items():
        val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"     - {k}: {val_str}")

    # Build tuned pipeline and fit on full training set
    tuned_model = XGBClassifier(
        **best_params,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    tuned_pipe = build_model_pipeline(
        num_cols=num_cols,
        cat_cols=cat_cols,
        model=tuned_model,
        scale_numeric=False,
    )
    tuned_pipe.fit(X_train, y_train)

    # Calibrate probabilities using Platt scaling strictly on training folds
    print("\n2) Calibrating Probabilities (Sigmoid Platt Scaling)...")
    calibrated_pipe = calibrate_pipeline(
        tuned_pipe, X_train, y_train, method="sigmoid", cv_folds=5
    )

    # Pick cost-optimal threshold strictly via Train CV (no test peeking!)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_cal_probs = cross_val_predict(
        calibrated_pipe, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    cv_best_t = find_best_threshold(y_train, oof_cal_probs, fp_cost=1.0, fn_cost=5.0)
    bayes_t = 1.0 / (1.0 + 5.0)  # Exact Bayes-optimal cutoff = 0.167

    # 3) UNLOCK THE VAULT: Final single evaluation on untouched 200-loan test set
    raw_test_probs = tuned_pipe.predict_proba(X_test)[:, 1]
    cal_test_probs = calibrated_pipe.predict_proba(X_test)[:, 1]

    cal_plot = Path("reports/lesson4_calibration_curve.png")
    brier_raw, brier_cal = plot_calibration_comparison(
        y_test, raw_test_probs, cal_test_probs, cal_plot
    )

    print(f"   Brier Score (lower=better): Raw = {brier_raw:.4f} -> Calibrated = {brier_cal:.4f}")
    print(f"   Saved calibration chart -> {cal_plot}")

    print("\n=== FINAL UNTOUCHED TEST SET EVALUATION (200 Loans, 60 Defaults) ===")
    print_row(
        "Tuned XGBoost (raw, t=0.50)",
        evaluate_predictions(y_test, raw_test_probs, threshold=0.50),
    )
    print_row(
        "Calibrated XGBoost (t=0.50)",
        evaluate_predictions(y_test, cal_test_probs, threshold=0.50),
    )
    print_row(
        f"Calibrated XGBoost (Bayes t={bayes_t:.2f})",
        evaluate_predictions(y_test, cal_test_probs, threshold=bayes_t),
    )
    print_row(
        f"Calibrated XGBoost (CV t={cv_best_t:.2f})",
        evaluate_predictions(y_test, cal_test_probs, threshold=cv_best_t),
    )

    # 4) SHAP Explainability
    print("\n3) Computing SHAP Values on Test Loans...")
    shap_plot = Path("reports/lesson4_shap_summary.png")
    importance = explain_tree_pipeline_shap(tuned_pipe, X_test, shap_plot)
    print("   Top 8 Features Driving Default Risk:")
    for i, row in importance.head(8).iterrows():
        print(f"     {i + 1}. {row['feature']:<35} mean(|SHAP|) = {row['mean_abs_shap']:.4f}")
    print(f"   Saved SHAP summary plot -> {shap_plot}")


if __name__ == "__main__":
    main()
