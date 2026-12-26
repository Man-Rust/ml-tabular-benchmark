from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml_tabular_benchmark.data import (
    get_feature_columns,
    load_credit_data,
    make_stratified_split,
)
from ml_tabular_benchmark.metrics import evaluate_predictions, find_best_threshold
from ml_tabular_benchmark.pipeline import build_model_pipeline


def print_row(name, m):
    print(
        f"{name:<32} | Acc: {m['accuracy']:.3f} | Prec: {m['precision']:.3f} "
        f"| Rec: {m['recall']:.3f} | F1: {m['f1']:.3f} "
        f"| PR-AUC: {m['pr_auc']:.3f} | Cost: {m['bank_cost']:5.0f} (FP={m['fp']}, FN={m['fn']})"
    )


def main():
    X, y = load_credit_data()
    num_cols, cat_cols = get_feature_columns(X)
    X_train, X_test, y_train, y_test = make_stratified_split(X, y)

    # 1. Lazy Baseline: always predicts "0" (Safe)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_probs = dummy.predict_proba(X_test)[:, 1]
    dummy_metrics = evaluate_predictions(y_test, dummy_probs, threshold=0.5)

    # 2. Logistic Regression Pipeline (default 0.50 threshold)
    pipe = build_model_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)
    test_probs = pipe.predict_proba(X_test)[:, 1]
    default_metrics = evaluate_predictions(y_test, test_probs, threshold=0.5)

    # 3. Leak-free Threshold Tuning (tune ONLY on train CV, evaluate on untouched test!)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    best_t = find_best_threshold(y_train, oof_probs, fp_cost=1.0, fn_cost=5.0)
    tuned_metrics = evaluate_predictions(y_test, test_probs, threshold=best_t)

    print("\n=== German Credit Risk (Test Set = 200 Loans, 60 Actual Defaults) ===")
    print("Cost Rule: False Alarm (FP) = $1k | Missed Default (FN) = $5k\n")
    print_row("1. Lazy Dummy (always Safe)", dummy_metrics)
    print_row("2. LogReg (default t=0.50)", default_metrics)
    print_row(f"3. LogReg (tuned t={best_t:.2f})", tuned_metrics)


if __name__ == "__main__":
    main()