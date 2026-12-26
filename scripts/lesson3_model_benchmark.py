from pathlib import Path

from ml_tabular_benchmark.benchmark import plot_cv_benchmark, run_cv_benchmark
from ml_tabular_benchmark.data import (
    get_feature_columns,
    load_credit_data,
    make_stratified_split,
)


def main() -> None:
    X, y = load_credit_data()
    num_cols, cat_cols = get_feature_columns(X)

    # Lock the 20% test set away; compare all models strictly on 80% train via CV
    X_train, _, y_train, _ = make_stratified_split(X, y)

    results = run_cv_benchmark(X_train, y_train, num_cols, cat_cols, n_splits=5)

    print("\n=== 5-Fold Stratified CV Leaderboard (Train Set = 800 Loans) ===")
    print("Note: Test set (200 loans) remains completely untouched!\n")
    for _, r in results.iterrows():
        print(
            f"{r['model']:<22} | PR-AUC: {r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f} "
            f"| ROC-AUC: {r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f} "
            f"| F1: {r['f1_mean']:.3f} | Fold Cost: {r['cost_mean']:5.1f}"
        )

    chart_path = Path("reports/lesson3_cv_benchmark.png")
    plot_cv_benchmark(results, chart_path)
    print(f"\nSaved comparison chart -> {chart_path}")


if __name__ == "__main__":
    main()
