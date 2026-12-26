import numpy as np

from ml_tabular_benchmark.metrics import evaluate_predictions, find_best_threshold


def test_evaluate_predictions_bank_cost_formula() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])  # 1 FP (idx 1), 1 FN (idx 2)
    res = evaluate_predictions(y_true, y_prob, threshold=0.5, fp_cost=1.0, fn_cost=5.0)
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["bank_cost"] == 6.0


def test_find_best_threshold_lowers_cutoff_when_fn_is_expensive() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.20, 0.35, 0.45, 0.30, 0.40, 0.60, 0.80])
    best_t = find_best_threshold(y_true, y_prob, fp_cost=1.0, fn_cost=5.0)
    assert best_t <= 0.35
