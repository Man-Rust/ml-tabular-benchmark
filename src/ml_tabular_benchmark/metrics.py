import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_prob, threshold=0.5, fp_cost=1.0, fn_cost=5.0):
    """Evaluate probabilities at a chosen cutoff threshold."""
    # Convert risk scores (0.0 to 1.0) into 0/1 decisions using our cutoff dial
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * fp_cost + fn * fn_cost

    return {
        "threshold": threshold,
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "fp": int(fp),
        "fn": int(fn),
        "bank_cost": float(total_cost),
    }


def find_best_threshold(y_true, y_prob, fp_cost=1.0, fn_cost=5.0):
    """Test thresholds from 0.05 to 0.95 and pick the one with lowest bank cost."""
    best_threshold = 0.5
    best_cost = float("inf")

    for t in np.linspace(0.05, 0.95, 91):
        res = evaluate_predictions(y_true, y_prob, threshold=float(t), fp_cost=fp_cost, fn_cost=fn_cost)
        if res["bank_cost"] < best_cost:
            best_cost = res["bank_cost"]
            best_threshold = float(t)

    return best_threshold