# ML Tabular Benchmark — Leakage-Free Credit Risk Modeling

An end-to-end, production-style classical ML benchmark on the **German Credit Risk** dataset (`OpenML ID 31`, `1,000` loans, `20` mixed numerical/categorical features, `30%` default rate). Designed to demonstrate leakage-free preprocessing, cost-sensitive evaluation, Bayesian hyperparameter optimization, probability calibration, and SHAP explainability.

---

## Key Engineering Standards
- **Zero Data Leakage:** All imputation, scaling, and one-hot encoding live inside `ColumnTransformer` + `Pipeline`, verified by automated `pytest` leakage and unseen-category crash tests.
- **Cost-Sensitive Evaluation:** Evaluates models on **PR-AUC**, **ROC-AUC**, and realistic banking cost (`False Alarm = $1k`, `Missed Default = $5k`), showing why raw accuracy (`70%` on a dummy classifier) fails on imbalanced risk problems.
- **Strict Test Vault:** Model selection, Optuna tuning, Platt calibration, and threshold optimization run exclusively inside **5-Fold Stratified CV** on the 80% training split; the 20% test set (`200` loans) is evaluated once at the end.

---

## 1. 5-Fold Stratified CV Leaderboard (800 Training Loans)

| Model Family | PR-AUC (mean ± std) | ROC-AUC (mean ± std) | F1 | Mean Fold Cost |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Optuna Tuned, 25 trials)** | **`0.637`** | — | — | — |
| **Random Forest (balanced)** | `0.635 ± 0.076` | `0.794 ± 0.041` | `0.599` | `106.0` |
| **XGBoost (default)** | `0.613 ± 0.063` | **`0.796 ± 0.040`** | **`0.610`** | **`103.0`** |
| **LightGBM (default)** | `0.608 ± 0.071` | `0.788 ± 0.045` | `0.591` | `116.2` |
| **Logistic Regression (unbalanced)** | `0.594 ± 0.070` | `0.771 ± 0.053` | `0.494` | `150.8` |
| **Logistic Regression (balanced)** | `0.589 ± 0.069` | `0.769 ± 0.053` | `0.570` | `111.8` |

![5-Fold CV Benchmark](reports/lesson3_cv_benchmark.png)

---

## 2. Calibration, Cost-Optimal Thresholding & Final Test Vault (200 Untouched Loans)

Class-weighted boosting inflates raw default probabilities. Applying **Sigmoid Platt Scaling** (`CalibratedClassifierCV`) inside training CV improved the Test **Brier Score** from `0.1733` to **`0.1637`**, enabling direct use of the theoretical Bayes-optimal threshold ($t^* = \frac{1}{1+5} \approx 0.17$):

| Model / Decision Rule | PR-AUC | ROC-AUC | Recall | F1 | Bank Cost ($k) | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lazy Dummy (always Safe — 70% Acc) | `0.300` | `0.500` | `0.000` | `0.000` | `300` | `0 / 60` |
| Tuned XGBoost (raw, `t=0.50`) | **`0.645`** | **`0.790`** | `0.650` | **`0.600`** | `136` | `31 / 21` |
| Calibrated XGBoost (`t=0.50`) | `0.641` | `0.785` | `0.433` | `0.515` | `185` | `15 / 34` |
| **Calibrated XGBoost (Bayes `t=0.17`)** | `0.641` | `0.785` | **`0.900`** | `0.574` | **`104`** | `74 / 6` |
| Calibrated XGBoost (CV-tuned `t=0.22`) | `0.641` | `0.785` | `0.833` | `0.578` | `113` | `63 / 10` |

![Probability Calibration Curve](reports/lesson4_calibration_curve.png)

---

## 3. Model Explainability (SHAP)

TreeSHAP on the held-out test set confirms primary risk drivers (`duration`, overdrawn `checking_status_<0`, `credit_amount`, low `savings_status_<100`, `<1yr` employment) while surfacing dataset-specific behavior (`checking_status_no checking` correlating with lower historical defaults in this cohort).

![SHAP Summary Plot](reports/lesson4_shap_summary.png)

---

## Quickstart (`uv` + Python 3.12)

```bash
# Install exact locked environment
uv sync

# Run unit, leakage, and SHAP smoke tests + linter
uv run pytest -v
uv run ruff check src tests scripts

# Reproduce all experiments
uv run python scripts/lesson2_accuracy_trap.py
uv run python scripts/lesson3_model_benchmark.py
uv run python scripts/lesson4_tune_calibrate_explain.py
```
