<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# Credit Card Fraud Prediction (Multi-Model Ensemble & Structural Low-Risk Calibration)

Standalone solution for **Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)**, implementing high-imbalance risk-modeling feature engineering, a multi-architecture 5-fold cross-validation ensemble, and localized rank refinement for low-risk subgroups, evaluated by **ROC-AUC**.

---

## Competition Results & Validation Performance

| Stage / Submission Config | Local 5-Fold OOF AUC | Public LB | Private LB | Final Rank |
|---|---|---|---|---|
| 5-Fold CV Core Framework (Sub `59096855`) | **0.95287072** | **0.95320** | **0.94959** | — |
| Full Higher-Order Ensemble Peak | — | **0.95819** | **0.94263** | **65 / 3,769 (Top 1.7%)** |

---

## Core Techniques & Engineering Design

1. **Behavioral Interaction Features & Pairwise Target Encoding (`src/train_fraud.py`)**:
   - Constructs domain-driven transaction velocity and amount behavioral ratios: hourly travel speed (`distance_from_home_km / hours_since_last_txn`), single-transaction balance ratio (`amount_usd / account_balance_usd`), merchant risk-velocity interaction (`merchant_risk_score * velocity_score`), and cumulative risk-flag counts;
   - Applies leak-free Out-of-Fold Target Encoding to high-frequency single columns and higher-order pairwise key combinations, controlling cardinality explosion while preserving interaction signals;
   - Co-trains five heterogeneous learners—**LightGBM (FE / Raw)**, **XGBoost**, **CatBoost**, and **HistGradientBoosting**—on identical fold splits, exporting aligned OOF and test prediction vectors.
2. **Structural Ultra-Low-Risk Region Isolation & Order-Preserving Refinement (`src/adjust_low_risk.py`)**:
   - Isolates a high-confidence safe subgroup and an extended low-risk partition within the strict zero-anomaly intersection (`cvv_retry_count == 0`, `prior_disputes == 0`, and all 8 security flags false);
   - Applies constrained order-preserving downward shifts in logit space, significantly purifying the ultra-low-risk ranking tail.
3. **Robust Percentile-Rank Blending (`src/make_submission.py`)**:
   - Normalizes predictions from distinct GBDT architectures to percentile ranks prior to weighted averaging, avoiding raw probability scale discrepancies across tree families.
4. **Sequential ID Drift Audit & Paired DeLong Testing (`src/audit_fraud_id_signal.py`, `src/evaluate_fraud_repeated_cv.py`)**:
   - Audits transaction ID temporal autocorrelation and periodic FFT spectra to rule out leakage artifacts; applies **Paired DeLong ROC-AUC tests** to rigorously verify the 90% lower confidence bound of multi-seed improvements.

---

## Repository Structure

```text
predicting-credit-card-fraud/
├── src/
│   ├── train_fraud.py                # 5-fold feature engineering, pairwise target encoding & multi-architecture training/export
│   ├── adjust_low_risk.py            # Zero/low-risk subgroup identification & order-preserving calibration
│   ├── make_submission.py            # Percentile-rank multi-model blending submission script
│   ├── audit_fraud_id_signal.py      # Temporal autocorrelation, FFT spectrum & forward-split leakage audit
│   └── evaluate_fraud_repeated_cv.py # Repeated CV & Paired DeLong significance evaluation
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Train each base model separately (exports OOF and test probabilities to outputs/)
python src/train_fraud.py --model lgbm_fe --data data --out outputs --threads 16
python src/train_fraud.py --model cat_fe  --data data --out outputs --threads 16
python src/train_fraud.py --model xgb_fe  --data data --out outputs --threads 16

# 2. Generate baseline submission via percentile-rank weighted blending
python src/make_submission.py --data data --output outputs/submission.csv     outputs/lgbm_fe_test.npy outputs/cat_fe_test.npy outputs/xgb_fe_test.npy

# 3. Apply structural low-risk localized calibration
python src/adjust_low_risk.py --data data --submission outputs/submission.csv     --output outputs/submission_calibrated.csv
```
