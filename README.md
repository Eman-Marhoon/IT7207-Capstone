# IT7207 Capstone — Predictive Maintenance (AWS SageMaker)

## Overview
Binary classification pipeline on `ai4i2020.csv` (10,000 rows, SHA-256 verified, no missing/duplicate rows) using 6 input features (`Type`, `Air_temperature_K`, `Process_temperature_K`, `Rotational_speed_rpm`, `Torque_Nm`, `Tool_wear_min`) to predict `Machine_failure`, excluding identifier and leakage columns.

## Data Split & Preprocessing
- Stratified split: **70% Train / 15% Validation / 15% Test** (`seed=42`).
- Categorical encoding (`L`, `M`, `H`) and `scale_pos_weight` computed from training data only to prevent leakage.
- Artifacts: `preprocessing_schema.json` and EDA plots (`eda_plots.png`).

## Modeling & Batch Inference
- Trained XGBoost (`binary:logistic`) in AWS Academy Sandbox (`us-east-1`): `v1_base` and `v2_depth6`.
- Evaluated `v2_depth6` on the held-out test set (1,500 rows) via **Batch Transform** (no persistent endpoint):
  - Baseline (all 0): Accuracy `0.9660`, F1 `0.0000`
  - `v2_depth6` (threshold `0.5`): Accuracy `0.9807`, Precision `0.6964`, Recall `0.7647`, F1 `0.7290`
  - Confusion Matrix: `TN=1432`, `FP=17`, `FN=12`, `TP=39`
- Saved outputs: `evaluation_summary.json` and `sample_audit.json`.

## Privacy Note
Sandbox bucket names, account IDs, and IAM role ARNs are redacted (`<SANDBOX_BUCKET>`, `<SAGEMAKER_EXECUTION_ROLE>`).
