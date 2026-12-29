# IT7207 Capstone: Predictive Maintenance (AWS SageMaker)

## Overview
Binary classification on the AI4I 2020 Predictive Maintenance dataset (`ai4i2020.csv`, 10,000 rows, no missing or duplicate rows). The model classifies a machine reading as failure or no failure from six inputs: `Type`, `Air_temperature_K`, `Process_temperature_K`, `Rotational_speed_rpm`, `Torque_Nm` and `Tool_wear_min`. It does not forecast when a future failure will happen. Identifier and failure-mode columns are excluded to prevent target leakage.

## How to run
Python 3.11.5 was used for the local steps. No AWS account is needed for these commands:

```
pip install -r requirements.txt
python client.py
python test_client.py
python evaluate_models.py
```

- `client.py` checks the input, sends it to the saved model, and returns the prediction, the score and the model version. It rejects missing columns, unknown `Type` values, text, infinity and empty values.
- `test_client.py` runs 8 tests.
- `evaluate_models.py` compares the two models, shows sample cases, and checks the reloaded model against the saved predictions.

The notebook `capstone - GitHub.ipynb` contains the AWS steps (upload, training, Batch Transform). It needs a SageMaker environment and your own bucket name.

## Data split and preprocessing
- Stratified split: 70% train, 15% validation, 15% test (seed 42).
- `scale_pos_weight` (28.54) is computed from the training data only.

## Results

Validation set (1,500 rows, threshold 0.5), used to choose the model:

| Model | max_depth | Precision | Recall | F1 | TN | FP | FN | TP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `v1_base` | 4 | 0.5493 | 0.7647 | 0.6393 | 1417 | 32 | 12 | 39 |
| `v2_depth6` | 6 | 0.7037 | 0.7451 | 0.7238 | 1433 | 16 | 13 | 38 |

`v2_depth6` was selected: it has half the false alarms and a higher F1, but it misses one more failure than `v1_base`.

Test set (1,500 rows), scored with SageMaker Batch Transform:

| Model | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (all 0) | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 1449 | 0 | 51 | 0 |
| `v2_depth6` | 0.9807 | 0.6964 | 0.7647 | 0.7290 | 1432 | 17 | 12 | 39 |

The model output is a score between 0 and 1. It is not a calibrated probability.

## Files
| File | Content |
| :--- | :--- |
| `model.tar.gz` | Selected model, `v2_depth6` |
| `model_v1.tar.gz` | Comparison model, `v1_base` |
| `preprocessing_schema.json` | Feature order, encoding, threshold, model version and model file hash |
| `data_dictionary.md` | Description of each column |
| `example_inputs.csv` | Three example rows |
| `test_predictions.csv` | Saved Batch Transform scores for the test set |
| `evaluation_summary.json` | Test metrics and job durations |
| `validation_comparison.json` | Validation metrics for both models |
| `sample_audit.json` | 6 correct and 4 misclassified test cases |

The notebook writes first versions of `preprocessing_schema.json` and `sample_audit.json`. The files in this repository are the final versions.

## Data source
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/601

## Privacy note
Sandbox bucket names, account IDs and IAM role ARNs are redacted (`<SANDBOX_BUCKET>`).
