"""Extra checks on the saved models. No AWS needed.

1. Compare v1_base and v2_depth6 on the validation set.
2. Show 6 correct cases (3 failures, 3 healthy) and 4 errors from the test set.
3. Compare 6 saved Batch Transform scores with the reloaded model.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from client import SCHEMA, load_model, preprocess_input

THRESHOLD = SCHEMA["classification_threshold"]

# Same cleaning and same 70/15/15 split (seed 42) as the notebook
df = pd.read_csv("ai4i2020.csv").rename(columns={
    "Air temperature [K]": "Air_temperature_K",
    "Process temperature [K]": "Process_temperature_K",
    "Rotational speed [rpm]": "Rotational_speed_rpm",
    "Torque [Nm]": "Torque_Nm",
    "Tool wear [min]": "Tool_wear_min",
    "Machine failure": "Machine_failure",
})
X, y = df[SCHEMA["feature_order"]], df["Machine_failure"]
_, X_temp, _, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

model_v1 = load_model("model_v1.tar.gz")
model_v2 = load_model("model.tar.gz")


def score(model, rows):
    return model.predict(xgb.DMatrix(preprocess_input(rows)))


print("=== 1. Validation comparison (1,500 rows, threshold 0.5) ===")
comparison = []
for name, depth, model in [("v1_base", 4, model_v1), ("v2_depth6", 6, model_v2)]:
    pred = (score(model, X_val) >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    comparison.append({
        "model": name, "max_depth": depth,
        "precision": round(float(precision_score(y_val, pred)), 4),
        "recall": round(float(recall_score(y_val, pred)), 4),
        "f1": round(float(f1_score(y_val, pred)), 4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    })
print(pd.DataFrame(comparison).to_string(index=False))
with open("validation_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

test = X_test.reset_index(drop=True)
test["actual"] = y_test.to_numpy()
test["score"] = score(model_v2, X_test)
test["pred"] = (test["score"] >= THRESHOLD).astype(int)
correct = test[test["actual"] == test["pred"]]
six = pd.concat([correct[correct["actual"] == 1].head(3), correct[correct["actual"] == 0].head(3)])
errors = test[test["actual"] != test["pred"]].head(4)
cols = ["Type", "Rotational_speed_rpm", "Torque_Nm", "Tool_wear_min", "actual", "score", "pred"]

print("\n=== 2a. Six correct test cases (3 failures, 3 healthy) ===")
print(six[cols].to_string())
print("\n=== 2b. Four misclassified test cases ===")
print(errors[cols].to_string())


def records(rows):
    return [{"test_row": int(i), **r} for i, r in zip(rows.index, rows[cols].to_dict("records"))]


with open("sample_audit.json", "w") as f:
    json.dump({"correct": records(six), "errors": records(errors)}, f, indent=2)

print("\n=== 3. Saved Batch Transform scores vs reloaded model ===")
saved = np.loadtxt("test_predictions.csv")
check = pd.DataFrame({"saved_score": saved[six.index], "reloaded_score": six["score"]}, index=six.index)
check["saved_pred"] = (check["saved_score"] >= THRESHOLD).astype(int)
check["reloaded_pred"] = six["pred"]
check["match"] = np.isclose(check["saved_score"], check["reloaded_score"], rtol=0, atol=1e-6)
print(check.to_string())
all_match = np.isclose(saved, test["score"], rtol=0, atol=1e-6)
print(f"All test rows matching: {all_match.sum()} of {len(saved)}")
