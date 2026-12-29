"""Client for the machine-failure model.

Checks the input, sends it to the saved model (model.tar.gz), and returns
the prediction, the score and the model version.
"""
import hashlib
import json
import tarfile

import numpy as np
import pandas as pd
import xgboost as xgb

SCHEMA_PATH = "preprocessing_schema.json"

with open(SCHEMA_PATH, "r") as f:
    SCHEMA = json.load(f)


def preprocess_input(df: pd.DataFrame) -> np.ndarray:
    """Validate and encode raw input rows using the saved schema."""
    expected_cols = SCHEMA["feature_order"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[expected_cols].copy()
    type_map = SCHEMA["type_mapping"]
    bad = [t for t in out["Type"].unique() if t not in type_map]
    if bad:
        raise ValueError(f"Invalid Type values: {bad}. Expected one of {list(type_map)}")
    out["Type"] = out["Type"].map(type_map)

    for col in expected_cols:
        try:
            out[col] = out[col].astype(np.float32)
        except (ValueError, TypeError):
            raise ValueError(f"Column {col} must contain numbers only") from None
        # Reject infinity and empty values (NaN)
        if not np.isfinite(out[col]).all():
            raise ValueError(f"Column {col} contains infinity or empty values")

    return out.to_numpy(dtype=np.float32)


def predict_from_probabilities(probs, threshold=None) -> list:
    """Convert raw scores into binary failure predictions."""
    thr = SCHEMA["classification_threshold"] if threshold is None else threshold
    return [int(p >= thr) for p in probs]


def load_model(path: str) -> xgb.Booster:
    """Load the XGBoost model stored inside a SageMaker model.tar.gz file."""
    with tarfile.open(path, "r:gz") as tar:
        raw = tar.extractfile("xgboost-model").read()
    booster = xgb.Booster()
    booster.load_model(bytearray(raw))
    return booster


def predict(df: pd.DataFrame) -> list:
    """Validate rows, send them to the selected model, return the results."""
    features = preprocess_input(df)

    # Make sure the file is really the version named in the schema
    with open(SCHEMA["model_file"], "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SCHEMA["model_sha256"]:
            raise ValueError(f"{SCHEMA['model_file']} is not {SCHEMA['model_version']}")

    scores = load_model(SCHEMA["model_file"]).predict(xgb.DMatrix(features))
    labels = predict_from_probabilities(scores)
    return [
        {"prediction": label, "score": float(score), "model_version": SCHEMA["model_version"]}
        for label, score in zip(labels, scores)
    ]


if __name__ == "__main__":
    for result in predict(pd.read_csv("example_inputs.csv")):
        print(result)
