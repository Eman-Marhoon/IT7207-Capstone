import os, sys
print("CWD:", os.getcwd())
print("Files:", os.listdir("."))
sys.path.insert(0, os.getcwd())
import json
import numpy as np
import pandas as pd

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
    if not set(out["Type"].unique()).issubset(type_map.keys()):
        bad = set(out["Type"].unique()) - set(type_map.keys())
        raise ValueError(f"Invalid Type values: {bad}. Expected one of {list(type_map.keys())}")

    out["Type"] = out["Type"].map(type_map).astype(np.float32)
    for col in expected_cols:
        if col != "Type":
            out[col] = out[col].astype(np.float32)
    return out.to_numpy(dtype=np.float32)

def predict_from_probabilities(probs, threshold=None) -> list:
    """Convert raw probabilities into binary failure predictions."""
    thr = SCHEMA["classification_threshold"] if threshold is None else threshold
    return [int(p >= thr) for p in probs]

if __name__ == "__main__":
    sample_df = pd.read_csv("example_inputs.csv")
    encoded = preprocess_input(sample_df)
    print(f"Successfully validated and encoded {encoded.shape[0]} rows with {encoded.shape[1]} features.")
