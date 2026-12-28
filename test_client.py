import pandas as pd
from client import preprocess_input, predict_from_probabilities

def test_valid_preprocessing():
    df = pd.read_csv("example_inputs.csv")
    X = preprocess_input(df)
    assert X.shape == (3, 6), f"Expected (3, 6), got {X.shape}"
    print("[PASS] test_valid_preprocessing")

def test_missing_column_raises():
    df = pd.read_csv("example_inputs.csv").drop(columns=["Torque_Nm"])
    try:
        preprocess_input(df)
        assert False, "Expected ValueError for missing column"
    except ValueError:
        print("[PASS] test_missing_column_raises")

def test_invalid_type_raises():
    df = pd.read_csv("example_inputs.csv")
    df.loc[0, "Type"] = "X"
    try:
        preprocess_input(df)
        assert False, "Expected ValueError for invalid Type"
    except ValueError:
        print("[PASS] test_invalid_type_raises")

def test_threshold_decision():
    preds = predict_from_probabilities([0.1, 0.49, 0.5, 0.85], threshold=0.5)
    assert preds == [0, 0, 1, 1], f"Unexpected predictions: {preds}"
    print("[PASS] test_threshold_decision")

if __name__ == "__main__":
    test_valid_preprocessing()
    test_missing_column_raises()
    test_invalid_type_raises()
    test_threshold_decision()
    print("All client tests passed successfully.")
