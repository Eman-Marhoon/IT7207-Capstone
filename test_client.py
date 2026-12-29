import numpy as np
import pandas as pd
from client import predict, predict_from_probabilities, preprocess_input


def assert_rejected(df):
    """The client must raise ValueError for this input."""
    try:
        preprocess_input(df)
    except ValueError as e:
        print("   rejected:", e)
        return
    raise AssertionError("Expected ValueError")


def test_valid_preprocessing():
    X = preprocess_input(pd.read_csv("example_inputs.csv"))
    assert X.shape == (3, 6), f"Expected (3, 6), got {X.shape}"


def test_missing_column_raises():
    assert_rejected(pd.read_csv("example_inputs.csv").drop(columns=["Torque_Nm"]))


def test_invalid_type_raises():
    df = pd.read_csv("example_inputs.csv")
    df.loc[0, "Type"] = "X"
    assert_rejected(df)


def test_text_value_raises():
    df = pd.read_csv("example_inputs.csv")
    df["Torque_Nm"] = ["abc", 46.3, 23.9]
    assert_rejected(df)


def test_infinity_raises():
    df = pd.read_csv("example_inputs.csv")
    df.loc[0, "Torque_Nm"] = np.inf
    assert_rejected(df)


def test_empty_value_raises():
    df = pd.read_csv("example_inputs.csv")
    df.loc[0, "Torque_Nm"] = np.nan
    assert_rejected(df)


def test_threshold_decision():
    preds = predict_from_probabilities([0.1, 0.49, 0.5, 0.85], threshold=0.5)
    assert preds == [0, 0, 1, 1], f"Unexpected predictions: {preds}"


def test_predict_returns_label_score_version():
    results = predict(pd.read_csv("example_inputs.csv"))
    assert len(results) == 3
    for r in results:
        assert r["prediction"] in (0, 1)
        assert 0 <= r["score"] <= 1
        assert r["model_version"] == "v2_depth6"


if __name__ == "__main__":
    tests = [
        test_valid_preprocessing,
        test_missing_column_raises,
        test_invalid_type_raises,
        test_text_value_raises,
        test_infinity_raises,
        test_empty_value_raises,
        test_threshold_decision,
        test_predict_returns_label_score_version,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print("All client tests passed successfully.")
