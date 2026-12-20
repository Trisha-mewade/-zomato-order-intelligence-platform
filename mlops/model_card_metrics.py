
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    average_precision_score,
    precision_score,
    recall_score
)


ROOT = Path(__file__).resolve().parent.parent

TEST_PATH = ROOT / "data" / "test.csv"
ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"


def load_project_files():
    test = pd.read_csv(TEST_PATH)

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold_data = json.load(file)

    threshold = float(threshold_data["threshold"])

    return test, eta_model, cancel_model, threshold


def calculate_metrics(data, eta_predictions, cancel_probabilities, threshold):
    actual_eta = data["delivery_time_min"].to_numpy()
    actual_cancel = data["cancelled"].astype(int).to_numpy()

    predicted_cancel = (cancel_probabilities >= threshold).astype(int)

    eta_rmse = np.sqrt(
        mean_squared_error(actual_eta, eta_predictions)
    )

    eta_mae = mean_absolute_error(actual_eta, eta_predictions)

    eta_r2 = (
        r2_score(actual_eta, eta_predictions)
        if len(data) >= 2 and np.unique(actual_eta).size > 1
        else np.nan
    )

    pr_auc = (
        average_precision_score(actual_cancel, cancel_probabilities)
        if np.sum(actual_cancel == 1) > 0
        else np.nan
    )

    precision = precision_score(
        actual_cancel, predicted_cancel, zero_division=0
    )

    recall = recall_score(
        actual_cancel, predicted_cancel, zero_division=0
    )

    return {
        "Orders": len(data),
        "Positive cancellations": int(np.sum(actual_cancel == 1)),
        "ETA RMSE": eta_rmse,
        "ETA MAE": eta_mae,
        "ETA R2": eta_r2,
        "Cancel PR-AUC": pr_auc,
        "Cancel precision": precision,
        "Cancel recall": recall
    }


def main():
    print("PART E - TASK 6: MODEL CARD METRICS")
    print("Loading saved pipelines and test data...")

    test, eta_model, cancel_model, threshold = load_project_files()

    if eta_model.steps[0][0] != "features":
        raise AssertionError("ETA pipeline does not start with features.")

    if cancel_model.steps[0][0] != "features":
        raise AssertionError("Cancellation pipeline does not start with features.")

    print("PASS: Both pipelines use their saved feature-processing step.")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation threshold: {threshold:.4f}")

    # Use the saved pipelines directly. No fitting or retraining.
    eta_predictions = eta_model.predict(test)
    cancel_probabilities = cancel_model.predict_proba(test)[:, 1]

    if not np.isfinite(eta_predictions).all():
        raise AssertionError("ETA predictions contain non-finite values.")

    if not np.isfinite(cancel_probabilities).all():
        raise AssertionError("Cancellation probabilities contain non-finite values.")

    overall = calculate_metrics(
        test, eta_predictions, cancel_probabilities, threshold
    )

    print("\nOVERALL TEST METRICS")
    print(pd.DataFrame([overall]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Evaluate separately by city and weather.
    for column in ["city", "weather"]:
        print(f"\nMETRICS BY {column.upper()}")

        rows = []

        for group_name, group in test.groupby(column, dropna=False):
            positions = group.index.to_numpy()

            # Test rows retain their original DataFrame index.
            result = calculate_metrics(
                group,
                eta_predictions[positions],
                cancel_probabilities[positions],
                threshold
            )

            result[column] = (
                "Missing" if pd.isna(group_name) else str(group_name)
            )

            rows.append(result)

        result_table = pd.DataFrame(rows)

        display_columns = [
            column,
            "Orders",
            "Positive cancellations",
            "ETA RMSE",
            "ETA MAE",
            "ETA R2",
            "Cancel PR-AUC",
            "Cancel precision",
            "Cancel recall"
        ]

        print(
            result_table[display_columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

    print("\nALL MODEL CARD METRIC CALCULATIONS COMPLETED.")
    print("No model was retrained or modified.")


if __name__ == "__main__":
    main()
