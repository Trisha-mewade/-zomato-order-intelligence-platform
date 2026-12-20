
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"

EXPECTED_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune",
]


def calculate_city_metrics(y_true, y_pred):
    """Calculate fairness metrics for one city."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total = len(y_true)

    selection_rate = (tp + fp) / total if total else np.nan
    tpr = tp / (tp + fn) if (tp + fn) else np.nan
    fpr = fp / (fp + tn) if (fp + tn) else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan

    return {
        "Orders": total,
        "Positive orders": int((y_true == 1).sum()),
        "Predicted high risk": tp + fp,
        "Selection rate": selection_rate,
        "TPR": tpr,
        "FPR": fpr,
        "Precision": precision,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def main():
    test = pd.read_csv(TEST_PATH)

    required_columns = {
        "city",
        "cancelled",
    }

    missing_columns = required_columns - set(test.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required test columns: {sorted(missing_columns)}"
        )

    if test["cancelled"].isna().any():
        raise ValueError("The cancellation target contains missing values.")

    if not set(test["cancelled"].unique()).issubset({0, 1}):
        raise ValueError("The cancellation target must contain only 0 and 1.")

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    threshold = float(threshold_data["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("The saved threshold must be between 0 and 1.")

    if not hasattr(model, "predict_proba"):
        raise TypeError("The cancellation model must support predict_proba.")

    class_values = list(model.classes_)

    if 1 not in class_values:
        raise ValueError("The cancellation model has no positive class 1.")

    positive_class_index = class_values.index(1)

    # Use the complete test data, including rows with missing weather.
    # The saved pipeline handles its own feature transformation and imputation.
    probabilities = model.predict_proba(test)[
        :, positive_class_index
    ]

    if np.isnan(probabilities).any():
        raise ValueError("Predicted probabilities contain NaN values.")

    predictions = (probabilities >= threshold).astype(int)

    evaluation = test[["city", "cancelled"]].copy()
    evaluation["predicted_cancelled"] = predictions

    if evaluation["city"].isna().any():
        raise ValueError("City values contain missing entries.")

    actual_cities = set(evaluation["city"].unique())

    if actual_cities != set(EXPECTED_CITIES):
        raise ValueError(
            "Unexpected city groups. "
            f"Expected {EXPECTED_CITIES}, found {sorted(actual_cities)}"
        )

    rows = []

    for city in EXPECTED_CITIES:
        city_data = evaluation[evaluation["city"] == city]

        metrics = calculate_city_metrics(
            city_data["cancelled"],
            city_data["predicted_cancelled"],
        )

        metrics["City"] = city
        rows.append(metrics)

    results = pd.DataFrame(rows).set_index("City")

    selection_rates = results["Selection rate"]
    true_positive_rates = results["TPR"]

    demographic_parity_difference = (
        selection_rates.max() - selection_rates.min()
    )

    equal_opportunity_difference = (
        true_positive_rates.max() - true_positive_rates.min()
    )

    selection_ratio = (
        selection_rates.min() / selection_rates.max()
        if selection_rates.max() > 0
        else np.nan
    )

    print("\nPART E - TASK 6: FAIRNESS EVALUATION")
    print("=" * 75)

    print(f"Test rows: {len(test)}")
    print(f"Saved cancellation threshold: {threshold:.4f}")
    print(f"Positive class: 1")
    print("\nCITY-WISE FAIRNESS METRICS")

    display_columns = [
        "Orders",
        "Positive orders",
        "Predicted high risk",
        "Selection rate",
        "TPR",
        "FPR",
        "Precision",
    ]

    print(
        results[display_columns].to_string(
            formatters={
                "Selection rate": "{:.4f}".format,
                "TPR": "{:.4f}".format,
                "FPR": "{:.4f}".format,
                "Precision": "{:.4f}".format,
            }
        )
    )

    print("\nOVERALL FAIRNESS MEASURES")
    print(
        "Demographic parity difference:",
        round(float(demographic_parity_difference), 4),
    )
    print(
        "Equal opportunity difference:",
        round(float(equal_opportunity_difference), 4),
    )
    print(
        "Selection ratio:",
        round(float(selection_ratio), 4)
        if not np.isnan(selection_ratio)
        else "Not defined",
    )

    if not np.isnan(selection_ratio):
        print(
            "Selection ratio below 0.80:",
            "YES" if selection_ratio < 0.80 else "NO",
        )

    print("\nINTERPRETATION NOTES")
    print(
        "Demographic parity difference is the gap between "
        "the highest and lowest city selection rates."
    )
    print(
        "Equal opportunity difference is the gap between "
        "the highest and lowest city true positive rates."
    )
    print(
        "Selection ratio compares the lowest city selection rate "
        "with the highest city selection rate."
    )
    print(
        "These measures describe differences between city groups. "
        "They do not prove that the model is fair or unfair by themselves."
    )

    print("\nFAIRNESS EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
