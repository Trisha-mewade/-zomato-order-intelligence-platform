
from pathlib import Path
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import mean_squared_error, average_precision_score

from src.features import NUMERIC_FEATURES, CATEGORICAL_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

ETA_MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"

EXPECTED_RAW_FEATURE_COUNT = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
EXPECTED_ENCODED_FEATURE_COUNT = 30
MINIMUM_MINOR_CLASS_SHARE = 0.05
MINIMUM_ETA_IMPROVEMENT = 0.30


def load_project_files():
    """Load the existing datasets and fitted pipelines."""

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_data = json.load(file)

    threshold = float(threshold_data["threshold"])

    return train, test, eta_pipeline, cancel_pipeline, threshold


def get_raw_feature_columns(pipeline):
    """Get the raw feature columns selected by the saved preprocessor."""

    preprocessor = pipeline.named_steps["preprocessor"]

    columns = []

    for name, transformer, selected_columns in preprocessor.transformers_:
        if name != "remainder":
            columns.extend(list(selected_columns))

    return columns


def contains_missing_values(transformed_data):
    """Check whether transformed model inputs contain NaN values."""

    if sparse.issparse(transformed_data):
        return bool(np.isnan(transformed_data.data).any())

    return bool(np.isnan(np.asarray(transformed_data)).any())


def data_quality_gate(train, eta_pipeline, cancel_pipeline,
                      simulate_failure=False):
    """Check training data quality and preprocessing requirements."""

    reasons = []
    expected_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    # Check that the cancellation target is binary and complete.
    if train["cancelled"].isna().any():
        reasons.append("Cancellation target contains missing values.")

    target_values = set(train["cancelled"].dropna().unique())

    if target_values != {0, 1}:
        reasons.append(
            f"Cancellation target must contain both 0 and 1. Found: "
            f"{sorted(target_values)}"
        )

    # Check the minority class share.
    class_shares = train["cancelled"].value_counts(normalize=True)

    if len(class_shares) == 2:
        minority_share = float(class_shares.min())

        if minority_share < MINIMUM_MINOR_CLASS_SHARE:
            reasons.append(
                f"Minority class share is {minority_share:.4%}, "
                f"below the required {MINIMUM_MINOR_CLASS_SHARE:.0%}."
            )
    else:
        reasons.append("Could not calculate the minority class share.")

    for model_name, pipeline in [
        ("ETA", eta_pipeline),
        ("Cancellation", cancel_pipeline)
    ]:
        # Confirm feature engineering is the first pipeline step.
        if pipeline.steps[0][0] != "features":
            reasons.append(
                f"{model_name}: feature engineering is not the first "
                f"pipeline step."
            )
            continue

        raw_columns = get_raw_feature_columns(pipeline)

        # Check the expected raw feature count and names.
        if len(raw_columns) != EXPECTED_RAW_FEATURE_COUNT:
            reasons.append(
                f"{model_name}: expected {EXPECTED_RAW_FEATURE_COUNT} "
                f"raw features, found {len(raw_columns)}."
            )

        if set(raw_columns) != set(expected_features):
            reasons.append(
                f"{model_name}: preprocessor feature columns do not "
                f"match src/features.py."
            )

        # Check the encoded feature count.
        encoded_count = pipeline.named_steps["model"].n_features_in_

        if encoded_count != EXPECTED_ENCODED_FEATURE_COUNT:
            reasons.append(
                f"{model_name}: expected {EXPECTED_ENCODED_FEATURE_COUNT} "
                f"encoded features, found {encoded_count}."
            )

        # Apply the saved feature-engineering step.
        engineered = pipeline.named_steps["features"].transform(train)

        # This option is only for demonstrating a failed gate.
        # It changes an in-memory copy, not the original dataset.
        if simulate_failure and model_name == "ETA":
            engineered = engineered.copy()
            engineered["items"] = 1

        # Check for constant raw model features.
        constant_features = [
            column
            for column in raw_columns
            if engineered[column].nunique(dropna=True) <= 1
        ]

        if constant_features:
            reasons.append(
                f"{model_name}: constant feature(s) detected: "
                f"{constant_features}."
            )

        # Check that the saved preprocessing pipeline removes missing values.
        transformed = pipeline[:-1].transform(train)

        if contains_missing_values(transformed):
            reasons.append(
                f"{model_name}: missing values remain after preprocessing."
            )

    return reasons


def model_performance_gate(train, test, eta_pipeline,
                           cancel_pipeline):
    """Check the final models against the required test metrics."""

    reasons = []

    # ETA regression check.
    y_train_eta = train["delivery_time_min"]
    y_test_eta = test["delivery_time_min"]

    eta_predictions = eta_pipeline.predict(test)

    baseline_prediction = np.full(
        len(y_test_eta),
        y_train_eta.mean()
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test_eta, baseline_prediction)
    )

    eta_rmse = np.sqrt(
        mean_squared_error(y_test_eta, eta_predictions)
    )

    required_eta_rmse = baseline_rmse * (
        1 - MINIMUM_ETA_IMPROVEMENT
    )

    print("\nETA MODEL PERFORMANCE")
    print(f"Baseline test RMSE: {baseline_rmse:.4f}")
    print(f"Final test RMSE:    {eta_rmse:.4f}")
    print(f"Required maximum:   {required_eta_rmse:.4f}")

    if eta_rmse > required_eta_rmse:
        reasons.append(
            f"ETA RMSE {eta_rmse:.4f} does not meet the required "
            f"30% improvement over baseline."
        )

    # Cancellation classification check.
    y_test_cancel = test["cancelled"]

    cancel_probabilities = cancel_pipeline.predict_proba(test)

    classes = list(cancel_pipeline.named_steps["model"].classes_)

    if 1 not in classes:
        reasons.append(
            "Cancellation model does not contain positive class 1."
        )
        cancel_pr_auc = float("nan")
    else:
        positive_class_index = classes.index(1)
        positive_probabilities = cancel_probabilities[
            :, positive_class_index
        ]

        if np.isnan(positive_probabilities).any():
            reasons.append(
                "Cancellation model produced NaN probabilities."
            )
            cancel_pr_auc = float("nan")
        else:
            cancel_pr_auc = average_precision_score(
                y_test_cancel,
                positive_probabilities
            )

            positive_rate = float(y_test_cancel.mean())
            required_pr_auc = 2 * positive_rate

            print("\nCANCELLATION MODEL PERFORMANCE")
            print(f"Test positive rate:       {positive_rate:.4f}")
            print(f"Test PR-AUC (average precision): {cancel_pr_auc:.4f}")
            print(f"Required minimum:         {required_pr_auc:.4f}")

            if cancel_pr_auc < required_pr_auc:
                reasons.append(
                    f"Cancellation PR-AUC {cancel_pr_auc:.4f} is below "
                    f"twice the test positive rate ({required_pr_auc:.4f})."
                )

    return reasons


def output_validity_gate(test, eta_pipeline, cancel_pipeline, threshold):
    """Check whether model outputs meet the required output rules."""

    reasons = []

    eta_predictions = eta_pipeline.predict(test)

    if not np.all(eta_predictions > 0):
        reasons.append(
            "ETA model produced zero or negative delivery-time predictions."
        )

    probabilities = cancel_pipeline.predict_proba(test)
    classes = list(cancel_pipeline.named_steps["model"].classes_)

    if 1 not in classes:
        reasons.append(
            "Cancellation model does not contain positive class 1."
        )
    else:
        positive_class_index = classes.index(1)
        positive_probabilities = probabilities[:, positive_class_index]

        if np.isnan(positive_probabilities).any():
            reasons.append(
                "Cancellation probabilities contain NaN values."
            )
        else:
            predicted_labels = (
                positive_probabilities >= threshold
            ).astype(int)

            valid_labels = set(np.unique(predicted_labels))

            if not valid_labels.issubset({0, 1}):
                reasons.append(
                    f"Cancellation predictions contain invalid labels: "
                    f"{valid_labels}."
                )

    return reasons


def print_gate(name, reasons):
    """Print a gate result and its reasons."""

    if reasons:
        print(f"\n[{name}] FAIL")

        for reason in reasons:
            print(f"- {reason}")

        return False

    print(f"\n[{name}] PASS")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Run Part E release gates."
    )

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Simulate a constant feature to verify gate failure."
    )

    args = parser.parse_args()

    train, test, eta_pipeline, cancel_pipeline, threshold = (
        load_project_files()
    )

    print("=" * 55)
    print("PART E - TASK 3: RELEASE GATES")
    print("=" * 55)

    if args.simulate_failure:
        print(
            "\nSIMULATION: An in-memory copy of the ETA feature "
            "data will contain a constant feature."
        )

    data_reasons = data_quality_gate(
        train,
        eta_pipeline,
        cancel_pipeline,
        simulate_failure=args.simulate_failure
    )

    model_reasons = model_performance_gate(
        train,
        test,
        eta_pipeline,
        cancel_pipeline
    )

    output_reasons = output_validity_gate(
        test,
        eta_pipeline,
        cancel_pipeline,
        threshold
    )

    data_pass = print_gate("DATA QUALITY GATE", data_reasons)
    model_pass = print_gate("MODEL PERFORMANCE GATE", model_reasons)
    output_pass = print_gate("OUTPUT VALIDITY GATE", output_reasons)

    print("\n" + "=" * 55)

    if data_pass and model_pass and output_pass:
        print("OVERALL RESULT: PASS")
        print("All three release gates passed.")
        return 0

    print("OVERALL RESULT: FAIL")
    print("One or more release gates failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
