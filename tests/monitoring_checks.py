from pathlib import Path
import json

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import (
    app,
    PREDICTION_LOG_PATH
)

from mlops.monitoring import metrics


# ---------------------------------------------------------
# 1. PROJECT PATHS AND REQUIRED COLUMNS
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_DATA_PATH = ROOT_DIR / "data" / "test.csv"

REQUIRED_COLUMNS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
    "is_value_outlier"
]


# ---------------------------------------------------------
# 2. CONVERT DATA INTO JSON-SAFE VALUES
# ---------------------------------------------------------

def make_json_safe(record):

    safe_record = {}

    for key, value in record.items():

        if pd.isna(value):
            safe_record[key] = None

        elif isinstance(value, np.generic):
            safe_record[key] = value.item()

        else:
            safe_record[key] = value

    return safe_record


# ---------------------------------------------------------
# 3. LOAD VALID TEST ROWS
# ---------------------------------------------------------

def load_valid_test_rows():

    test_data = pd.read_csv(
        TEST_DATA_PATH
    )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in test_data.columns
    ]

    assert not missing_columns, (
        f"Missing columns: {missing_columns}"
    )

    valid_data = test_data.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    valid_data = valid_data[
        valid_data["weather"].isin(
            ["clear", "rain", "heavy_rain"]
        )
    ]

    assert len(valid_data) >= 5

    return valid_data.head(5)


# ---------------------------------------------------------
# 4. COUNT EXISTING LOG LINES
# ---------------------------------------------------------

def count_existing_log_lines():

    if not PREDICTION_LOG_PATH.exists():
        return 0

    with open(
        PREDICTION_LOG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return sum(1 for _ in file)


# ---------------------------------------------------------
# 5. CHECK LOG PRIVACY
# ---------------------------------------------------------

def collect_keys(data):

    keys = set()

    if isinstance(data, dict):

        for key, value in data.items():

            keys.add(key)

            keys.update(
                collect_keys(value)
            )

    elif isinstance(data, list):

        for value in data:

            keys.update(
                collect_keys(value)
            )

    return keys


def verify_log_privacy(entries):

    forbidden_keys = {
        "customer_id",
        "order_id",
        "restaurant_id",
        "order_ts",
        "city",
        "question",
        "request",
        "request_body",
        "api_key",
        "token",
        "email",
        "phone"
    }

    required_keys = {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "latency_ms"
    }

    for entry in entries:

        assert required_keys.issubset(
            entry.keys()
        )

        all_keys = collect_keys(entry)

        assert not (
            all_keys & forbidden_keys
        ), (
            f"Sensitive fields found in log: "
            f"{all_keys & forbidden_keys}"
        )

        assert entry["timestamp"]
        assert entry["model_version"]

        assert entry["endpoint"] in {
            "/predict/eta",
            "/predict/cancel-risk"
        }

        assert entry["latency_ms"] >= 0

    print(
        "PASS: Required log fields are present."
    )

    print(
        "PASS: No request bodies or personal-data fields "
        "were found in the log entries."
    )


# ---------------------------------------------------------
# 6. RUN 200 SIMULATED PREDICTION REQUESTS
# ---------------------------------------------------------

def run_monitoring_checks():

    print("\n" + "=" * 65)
    print("PART E - TASK 4: MONITORING VERIFICATION")
    print("=" * 65)

    valid_rows = load_valid_test_rows()

    # Start a fresh in-memory monitoring test.
    metrics.reset()

    # Preserve earlier log entries.
    previous_log_count = count_existing_log_lines()

    flagged_results = []

    with TestClient(app) as client:

        for index in range(100):

            row = valid_rows.iloc[
                index % len(valid_rows)
            ]

            payload = make_json_safe(
                row.to_dict()
            )

            # Request 1: ETA prediction.
            eta_response = client.post(
                "/predict/eta",
                json=payload
            )

            assert eta_response.status_code == 200, (
                f"ETA request failed: {eta_response.text}"
            )

            assert (
                eta_response.json()["eta_minutes"] > 0
            )

            # Request 2: Cancellation prediction.
            cancel_response = client.post(
                "/predict/cancel-risk",
                json=payload
            )

            assert cancel_response.status_code == 200, (
                "Cancellation request failed: "
                f"{cancel_response.text}"
            )

            cancel_result = cancel_response.json()

            assert 0 <= cancel_result[
                "cancel_probability"
            ] <= 1

            flagged_results.append(
                cancel_result["flagged"]
            )

    print(
        "PASS: 100 ETA requests completed."
    )

    print(
        "PASS: 100 cancellation-risk requests completed."
    )

    print(
        "PASS: 200 simulated requests completed successfully."
    )

    # -----------------------------------------------------
    # 7. VERIFY MONITORING METRICS
    # -----------------------------------------------------

    results = metrics.snapshot()

    assert results["total_predictions"] == 200

    assert results["total_errors"] == 0

    assert results[
        "cancel_risk_observations"
    ] == 100

    expected_flag_share = (
        sum(flagged_results) / len(flagged_results)
    )

    actual_flag_share = results[
        "cancel_risk_flag_share"
    ]

    assert np.isclose(
        actual_flag_share,
        expected_flag_share
    )

    latency = results[
        "latency_distribution"
    ]

    assert latency["count"] == 200

    assert latency["p50_ms"] is not None
    assert latency["p95_ms"] is not None
    assert latency["p99_ms"] is not None

    print("\nMONITORING METRICS")

    print(
        "Total predictions:",
        results["total_predictions"]
    )

    print(
        "Total errors:",
        results["total_errors"]
    )

    print(
        "Cancellation-risk observations:",
        results["cancel_risk_observations"]
    )

    print(
        "Cancellation flagged share:",
        f"{actual_flag_share:.4f}"
    )

    print("\nLATENCY DISTRIBUTION")

    print(
        f"P50 latency: {latency['p50_ms']:.4f} ms"
    )

    print(
        f"P95 latency: {latency['p95_ms']:.4f} ms"
    )

    print(
        f"P99 latency: {latency['p99_ms']:.4f} ms"
    )

    # -----------------------------------------------------
    # 8. VERIFY JSONL LOG ENTRIES
    # -----------------------------------------------------

    with open(
        PREDICTION_LOG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        all_lines = file.readlines()

    new_lines = all_lines[
        previous_log_count:
    ]

    assert len(new_lines) == 200, (
        f"Expected 200 new log lines, "
        f"found {len(new_lines)}."
    )

    entries = [
        json.loads(line)
        for line in new_lines
    ]

    verify_log_privacy(entries)

    eta_entries = [
        entry
        for entry in entries
        if entry["endpoint"] == "/predict/eta"
    ]

    cancel_entries = [
        entry
        for entry in entries
        if entry["endpoint"] == "/predict/cancel-risk"
    ]

    assert len(eta_entries) == 100
    assert len(cancel_entries) == 100

    print(
        "PASS: Exactly 200 new JSON log lines were written."
    )

    print(
        "PASS: 100 ETA and 100 cancellation log entries found."
    )

    # -----------------------------------------------------
    # 9. DISPLAY 20 SAFE SAMPLE LOG LINES
    # -----------------------------------------------------

    print("\n20 SAMPLE JSON LOG LINES")

    for line in new_lines[-20:]:

        print(
            line.rstrip()
        )

    # -----------------------------------------------------
    # 10. FINAL RESULT
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL MONITORING CHECKS PASSED")
    print("=" * 65)


# ---------------------------------------------------------
# 11. MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    run_monitoring_checks()
    