
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    PROJECT_ROOT / "reports" / "eta_test_predictions.csv"
)


# --------------------------------------------------
# 2. LOAD AND VALIDATE SAVED PREDICTIONS
# --------------------------------------------------

required_columns = [
    "actual_delivery_time_min",
    "predicted_delivery_time_min",
    "residual_min",
    "city",
    "distance_km",
]

if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"Predictions file not found: {PREDICTIONS_PATH}"
    )

df = pd.read_csv(PREDICTIONS_PATH)

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if len(df) != 2392:
    raise ValueError(
        f"Expected 2392 predictions, found {len(df)}"
    )

print("=" * 60)
print("TASK 7: RESIDUAL AND SEGMENT ANALYSIS")
print("=" * 60)

print("\nPrediction data loaded successfully.")
print("Number of rows:", len(df))


# --------------------------------------------------
# 3. VERIFY RESIDUALS AND CALCULATE OVERALL METRICS
# --------------------------------------------------

calculated_residuals = (
    df["actual_delivery_time_min"]
    - df["predicted_delivery_time_min"]
)

if not np.allclose(
    calculated_residuals,
    df["residual_min"],
):
    raise ValueError("Residual values do not match.")

residual_mean = df["residual_min"].mean()
residual_std = df["residual_min"].std()

print("\nOVERALL RESIDUAL ANALYSIS")

print("Residual mean:", round(residual_mean, 4))
print("Residual standard deviation:", round(residual_std, 4))


# --------------------------------------------------
# 4. CREATE DISTANCE BANDS
# --------------------------------------------------

df["distance_band"] = pd.cut(
    df["distance_km"],
    bins=[-np.inf, 3, 7, np.inf],
    labels=["Short", "Medium", "Long"],
    right=True,
)

df["distance_band"] = (
    df["distance_band"]
    .cat.add_categories("Missing distance")
    .fillna("Missing distance")
)


# --------------------------------------------------
# 5. FUNCTION TO CALCULATE SEGMENT RMSE
# --------------------------------------------------

def calculate_segment_metrics(data, group_column):

    results = []

    for segment, group in data.groupby(
        group_column,
        observed=True,
        dropna=False,
    ):

        rmse = np.sqrt(
            np.mean(group["residual_min"] ** 2)
        )

        results.append({
            group_column: segment,
            "order_count": len(group),
            "rmse_min": rmse,
        })

    return pd.DataFrame(results).sort_values(
        "rmse_min",
        ascending=False,
    )


# --------------------------------------------------
# 6. CITY-WISE AND DISTANCE-WISE RMSE
# --------------------------------------------------

city_metrics = calculate_segment_metrics(
    df,
    "city",
)

distance_metrics = calculate_segment_metrics(
    df,
    "distance_band",
)

print("\nCITY-WISE TEST RMSE")

print(city_metrics.to_string(index=False))

print("\nDISTANCE-WISE TEST RMSE")

print(distance_metrics.to_string(index=False))


# --------------------------------------------------
# 7. IDENTIFY LEAST RELIABLE SEGMENTS
# --------------------------------------------------

worst_city = city_metrics.iloc[0]

measured_distance_metrics = distance_metrics[
    distance_metrics["distance_band"] != "Missing distance"
]

worst_distance_band = measured_distance_metrics.iloc[0]

missing_distance_metrics = distance_metrics[
    distance_metrics["distance_band"] == "Missing distance"
]

print("\nLEAST RELIABLE SEGMENTS")

print(
    "City:",
    worst_city["city"],
    "| RMSE:",
    round(worst_city["rmse_min"], 4),
)

print(
    "Distance band:",
    worst_distance_band["distance_band"],
    "| RMSE:",
    round(worst_distance_band["rmse_min"], 4),
)

if not missing_distance_metrics.empty:

    print(
        "Missing-distance RMSE:",
        round(
            missing_distance_metrics.iloc[0]["rmse_min"],
            4,
        ),
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TASK 7 ANALYSIS COMPLETED")
print("=" * 60)
