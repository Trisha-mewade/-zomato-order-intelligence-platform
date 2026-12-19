
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score


# --------------------------------------------------
# 1. LOAD CLEANED TRAINING AND TEST DATA
# --------------------------------------------------

train = pd.read_csv(
    "data/train.csv",
    dtype={"order_id": str}
)

test = pd.read_csv(
    "data/test.csv",
    dtype={"order_id": str}
)

# Combine training and test data as required by the assignment
orders = pd.concat(
    [train, test],
    ignore_index=True
)

print("Combined cleaned orders:", orders.shape)
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())


# --------------------------------------------------
# 2. LOAD ANOMALY GROUND TRUTH
# --------------------------------------------------

truth = pd.read_csv(
    "data/anomaly_truth.csv",
    dtype={"order_id": str}
)

# Mark an order as anomalous if its ID is present
# in anomaly_truth.csv
y_true = orders["order_id"].isin(truth["order_id"]).astype(int)

print("Actual anomalous orders:", int(y_true.sum()))


# --------------------------------------------------
# 3. SELECT FEATURES AND HANDLE MISSING VALUES
# --------------------------------------------------

features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

# Check that all required columns are available
missing_columns = [
    col for col in features
    if col not in orders.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert the selected features to numeric values
orders[features] = orders[features].apply(
    pd.to_numeric,
    errors="coerce"
)

# Calculate median values from the combined cleaned dataset
feature_medians = orders[features].median()

if feature_medians.isna().any():
    raise ValueError(
        "At least one feature has no valid values for median imputation."
    )

# Fill missing numeric values with their respective medians
orders[features] = orders[features].fillna(feature_medians)

# Check that no missing values remain
assert orders[features].isna().sum().sum() == 0


# --------------------------------------------------
# 4. METHOD 1: Z-SCORE RULE
# --------------------------------------------------

order_value = orders["order_value_inr"]

mean_value = order_value.mean()
std_value = order_value.std(ddof=0)

if std_value == 0:
    z_scores = pd.Series(0, index=orders.index)
else:
    z_scores = (order_value - mean_value) / std_value

# Flag values with absolute z-score greater than 3
z_score_flags = (z_scores.abs() > 3).astype(int)


# --------------------------------------------------
# 5. METHOD 2: INTERQUARTILE RANGE (IQR) RULE
# --------------------------------------------------

q1 = order_value.quantile(0.25)
q3 = order_value.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - (1.5 * iqr)
upper_bound = q3 + (1.5 * iqr)

# Flag values outside the IQR boundaries
iqr_flags = (
    (order_value < lower_bound) |
    (order_value > upper_bound)
).astype(int)


# --------------------------------------------------
# 6. METHOD 3: ISOLATION FOREST
# --------------------------------------------------

isolation_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

# Fit the model using the five required features
isolation_predictions = isolation_forest.fit_predict(
    orders[features]
)

# Isolation Forest returns -1 for anomalies and 1 for normal points
isolation_flags = (
    isolation_predictions == -1
).astype(int)


# --------------------------------------------------
# 7. EVALUATE ALL THREE METHODS
# --------------------------------------------------

methods = {
    "Z-Score": z_score_flags,
    "IQR": iqr_flags,
    "Isolation Forest": isolation_flags
}

results = []

for method_name, predictions in methods.items():

    flagged_count = int(predictions.sum())

    true_positives = int(
        ((predictions == 1) & (y_true == 1)).sum()
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    results.append({
        "Method": method_name,
        "Flagged Count": flagged_count,
        "True Positives": true_positives,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# --------------------------------------------------
# 8. DISPLAY AND SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nANOMALY DETECTION RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format
        }
    )
)

# Save the comparison table
Path("reports").mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    "reports/partC_anomaly_detection_results.csv",
    index=False
)

print(
    "\nResults saved to "
    "reports/partC_anomaly_detection_results.csv"
)

print("\nIQR lower boundary:", round(lower_bound, 2))
print("IQR upper boundary:", round(upper_bound, 2))
print("Z-score mean:", round(mean_value, 2))
print("Z-score standard deviation:", round(std_value, 2))
