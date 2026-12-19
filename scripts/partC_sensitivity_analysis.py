
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score


# 1. LOAD CLEANED TRAINING AND TEST DATA
train = pd.read_csv("data/train.csv", dtype={"order_id": str})
test = pd.read_csv("data/test.csv", dtype={"order_id": str})

orders = pd.concat([train, test], ignore_index=True)

print("Combined cleaned orders:", orders.shape)
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())


# 2. LOAD ANOMALY GROUND TRUTH
truth = pd.read_csv("data/anomaly_truth.csv", dtype={"order_id": str})

y_true = orders["order_id"].isin(truth["order_id"]).astype(int)

print("Actual anomalous orders:", int(y_true.sum()))


# 3. SELECT FEATURES AND HANDLE MISSING VALUES
features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

missing_columns = [col for col in features if col not in orders.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

orders[features] = orders[features].apply(
    pd.to_numeric, errors="coerce"
)

feature_medians = orders[features].median()

if feature_medians.isna().any():
    raise ValueError(
        "At least one feature has no valid values for median imputation."
    )

X = orders[features].fillna(feature_medians)

assert X.isna().sum().sum() == 0


# 4. TEST DIFFERENT CONTAMINATION VALUES
contamination_values = [0.005, 0.01, 0.02]

results = []

for contamination in contamination_values:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(X)
    y_pred = (predictions == -1).astype(int)

    flagged_count = int(y_pred.sum())
    true_positives = int(((y_pred == 1) & (y_true == 1)).sum())

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    results.append({
        "Contamination": contamination,
        "Flagged Count": flagged_count,
        "True Positives": true_positives,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# 5. DISPLAY RESULTS
results_df = pd.DataFrame(results)

print("\nISOLATION FOREST SENSITIVITY RESULTS")
print("=" * 75)

print(results_df.to_string(
    index=False,
    formatters={
        "Contamination": "{:.3f}".format,
        "Precision": "{:.4f}".format,
        "Recall": "{:.4f}".format,
        "F1 Score": "{:.4f}".format
    }
))

# 6. SAVE RESULTS
Path("reports").mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    "reports/partC_sensitivity_results.csv",
    index=False
)

print("\nResults saved to reports/partC_sensitivity_results.csv")
