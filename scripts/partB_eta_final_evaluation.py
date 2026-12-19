
import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"
LOG_PATH = PROJECT_ROOT / "experiments" / "experiment_log.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"

REPORT_DIR = PROJECT_ROOT / "reports"
PREDICTIONS_PATH = REPORT_DIR / "eta_test_predictions.csv"

LOCK_PATH = REPORT_DIR / "eta_final_evaluation_started.txt"

EXPECTED_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

BASELINE_TEST_RMSE = 14.7496
TARGET_RMSE = BASELINE_TEST_RMSE * 0.70

EXPECTED_ALPHA = 0.01

print("=" * 60)
print("FINAL ETA MODEL EVALUATION")
print("=" * 60)


# --------------------------------------------------
# 2. IMPORT EXISTING PROJECT FUNCTIONS
# --------------------------------------------------

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from src.validation import create_eta_validation_split


# --------------------------------------------------
# 3. PRE-EVALUATION SAFETY CHECKS
# --------------------------------------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError("data/train.csv was not found.")

if not LOG_PATH.exists():
    raise FileNotFoundError("The experiment log was not found.")

if LOCK_PATH.exists():
    raise RuntimeError(
        "A previous final evaluation was started. "
        "Do not run the test evaluation again."
    )

if not REPORT_DIR.exists():
    REPORT_DIR.mkdir(parents=True)

if not MODEL_DIR.exists():
    MODEL_DIR.mkdir(parents=True)


experiment_log = pd.read_csv(LOG_PATH)

if experiment_log.columns.tolist() != EXPECTED_COLUMNS:
    raise ValueError(
        "The experiment log columns do not match the required schema."
    )

if experiment_log["run_id"].duplicated().any():
    raise ValueError("Duplicate run IDs found in the experiment log.")

if (experiment_log["run_id"] == "FINAL").any():
    raise RuntimeError(
        "A FINAL row already exists. Test evaluation must not be repeated."
    )

test_metric_columns = [
    "test_rmse",
    "test_mae",
    "test_r2"
]

if experiment_log[test_metric_columns].notna().any().any():
    raise RuntimeError(
        "Test metrics already exist in the experiment log. "
        "Test evaluation must not be repeated."
    )


# --------------------------------------------------
# 4. LOAD TRAINING DATA AND VERIFY ITS HASH
# --------------------------------------------------

train = pd.read_csv(
    TRAIN_PATH,
    keep_default_na=False,
    na_values=[""]
)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

data_version = hashlib.sha256(
    TRAIN_PATH.read_bytes()
).hexdigest()

if not experiment_log["data_version"].eq(data_version).all():
    raise ValueError(
        "The training-data hash does not match every experiment-log row."
    )

print("\nTraining-data hash verified:")
print(data_version)


# --------------------------------------------------
# 5. VERIFY THE RECORDED LASSO CANDIDATE
# --------------------------------------------------

lasso_rows = experiment_log[
    experiment_log["run_id"] == "COMPARE_LASSO_001"
]

if len(lasso_rows) != 1:
    raise ValueError(
        "Expected exactly one COMPARE_LASSO_001 experiment-log row."
    )

recorded_lasso = lasso_rows.iloc[0]

recorded_params = json.loads(
    recorded_lasso["params_json"]
)

recorded_alpha = float(
    recorded_params["model__alpha"]
)

if not np.isclose(recorded_alpha, EXPECTED_ALPHA, atol=1e-12):
    raise ValueError(
        "The recorded Lasso alpha is not the frozen alpha of 0.01."
    )

print("\nRecorded Lasso candidate verified.")
print("Recorded alpha:", recorded_alpha)


# --------------------------------------------------
# 6. RECREATE THE SAME VALIDATION SPLIT
# --------------------------------------------------

freq_counts = X["restaurant_id"].value_counts().to_dict()

X_fit, X_val, y_fit, y_val = create_eta_validation_split(X, y)

print("\nModel fitting rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 7. BUILD THE SAME LASSO PIPELINE
# --------------------------------------------------

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=True
)

lasso_pipeline = Pipeline([
    ("features", feature_transformer),
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=50000))
])


# --------------------------------------------------
# 8. REPEAT THE ORIGINAL LASSO GRID SEARCH
# --------------------------------------------------

alpha_grid = np.logspace(-5, 3, 17)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={"model__alpha": alpha_grid},
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=1,
    refit=True
)

lasso_search.fit(X_fit, y_fit)

best_alpha = lasso_search.best_params_["model__alpha"]

cv_rmse_mean = -lasso_search.best_score_

cv_rmse_std = lasso_search.cv_results_["std_test_score"][
    lasso_search.best_index_
]

best_lasso = lasso_search.best_estimator_

val_predictions = best_lasso.predict(X_val)

val_rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)


# --------------------------------------------------
# 9. COMPARE REPRODUCED RESULTS WITH THE LOG
# --------------------------------------------------

if not np.isclose(best_alpha, recorded_alpha, atol=1e-12):
    raise ValueError("Reproduced Lasso alpha does not match the log.")

if not np.isclose(
    cv_rmse_mean,
    recorded_lasso["cv_rmse_mean"],
    rtol=1e-6,
    atol=1e-5
):
    raise ValueError("Reproduced CV RMSE does not match the log.")

if not np.isclose(
    cv_rmse_std,
    recorded_lasso["cv_rmse_std"],
    rtol=1e-6,
    atol=1e-5
):
    raise ValueError("Reproduced CV standard deviation does not match the log.")

if not np.isclose(
    val_rmse,
    recorded_lasso["val_rmse"],
    rtol=1e-6,
    atol=1e-5
):
    raise ValueError("Reproduced validation RMSE does not match the log.")

print("\nLasso results reproduced successfully.")
print("Selected alpha:", best_alpha)
print(f"CV RMSE: {cv_rmse_mean:.6f}")
print(f"CV RMSE standard deviation: {cv_rmse_std:.6f}")
print(f"Validation RMSE: {val_rmse:.6f}")


# --------------------------------------------------
# 10. REFIT THE SELECTED PIPELINE ON FULL TRAINING DATA
# --------------------------------------------------

final_pipeline = clone(best_lasso)

final_pipeline.fit(X, y)

if final_pipeline.steps[0][0] != "features":
    raise RuntimeError(
        "Feature engineering is not the first pipeline step."
    )

if not isinstance(
    final_pipeline.named_steps["features"],
    FunctionTransformer
):
    raise RuntimeError(
        "The first pipeline step is not a FunctionTransformer."
    )

print("\nFinal pipeline fitted on all training rows.")


# --------------------------------------------------
# 11. SAVE THE PIPELINE AND CHECK ITS SIZE
# --------------------------------------------------

joblib.dump(
    final_pipeline,
    MODEL_PATH,
    compress=3
)

model_size_bytes = MODEL_PATH.stat().st_size
model_size_mb = model_size_bytes / (1024 ** 2)

print("\nSaved model:", MODEL_PATH)
print(f"Model size: {model_size_mb:.4f} MB")

if model_size_mb >= 25:
    raise RuntimeError(
        "The saved model is not under the 25 MB assignment limit."
    )

model_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("Model SHA-256:")
print(model_hash)


# --------------------------------------------------
# 12. LOAD THE SAVED MODEL
# --------------------------------------------------

loaded_pipeline = joblib.load(MODEL_PATH)

if loaded_pipeline.steps[0][0] != "features":
    raise RuntimeError(
        "The loaded model does not have feature engineering first."
    )

print("\nSaved pipeline loaded successfully.")


# --------------------------------------------------
# 13. CREATE THE ONE-TIME EVALUATION LOCK
# --------------------------------------------------

# The exclusive file mode prevents a second evaluation attempt.
if not TEST_PATH.exists():
    raise FileNotFoundError("data/test.csv was not found.")
with LOCK_PATH.open("x") as lock_file:
    lock_file.write(
        "Final ETA test evaluation started. "
        "Do not repeat the test evaluation.\n"
    )


# --------------------------------------------------
# 14. LOAD TEST DATA AND PREDICT ONCE
# --------------------------------------------------

if not TEST_PATH.exists():
    raise FileNotFoundError("data/test.csv was not found.")

test = pd.read_csv(
    TEST_PATH,
    keep_default_na=False,
    na_values=[""]
)

if "delivery_time_min" not in test.columns:
    raise ValueError("The test dataset has no delivery_time_min target.")

required_output_columns = ["city", "distance_km"]

for column in required_output_columns:
    if column not in test.columns:
        raise ValueError(
            f"The test dataset is missing the required column: {column}"
        )

X_test = test.drop(columns=["delivery_time_min"])
y_test = test["delivery_time_min"]

# This is the only prediction call on the test dataset.
test_predictions = loaded_pipeline.predict(X_test)


# --------------------------------------------------
# 15. PRINT THE FIRST FIVE TEST PREDICTIONS
# --------------------------------------------------

first_five_predictions = pd.DataFrame({
    "actual_delivery_time_min": y_test.iloc[:5].to_numpy(),
    "predicted_delivery_time_min": test_predictions[:5]
})

print("\nFirst five test predictions:")
print(first_five_predictions.to_string(index=False))


# --------------------------------------------------
# 16. CALCULATE FINAL TEST METRICS
# --------------------------------------------------

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_r2 = r2_score(
    y_test,
    test_predictions
)

print("\nFINAL TEST RESULTS")
print(f"Test RMSE: {test_rmse:.4f} minutes")
print(f"Test MAE: {test_mae:.4f} minutes")
print(f"Test R2: {test_r2:.4f}")

print(f"\nBaseline test RMSE: {BASELINE_TEST_RMSE:.4f}")
print(f"Required RMSE threshold: {TARGET_RMSE:.4f}")

if test_rmse <= TARGET_RMSE:
    print("Result: The 30% RMSE reduction target is met.")
else:
    print("Result: The 30% RMSE reduction target is not met.")


# --------------------------------------------------
# 17. SAVE ROW-LEVEL TEST PREDICTIONS
# --------------------------------------------------

residuals = y_test.to_numpy() - test_predictions

predictions_output = pd.DataFrame({
    "actual_delivery_time_min": y_test.to_numpy(),
    "predicted_delivery_time_min": test_predictions,
    "residual_min": residuals,
    "city": test["city"].to_numpy(),
    "distance_km": test["distance_km"].to_numpy()
})

predictions_output.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print("\nSaved test predictions:")
print(PREDICTIONS_PATH)


# --------------------------------------------------
# 18. ADD THE SINGLE FINAL ROW TO THE EXPERIMENT LOG
# --------------------------------------------------

final_result = {
    "run_id": "FINAL",
    "model": "Lasso",
    "data_version": data_version,
    "params_json": json.dumps({
        "model__alpha": float(best_alpha)
    }),
    "cv_rmse_mean": float(cv_rmse_mean),
    "cv_rmse_std": float(cv_rmse_std),
    "val_rmse": float(val_rmse),
    "test_rmse": float(test_rmse),
    "test_mae": float(test_mae),
    "test_r2": float(test_r2),
    "notes": (
        "Final Lasso model selected using training CV and the fixed "
        "ETA validation split; refitted on full training data; "
        "test set evaluated once."
    )
}

experiment_log = pd.concat(
    [
        experiment_log,
        pd.DataFrame([final_result], columns=EXPECTED_COLUMNS)
    ],
    ignore_index=True
)

experiment_log.to_csv(
    LOG_PATH,
    index=False
)


# --------------------------------------------------
# 19. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL EVALUATION COMPLETED")
print("=" * 60)

print("Final model: Lasso")
print("Selected alpha:", best_alpha)
print(f"Final test RMSE: {test_rmse:.4f}")
print(f"Final test MAE: {test_mae:.4f}")
print(f"Final test R2: {test_r2:.4f}")
print(f"Model size: {model_size_mb:.4f} MB")
print("Model SHA-256:", model_hash)
print("Experiment log updated with one FINAL row.")
print("Test predictions saved.")
print("The test evaluation must not be repeated.")
