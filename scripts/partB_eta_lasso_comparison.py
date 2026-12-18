

import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# Locate the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse existing project functions.
from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
from src.validation import create_eta_validation_split


# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

train_path = PROJECT_ROOT / "data" / "train.csv"

train = pd.read_csv(
    train_path,
    keep_default_na=False,
    na_values=[""]
)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

freq_counts = X["restaurant_id"].value_counts().to_dict()

data_version = hashlib.sha256(
    train_path.read_bytes()
).hexdigest()


# --------------------------------------------------
# 2. REUSE THE FIXED VALIDATION SPLIT
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = create_eta_validation_split(X, y)


# --------------------------------------------------
# 3. BUILD THE LASSO PIPELINE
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
# 4. SEARCH FOR THE BEST ALPHA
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


# --------------------------------------------------
# 5. VALIDATION RMSE
# --------------------------------------------------

best_lasso = lasso_search.best_estimator_

val_predictions = best_lasso.predict(X_val)

val_rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)


# --------------------------------------------------
# 6. UPDATE THE EXPERIMENT LOG
# --------------------------------------------------

log_path = PROJECT_ROOT / "experiments" / "experiment_log.csv"

experiment_log = pd.read_csv(log_path)

lasso_result = {
    "run_id": "COMPARE_LASSO_001",
    "model": "Lasso",
    "data_version": data_version,
    "params_json": json.dumps({
        "model__alpha": float(best_alpha)
    }),
    "cv_rmse_mean": cv_rmse_mean,
    "cv_rmse_std": cv_rmse_std,
    "val_rmse": val_rmse,
    "test_rmse": "",
    "test_mae": "",
    "test_r2": "",
    "notes": "Lasso alpha selected using 5-fold CV on fixed 80% fitting split"
}

# Replace the earlier fixed-alpha comparison row.
experiment_log = experiment_log[
    experiment_log["run_id"] != "COMPARE_LASSO_001"
]

experiment_log = pd.concat(
    [experiment_log, pd.DataFrame([lasso_result])],
    ignore_index=True
)

experiment_log.to_csv(log_path, index=False)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("LASSO GRID SEARCH")
print("Number of alpha values:", len(alpha_grid))
print("Selected alpha:", best_alpha)
print(f"Best CV RMSE: {cv_rmse_mean:.4f} minutes")
print(f"CV RMSE standard deviation: {cv_rmse_std:.4f}")
print(f"Validation RMSE: {val_rmse:.4f} minutes")

print("\nUpdated experiment log.")
print("Total experiment records:", len(experiment_log))
print("Test dataset was not loaded or evaluated.")
