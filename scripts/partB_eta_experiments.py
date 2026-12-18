
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    KFold
)
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from xgboost import XGBRegressor

# Find the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import our existing feature engineering and validation functions.
from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
from src.validation import create_eta_validation_split


# --------------------------------------------------
# 1. LOAD THE TRAINING DATA
# --------------------------------------------------

train_path = PROJECT_ROOT / "data" / "train.csv"

train = pd.read_csv(
    train_path,
    keep_default_na=False,
    na_values=[""]
)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

# Calculate restaurant frequencies using training data only.
freq_counts = X["restaurant_id"].value_counts().to_dict()

# Create a SHA-256 fingerprint of the training dataset.
data_version = hashlib.sha256(train_path.read_bytes()).hexdigest()

print("Training rows:", len(X))
print("Unique restaurants:", len(freq_counts))
print("Training data SHA-256:", data_version)


# --------------------------------------------------
# 2. CREATE THE FIXED VALIDATION SPLIT
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = create_eta_validation_split(X, y)

print("\nVALIDATION SPLIT")
print("Model fitting rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 3. CREATE THE COMMON PREPROCESSING PIPELINE
# --------------------------------------------------

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

def create_model_pipeline(model):
    preprocessor = build_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        linear_model=False
    )

    return Pipeline([
        ("features", feature_transformer),
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# --------------------------------------------------
# 4. DEFINE CROSS-VALIDATION
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 5. RANDOM FOREST: EXHAUSTIVE GRID SEARCH
# --------------------------------------------------

print("\nRANDOM FOREST GRID SEARCH")

rf_pipeline = create_model_pipeline(
    RandomForestRegressor(
        random_state=42,
        n_jobs=1
    )
)

rf_param_grid = {
    "model__n_estimators": [150, 300],
    "model__max_depth": [None, 20],
    "model__min_samples_leaf": [1, 2]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=1,
    refit=False,
    return_train_score=False
)

rf_search.fit(X_fit, y_fit)

print("Random Forest configurations:", len(rf_search.cv_results_["params"]))
print("Best CV RMSE:", -rf_search.best_score_)
print("Best parameters:", rf_search.best_params_)


# --------------------------------------------------
# 6. XGBOOST: RANDOMIZED SEARCH
# --------------------------------------------------

print("\nXGBOOST RANDOMIZED SEARCH")

xgb_pipeline = create_model_pipeline(
    XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=1,
        tree_method="hist",
        verbosity=0
    )
)

xgb_param_distributions = {
    "model__n_estimators": [150, 200, 250, 300],
    "model__learning_rate": [0.03, 0.05, 0.08],
    "model__max_depth": [3, 4, 5],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
    "model__min_child_weight": [1, 3]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=1,
    refit=False,
    return_train_score=False
)

xgb_search.fit(X_fit, y_fit)

print("XGBoost configurations:", len(xgb_search.cv_results_["params"]))
print("Best CV RMSE:", -xgb_search.best_score_)
print("Best parameters:", xgb_search.best_params_)


# --------------------------------------------------
# 7. CALCULATE VALIDATION RMSE FOR EVERY CONFIGURATION
# --------------------------------------------------

def collect_experiment_results(search, pipeline, model_name, search_type):
    results = []

    configurations = search.cv_results_["params"]
    cv_means = -search.cv_results_["mean_test_score"]
    cv_stds = search.cv_results_["std_test_score"]

    for index, params in enumerate(configurations):

        # Create a fresh pipeline with this configuration.
        candidate_model = clone(pipeline).set_params(**params)

        # Fit only on the 80% model-fitting portion.
        candidate_model.fit(X_fit, y_fit)

        # Predict the separate validation portion.
        val_predictions = candidate_model.predict(X_val)

        # Calculate validation RMSE in minutes.
        val_rmse = np.sqrt(
            mean_squared_error(y_val, val_predictions)
        )

        results.append({
            "run_id": f"{search_type}_{index + 1:03d}",
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True, default=str),
            "cv_rmse_mean": cv_means[index],
            "cv_rmse_std": cv_stds[index],
            "val_rmse": val_rmse,
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": f"{search_type}; 5-fold CV; validation fit on 80% training data"
        })

        print(
            f"{search_type} configuration {index + 1}: "
            f"CV RMSE = {cv_means[index]:.4f}, "
            f"Validation RMSE = {val_rmse:.4f}"
        )

    return results


# Collect all Random Forest configurations.
rf_results = collect_experiment_results(
    rf_search,
    rf_pipeline,
    "RandomForestRegressor",
    "GRID_RF"
)

# Collect all XGBoost configurations.
xgb_results = collect_experiment_results(
    xgb_search,
    xgb_pipeline,
    "XGBRegressor",
    "RANDOM_XGB"
)


# --------------------------------------------------
# 8. CREATE THE EXPERIMENT LOG
# --------------------------------------------------

all_results = rf_results + xgb_results

experiment_columns = [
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

experiment_log = pd.DataFrame(
    all_results,
    columns=experiment_columns
)

experiments_dir = PROJECT_ROOT / "experiments"
experiments_dir.mkdir(parents=True, exist_ok=True)

log_path = experiments_dir / "experiment_log.csv"

experiment_log.to_csv(log_path, index=False)

print("\nEXPERIMENT LOG CREATED")
print("Total experiment configurations:", len(experiment_log))
print("Log location:", log_path)

print("\nBEST CONFIGURATIONS")
print(
    experiment_log.sort_values("cv_rmse_mean")[
        ["run_id", "model", "cv_rmse_mean", "val_rmse"]
    ].head(10).to_string(index=False)
)

print("\nTest metrics are intentionally empty.")
print("The test dataset has not been loaded or evaluated.")
