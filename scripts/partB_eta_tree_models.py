

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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

train = pd.read_csv(
    PROJECT_ROOT / "data" / "train.csv",
    keep_default_na=False,
    na_values=[""]
)

X = train.drop(columns=["delivery_time_min"])
y = train["delivery_time_min"]

# Frequency counts are calculated using training data only.
freq_counts = X["restaurant_id"].value_counts().to_dict()

print("Training rows:", len(train))
print("Unique restaurants:", len(freq_counts))


# --------------------------------------------------
# 2. CREATE THE SHARED VALIDATION SPLIT
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = create_eta_validation_split(X, y)

print("\nVALIDATION SPLIT")
print("Model fitting rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 3. FEATURE ENGINEERING AND PREPROCESSING
# --------------------------------------------------

feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=False
)

# Fit preprocessing only on the 80% fitting portion.
X_fit_features = feature_transformer.transform(X_fit)
X_val_features = feature_transformer.transform(X_val)

X_fit_processed = preprocessor.fit_transform(X_fit_features)
X_val_processed = preprocessor.transform(X_val_features)

feature_names = preprocessor.get_feature_names_out()

print("\nProcessed training shape:", X_fit_processed.shape)
print("Processed validation shape:", X_val_processed.shape)


# --------------------------------------------------
# 4. RANDOM FOREST REGRESSION
# --------------------------------------------------

print("\n" + "=" * 55)
print("RANDOM FOREST REGRESSION")
print("=" * 55)

rf_model = RandomForestRegressor(
    n_estimators=500,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_fit_processed, y_fit)

rf_val_predictions = rf_model.predict(X_val_processed)

rf_val_rmse = np.sqrt(
    mean_squared_error(y_val, rf_val_predictions)
)

rf_val_r2 = r2_score(y_val, rf_val_predictions)

print("OOB R2:", round(rf_model.oob_score_, 4))
print("Validation R2:", round(rf_val_r2, 4))
print("Validation RMSE:", round(rf_val_rmse, 4), "minutes")


# --------------------------------------------------
# 5. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

print("\nTOP FIVE FEATURES - IMPURITY IMPORTANCE")

impurity_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_model.feature_importances_
})

impurity_importance = impurity_importance.sort_values(
    by="importance",
    ascending=False
)

print(impurity_importance.head(5).to_string(index=False))


print("\nTOP FIVE FEATURES - PERMUTATION IMPORTANCE")

permutation_result = permutation_importance(
    rf_model,
    X_val_processed,
    y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

permutation_importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": permutation_result.importances_mean
})

permutation_importance_table = permutation_importance_table.sort_values(
    by="importance",
    ascending=False
)

print(permutation_importance_table.head(5).to_string(index=False))


# --------------------------------------------------
# 6. XGBOOST REGRESSION WITH EARLY STOPPING
# --------------------------------------------------

print("\n" + "=" * 55)
print("XGBOOST REGRESSION")
print("=" * 55)

xgb_model = xgboost.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=4
)

xgb_model.fit(
    X_fit_processed,
    y_fit,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_val_predictions = xgb_model.predict(X_val_processed)

xgb_val_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_val_predictions)
)

xgb_val_r2 = r2_score(y_val, xgb_val_predictions)

print("Best iteration:", xgb_model.best_iteration)
print("Validation R2:", round(xgb_val_r2, 4))
print("Validation RMSE:", round(xgb_val_rmse, 4), "minutes")


# --------------------------------------------------
# 7. COMPARISON
# --------------------------------------------------

print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)

comparison = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost"],
    "Validation RMSE": [rf_val_rmse, xgb_val_rmse],
    "Validation R2": [rf_val_r2, xgb_val_r2]
})

print(comparison.to_string(index=False))

print("\nTask 5 experiment completed.")
print("The test dataset was not loaded or evaluated.")
