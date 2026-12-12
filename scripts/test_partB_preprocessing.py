import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

# Load training data
train = pd.read_csv("data/train.csv", keep_default_na=False, na_values=[""])

# Calculate restaurant frequency from training data only
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Build features
feature_transformer = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

# Build preprocessing pipeline
preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=True
)

pipeline = Pipeline([
    ("features", feature_transformer),
    ("preprocessor", preprocessor)
])

# Fit and transform training data
X = pipeline.fit_transform(train)

# Check linear design matrix rank
X_dense = X.toarray() if hasattr(X, "toarray") else X

X_with_intercept = np.column_stack([
    np.ones(X_dense.shape[0]),
    X_dense
])

matrix_rank = np.linalg.matrix_rank(X_with_intercept)
expected_rank = X_dense.shape[1] + 1

print("\nLinear design matrix rank check:")
print("Actual rank:", matrix_rank)
print("Expected rank:", expected_rank)

assert matrix_rank == expected_rank

print("Full column rank verified.")

# Check output
print("Original rows:", len(train))
print("Transformed shape:", X.shape)
print("Missing values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())

assert X.shape[0] == len(train)
assert np.isfinite(X).all()

print("\nPreprocessing test passed.")

# Test unseen categories
unseen_row = train.iloc[[0]].copy()

# Generate features first
unseen_features = pipeline.named_steps["features"].transform(unseen_row)

# Replace selected categories with values not present during training
unseen_features["city"] = "UnknownCity"
unseen_features["weather"] = "unknown_weather"
unseen_features["cuisine"] = "UnknownCuisine"

# Transform using the already-fitted preprocessor
X_unseen = pipeline.named_steps["preprocessor"].transform(unseen_features)

print("\nUnseen category test:")
print("Transformed shape:", X_unseen.shape)
print("Missing values:", np.isnan(X_unseen).sum())

assert X_unseen.shape[1] == X.shape[1]
assert np.isfinite(X_unseen).all()

print("Unseen category test passed.")