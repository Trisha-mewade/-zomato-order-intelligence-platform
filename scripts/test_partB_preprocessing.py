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

# Check output
print("Original rows:", len(train))
print("Transformed shape:", X.shape)
print("Missing values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())

assert X.shape[0] == len(train)
assert np.isfinite(X).all()

print("\nPreprocessing test passed.")