import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

train = pd.read_csv(
    "data/train.csv",
    keep_default_na=False,
    na_values=[""]
)

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

print("Training rows:", len(train))


# --------------------------------------------------
# 2. Calculate restaurant frequency counts
# --------------------------------------------------

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)

print("Unique restaurants:", len(freq_counts))


# --------------------------------------------------
# 3. Create the preprocessing pipeline
# --------------------------------------------------

def create_pipeline(model):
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

    return Pipeline([
        ("features", feature_transformer),
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# --------------------------------------------------
# 4. Fit Linear Regression
# --------------------------------------------------

linear_pipeline = create_pipeline(LinearRegression())

linear_pipeline.fit(X_train, y_train)

print("\nLINEAR REGRESSION")
print("-----------------")
print("Model fitted successfully.")


# --------------------------------------------------
# 5. Extract the three largest coefficients
# --------------------------------------------------

preprocessor = linear_pipeline.named_steps["preprocessor"]
linear_model = linear_pipeline.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
coefficients = linear_model.coef_

coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_table["absolute_coefficient"] = (
    coefficient_table["coefficient"].abs()
)

top_three = coefficient_table.nlargest(
    3,
    "absolute_coefficient"
)

# Identify the reference category for each categorical feature.
categorical_pipeline = (
    preprocessor.named_transformers_["categorical"]
)

encoder = categorical_pipeline.named_steps["encoder"]

reference_categories = {
    feature: categories[0]
    for feature, categories in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_
    )
}

print("\nReference categories for categorical features:")
for feature, category in reference_categories.items():
    print(f"{feature}: {category}")

print("\nTOP THREE LINEAR REGRESSION COEFFICIENTS")
print("----------------------------------------")

for _, row in top_three.iterrows():
    feature_name = row["feature"]
    coefficient = row["coefficient"]

    if feature_name.startswith("numeric__"):
        original_feature = feature_name.replace("numeric__", "")

        print(
            f"{feature_name}: {coefficient:.4f} minutes "
            f"per one standard deviation increase in {original_feature}"
        )

    else:
        interpretation = "difference from the reference category"

        for feature in CATEGORICAL_FEATURES:
            prefix = f"categorical__{feature}_"

            if feature_name.startswith(prefix):
                category = feature_name[len(prefix):]
                baseline = reference_categories[feature]

                interpretation = (
                    f"{category} compared with {baseline} "
                    f"for {feature}"
                )
                break

        print(
            f"{feature_name}: {coefficient:.4f} minutes "
            f"({interpretation})"
        )


# --------------------------------------------------
# 6. KNN Regression: 5-fold cross-validation
# --------------------------------------------------

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

k_values = range(3, 32, 2)

knn_results = []

print("\nKNN REGRESSION - CROSS-VALIDATION")
print("--------------------------------")

for k in k_values:
    knn_pipeline = create_pipeline(
        KNeighborsRegressor(n_neighbors=k)
    )

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error"
    )

    mean_rmse = -scores.mean()

    knn_results.append({
        "k": k,
        "mean_cv_rmse": mean_rmse
    })

    print(f"K = {k:2d} | Mean CV RMSE = {mean_rmse:.4f} minutes")


# --------------------------------------------------
# 7. Identify the best K
# --------------------------------------------------

results_df = pd.DataFrame(knn_results)

best_result = results_df.loc[
    results_df["mean_cv_rmse"].idxmin()
]

best_k = int(best_result["k"])
best_rmse = best_result["mean_cv_rmse"]

print("\nKNN RESULTS TABLE")
print("-----------------")
print(results_df.to_string(index=False))

print("\nBEST KNN CONFIGURATION")
print("----------------------")
print("Best K:", best_k)
print(f"Best mean CV RMSE: {best_rmse:.4f} minutes")
