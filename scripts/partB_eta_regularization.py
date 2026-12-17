import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, GridSearchCV

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

# Load training data only
train = pd.read_csv(
    "data/train.csv",
    keep_default_na=False,
    na_values=[""]
)

X_train = train.drop(columns=["delivery_time_min"])
y_train = train["delivery_time_min"]

# Calculate restaurant frequencies using training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Same five-fold CV strategy used in Task 3
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Twelve penalty strengths on a logarithmic scale
alpha_grid = np.logspace(-5, 3, 17)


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


# Models and their settings
models = {
    "Ridge": Ridge(),
    "Lasso": Lasso(max_iter=50000),
    "ElasticNet": ElasticNet(
        l1_ratio=0.5,
        max_iter=50000
    )
}

all_results = {}
best_estimators = {}

for model_name, model in models.items():

    print(f"\n{'=' * 50}")
    print(f"{model_name.upper()} REGRESSION")
    print(f"{'=' * 50}")

    pipeline = create_pipeline(model)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"model__alpha": alpha_grid},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        return_train_score=False
    )

    search.fit(X_train, y_train)

    best_estimators[model_name] = search.best_estimator_

    results = pd.DataFrame({
        "alpha": search.cv_results_["param_model__alpha"].astype(float),
        "mean_cv_rmse": -search.cv_results_["mean_test_score"],
        "std_cv_rmse": search.cv_results_["std_test_score"]
    })

    results = results.sort_values("alpha").reset_index(drop=True)
    all_results[model_name] = results

    print("\nCV results:")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print(f"\nSelected alpha: {search.best_params_['model__alpha']}")
    print(f"Best mean CV RMSE: {-search.best_score_:.4f} minutes")


# Identify Lasso coefficients that are exactly zero
lasso_pipeline = best_estimators["Lasso"]

lasso_preprocessor = lasso_pipeline.named_steps["preprocessor"]
lasso_model = lasso_pipeline.named_steps["model"]

feature_names = lasso_preprocessor.get_feature_names_out()
coefficients = lasso_model.coef_

coefficient_table = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

zero_coefficients = coefficient_table[
    coefficient_table["coefficient"] == 0
]

nonzero_coefficients = coefficient_table[
    coefficient_table["coefficient"] != 0
]

print("\n" + "=" * 50)
print("LASSO COEFFICIENT ANALYSIS")
print("=" * 50)

print(f"\nTotal coefficients: {len(coefficients)}")
print(f"Exact-zero coefficients: {len(zero_coefficients)}")
print(f"Non-zero coefficients: {len(nonzero_coefficients)}")

print("\nFeatures with exactly zero coefficients:")

if len(zero_coefficients) > 0:
    for feature in zero_coefficients["feature"]:
        print(feature)
else:
    print("No coefficients were reduced to exactly zero.")

print("\nRegularization analysis completed.")
