
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "partB_cancel_risk.md"

RANDOM_STATE = 42
TARGET = "cancelled"

EXCLUDED_FEATURES = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "prep_time_min",
    "rider_load"
]


class FoldRestaurantFeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = (
            X["restaurant_id"].value_counts().to_dict()
        )
        return self

    def transform(self, X):
        return build_features(
            X,
            freq_counts=self.freq_counts_
        )


print("\nTASK 13: VALIDATION-BASED TREE PRUNING")

# Load training data only.
train = pd.read_csv(ROOT / "data" / "train.csv")

y = train[TARGET]
X = train.drop(columns=EXCLUDED_FEATURES)

# Create a validation split from the training data.
X_subtrain, X_validation, y_subtrain, y_validation = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )
)

print("\nDATA SPLIT")
print("Subtraining rows:", len(X_subtrain))
print("Validation rows:", len(X_validation))

# Fit feature engineering only on the subtraining data.
feature_builder = FoldRestaurantFeatureBuilder()

X_subtrain_features = feature_builder.fit_transform(
    X_subtrain,
    y_subtrain
)

X_validation_features = feature_builder.transform(
    X_validation
)

# Fit preprocessing only on the subtraining data.
preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=False
)

X_subtrain_processed = preprocessor.fit_transform(
    X_subtrain_features
)

X_validation_processed = preprocessor.transform(
    X_validation_features
)

# Compare pruning configurations using validation PR-AUC.
configurations = [
    {"max_depth": 4, "min_samples_leaf": 10},
    {"max_depth": 4, "min_samples_leaf": 20},
    {"max_depth": 6, "min_samples_leaf": 10},
    {"max_depth": 6, "min_samples_leaf": 20},
    {"max_depth": 8, "min_samples_leaf": 10},
    {"max_depth": 8, "min_samples_leaf": 20},
    {"max_depth": 10, "min_samples_leaf": 20},
    {"max_depth": None, "min_samples_leaf": 20},
]

results = []

for config in configurations:

    tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        random_state=RANDOM_STATE
    )

    tree.fit(X_subtrain_processed, y_subtrain)

    validation_probabilities = tree.predict_proba(
        X_validation_processed
    )[:, 1]

    validation_pr_auc = average_precision_score(
        y_validation,
        validation_probabilities
    )

    results.append({
        "max_depth": config["max_depth"],
        "min_samples_leaf": config["min_samples_leaf"],
        "validation_pr_auc": validation_pr_auc,
        "model": tree
    })

# Select the configuration with the highest validation PR-AUC.
best_result = max(
    results,
    key=lambda result: result["validation_pr_auc"]
)

best_tree = best_result["model"]

best_train_probabilities = best_tree.predict_proba(
    X_subtrain_processed
)[:, 1]

best_train_pr_auc = average_precision_score(
    y_subtrain,
    best_train_probabilities
)

best_validation_pr_auc = best_result["validation_pr_auc"]

print("\nPRUNING CONFIGURATION RESULTS")

for result in results:
    print(
        f"max_depth={result['max_depth']}, "
        f"min_samples_leaf={result['min_samples_leaf']}, "
        f"validation PR-AUC={result['validation_pr_auc']:.4f}"
    )

print("\nSELECTED TREE")
print("Max depth:", best_result["max_depth"])
print("Minimum samples per leaf:", best_result["min_samples_leaf"])
print(f"Training PR-AUC: {best_train_pr_auc:.4f}")
print(f"Validation PR-AUC: {best_validation_pr_auc:.4f}")

# Manually calculate root-node Gini impurity.
root_class_counts = np.bincount(
    y_subtrain,
    minlength=2
)

root_class_proportions = (
    root_class_counts / root_class_counts.sum()
)

manual_root_gini = (
    1 - np.sum(root_class_proportions ** 2)
)

tree_root_gini = best_tree.tree_.impurity[0]

print("\nROOT GINI IMPURITY")
print(f"Manual Gini: {manual_root_gini:.12f}")
print(f"Tree Gini:   {tree_root_gini:.12f}")

assert abs(manual_root_gini - tree_root_gini) < 1e-9

print("Root Gini assertion passed.")

# Display selected tree rules.
feature_names = preprocessor.get_feature_names_out()

tree_rules = export_text(
    best_tree,
    feature_names=list(feature_names),
    max_depth=4
)

print("\nSELECTED TREE RULES")
print(tree_rules)

print("\nTask 13 validation check completed.")
print("The test dataset was not loaded or evaluated.")


# Save corrected Task 13 results to the report.

configuration_rows = []

for result in results:
    configuration_rows.append(
        f"| {result['max_depth']} | "
        f"{result['min_samples_leaf']} | "
        f"{result['validation_pr_auc']:.4f} |"
    )

configuration_table = "\n".join(configuration_rows)

task13_report = f"""## Task 13: Decision tree and pruning

A stratified validation split was created from the training data.
The test dataset was not used for pruning selection.

### Pruning configuration comparison

| Max depth | Minimum samples per leaf | Validation PR-AUC |
|---:|---:|---:|
{configuration_table}

### Selected decision tree

- Selected max depth: **{best_result['max_depth']}**
- Selected minimum samples per leaf: **{best_result['min_samples_leaf']}**
- Training PR-AUC: **{best_train_pr_auc:.4f}**
- Validation PR-AUC: **{best_validation_pr_auc:.4f}**

The configuration was selected using validation PR-AUC only.

### Root-node Gini calculation

- Manual root Gini: **{manual_root_gini:.12f}**
- Decision tree root Gini: **{tree_root_gini:.12f}**
- Assertion passed within a tolerance of 1e-9.

### Selected decision tree rules

```text
{tree_rules}
```

### Methodology note

An earlier version compared pruning configurations using test PR-AUC.
This exposed the test set during the earlier model-selection process.
The corrected procedure uses training/validation data only.
The earlier exposure cannot be reversed, so the test set must not
be described as an untouched final evaluation set.
"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

heading = "## Task 13: Decision tree and pruning"

if heading in existing_report:
    start = existing_report.index(heading)
    next_section = existing_report.find(
        "\n## Task ", start + len(heading)
    )

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task13_report,
    encoding="utf-8"
)

print("\nCorrected Task 13 results saved to the report.")
