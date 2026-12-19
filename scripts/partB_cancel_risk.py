import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score
)

from src.features import (
    build_features,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# --------------------------------------------------
# TASK 9: Understand cancellation class imbalance
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "partB_cancel_risk.md"

# Load the original training and test datasets.
train = pd.read_csv(
    ROOT / "data" / "train.csv",
    keep_default_na=False,
    na_values=[""]
)

test = pd.read_csv(
    ROOT / "data" / "test.csv",
    keep_default_na=False,
    na_values=[""]
)

# The target column: 1 = cancelled, 0 = not cancelled.
y_train = train["cancelled"].astype(int)
y_test = test["cancelled"].astype(int)

# Count both classes in training and test data.
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

print("\nTASK 9: CLASS DISTRIBUTION")
print("Training:")
print(f"Not cancelled (0): {train_counts.get(0, 0)}")
print(f"Cancelled (1):     {train_counts.get(1, 0)}")

print("\nTest:")
print(f"Not cancelled (0): {test_counts.get(0, 0)}")
print(f"Cancelled (1):     {test_counts.get(1, 0)}")

# Calculate cancellation rates.
train_rate = y_train.mean()
test_rate = y_test.mean()

# A dummy model always predicts the majority class.
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(train[["order_id"]], y_train)

dummy_predictions = dummy.predict(test[["order_id"]])
dummy_accuracy = accuracy_score(y_test, dummy_predictions)

# No-skill PR-AUC equals the positive-class rate.
no_skill_pr_auc = test_rate

print("\nBASELINE RESULTS")
print(f"Training cancellation rate: {train_rate:.4f}")
print(f"Test cancellation rate:      {test_rate:.4f}")
print(f"Dummy classifier accuracy:   {dummy_accuracy:.4f}")
print(f"No-skill PR-AUC:             {no_skill_pr_auc:.4f}")

# Confirm the dummy predicts only the majority class.
assert set(dummy_predictions) == {0}
assert abs(dummy_accuracy - (1 - test_rate)) < 1e-12
assert abs(no_skill_pr_auc - test_rate) < 1e-12


# Write Task 9 results without deleting other report sections.
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

task9_report = f"""## Task 9: Class imbalance and baseline

| Measure | Training | Test |
|---|---:|---:|
| Not cancelled (0) | {train_counts.get(0, 0)} | {test_counts.get(0, 0)} |
| Cancelled (1) | {train_counts.get(1, 0)} | {test_counts.get(1, 0)} |
| Cancellation rate | {train_rate:.4f} | {test_rate:.4f} |

- Dummy classifier accuracy: **{dummy_accuracy:.4f}**
- Dummy classifier recall for cancellations: **0.0000**
- No-skill PR-AUC: **{no_skill_pr_auc:.4f}**

Accuracy is a poor headline metric because a model can predict every order as not cancelled and still achieve high accuracy while missing cancellations. ROC-AUC can hide poor performance on a rare positive class, so PR-AUC is more useful because it focuses on precision and recall for cancellations.
"""

if REPORT_PATH.exists():
    existing_report = REPORT_PATH.read_text(encoding="utf-8")
else:
    existing_report = "# Part B — Cancellation Risk Classification\n"

heading = "## Task 9: Class imbalance and baseline"

if heading in existing_report:
    start = existing_report.index(heading)
    next_section = existing_report.find("\n## Task ", start + len(heading))

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = existing_report[:start] + existing_report[next_section + 1:]

existing_report = existing_report.rstrip() + "\n\n" + task9_report

REPORT_PATH.write_text(existing_report, encoding="utf-8")


print("\nTask 9 assertions passed.")
print(f"Initial report saved to: {REPORT_PATH}")



# --------------------------------------------------
# TASK 10: Demonstrate data leakage
# --------------------------------------------------

print("\nTASK 10: DATA LEAKAGE DEMONSTRATION")

# These two features are unavailable at order time.
LEAKED_FEATURES = ["refund_issued", "delivery_time_min"]

X_leak_train = train[LEAKED_FEATURES].astype(float)
X_leak_test = test[LEAKED_FEATURES].astype(float)

# Plain logistic regression with basic numeric preprocessing.
leakage_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

leakage_model.fit(X_leak_train, y_train)

leakage_probabilities = leakage_model.predict_proba(X_leak_test)[:, 1]
leakage_roc_auc = roc_auc_score(y_test, leakage_probabilities)
assert 0.0 <= leakage_roc_auc <= 1.0

print(f"Leakage model test ROC-AUC: {leakage_roc_auc:.4f}")

# Record why these features must not be used for prediction.
leakage_register_path = (
    ROOT / "reports" / "partB_feature_leakage_register.md"
)

stage2_leakage_section = """
## Stage 2: Cancellation-risk feature availability

| Feature | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | It is a post-order outcome and is directly linked to cancellation in the generated data. |
| delivery_time_min | Excluded | Actual delivery duration is not available when the order is placed. |
| prep_time_min | Excluded | Actual preparation duration is not assumed to be available at the prediction time. |
| rider_load | Excluded | Its availability at the prediction time has not been established. |

The cancellation model uses only information available at order time.
"""

if leakage_register_path.exists():
    leakage_register = leakage_register_path.read_text(encoding="utf-8")
else:
    leakage_register = "# Feature Leakage Register\n"

stage2_heading = "## Stage 2: Cancellation-risk feature availability"

if stage2_heading in leakage_register:
    start = leakage_register.index(stage2_heading)
    next_section = leakage_register.find("\n## ", start + len(stage2_heading))

    if next_section == -1:
        leakage_register = leakage_register[:start].rstrip()
    else:
        leakage_register = (
            leakage_register[:start].rstrip()
            + "\n\n"
            + leakage_register[next_section + 1:]
        ).rstrip()

leakage_register = (
    leakage_register.rstrip()
    + "\n\n"
    + stage2_leakage_section.strip()
    + "\n"
)

leakage_register_path.write_text(
    leakage_register, encoding="utf-8"
)

# Add Task 10 results to the existing report.
task10_report = f"""## Task 10: Data leakage demonstration

- Features used: `refund_issued`, `delivery_time_min`
- Test ROC-AUC using leaked features: **{leakage_roc_auc:.4f}**

These features are excluded from the final cancellation model because they are unavailable at order time. The exclusions of `prep_time_min` and `rider_load` follow the same availability decisions documented in the Stage 1 leakage register.

"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task10_heading = "## Task 10: Data leakage demonstration"

if task10_heading in existing_report:
    start = existing_report.index(task10_heading)
    next_section = existing_report.find("\n## Task ", start + len(task10_heading))
    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = existing_report[:start] + existing_report[next_section + 1:]

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task10_report,
    encoding="utf-8"
)

print("Task 10 leakage register and report updated.")



# --------------------------------------------------
# TASK 11: Logistic regression and class weighting
# --------------------------------------------------

print("\nTASK 11: LOGISTIC REGRESSION")

# Remove the target and all unavailable or leaked features.
EXCLUDED_FEATURES = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "prep_time_min",
    "rider_load"
]

X_train = train.drop(columns=EXCLUDED_FEATURES)
X_test = test.drop(columns=EXCLUDED_FEATURES)

# Learn restaurant frequencies from training data only.
restaurant_frequency = (
    train["restaurant_id"].value_counts().to_dict()
)

# Build the Stage 1 feature engineering and preprocessing pipeline.
def create_logistic_pipeline(class_weight=None):
    feature_builder = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": restaurant_frequency},
        validate=False
    )

    preprocessor = build_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
        linear_model=True
    )

    return Pipeline([
        ("features", feature_builder),
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight=class_weight
        ))
    ])


# Evaluate a model at the default 0.5 threshold.
def evaluate_classifier(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    precision = precision_score(
        y, predictions, zero_division=0
    )
    recall = recall_score(
        y, predictions, zero_division=0
    )
    f1 = f1_score(
        y, predictions, zero_division=0
    )

    # Calculate metrics manually from confusion matrix cells.
    manual_precision = tp / (tp + fp) if tp + fp else 0.0
    manual_recall = tp / (tp + fn) if tp + fn else 0.0
    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if manual_precision + manual_recall else 0.0
    )

    # Verify manual calculations against sklearn.
    assert abs(precision - manual_precision) < 1e-12
    assert abs(recall - manual_recall) < 1e-12
    assert abs(f1 - manual_f1) < 1e-12

    return {
        "matrix": matrix,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "manual_precision": manual_precision,
        "manual_recall": manual_recall,
        "manual_f1": manual_f1,
        "probabilities": probabilities,
        "predictions": predictions
    }


# Model 1: Default logistic regression.
default_logistic = create_logistic_pipeline()
default_logistic.fit(X_train, y_train)

default_results = evaluate_classifier(
    default_logistic, X_test, y_test
)

# Model 2: Class-weighted logistic regression.
balanced_logistic = create_logistic_pipeline(
    class_weight="balanced"
)
balanced_logistic.fit(X_train, y_train)

balanced_results = evaluate_classifier(
    balanced_logistic, X_test, y_test
)

# Print evaluation results.
for model_name, results in [
    ("Default Logistic Regression", default_results),
    ("Class-Weighted Logistic Regression", balanced_results)
]:
    print(f"\n{model_name}")
    print("Confusion matrix:")
    print(results["matrix"])
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-score:  {results['f1']:.4f}")
    print("Manual calculations:")
    print(f"Precision: {results['manual_precision']:.4f}")
    print(f"Recall:    {results['manual_recall']:.4f}")
    print(f"F1-score:  {results['manual_f1']:.4f}")
    print("Manual metric assertions passed.")


# Show predictions and probabilities for five test orders.
five_order_results = pd.DataFrame({
    "order_id": test["order_id"].head(5).values,
    "actual_cancelled": y_test.head(5).values,
    "predicted_class": default_results["predictions"][:5],
    "cancellation_probability": (
        default_results["probabilities"][:5]
    )
})

print("\nFIVE TEST ORDER PREDICTIONS")
print(five_order_results.to_string(index=False))


# Add Task 11 results to the report.
def format_task11_model(name, results):
    tn, fp, fn, tp = results["matrix"].ravel()

    return f"""### {name}

Confusion matrix (rows = actual, columns = predicted):

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actual not cancelled | {tn} | {fp} |
| Actual cancelled | {fn} | {tp} |

- Precision: **{results['precision']:.4f}**
- Recall: **{results['recall']:.4f}**
- F1-score: **{results['f1']:.4f}**

- Manually calculated precision: **{results['manual_precision']:.4f}**
- Manually calculated recall: **{results['manual_recall']:.4f}**
- Manually calculated F1-score: **{results['manual_f1']:.4f}**

Manual calculations from the confusion matrix matched the scikit-learn metrics.
"""


task11_report = """## Task 11: Logistic regression

Both models use the Stage 1 preprocessing design, with drop-first one-hot encoding for logistic regression. Evaluation uses a probability threshold of 0.5.

"""

task11_report += format_task11_model(
    "Default logistic regression", default_results
)

task11_report += format_task11_model(
    "Class-weighted logistic regression", balanced_results
)

task11_report += """

Predictions below are from the default logistic regression model at a 0.5 threshold.

### Five test-order predictions

| Order ID | Actual class | Predicted class | Cancellation probability |
|---|---:|---:|---:|
"""

for _, row in five_order_results.iterrows():
    task11_report += (
        f"| {row['order_id']} | {row['actual_cancelled']} "
        f"| {row['predicted_class']} "
        f"| {row['cancellation_probability']:.4f} |\n"
    )

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task11_heading = "## Task 11: Logistic regression"

if task11_heading in existing_report:
    start = existing_report.index(task11_heading)
    next_section = existing_report.find(
        "\n## Task ", start + len(task11_heading)
    )
    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task11_report,
    encoding="utf-8"
)

print("\nTask 11 manual metric assertions passed.")
print("Task 11 results added to the report.")


# --------------------------------------------------
# TASK 12: Compare five models using cross-validation
# --------------------------------------------------

print("\nTASK 12: FIVE-FOLD CROSS-VALIDATION")


# Learn restaurant frequencies separately in each training fold.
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


# XGBoost calculates class weight separately in each training fold.
class FoldXGBoostClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, random_state=42, n_jobs=-1):
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.classes_ = np.unique(y)

        negative = (y == 0).sum()
        positive = (y == 1).sum()

        self.model_ = XGBClassifier(
            scale_pos_weight=negative / positive,
            random_state=self.random_state,
            eval_metric="logloss",
            n_jobs=self.n_jobs
        )

        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# Create the same stratified folds for all five approaches.
cv_splitter = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_folds = list(
    cv_splitter.split(X_train, y_train)
)


# Common evaluation metrics.
scoring_metrics = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}


# Build a fresh pipeline for each model.
def create_cv_pipeline(model_type):

    feature_builder = FoldRestaurantFeatureBuilder()

    if model_type == "default_logistic":
        preprocessor = build_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            linear_model=True
        )

        model = LogisticRegression(max_iter=1000)

        return Pipeline([
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    elif model_type == "weighted_logistic":
        preprocessor = build_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            linear_model=True
        )

        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )

        return Pipeline([
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    elif model_type == "smote_logistic":
        preprocessor = build_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            linear_model=True
        )

        return ImbPipeline([
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000))
        ])

    elif model_type == "random_forest":
        preprocessor = build_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            linear_model=False
        )

        model = RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        return Pipeline([
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    elif model_type == "xgboost":
        preprocessor = build_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
            linear_model=False
        )

        model = FoldXGBoostClassifier()

        return Pipeline([
            ("features", feature_builder),
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Define the five approaches.
cv_models = {
    "Default Logistic Regression": "default_logistic",
    "Class-Weighted Logistic Regression": "weighted_logistic",
    "SMOTE Logistic Regression": "smote_logistic",
    "Class-Weighted Random Forest": "random_forest",
    "XGBoost": "xgboost"
}


# Evaluate all approaches using exactly the same folds.
cv_results = {}

for model_name, model_type in cv_models.items():

    print(f"\nEvaluating: {model_name}")

    model_pipeline = create_cv_pipeline(model_type)

    scores = cross_validate(
        model_pipeline,
        X_train,
        y_train,
        cv=cv_folds,
        scoring=scoring_metrics,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    cv_results[model_name] = {
        "precision": scores["test_precision"].mean(),
        "recall": scores["test_recall"].mean(),
        "f1": scores["test_f1"].mean(),
        "pr_auc": scores["test_pr_auc"].mean(),
        "roc_auc": scores["test_roc_auc"].mean(),
        "pr_auc_std": scores["test_pr_auc"].std(ddof=1)
    }


# Create the comparison table.
cv_comparison = pd.DataFrame(cv_results).T

assert np.isfinite(cv_comparison.to_numpy()).all(), (
    "Cross-validation produced invalid metric values."
)

cv_comparison = cv_comparison[
    ["precision", "recall", "f1", "pr_auc", "roc_auc", "pr_auc_std"]
]

print("\nCROSS-VALIDATION COMPARISON")
print(cv_comparison.round(4).to_string())


# Select the model with the highest mean PR-AUC.
ranked_models = cv_comparison.sort_values(
    "pr_auc",
    ascending=False
)

best_model_name = ranked_models.index[0]
best_pr_auc = ranked_models.iloc[0]["pr_auc"]
best_pr_auc_std = ranked_models.iloc[0]["pr_auc_std"]

print(f"\nBest model by mean PR-AUC: {best_model_name}")
print(f"Mean PR-AUC: {best_pr_auc:.4f}")
print(f"PR-AUC fold standard deviation: {best_pr_auc_std:.4f}")


# Check whether the top two models are close.
if len(ranked_models) > 1:

    second_model_name = ranked_models.index[1]
    second_pr_auc = ranked_models.iloc[1]["pr_auc"]

    pr_auc_difference = best_pr_auc - second_pr_auc

    if pr_auc_difference < best_pr_auc_std:
        near_tie_message = (
            f"Near-tie: {best_model_name} and "
            f"{second_model_name} differ in mean PR-AUC "
            f"by {pr_auc_difference:.4f}, which is less than "
            f"the leading model's fold standard deviation "
            f"of {best_pr_auc_std:.4f}."
        )
    else:
        near_tie_message = (
            f"{best_model_name} leads the second-best model "
            f"by {pr_auc_difference:.4f} mean PR-AUC."
        )

else:
    near_tie_message = "Only one model was evaluated."

print(near_tie_message)


# Add Task 12 results to the report.
task12_report = """## Task 12: Five-fold cross-validation

All five approaches were evaluated using the same stratified five-fold
splits, with shuffling and random_state=42. SMOTE was applied only
inside each training fold through an imbalanced-learn pipeline.
Validation folds were not oversampled.

"""

task12_report += (
    "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | "
    "PR-AUC fold std. |\n"
)

task12_report += (
    "|---|---:|---:|---:|---:|---:|---:|\n"
)

for model_name, row in cv_comparison.iterrows():
    task12_report += (
        f"| {model_name} "
        f"| {row['precision']:.4f} "
        f"| {row['recall']:.4f} "
        f"| {row['f1']:.4f} "
        f"| {row['pr_auc']:.4f} "
        f"| {row['roc_auc']:.4f} "
        f"| {row['pr_auc_std']:.4f} |\n"
    )

task12_report += f"""

**Selected model:** {best_model_name}

It was selected because it achieved the highest mean cross-validation
PR-AUC of {best_pr_auc:.4f}.

{near_tie_message}

"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task12_heading = "## Task 12: Five-fold cross-validation"

if task12_heading in existing_report:
    start = existing_report.index(task12_heading)

    next_section = existing_report.find(
        "\n## Task ", start + len(task12_heading)
    )

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task12_report,
    encoding="utf-8"
)

print("\nTask 12 cross-validation comparison added to the report.")


# --------------------------------------------------
# TASK 13: Decision tree and pruning
# --------------------------------------------------

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

print("\nTASK 13: VALIDATION-BASED DECISION TREE PRUNING")

# Create a validation split using training data only.
X_tree_subtrain, X_tree_validation, y_tree_subtrain, y_tree_validation = (
    train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )
)

# Fit feature engineering using only the subtraining data.
tree_feature_builder = FoldRestaurantFeatureBuilder()

X_tree_subtrain_features = tree_feature_builder.fit_transform(
    X_tree_subtrain,
    y_tree_subtrain
)

X_tree_validation_features = tree_feature_builder.transform(
    X_tree_validation
)

# Fit preprocessing using only the subtraining data.
tree_preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=False
)

X_tree_subtrain_processed = tree_preprocessor.fit_transform(
    X_tree_subtrain_features
)

X_tree_validation_processed = tree_preprocessor.transform(
    X_tree_validation_features
)

print("\nDATA SPLIT")
print(f"Subtraining rows: {len(X_tree_subtrain)}")
print(f"Validation rows: {len(X_tree_validation)}")

# Compare pruning configurations using validation PR-AUC.
tree_configurations = [
    {"max_depth": 4, "min_samples_leaf": 10},
    {"max_depth": 4, "min_samples_leaf": 20},
    {"max_depth": 6, "min_samples_leaf": 10},
    {"max_depth": 6, "min_samples_leaf": 20},
    {"max_depth": 8, "min_samples_leaf": 10},
    {"max_depth": 8, "min_samples_leaf": 20},
    {"max_depth": 10, "min_samples_leaf": 20},
    {"max_depth": None, "min_samples_leaf": 20},
]

tree_results = []

for config in tree_configurations:

    candidate_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        random_state=42
    )

    candidate_tree.fit(
        X_tree_subtrain_processed,
        y_tree_subtrain
    )

    validation_probabilities = candidate_tree.predict_proba(
        X_tree_validation_processed
    )[:, 1]

    validation_pr_auc = average_precision_score(
        y_tree_validation,
        validation_probabilities
    )

    tree_results.append({
        "max_depth": config["max_depth"],
        "min_samples_leaf": config["min_samples_leaf"],
        "validation_pr_auc": validation_pr_auc,
        "model": candidate_tree
    })

# Select the tree with the highest validation PR-AUC.
best_tree_result = max(
    tree_results,
    key=lambda result: result["validation_pr_auc"]
)

pruned_tree = best_tree_result["model"]

# Calculate training PR-AUC as a diagnostic.
train_probabilities = pruned_tree.predict_proba(
    X_tree_subtrain_processed
)[:, 1]

train_pr_auc = average_precision_score(
    y_tree_subtrain,
    train_probabilities
)

validation_pr_auc = best_tree_result["validation_pr_auc"]

print("\nPRUNING CONFIGURATION RESULTS")

for result in tree_results:
    print(
        f"max_depth={result['max_depth']}, "
        f"min_samples_leaf={result['min_samples_leaf']}, "
        f"validation PR-AUC={result['validation_pr_auc']:.4f}"
    )

print("\nSELECTED TREE")
print(f"Max depth: {best_tree_result['max_depth']}")
print(
    "Minimum samples per leaf: "
    f"{best_tree_result['min_samples_leaf']}"
)
print(f"Training PR-AUC: {train_pr_auc:.4f}")
print(f"Validation PR-AUC: {validation_pr_auc:.4f}")

# Manually calculate root-node Gini impurity.
root_class_counts = np.bincount(
    y_tree_subtrain,
    minlength=2
)

root_class_proportions = (
    root_class_counts / root_class_counts.sum()
)

manual_root_gini = (
    1 - np.sum(root_class_proportions ** 2)
)

tree_root_gini = pruned_tree.tree_.impurity[0]

print("\nROOT GINI IMPURITY")
print(f"Manual Gini: {manual_root_gini:.12f}")
print(f"Tree Gini:   {tree_root_gini:.12f}")

assert abs(manual_root_gini - tree_root_gini) < 1e-9

print("Root Gini assertion passed.")

# Display readable rules from the selected tree.
feature_names = tree_preprocessor.get_feature_names_out()

tree_rules = export_text(
    pruned_tree,
    feature_names=list(feature_names),
    max_depth=4
)

print("\nSELECTED TREE RULES")
print(tree_rules)

# Prepare the pruning comparison table for the report.
configuration_rows = []

for result in tree_results:
    configuration_rows.append(
        "| "
        f"{result['max_depth']} | "
        f"{result['min_samples_leaf']} | "
        f"{result['validation_pr_auc']:.4f} |"
    )

configuration_table = "\n".join(configuration_rows)

selected_depth = best_tree_result["max_depth"]
selected_leaf_size = best_tree_result["min_samples_leaf"]

task13_report = f"""## Task 13: Decision tree and pruning

A stratified validation split was created from the training data.
The validation set contains 20% of the original training data.
The test dataset was not used for pruning selection.

### Pruning configuration comparison

| Max depth | Minimum samples per leaf | Validation PR-AUC |
|---:|---:|---:|
{configuration_table}

### Selected decision tree

- Selected max depth: **{selected_depth}**
- Selected minimum samples per leaf: **{selected_leaf_size}**
- Training PR-AUC: **{train_pr_auc:.4f}**
- Validation PR-AUC: **{validation_pr_auc:.4f}**

The configuration was selected using validation PR-AUC only.
Training PR-AUC is reported as a diagnostic and was not used for selection.

### Root-node Gini calculation

The manually calculated root Gini impurity is **{manual_root_gini:.12f}**.
The decision tree root impurity is **{tree_root_gini:.12f}**.
The assertion comparing both values passed within a tolerance of 1e-9.

### Selected decision tree rules

```text
{tree_rules}
```

### Methodology note

An earlier version of this task compared pruning configurations using test PR-AUC.
That exposed the test set during the earlier model-selection process.
The corrected procedure uses training/validation data only.
This earlier exposure cannot be reversed, so the test set must not be
described as an untouched final evaluation set.
"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task13_heading = "## Task 13: Decision tree and pruning"

if task13_heading in existing_report:
    start = existing_report.index(task13_heading)
    next_section = existing_report.find(
        "\n## Task ", start + len(task13_heading)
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

print("\nTask 13 results added to the report.")


# --------------------------------------------------
# TASK 14: Find the best cancellation threshold
# --------------------------------------------------

from sklearn.model_selection import cross_val_predict
import json

print("\nTASK 14: COST-BASED THRESHOLD OPTIMISATION")

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15

cv_model_type = cv_models[best_model_name]

selected_cv_pipeline = create_cv_pipeline(cv_model_type)

oof_probabilities = cross_val_predict(
    selected_cv_pipeline,
    X_train,
    y_train,
    cv=cv_folds,
    method="predict_proba",
    n_jobs=1
)[:, 1]


# Evaluate thresholds from 0.05 to 0.95.
threshold_values = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

threshold_results = []

for threshold in threshold_values:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(y_train)
    ) * 1000

    threshold_results.append({
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_cost": total_cost,
        "cost_per_1000": cost_per_1000
    })


threshold_table = pd.DataFrame(threshold_results)

best_threshold_row = threshold_table.loc[
    threshold_table["total_cost"].idxmin()
]

best_threshold = float(best_threshold_row["threshold"])

print("\nBEST TRAINING OOF THRESHOLD")
print(f"Threshold: {best_threshold:.2f}")
print(
    f"Estimated cost per 1,000 orders: "
    f"INR {best_threshold_row['cost_per_1000']:.2f}"
)


# Fit the selected model on the complete training set.
final_cv_pipeline = create_cv_pipeline(cv_model_type)
final_cv_pipeline.fit(X_train, y_train)

test_probabilities = final_cv_pipeline.predict_proba(
    X_test
)[:, 1]


# Evaluate a probability threshold.
def evaluate_cost_threshold(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {
        "threshold": threshold,
        "matrix": matrix,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost": total_cost,
        "cost_per_1000": cost_per_1000,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        )
    }


best_threshold_test = evaluate_cost_threshold(
    y_test,
    test_probabilities,
    best_threshold
)

default_threshold_test = evaluate_cost_threshold(
    y_test,
    test_probabilities,
    0.5
)


print("\nTEST RESULTS AT SELECTED THRESHOLD")
print(f"Threshold: {best_threshold:.2f}")
print(best_threshold_test["matrix"])
print(f"Precision: {best_threshold_test['precision']:.4f}")
print(f"Recall:    {best_threshold_test['recall']:.4f}")
print(
    f"Cost per 1,000 orders: "
    f"INR {best_threshold_test['cost_per_1000']:.2f}"
)

print("\nTEST RESULTS AT DEFAULT THRESHOLD 0.50")
print(default_threshold_test["matrix"])
print(f"Precision: {default_threshold_test['precision']:.4f}")
print(f"Recall:    {default_threshold_test['recall']:.4f}")
print(
    f"Cost per 1,000 orders: "
    f"INR {default_threshold_test['cost_per_1000']:.2f}"
)


# Save the selected threshold.
models_dir = ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

threshold_path = models_dir / "cancel_threshold.json"

threshold_data = {
    "selected_model": best_model_name,
    "threshold": best_threshold,
    "false_negative_cost_inr": FALSE_NEGATIVE_COST,
    "false_positive_cost_inr": FALSE_POSITIVE_COST,
    "selection_method": (
        "Minimum cost using out-of-fold training probabilities"
    ),
    "cv_folds": 5,
    "random_state": 42
}

with open(threshold_path, "w", encoding="utf-8") as file:
    json.dump(threshold_data, file, indent=4)

print(f"\nThreshold saved to: {threshold_path}")


# Add Task 14 results to the report.
task14_report = f"""## Task 14: Cost-based threshold optimisation

The selected model was **{best_model_name}**.

The threshold was selected using out-of-fold training probabilities.
Thresholds from 0.05 to 0.95 were evaluated using the business costs:
INR 120 per false negative and INR 15 per false positive.

- Selected threshold: **{best_threshold:.2f}**
- Estimated training OOF cost per 1,000 orders: **INR {best_threshold_row['cost_per_1000']:.2f}**

### Test results

| Metric | Selected threshold ({best_threshold:.2f}) | Default threshold (0.50) |
|---|---:|---:|
| True negatives | {best_threshold_test['tn']} | {default_threshold_test['tn']} |
| False positives | {best_threshold_test['fp']} | {default_threshold_test['fp']} |
| False negatives | {best_threshold_test['fn']} | {default_threshold_test['fn']} |
| True positives | {best_threshold_test['tp']} | {default_threshold_test['tp']} |
| Precision | {best_threshold_test['precision']:.4f} | {default_threshold_test['precision']:.4f} |
| Recall | {best_threshold_test['recall']:.4f} | {default_threshold_test['recall']:.4f} |
| Cost per 1,000 orders | INR {best_threshold_test['cost_per_1000']:.2f} | INR {default_threshold_test['cost_per_1000']:.2f} |

The selected threshold was saved to `models/cancel_threshold.json`.
"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task14_heading = "## Task 14: Cost-based threshold optimisation"

if task14_heading in existing_report:
    start = existing_report.index(task14_heading)
    next_section = existing_report.find(
        "\n## Task ", start + len(task14_heading)
    )

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task14_report,
    encoding="utf-8"
)

print("\nTask 14 results added to the report.")


# --------------------------------------------------
# TASK 15: Explain predictions using SHAP
# --------------------------------------------------

import shap

print("\nTASK 15: SHAP MODEL EXPLANATIONS")


# Prepare feature engineering and preprocessing.
shap_feature_builder = FoldRestaurantFeatureBuilder()
shap_feature_builder.fit(X_train, y_train)

X_train_features = shap_feature_builder.transform(X_train)
X_test_features = shap_feature_builder.transform(X_test)

shap_preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=False
)

X_train_processed = shap_preprocessor.fit_transform(
    X_train_features
)

X_test_processed = shap_preprocessor.transform(
    X_test_features
)

shap_feature_names = shap_preprocessor.get_feature_names_out()


# Train XGBoost using the training-set class ratio.
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

shap_xgb_model = XGBClassifier(
    scale_pos_weight=negative_count / positive_count,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

shap_xgb_model.fit(
    X_train_processed,
    y_train
)


# Calculate SHAP values using TreeExplainer.
shap_explainer = shap.TreeExplainer(shap_xgb_model)

shap_explanation = shap_explainer(
    X_test_processed
)

shap_values = np.asarray(shap_explanation.values)
base_values = np.asarray(shap_explanation.base_values)

# Confirm binary classification SHAP output dimensions.
assert shap_values.ndim == 2
assert shap_values.shape[1] == len(shap_feature_names)


# Calculate overall feature importance.
mean_absolute_shap = np.abs(shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "feature": shap_feature_names,
    "mean_absolute_shap": mean_absolute_shap
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

top_five_shap = shap_importance.head(5)

print("\nTOP FIVE FEATURES BY MEAN ABSOLUTE SHAP VALUE")
print(top_five_shap.to_string(index=False))


# Select three test orders using predicted cancellation risk.
xgb_test_probabilities = shap_xgb_model.predict_proba(
    X_test_processed
)[:, 1]

highest_risk_index = int(
    np.argmax(xgb_test_probabilities)
)

median_risk_index = int(
    np.argsort(xgb_test_probabilities)[
        len(xgb_test_probabilities) // 2
    ]
)

lowest_risk_index = int(
    np.argmin(xgb_test_probabilities)
)

selected_orders = [
    ("Highest-risk order", highest_risk_index),
    ("Near-median-risk order", median_risk_index),
    ("Lowest-risk order", lowest_risk_index)
]


# Explain each selected order.
individual_explanations = []

for order_label, order_index in selected_orders:

    order_shap_values = shap_values[order_index]

    order_base_value = float(
        np.asarray(
            base_values[order_index]
        ).reshape(-1)[0]
    )

    # XGBoost raw output is the log-odds margin.
    raw_model_output = float(
        shap_xgb_model.predict(
            X_test_processed[
                order_index:order_index + 1
            ],
            output_margin=True
        )[0]
    )

    # Verify SHAP additivity.
    reconstructed_output = (
        order_base_value + order_shap_values.sum()
    )

    additivity_difference = abs(
        reconstructed_output - raw_model_output
    )

    assert additivity_difference < 1e-4

    # Find the three largest feature contributions.
    top_three_indices = np.argsort(
        np.abs(order_shap_values)
    )[-3:][::-1]

    order_contributions = []

    for feature_index in top_three_indices:

        order_contributions.append({
            "feature": str(
                shap_feature_names[feature_index]
            ),
            "shap_value": float(
                order_shap_values[feature_index]
            )
        })

    # Identify the strongest positive and negative contributions.
    positive_contributions = [
        item for item in order_contributions
        if item["shap_value"] > 0
    ]

    negative_contributions = [
        item for item in order_contributions
        if item["shap_value"] < 0
    ]

    if positive_contributions:
        strongest_positive = max(
            positive_contributions,
            key=lambda item: item["shap_value"]
        )
        positive_text = (
            f"{strongest_positive['feature']} increases "
            f"the predicted cancellation risk"
        )
    else:
        positive_text = (
            "none of the three strongest contributions "
            "increases cancellation risk"
        )

    if negative_contributions:
        strongest_negative = min(
            negative_contributions,
            key=lambda item: item["shap_value"]
        )
        negative_text = (
            f"{strongest_negative['feature']} reduces "
            f"the predicted cancellation risk"
        )
    else:
        negative_text = (
            "none of the three strongest contributions "
            "reduces cancellation risk"
        )

    operations_interpretation = (
        f"The model assigns this order a cancellation probability "
        f"of {xgb_test_probabilities[order_index]:.1%}. "
        f"{positive_text}, while {negative_text}."
    )

    individual_explanations.append({
        "label": order_label,
        "index": order_index,
        "order_id": str(
            test.iloc[order_index]["order_id"]
        ),
        "probability": float(
            xgb_test_probabilities[order_index]
        ),
        "base_value": order_base_value,
        "raw_output": raw_model_output,
        "additivity_difference": additivity_difference,
        "contributions": order_contributions,
        "operations_interpretation": operations_interpretation
    })

    print(f"\n{order_label}")
    print(
        f"Order ID: "
        f"{test.iloc[order_index]['order_id']}"
    )

    print(
        f"Cancellation probability: "
        f"{xgb_test_probabilities[order_index]:.4f}"
    )

    print(f"SHAP base value: {order_base_value:.6f}")

    print("Top three feature contributions:")

    for contribution in order_contributions:

        direction = (
            "increases cancellation risk"
            if contribution["shap_value"] > 0
            else "decreases cancellation risk"
        )

        print(
            f"{contribution['feature']}: "
            f"{contribution['shap_value']:+.6f} "
            f"({direction})"
        )

    print(f"Model raw output: {raw_model_output:.6f}")

    print(
        f"SHAP reconstruction difference: "
        f"{additivity_difference:.10f}"
    )

    print("SHAP additivity assertion passed.")
    print(f"Operations interpretation: {operations_interpretation}")


# Add Task 15 results to the report.
task15_report = """## Task 15: SHAP model explanations

XGBoost was trained for this explanation task. TreeExplainer was used
to calculate SHAP values. Positive SHAP values increase the model's
cancellation log-odds, while negative SHAP values decrease them.

### Top five features

| Feature | Mean absolute SHAP value |
|---|---:|
"""

for _, row in top_five_shap.iterrows():

    task15_report += (
        f"| {row['feature']} "
        f"| {row['mean_absolute_shap']:.6f} |\n"
    )

task15_report += "\n### Individual order explanations\n"

for explanation in individual_explanations:

    task15_report += f"""
#### {explanation['label']}

- Order ID: `{explanation['order_id']}`
- Cancellation probability: **{explanation['probability']:.4f}**
- SHAP base value: **{explanation['base_value']:.6f}**
- Model raw output (log-odds): **{explanation['raw_output']:.6f}**

| Feature | SHAP contribution |
|---|---:|
"""

    for contribution in explanation["contributions"]:

        task15_report += (
            f"| {contribution['feature']} "
            f"| {contribution['shap_value']:+.6f} |\n"
        )

    task15_report += f"""
- SHAP reconstruction difference: **{explanation['additivity_difference']:.10f}**
- Additivity assertion: **Passed**

Operations interpretation: {explanation['operations_interpretation']}

These are model associations, not proof that a feature causes cancellation.
"""

# Replace an existing Task 15 section if present.
existing_report = REPORT_PATH.read_text(encoding="utf-8")

task15_heading = "## Task 15: SHAP model explanations"

if task15_heading in existing_report:

    start = existing_report.index(task15_heading)

    next_section = existing_report.find(
        "\n## Task ", start + len(task15_heading)
    )

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task15_report,
    encoding="utf-8"
)

print("\nTask 15 results added to the report.")


# --------------------------------------------------
# TASK 16: Save the final cancellation pipeline
# --------------------------------------------------

import joblib
from sklearn.base import clone

print("\nTASK 16: SAVE FINAL CANCELLATION PIPELINE")


# Identify the model selected in Task 12.
selected_model_type = cv_models[best_model_name]

selected_model_template = create_cv_pipeline(
    selected_model_type
).named_steps["model"]

final_classifier = clone(selected_model_template)


# Use the correct encoding for the selected model.
use_linear_preprocessing = selected_model_type in [
    "default_logistic",
    "weighted_logistic",
    "smote_logistic"
]

final_preprocessor = build_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    linear_model=use_linear_preprocessing
)


# Keep feature engineering as the first pipeline step.
final_steps = [
    (
        "features",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": restaurant_frequency},
            validate=False
        )
    ),
    ("preprocessor", final_preprocessor)
]


# Apply SMOTE during final training only if it was the selected approach.
if selected_model_type == "smote_logistic":

    final_steps.append(
        ("smote", SMOTE(random_state=42))
    )


final_steps.append(
    ("model", final_classifier)
)


# Use an imbalanced-learn pipeline when SMOTE is selected.
if selected_model_type == "smote_logistic":

    final_cancel_pipeline = ImbPipeline(final_steps)

else:

    final_cancel_pipeline = Pipeline(final_steps)


# Fit the final pipeline on the complete training dataset.
final_cancel_pipeline.fit(X_train, y_train)


# Check predictions before saving.
sample_probabilities_before_save = (
    final_cancel_pipeline.predict_proba(
        X_test.head(5)
    )[:, 1]
)

assert np.isfinite(sample_probabilities_before_save).all()

print("Final pipeline prediction check passed.")


# Save the fitted pipeline.
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

pipeline_path = MODEL_DIR / "cancel_pipeline.joblib"

joblib.dump(
    final_cancel_pipeline,
    pipeline_path
)


# Check the saved model size.
pipeline_size_bytes = pipeline_path.stat().st_size
pipeline_size_mb = pipeline_size_bytes / (1024 * 1024)

print(f"\nSelected model: {best_model_name}")
print(f"Saved pipeline: {pipeline_path}")
print(f"Pipeline size: {pipeline_size_mb:.4f} MB")

assert pipeline_size_bytes < 25 * 1024 * 1024

print("Pipeline size assertion passed.")


# Reload the saved pipeline and verify its predictions.
loaded_cancel_pipeline = joblib.load(pipeline_path)

sample_probabilities_after_load = (
    loaded_cancel_pipeline.predict_proba(
        X_test.head(5)
    )[:, 1]
)

assert np.allclose(
    sample_probabilities_before_save,
    sample_probabilities_after_load,
    atol=1e-10
)

print("Saved pipeline reload check passed.")


# Verify the threshold file created in Task 14.
threshold_path = MODEL_DIR / "cancel_threshold.json"

assert threshold_path.exists(), (
    "Threshold file is missing. Check Task 14."
)

with open(threshold_path, "r", encoding="utf-8") as file:
    saved_threshold_data = json.load(file)

saved_threshold = saved_threshold_data.get(
    "threshold",
    saved_threshold_data.get("selected_threshold")
)

assert saved_threshold is not None
assert 0.05 <= float(saved_threshold) <= 0.95

print(f"Threshold file verified: {threshold_path}")
print(f"Saved cancellation threshold: {float(saved_threshold):.2f}")


# Add Task 16 results to the report.
task16_report = f"""## Task 16: Save final cancellation pipeline

- Selected model from Task 12: **{best_model_name}**
- Pipeline file: `models/cancel_pipeline.joblib`
- Pipeline size: **{pipeline_size_mb:.4f} MB**
- Maximum permitted size: **25 MB**
- Pipeline size assertion: **Passed**
- Saved pipeline reload check: **Passed**
- Threshold file: `models/cancel_threshold.json`
- Selected cancellation threshold: **{float(saved_threshold):.2f}**
- Threshold verification: **Passed**

The fitted pipeline includes feature engineering as its first step,
followed by preprocessing and the selected classifier. It was fitted
using the complete training dataset. When SMOTE was selected, it was
applied during training and is not applied during prediction.
"""

existing_report = REPORT_PATH.read_text(encoding="utf-8")

task16_heading = "## Task 16: Save final cancellation pipeline"

if task16_heading in existing_report:

    start = existing_report.index(task16_heading)

    next_section = existing_report.find(
        "\n## Task ", start + len(task16_heading)
    )

    if next_section == -1:
        existing_report = existing_report[:start]
    else:
        existing_report = (
            existing_report[:start]
            + existing_report[next_section + 1:]
        )

REPORT_PATH.write_text(
    existing_report.rstrip() + "\n\n" + task16_report,
    encoding="utf-8"
)

print("\nTask 16 results added to the report.")
print("Tasks 9–16 code is now assembled.")
