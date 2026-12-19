# ============================================================
# PART B — STAGE 3: NEURAL NETWORK CHALLENGER
# ============================================================

# Task 17: Build the neural-network architecture

import sys
from pathlib import Path
import copy

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    log_loss,
    confusion_matrix,
    accuracy_score
)
from torch.utils.data import TensorDataset, DataLoader
import json

# Reproducibility
import random

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Load the fitted Stage 2 pipeline
pipeline_path = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"

stage2_pipeline = joblib.load(pipeline_path)


# Load training data
train = pd.read_csv(
    PROJECT_ROOT / "data" / "train.csv",
    keep_default_na=False,
    na_values=[""]
)

# Remove the target and columns unavailable at prediction time
EXCLUDED_FEATURES = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "prep_time_min",
    "rider_load"
]

X_train_raw = train.drop(columns=EXCLUDED_FEATURES)


# Reuse Stage 2 feature engineering and fitted preprocessing
feature_frame = stage2_pipeline.named_steps["features"].transform(
    X_train_raw
)

X_train_processed = stage2_pipeline.named_steps["preprocessor"].transform(
    feature_frame
)

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

X_train_processed = np.asarray(
    X_train_processed,
    dtype=np.float32
)

input_dim = X_train_processed.shape[1]


# Define the neural network
class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        self.output = nn.Linear(32, 1)

        # He initialization
        for layer in [self.fc1, self.fc2, self.output]:
            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))

        return self.output(x).squeeze(1)


# Create the model
model = CancellationMLP(input_dim)

# Calculate expected trainable parameters
expected_parameters = (
    (input_dim * 64 + 64)
    + (64 * 32 + 32)
    + (32 * 1 + 1)
    + (2 * 64)
    + (2 * 32)
)

actual_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

assert actual_parameters == expected_parameters, (
    "Parameter count verification failed."
)

print("Task 17 completed successfully.")
print(f"Input features: {input_dim}")
print(f"Parameter count by formula: {expected_parameters}")
print(f"Parameter count from model: {actual_parameters}")
print("Architecture: Input → 64 → 32 → 1")


# ============================================================
# Task 18: Configure loss function and optimizer
# ============================================================

# Extract the cancellation target
y_train = train["cancelled"].astype(int).to_numpy()

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTask 18 completed successfully.")
print(f"Total training samples: {len(y_train)}")
print("Optimizer: Adam")


# ============================================================
# Task 19: Prepare training and validation data
# ============================================================

from sklearn.model_selection import train_test_split

# Split training data while preserving class proportions
X_train_part, X_val, y_train_part, y_val = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Calculate class weight using training subset only
negative_count = np.sum(y_train_part == 0)
positive_count = np.sum(y_train_part == 1)

positive_weight = negative_count / positive_count

pos_weight_tensor = torch.tensor(
    [positive_weight],
    dtype=torch.float32
)

# Weighted binary cross-entropy loss
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight_tensor
)

# Convert data into PyTorch tensors
X_train_tensor = torch.tensor(
    X_train_part,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train_part,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
)

# Create training dataset and DataLoader
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True,
    drop_last=False
)

print("\nTask 19 completed successfully.")
print(f"Training samples: {len(X_train_part)}")
print(f"Validation samples: {len(X_val)}")
print(f"Training batches: {len(train_loader)}")
print(f"Batch size: {train_loader.batch_size}")
print(f"Non-cancelled training samples: {negative_count}")
print(f"Cancelled training samples: {positive_count}")
print(f"Positive class weight: {positive_weight:.4f}")
print(f"Training cancellation rate: {y_train_part.mean():.4f}")
print(f"Validation cancellation rate: {y_val.mean():.4f}")
print("Loss function: BCEWithLogitsLoss")


# ============================================================
# Task 20: Train, evaluate and save the neural network
# ============================================================

MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

history = []
best_val_pr_auc = -float("inf")
best_model_state = None
epochs_without_improvement = 0
stopped_epoch = None

model_path = PROJECT_ROOT / "models" / "cancel_mlp.pt"
model_path.parent.mkdir(parents=True, exist_ok=True)

for epoch in range(1, MAX_EPOCHS + 1):

    # Training phase
    model.train()
    total_train_loss = 0.0

    for batch_X, batch_y in train_loader:

        # Step 1: Clear previous gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        logits = model(batch_X)

        # Step 3: Calculate loss
        loss = criterion(logits, batch_y)

        # Step 4: Backward pass
        loss.backward()

        # Step 5: Update model parameters
        optimizer.step()

        total_train_loss += loss.item() * len(batch_y)

    average_train_loss = total_train_loss / len(train_dataset)

    # Validation phase without gradient tracking
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val_tensor)
        val_probabilities = torch.sigmoid(val_logits).numpy()

    val_pr_auc = average_precision_score(
        y_val,
        val_probabilities
    )

    # Update learning-rate scheduler
    scheduler.step(val_pr_auc)

    # Read learning rate after scheduler update
    current_lr = optimizer.param_groups[0]["lr"]

    # Save training history
    history.append({
        "epoch": epoch,
        "train_loss": average_train_loss,
        "validation_pr_auc": val_pr_auc,
        "learning_rate": current_lr,
        "early_stopping": False
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train Loss: {average_train_loss:.4f} | "
        f"Validation PR-AUC: {val_pr_auc:.4f} | "
        f"Learning Rate: {current_lr:.6f}"
    )

    # Save the best model weights
    if val_pr_auc > best_val_pr_auc:
        best_val_pr_auc = val_pr_auc
        best_model_state = copy.deepcopy(model.state_dict())

        torch.save(best_model_state, model_path)

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        history[-1]["early_stopping"] = True
        stopped_epoch = epoch
        print(f"Early stopping triggered at epoch {epoch}.")
        break

# Create a fresh model and reload the best checkpoint
reloaded_model = CancellationMLP(input_dim)

reloaded_model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

reloaded_model.eval()

# Reconstruct the best model for prediction comparison
best_model = CancellationMLP(input_dim)

best_model.load_state_dict(best_model_state)
best_model.eval()

# Verify validation logits match after reloading
with torch.no_grad():
    best_logits = best_model(X_val_tensor).numpy()
    reloaded_logits = reloaded_model(X_val_tensor).numpy()

assert np.allclose(
    best_logits,
    reloaded_logits,
    atol=1e-6
), "Reloaded model logits do not match the best model."

print("\nTask 20 completed successfully.")
print(f"Epochs completed: {len(history)}")
print(f"Best validation PR-AUC: {best_val_pr_auc:.4f}")
print(f"Best epoch: {max(history, key=lambda row: row['validation_pr_auc'])['epoch']}")
print(f"Early stopping epoch: {stopped_epoch if stopped_epoch else 'Not triggered'}")
print(f"Saved model: {model_path}")
print("Checkpoint reload assertion passed.")

# Display training history
print("\nTraining History:")
print("Epoch | Train Loss | Validation PR-AUC | Learning Rate | Status")

for row in history:
    status = "EARLY STOP" if row["early_stopping"] else ""

    print(
        f"{row['epoch']:5d} | "
        f"{row['train_loss']:.4f} | "
        f"{row['validation_pr_auc']:.4f} | "
        f"{row['learning_rate']:.6f} | "
        f"{status}"
    )

# ============================================================
# Task 21: Compare MLP with the Stage 2 Logistic Regression
# ============================================================

# Recreate the same stratified validation indices
train_indices, val_indices = train_test_split(
    np.arange(len(y_train)),
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Verify that the recreated split matches Task 19
assert np.array_equal(y_train[val_indices], y_val)


# Load the Stage 2 decision threshold
threshold_path = PROJECT_ROOT / "models" / "cancel_threshold.json"

with open(threshold_path, "r") as file:
    threshold_info = json.load(file)

selected_threshold = float(
    threshold_info["threshold"]
)

print(f"\nDecision threshold: {selected_threshold}")


# ------------------------------------------------------------
# 1. Validation comparison
# ------------------------------------------------------------

# Fit a copy of the Stage 2 classifier only on the training subset
stage2_validation_model = clone(
    stage2_pipeline.named_steps["model"]
)

stage2_validation_model.fit(
    X_train_processed[train_indices],
    y_train[train_indices]
)

stage2_val_prob = stage2_validation_model.predict_proba(
    X_train_processed[val_indices]
)[:, 1]

# Load the best MLP checkpoint
validation_model = CancellationMLP(input_dim)

validation_model.load_state_dict(
    torch.load(model_path, map_location="cpu", weights_only=True)
)

validation_model.eval()

with torch.no_grad():
    mlp_val_prob = torch.sigmoid(
        validation_model(X_val_tensor)
    ).numpy()


# ------------------------------------------------------------
# 2. Helper function for evaluation metrics
# ------------------------------------------------------------

def evaluate_classifier(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities
    )

    loss = log_loss(
        y_true,
        probabilities,
        labels=[0, 1]
    )

    accuracy = accuracy_score(y_true, predictions)

    cost_per_1000 = (
        (120 * fn + 15 * fp) / len(y_true)
    ) * 1000

    return {
        "PR-AUC": pr_auc,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Log Loss": loss,
        "Cost per 1000 (INR)": cost_per_1000,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

stage2_val_metrics = evaluate_classifier(
    y_val,
    stage2_val_prob,
    selected_threshold
)

mlp_val_metrics = evaluate_classifier(
    y_val,
    mlp_val_prob,
    selected_threshold
)

print("\nVALIDATION COMPARISON")
print("Stage 2 Logistic Regression:", stage2_val_metrics)
print("Neural Network:", mlp_val_metrics)


# ------------------------------------------------------------
# 3. Refit MLP on the complete training dataset
# ------------------------------------------------------------

# Use the best epoch count selected using validation data
best_epoch_count = max(
    history,
    key=lambda row: row["validation_pr_auc"]
)["epoch"]

# Recalculate positive-class weight for full-data training
full_negative_count = np.sum(y_train == 0)
full_positive_count = np.sum(y_train == 1)

full_positive_weight = full_negative_count / full_positive_count

full_pos_weight_tensor = torch.tensor(
    [full_positive_weight],
    dtype=torch.float32
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=full_pos_weight_tensor
)

final_model = CancellationMLP(input_dim)

final_optimizer = torch.optim.Adam(
    final_model.parameters(),
    lr=0.001
)

full_train_dataset = TensorDataset(
    torch.tensor(X_train_processed, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

full_train_loader = DataLoader(
    full_train_dataset,
    batch_size=256,
    shuffle=True,
    drop_last=False
)

for epoch in range(1, best_epoch_count + 1):

    final_model.train()
    total_loss = 0.0

    for batch_X, batch_y in full_train_loader:

        final_optimizer.zero_grad()

        logits = final_model(batch_X)
        loss = criterion(logits, batch_y)

        loss.backward()
        final_optimizer.step()

        total_loss += loss.item() * len(batch_y)

    print(
        f"Full-data training epoch {epoch}/{best_epoch_count} | "
        f"Loss: {total_loss / len(full_train_dataset):.4f}"
    )


# Save the final full-training MLP separately
final_model_path = PROJECT_ROOT / "models" / "cancel_mlp_final.pt"

torch.save(
    final_model.state_dict(),
    final_model_path
)


# ------------------------------------------------------------
# 4. Final test comparison
# ------------------------------------------------------------

# Load test data only now, after model training is complete
test = pd.read_csv(
    PROJECT_ROOT / "data" / "test.csv",
    keep_default_na=False,
    na_values=[""]
)

y_test = test["cancelled"].astype(int).to_numpy()

X_test_raw = test.drop(
    columns=EXCLUDED_FEATURES
)

# Transform test data using the fitted Stage 2 preprocessing
test_feature_frame = stage2_pipeline.named_steps["features"].transform(
    X_test_raw
)

X_test_processed = stage2_pipeline.named_steps["preprocessor"].transform(
    test_feature_frame
)

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)

X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32
)

# Final MLP probabilities
final_model.eval()

with torch.no_grad():
    mlp_test_prob = torch.sigmoid(
        final_model(X_test_tensor)
    ).numpy()

# Stage 2 final pipeline probabilities
stage2_test_prob = stage2_pipeline.predict_proba(
    X_test_raw
)[:, 1]


stage2_test_metrics = evaluate_classifier(
    y_test,
    stage2_test_prob,
    selected_threshold
)

mlp_test_metrics = evaluate_classifier(
    y_test,
    mlp_test_prob,
    selected_threshold
)

print("\nFINAL TEST COMPARISON")
print("Stage 2 Logistic Regression:", stage2_test_metrics)
print("Neural Network:", mlp_test_metrics)



# ------------------------------------------------------------
# 5. Save the Stage 3 report automatically
# ------------------------------------------------------------

report_path = (
    PROJECT_ROOT / "reports" / "partB_neural_challenger.md"
)

report_path.parent.mkdir(parents=True, exist_ok=True)

# Get the actual parameter count and best epoch
best_epoch_count = max(
    history,
    key=lambda row: row["validation_pr_auc"]
)["epoch"]

report = [
    "# Part B — Stage 3: Neural Network Challenger",
    "",
    "## Model configuration",
    "",
    f"- Architecture: {input_dim} input features, hidden layers of 64 and 32 neurons, one output.",
    "- Activation: ReLU.",
    "- Normalization: Batch Normalization.",
    "- Hidden-layer order: Linear → BatchNorm → ReLU.",
    "- Output layer: Linear only, without BatchNorm or ReLU.",
    "- Weight initialization: He (Kaiming) initialization.",
    "- Loss: BCEWithLogitsLoss with positive-class weighting.",
    "- Optimizer: Adam.",
    f"- Best validation epoch: {best_epoch_count}.",
    f"- Best validation PR-AUC: {best_val_pr_auc:.4f}.",
    f"- Decision threshold: {selected_threshold:.2f}.",
    "",
    "## Training configuration",
    "",
    f"- Trainable parameters by formula: {expected_parameters:,}.",
    f"- Trainable parameters from model.parameters(): {actual_parameters:,}.",
    f"- Positive-class weight for validation training: {positive_weight:.4f}.",
    f"- Positive-class weight for full-data retraining: {full_positive_weight:.4f}.",
    f"- Optimizer: Adam, initial learning rate {optimizer.defaults['lr']:.6f}.",
    "- Validation split: Stratified 80:20 split, random_state=42.",
    f"- DataLoader: Batch size {train_loader.batch_size}, shuffled training batches.",
    "- Scheduler: ReduceLROnPlateau, factor 0.5, patience 3, minimum learning rate 0.00001.",
    f"- Maximum epochs: {MAX_EPOCHS}.",
    f"- Early stopping: Validation PR-AUC, patience {EARLY_STOPPING_PATIENCE}.",
    f"- Epochs completed: {len(history)}.",
    f"- Early stopping epoch: {stopped_epoch if stopped_epoch is not None else 'Not triggered'}.",
    "- Best checkpoint: models/cancel_mlp.pt.",
    "- Checkpoint reload verification: Passed (logits match within 1e-6).",
    "- Final full-training model: models/cancel_mlp_final.pt.",
    "",
    "## Training history",
    "",
    "| Epoch | Training Loss | Validation PR-AUC | Learning Rate | Status |",
    "|---:|---:|---:|---:|---|"
]

# Add the actual history from this execution
for row in history:
    status = "EARLY STOP" if row["early_stopping"] else ""

    report.append(
        f"| {row['epoch']} | "
        f"{row['train_loss']:.4f} | "
        f"{row['validation_pr_auc']:.4f} | "
        f"{row['learning_rate']:.6f} | "
        f"{status} |"
    )


# Create comparison tables using calculated metrics
def add_metrics_table(title, first_name, first_metrics,
                      second_name, second_metrics):

    report.extend([
        "",
        f"## {title}",
        "",
        f"| Metric | {first_name} | {second_name} |",
        "|---|---:|---:|"
    ])

    for metric in [
        "PR-AUC",
        "Accuracy",
        "Precision",
        "Recall",
        "Log Loss",
        "Cost per 1000 (INR)"
    ]:
        report.append(
            f"| {metric} | "
            f"{first_metrics[metric]:.4f} | "
            f"{second_metrics[metric]:.4f} |"
        )

    report.extend([
        "",
        f"Confusion matrix counts for {first_name}: "
        f"TN={first_metrics['TN']}, FP={first_metrics['FP']}, "
        f"FN={first_metrics['FN']}, TP={first_metrics['TP']}.",
        "",
        f"Confusion matrix counts for {second_name}: "
        f"TN={second_metrics['TN']}, FP={second_metrics['FP']}, "
        f"FN={second_metrics['FN']}, TP={second_metrics['TP']}."
    ])


# Validation comparison
add_metrics_table(
    "Validation comparison",
    "Stage 2 Logistic Regression",
    stage2_val_metrics,
    "Neural Network",
    mlp_val_metrics
)

# Final test comparison
add_metrics_table(
    "Final test comparison",
    "Stage 2 Logistic Regression",
    stage2_test_metrics,
    "Neural Network",
    mlp_test_metrics
)


# Methodology and reproducibility notes
report.extend([
    "",
    "## Methodology note",
    "",
    "The validation comparison uses a Stage 2 Logistic Regression "
    "refitted on the same 80% training subset used for MLP training. "
    "The final test comparison uses the original Stage 2 pipeline "
    "and an MLP refitted on the complete training set using the "
    "best epoch count selected on validation data.",
    "",
    "The fitted Stage 2 feature preprocessing was reused for both "
    "models. It had originally been fitted on the complete training "
    "dataset, so its unsupervised preprocessing statistics include "
    "the validation rows.",
    "",
    "The decision threshold was selected previously using Stage 2 "
    "training out-of-fold predictions. It was not tuned on validation "
    "or test data.",
    "",
    "The Python random module, NumPy and PyTorch were seeded with 42. "
    "Exact reproducibility may still depend on the hardware and "
    "operations used.",
    "",
    "The positive-class weight for validation training was calculated "
    "using only the training subset. It was recalculated using the "
    "complete training dataset for final MLP retraining.",
    "",
    "## Recommendation",
    ""
])


# Base the model recommendation on validation results.
# Test results are reported as an additional confirmation.
if (
    mlp_val_metrics["PR-AUC"] > stage2_val_metrics["PR-AUC"]
    and mlp_val_metrics["Accuracy"] > stage2_val_metrics["Accuracy"]
    and mlp_val_metrics["Cost per 1000 (INR)"]
    < stage2_val_metrics["Cost per 1000 (INR)"]
):
    recommendation = (
        "The Neural Network performs better on validation PR-AUC and "
        "accuracy while also having lower operating cost. The test "
        "comparison should also be considered before deployment. "
        "Logistic Regression remains simpler to interpret and operate."
    )
else:
    recommendation = (
        f"Stage 2 Logistic Regression is the preferred model. On "
        f"validation data, it achieves PR-AUC of "
        f"{stage2_val_metrics['PR-AUC']:.4f}, compared with "
        f"{mlp_val_metrics['PR-AUC']:.4f} for the Neural Network. "
        f"Its operating cost is INR "
        f"{stage2_val_metrics['Cost per 1000 (INR)']:.2f} per 1,000 "
        f"orders, compared with INR "
        f"{mlp_val_metrics['Cost per 1000 (INR)']:.2f} for the "
        f"Neural Network. The Neural Network has higher recall but "
        f"generates more false positives. Logistic Regression is "
        f"also easier to interpret. Its simpler design and lower "
        f"operating cost make it the better deployment choice."
    )

report.append(recommendation)

# Write the report, replacing the previous version
report_path.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print(f"Best validation checkpoint: {model_path}")
print(f"Final full-training model: {final_model_path}")
print("\nTask 21 completed successfully.")
print(f"Final MLP saved: {final_model_path}")
print(f"Report saved: {report_path}")
print("The test set was not used for threshold selection.")
