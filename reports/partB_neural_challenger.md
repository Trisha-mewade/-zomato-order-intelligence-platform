# Part B — Stage 3: Neural Network Challenger

## Model configuration

- Architecture: 30 input features, hidden layers of 64 and 32 neurons, one output.
- Activation: ReLU.
- Normalization: Batch Normalization.
- Hidden-layer order: Linear → BatchNorm → ReLU.
- Output layer: Linear only, without BatchNorm or ReLU.
- Weight initialization: He (Kaiming) initialization.
- Loss: BCEWithLogitsLoss with positive-class weighting.
- Optimizer: Adam.
- Best validation epoch: 12.
- Best validation PR-AUC: 0.2030.
- Decision threshold: 0.11.

## Training configuration

- Trainable parameters by formula: 4,289.
- Trainable parameters from model.parameters(): 4,289.
- Positive-class weight for validation training: 14.2774.
- Positive-class weight for full-data retraining: 14.2843.
- Optimizer: Adam, initial learning rate 0.001000.
- Validation split: Stratified 80:20 split, random_state=42.
- DataLoader: Batch size 256, shuffled training batches.
- Scheduler: ReduceLROnPlateau, factor 0.5, patience 3, minimum learning rate 0.00001.
- Maximum epochs: 60.
- Early stopping: Validation PR-AUC, patience 8.
- Epochs completed: 20.
- Early stopping epoch: 20.
- Best checkpoint: models/cancel_mlp.pt.
- Checkpoint reload verification: Passed (logits match within 1e-6).
- Final full-training model: models/cancel_mlp_final.pt.

## Training history

| Epoch | Training Loss | Validation PR-AUC | Learning Rate | Status |
|---:|---:|---:|---:|---|
| 1 | 1.3332 | 0.1586 | 0.001000 |  |
| 2 | 1.2011 | 0.1867 | 0.001000 |  |
| 3 | 1.1559 | 0.1856 | 0.001000 |  |
| 4 | 1.1185 | 0.1899 | 0.001000 |  |
| 5 | 1.0925 | 0.1924 | 0.001000 |  |
| 6 | 1.0715 | 0.1956 | 0.001000 |  |
| 7 | 1.0571 | 0.1886 | 0.001000 |  |
| 8 | 1.0403 | 0.1940 | 0.001000 |  |
| 9 | 1.0238 | 0.1969 | 0.001000 |  |
| 10 | 1.0137 | 0.1952 | 0.001000 |  |
| 11 | 0.9973 | 0.1920 | 0.001000 |  |
| 12 | 0.9934 | 0.2030 | 0.001000 |  |
| 13 | 0.9802 | 0.1918 | 0.001000 |  |
| 14 | 0.9615 | 0.1937 | 0.001000 |  |
| 15 | 0.9511 | 0.1859 | 0.001000 |  |
| 16 | 0.9396 | 0.1947 | 0.000500 |  |
| 17 | 0.9255 | 0.1868 | 0.000500 |  |
| 18 | 0.9204 | 0.1803 | 0.000500 |  |
| 19 | 0.9071 | 0.1821 | 0.000500 |  |
| 20 | 0.9081 | 0.1866 | 0.000250 | EARLY STOP |

## Validation comparison

| Metric | Stage 2 Logistic Regression | Neural Network |
|---|---:|---:|
| PR-AUC | 0.2361 | 0.2030 |
| Accuracy | 0.8511 | 0.1735 |
| Precision | 0.2143 | 0.0707 |
| Recall | 0.4800 | 0.9600 |
| Log Loss | 0.2110 | 0.5549 |
| Cost per 1000 (INR) | 5799.3730 | 12672.4138 |

Confusion matrix counts for Stage 2 Logistic Regression: TN=1569, FP=220, FN=65, TP=60.

Confusion matrix counts for Neural Network: TN=212, FP=1577, FN=5, TP=120.

## Final test comparison

| Metric | Stage 2 Logistic Regression | Neural Network |
|---|---:|---:|
| PR-AUC | 0.2508 | 0.2202 |
| Accuracy | 0.8411 | 0.1559 |
| Precision | 0.2042 | 0.0710 |
| Recall | 0.4904 | 0.9809 |
| Log Loss | 0.2101 | 0.5593 |
| Cost per 1000 (INR) | 5894.6488 | 12792.6421 |

Confusion matrix counts for Stage 2 Logistic Regression: TN=1935, FP=300, FN=80, TP=77.

Confusion matrix counts for Neural Network: TN=219, FP=2016, FN=3, TP=154.

## Methodology note

The validation comparison uses a Stage 2 Logistic Regression refitted on the same 80% training subset used for MLP training. The final test comparison uses the original Stage 2 pipeline and an MLP refitted on the complete training set using the best epoch count selected on validation data.

The fitted Stage 2 feature preprocessing was reused for both models. It had originally been fitted on the complete training dataset, so its unsupervised preprocessing statistics include the validation rows.

The decision threshold was selected previously using Stage 2 training out-of-fold predictions. It was not tuned on validation or test data.

The Python random module, NumPy and PyTorch were seeded with 42. Exact reproducibility may still depend on the hardware and operations used.

The positive-class weight for validation training was calculated using only the training subset. It was recalculated using the complete training dataset for final MLP retraining.

## Recommendation

Stage 2 Logistic Regression is the preferred model. On validation data, it achieves PR-AUC of 0.2361, compared with 0.2030 for the Neural Network. Its operating cost is INR 5799.37 per 1,000 orders, compared with INR 12672.41 for the Neural Network. The Neural Network has higher recall but generates more false positives. Logistic Regression is also easier to interpret. Its simpler design and lower operating cost make it the better deployment choice.
