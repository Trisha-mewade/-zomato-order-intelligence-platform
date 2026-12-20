# Part B — Cancellation Risk Classification

## Task 9: Class imbalance and baseline

| Measure | Training | Test |
|---|---:|---:|
| Not cancelled (0) | 8942 | 2235 |
| Cancelled (1) | 626 | 157 |
| Cancellation rate | 0.0654 | 0.0656 |

- Dummy classifier accuracy: **0.9344**
- Dummy classifier recall for cancellations: **0.0000**
- No-skill PR-AUC: **0.0656**

Accuracy is a poor headline metric because a model can predict every order as not cancelled and still achieve high accuracy while missing cancellations. ROC-AUC can hide poor performance on a rare positive class, so PR-AUC is more useful because it focuses on precision and recall for cancellations.

## Task 10: Data leakage demonstration

- Features used: `refund_issued`, `delivery_time_min`
- Test ROC-AUC using leaked features: **0.9975**

These features are excluded from the final cancellation model because they are unavailable at order time. The exclusions of `prep_time_min` and `rider_load` follow the same availability decisions documented in the Stage 1 leakage register.

## Task 11: Logistic regression

Both models use the Stage 1 preprocessing design, with drop-first one-hot encoding for logistic regression. Evaluation uses a probability threshold of 0.5.

### Default logistic regression

Confusion matrix (rows = actual, columns = predicted):

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actual not cancelled | 2232 | 3 |
| Actual cancelled | 150 | 7 |

- Precision: **0.7000**
- Recall: **0.0446**
- F1-score: **0.0838**

- Manually calculated precision: **0.7000**
- Manually calculated recall: **0.0446**
- Manually calculated F1-score: **0.0838**

Manual calculations from the confusion matrix matched the scikit-learn metrics.
### Class-weighted logistic regression

Confusion matrix (rows = actual, columns = predicted):

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actual not cancelled | 1597 | 638 |
| Actual cancelled | 48 | 109 |

- Precision: **0.1459**
- Recall: **0.6943**
- F1-score: **0.2412**

- Manually calculated precision: **0.1459**
- Manually calculated recall: **0.6943**
- Manually calculated F1-score: **0.2412**

Manual calculations from the confusion matrix matched the scikit-learn metrics.


Predictions below are from the default logistic regression model at a 0.5 threshold.

### Five test-order predictions

| Order ID | Actual class | Predicted class | Cancellation probability |
|---|---:|---:|---:|
| 100376.0 | 0.0 | 0.0 | 0.0345 |
| 105045.0 | 0.0 | 0.0 | 0.0370 |
| 105272.0 | 0.0 | 0.0 | 0.0208 |
| 104708.0 | 0.0 | 0.0 | 0.0205 |
| 101619.0 | 1.0 | 0.0 | 0.1409 |

## Task 12: Five-fold cross-validation

All five approaches were evaluated using the same stratified five-fold
splits, with shuffling and random_state=42. SMOTE was applied only
inside each training fold through an imbalanced-learn pipeline.
Validation folds were not oversampled.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold std. |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.3267 | 0.0144 | 0.0274 | 0.2054 | 0.7400 | 0.0240 |
| Class-Weighted Logistic Regression | 0.1366 | 0.6469 | 0.2254 | 0.1971 | 0.7374 | 0.0220 |
| SMOTE Logistic Regression | 0.1322 | 0.6214 | 0.2179 | 0.1980 | 0.7333 | 0.0185 |
| Class-Weighted Random Forest | 0.0000 | 0.0000 | 0.0000 | 0.1689 | 0.7075 | 0.0115 |
| XGBoost | 0.1814 | 0.1502 | 0.1638 | 0.1371 | 0.6623 | 0.0126 |


**Selected model:** Default Logistic Regression

It was selected because it achieved the highest mean cross-validation
PR-AUC of 0.2054.

Near-tie: Default Logistic Regression and SMOTE Logistic Regression differ in mean PR-AUC by 0.0074, which is less than the leading model's fold standard deviation of 0.0240.

## Task 14: Cost-based threshold optimisation

The selected model was **Default Logistic Regression**.

The threshold was selected using out-of-fold training probabilities.
Thresholds from 0.05 to 0.95 were evaluated using the business costs:
INR 120 per false negative and INR 15 per false positive.

- Selected threshold: **0.11**
- Estimated training OOF cost per 1,000 orders: **INR 6161.16**

### Test results

| Metric | Selected threshold (0.11) | Default threshold (0.50) |
|---|---:|---:|
| True negatives | 1935 | 2232 |
| False positives | 300 | 3 |
| False negatives | 80 | 150 |
| True positives | 77 | 7 |
| Precision | 0.2042 | 0.7000 |
| Recall | 0.4904 | 0.0446 |
| Cost per 1,000 orders | INR 5894.65 | INR 7543.90 |

The selected threshold was saved to `models/cancel_threshold.json`.

## Task 15: SHAP model explanations

XGBoost was trained for this explanation task. TreeExplainer was used
to calculate SHAP values. Positive SHAP values increase the model's
cancellation log-odds, while negative SHAP values decrease them.

### Top five features

| Feature | Mean absolute SHAP value |
|---|---:|
| numeric__distance_km | 0.856980 |
| numeric__order_value_inr | 0.814123 |
| categorical__payment_mode_cod | 0.485380 |
| numeric__avg_prep_min | 0.454933 |
| categorical__promo_used_0 | 0.345032 |

### Individual order explanations

#### Highest-risk order

- Order ID: `106784`
- Cancellation probability: **0.9737**
- SHAP base value: **-0.033262**
- Model raw output (log-odds): **3.610725**

| Feature | SHAP contribution |
|---|---:|
| numeric__distance_km | +1.845399 |
| categorical__payment_mode_cod | +1.162540 |
| numeric__hour_sin | +0.535398 |

- SHAP reconstruction difference: **0.0000009537**
- Additivity assertion: **Passed**

Operations interpretation: The model assigns this order a cancellation probability of 97.4%. numeric__distance_km increases the predicted cancellation risk, while none of the three strongest contributions reduces cancellation risk.

These are model associations, not proof that a feature causes cancellation.

#### Near-median-risk order

- Order ID: `111968`
- Cancellation probability: **0.0397**
- SHAP base value: **-0.033262**
- Model raw output (log-odds): **-3.185253**

| Feature | SHAP contribution |
|---|---:|
| numeric__distance_km | -1.497498 |
| numeric__rating | -0.682831 |
| numeric__order_value_inr | -0.384039 |

- SHAP reconstruction difference: **0.0000014305**
- Additivity assertion: **Passed**

Operations interpretation: The model assigns this order a cancellation probability of 4.0%. none of the three strongest contributions increases cancellation risk, while numeric__distance_km reduces the predicted cancellation risk.

These are model associations, not proof that a feature causes cancellation.

#### Lowest-risk order

- Order ID: `101126`
- Cancellation probability: **0.0000**
- SHAP base value: **-0.033262**
- Model raw output (log-odds): **-10.009290**

| Feature | SHAP contribution |
|---|---:|
| numeric__avg_prep_min | -3.327184 |
| numeric__hour | -2.005939 |
| numeric__order_value_inr | -1.454725 |

- SHAP reconstruction difference: **0.0000000000**
- Additivity assertion: **Passed**

Operations interpretation: The model assigns this order a cancellation probability of 0.0%. none of the three strongest contributions increases cancellation risk, while numeric__avg_prep_min reduces the predicted cancellation risk.

These are model associations, not proof that a feature causes cancellation.

## Task 16: Save final cancellation pipeline

- Selected model from Task 12: **Default Logistic Regression**
- Pipeline file: `models/cancel_pipeline.joblib`
- Pipeline size: **0.0085 MB**
- Maximum permitted size: **25 MB**
- Pipeline size assertion: **Passed**
- Saved pipeline reload check: **Passed**
- Threshold file: `models/cancel_threshold.json`
- Selected cancellation threshold: **0.11**
- Threshold verification: **Passed**

The selected model does not use SMOTE. The fitted pipeline includes
feature engineering as its first step, followed by preprocessing
and the selected classifier. It was fitted using the complete
training dataset.

## Task 13: Decision tree and pruning

A stratified validation split was created from the training data.

The corrected procedure uses training/validation data only.
An earlier version used test PR-AUC for pruning comparison, exposing
the test set during model selection. This exposure cannot be reversed,
so the test set is not an untouched final evaluation set.

### Pruning configuration comparison

| Max depth | Minimum samples per leaf | Validation PR-AUC |
|---:|---:|---:|
| 4 | 10 | 0.1852 |
| 4 | 20 | 0.1719 |
| 6 | 10 | 0.1944 |
| 6 | 20 | 0.1758 |
| 8 | 10 | 0.1745 |
| 8 | 20 | 0.1733 |
| 10 | 20 | 0.1779 |
| None | 20 | 0.1623 |

### Selected decision tree

- Selected max depth: **6**
- Selected minimum samples per leaf: **10**
- Training PR-AUC: **0.2802**
- Validation PR-AUC: **0.1944**

The configuration was selected using validation PR-AUC only.

### Root-node Gini calculation

- Manual root Gini: **0.122342973259**
- Decision tree root Gini: **0.122342973259**
- Assertion passed within a tolerance of 1e-9.

### Selected decision tree rules

```text
|--- numeric__distance_km <= 1.50
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__distance_rain_interaction <= 1.51
|   |   |   |   |--- numeric__distance_km <= 0.89
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- numeric__distance_km >  0.89
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__distance_rain_interaction >  1.51
|   |   |   |   |--- numeric__distance_km <= 0.28
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- numeric__distance_km >  0.28
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- categorical__promo_used_1 <= 0.50
|   |   |   |   |--- numeric__distance_km <= 1.34
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- numeric__distance_km >  1.34
|   |   |   |   |   |--- class: 0
|   |   |   |--- categorical__promo_used_1 >  0.50
|   |   |   |   |--- numeric__hour <= -1.82
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__hour >  -1.82
|   |   |   |   |   |--- truncated branch of depth 2
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__order_value_inr <= 0.04
|   |   |   |--- numeric__order_value_inr <= -0.10
|   |   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__order_value_inr >  -0.10
|   |   |   |   |--- numeric__rating <= -2.10
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__rating >  -2.10
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- numeric__order_value_inr >  0.04
|   |   |   |--- numeric__distance_km <= 0.76
|   |   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__distance_km >  0.76
|   |   |   |   |--- numeric__order_value_inr <= 0.13
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- numeric__order_value_inr >  0.13
|   |   |   |   |   |--- class: 0
|--- numeric__distance_km >  1.50
|   |--- numeric__order_value_inr <= -0.20
|   |   |--- numeric__order_value_inr <= -0.30
|   |   |   |--- categorical__city_Pune <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__city_Pune >  0.50
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.30
|   |   |   |--- numeric__order_value_inr <= -0.26
|   |   |   |   |--- categorical__cuisine_Pizza <= 0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- categorical__cuisine_Pizza >  0.50
|   |   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.26
|   |   |   |   |--- categorical__city_Hyderabad <= 0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- categorical__city_Hyderabad >  0.50
|   |   |   |   |   |--- class: 0
|   |--- numeric__order_value_inr >  -0.20
|   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |   |--- numeric__distance_km <= 3.73
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- numeric__distance_km >  3.73
|   |   |   |   |   |--- class: 0
|   |   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |   |--- categorical__city_Mumbai <= 0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- categorical__city_Mumbai >  0.50
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |--- numeric__rating <= -0.89
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rating >  -0.89
|   |   |   |   |--- numeric__hour_sin <= -0.04
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- numeric__hour_sin >  -0.04
|   |   |   |   |   |--- class: 0

```

### Methodology note

An earlier version compared pruning configurations using test PR-AUC.
This exposed the test set during the earlier model-selection process.
The corrected procedure uses training/validation data only.
The earlier exposure cannot be reversed, so the test set must not
be described as an untouched final evaluation set.
The final train-test PR-AUC comparison and train-test gap calculation were not repeated in the corrected validation-based evaluation. Therefore, these results are not reported.
