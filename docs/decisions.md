# Project Decision Records and Risk Register

## 1. Decision Records

### Decision 1: Selection of the ETA Regression Model

**Context:**

The project required a model to predict delivery time. A baseline model was evaluated before selecting the final regression model.

**Decision:**

Lasso Regression with `alpha=0.01` was selected as the final ETA model.

**Reason:**

- Baseline test RMSE: 14.7496 minutes.
- Final Lasso test RMSE: 6.1110 minutes.
- Final MAE: 4.6530 minutes.
- Final R²: 0.8283.

The final model reduced test RMSE by 58.57% compared with the baseline.

**Consequence:**

The saved Lasso pipeline is used for ETA predictions. Its performance must be monitored, particularly in segments such as Pune and orders with missing weather information.

---

### Decision 2: Selection of the Cancellation-Risk Model and Threshold

**Context:**

Cancellation is a relatively rare event in the dataset. Therefore, accuracy alone was not considered sufficient for evaluating the classifier. The project also considered the different costs of false negatives and false positives.

**Decision:**

Logistic Regression was selected as the cancellation-risk model, with a decision threshold of `0.11`.

The threshold was selected using the out-of-fold cost evaluation in Part B.

**Reason:**

- False negative cost: INR 120.
- False positive cost: INR 15.
- Selected threshold: 0.11.
- Out-of-fold estimated cost: INR 6,161.16 per 1,000 orders.
- Test PR-AUC: 0.2508.
- Test precision at the selected threshold: 0.2042.
- Test recall at the selected threshold: 0.4904.

**Consequence:**

The model identifies potentially high-risk orders for further attention. The threshold reflects the project's assumed business costs and should be reviewed if those costs or cancellation patterns change. A high-risk prediction does not automatically justify cancelling an order or penalising a customer.

---

### Decision 3: Keeping Feature Engineering Inside the Saved Pipelines

**Context:**

The API must produce the same predictions as the offline training and evaluation pipelines. Recreating feature engineering separately inside the API could cause differences between training and serving.

**Decision:**

The shared `build_features()` function is embedded as the first step of both saved model pipelines using `FunctionTransformer`. Restaurant frequency counts are stored with the fitted feature transformer.

**Reason:**

- The same feature-processing logic is used during training and API prediction.
- The API does not calculate restaurant frequency counts from incoming requests.
- The API and offline predictions were compared on five valid test rows.
- All five ETA and cancellation predictions matched within a tolerance of `1e-9`.

**Consequence:**

Both saved pipelines handle feature engineering and preprocessing consistently. Changes to the feature-generation logic require the pipelines to be rebuilt and verified before deployment.

---

### Decision 4: Using Human Oversight for Cancellation-Risk Actions

**Context:**

The cancellation model produces false positives and false negatives. Its test precision at threshold 0.11 was 0.2042, meaning many flagged orders were not actually cancelled.

**Decision:**

Cancellation-risk predictions should support prioritisation and customer assistance, not automatic decisions. Human support should be involved before taking consequential action.

**Reason:**

- Model predictions are estimates, not certain outcomes.
- City-wise selection rates and error rates differ.
- Some evaluation groups have relatively few cancellation cases.
- Automatic action based only on a model score could create unnecessary customer impact.

**Consequence:**

The system can use risk bands to guide proportionate actions, while keeping human review available for higher-risk cases. This adds operational effort but reduces the chance of inappropriate automated decisions.

---

### Decision 5: Excluding Personal Information from Prediction Logs

**Context:**

Prediction logs are needed for monitoring model usage, errors, and latency. However, storing raw request data could expose customer or order information.

**Decision:**

Prediction logs store technical metadata and prediction results without raw request bodies or customer identifiers.

**Reason:**

The monitoring requirements can be met using fields such as timestamp, model version, endpoint, prediction, confidence, and latency.

**Consequence:**

The logs support monitoring while reducing unnecessary exposure of personal information. Access to logs should still be restricted because prediction results and timestamps may reveal operational information.

---

## 2. Risk Register

| Risk | Possible impact | Mitigation |
|---|---|---|
| Synthetic training data may not represent real delivery conditions. | Model performance may decrease in production. | Validate using representative real-world data before deployment. |
| Data drift in order features or weather categories. | Predictions may become less reliable over time. | Monitor PSI and KS statistics and investigate significant drift. |
| False positive cancellation predictions. | Unnecessary customer contact and support workload. | Use proportionate risk-based actions and monitor precision. |
| False negative cancellation predictions. | At-risk orders may not receive timely assistance. | Monitor recall and review missed cancellations. |
| Different performance across cities. | Some city groups may receive less reliable predictions or more high-risk flags. | Monitor city-wise metrics and investigate differences. |
| Missing or incorrect input values. | Prediction quality may decrease. | Validate incoming requests and monitor missing-value patterns. |
| Exposure of identifiers or sensitive support text. | Customer privacy may be affected. | Minimise stored personal data, pseudonymise identifiers, and restrict access. |
| Model or dependency version changes. | Predictions may change or saved models may fail to load. | Pin dependencies and verify the API and model pipelines before release. |

## 3. Review and Update Policy

These decisions and risks should be reviewed when:
- New training data becomes available.
- Model performance or data distributions change.
- Business costs used for threshold selection change.
- New features or model versions are introduced.
- Privacy or operational requirements change.

Any model update should pass the project's data-quality, model-performance, and output-validity release gates before deployment.