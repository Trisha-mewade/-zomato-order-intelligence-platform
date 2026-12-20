# Part E — Serving, MLOps and Responsible AI

## Task 1 — API Development and Model Serving

The machine learning models developed in Part B were integrated into a FastAPI application in `app/main.py`. The purpose was to make the trained models accessible through API endpoints so that other applications could send order information and receive predictions.

The API provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Returns a welcome message |
| GET | `/health` | Checks whether the API is running |
| GET | `/info` | Provides model information |
| POST | `/predict/eta` | Predicts delivery time |
| POST | `/predict/cancel-risk` | Predicts cancellation probability |
| POST | `/support/ask` | Handles customer support questions |

The saved ETA and cancellation-risk pipelines are loaded during application startup rather than being loaded for every request. This avoids unnecessary repeated loading.

Pydantic models are used to validate incoming requests. For example, an order with zero items or an unsupported weather value is rejected with an HTTP 422 response.

An important part of the implementation was maintaining consistency between model training and API predictions. The saved pipelines already contain the `build_features` transformation as their first step. The API uses these same saved pipelines instead of independently recreating the feature engineering process. This helps prevent differences between offline predictions and predictions made through the API.

The support endpoint also connects the Part D support assistant components, including the input guard, retrieval process, threshold guard and output guard.

**Outcome:** The API implementation was tested using valid and invalid requests. Predictions from the API matched the offline pipeline predictions for five test rows within a tolerance of `1e-9`. Invalid inputs were rejected, and a prompt-injection attempt was refused. Detailed test evidence is recorded in `docs/verification_log.md`.

## Task 2 — Packaging and Docker

The application was prepared for deployment by adding the required packaging and configuration files.

The following files support this process:

- `requirements.txt` contains pinned dependency versions.
- `.gitignore` excludes local environments, generated files, Chroma storage and prediction logs.
- `.dockerignore` excludes unnecessary files from the Docker build context.
- `Dockerfile` defines the application environment and startup process.

The Docker image uses `python:3.10-slim` as its base image. Dependencies are installed before the project source code is copied, allowing Docker to reuse the dependency layer when the source code changes.

The CPU-only PyTorch package index was used to avoid installing unnecessary CUDA-related dependencies in the Linux image. The container starts the FastAPI application through Uvicorn on port 8000.

**Outcome:** The Docker image was built successfully, the container was started, and the `/health` endpoint returned `{"status": "ok"}`. The build and deployment evidence is available in `docs/verification_log.md`.

## Task 3 — Model Release Gates

Before allowing the saved models to be used, release checks were implemented in `mlops/pipeline_gates.py`.

The purpose of these checks is to identify problems in the data, model performance or prediction outputs before a model is accepted for release.

Three types of checks were implemented:

1. **Data quality gate:** Checks the training data, target values, feature count, constant features and missing values after preprocessing.
2. **Model performance gate:** Checks whether the ETA model improves over its baseline and whether the cancellation model meets its minimum PR-AUC requirement.
3. **Output validity gate:** Checks whether ETA predictions are positive and cancellation predictions contain valid binary labels.

The gates were tested in two situations. First, the normal release check was executed using the saved models and existing evaluation results. Second, a deliberate failure was introduced by making the `items` feature constant in an in-memory copy of the ETA feature data.

The failure simulation was designed to check whether the data-quality gate could detect an unsuitable input feature. It did not modify the original training data or saved model files.

**Outcome:** All three gates passed during the normal run. The deliberate failure was detected by the data-quality gate, causing the overall release check to fail. This demonstrated that the release process could identify at least one type of data-quality problem before release.

Detailed gate results are recorded in `docs/verification_log.md`.

## Task 4 — Structured Logging and Monitoring

After making the API available, structured logging and monitoring were added to observe its behaviour during prediction requests.

The implementation is mainly handled through:

- `mlops/monitoring.py` — calculates monitoring metrics.
- `app/main.py` — records prediction information.
- `tests/monitoring_checks.py` — checks the monitoring implementation.

The API records structured prediction logs in JSON Lines format. Each log entry contains:

- UTC timestamp
- Model version
- API endpoint
- Prediction result
- Confidence value
- Prediction latency in milliseconds

Raw request bodies and personal information are not included in the prediction logs. For cancellation predictions, confidence is calculated as `max(p, 1-p)`. ETA regression does not produce a confidence score, so its confidence field is recorded as `null`.

Monitoring covers the ETA and cancellation-risk prediction endpoints. It tracks the number of predictions, errors, cancellation flag share and prediction latency distribution.

The monitoring implementation was tested using 200 simulated requests: 100 ETA requests and 100 cancellation-risk requests.

**Outcome:** All 200 requests completed successfully, with no errors. The measured latency values were:

| Metric | Result |
|---|---:|
| P50 latency | 4.4957 ms |
| P95 latency | 5.6785 ms |
| P99 latency | 7.5963 ms |
| Successful requests | 200 |
| Errors | 0 |

The logs were also checked to ensure that the expected fields were present and that raw request information and personal data were not recorded.

The detailed monitoring results and sample log entries are available in `docs/verification_log.md`.

## Task 5 — Data Drift Detection

### Objective

The purpose of this task was to check whether the input data distribution changed between the training and testing datasets. I used the training dataset as the reference and compared it with the original test dataset and a deliberately shifted copy of the test dataset.

### Method

I implemented the drift checks in `mlops/drift.py`.

- **Kolmogorov–Smirnov (KS) test:** Used for the six numeric input columns to compare their distributions.
- **Population Stability Index (PSI):** Used to measure the size of distribution changes.
- **Numeric PSI:** Used 10 quantile-based bins from the reference data. Duplicate quantile boundaries were removed, so the actual number of bins could be lower for features with repeated values.
- **Weather PSI:** Used four categories: `clear`, `rain`, `heavy_rain`, and `missing`. Missing weather values were treated as a separate category.
- Empty bins were handled using a small value of 0.0001 to avoid division by zero and logarithm errors.

The six numeric columns monitored were `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, and `promo_used`. I also monitored `prep_time_min` and `rider_load` even though they are not used as model features, because they are useful operational variables.

PSI interpretation:

| PSI value | Interpretation |
|---|---|
| Below 0.10 | No meaningful drift |
| 0.10 to 0.20 | Monitor |
| Above 0.20 | Significant drift |

### Dataset details

| Dataset | Rows |
|---|---:|
| Training reference | 9,568 |
| Original test | 2,392 |
| Shifted test | 2,392 |

### Experiment 1 — Original training data vs original test data

| Feature | KS statistic | KS p-value | PSI | Bins | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.999620 | 0.0009 | 6 | No meaningful drift |
| order_value_inr | 0.0133 | 0.886114 | 0.0018 | 10 | No meaningful drift |
| distance_km | 0.0142 | 0.847073 | 0.0025 | 10 | No meaningful drift |
| prep_time_min | 0.0144 | 0.832381 | 0.0025 | 10 | No meaningful drift |
| rider_load | 0.0048 | 1.000000 | 0.0007 | 5 | No meaningful drift |
| promo_used | 0.0080 | 0.999620 | 0.0000 | 1 | No meaningful drift |
| weather | N/A | N/A | 0.0007 | 4 | No meaningful drift |

Missing values were excluded from the numeric KS and PSI calculations. The numeric reference and comparison sample sizes were therefore lower for columns containing missing values.

### Experiment 2 — Original training data vs deliberately shifted test data

I created a copy of the test dataset without changing the original file. I added 4 km to every `distance_km` value. I also changed randomly selected weather values to `heavy_rain`, using random seed 42, until exactly 25% of the shifted test dataset was labelled `heavy_rain`.

| Feature | KS statistic | KS p-value | PSI | Bins | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.999620 | 0.0009 | 6 | No meaningful drift |
| order_value_inr | 0.0133 | 0.886114 | 0.0018 | 10 | No meaningful drift |
| distance_km | 0.6178 | 0.000000 | 4.9036 | 10 | Significant drift |
| prep_time_min | 0.0144 | 0.832381 | 0.0025 | 10 | No meaningful drift |
| rider_load | 0.0048 | 1.000000 | 0.0007 | 5 | No meaningful drift |
| promo_used | 0.0080 | 0.999620 | 0.0000 | 1 | No meaningful drift |
| weather | N/A | N/A | 0.2326 | 4 | Significant drift |

The displayed KS p-value of 0.000000 is rounded; it indicates a value below the displayed precision.

### Weather category counts

| Weather category | Training | Original test | Shifted test |
|---|---:|---:|---:|
| clear | 6,566 | 1,670 | 1,353 |
| rain | 2,053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |
| **Total** | **9,568** | **2,392** | **2,392** |

The original test dataset had 184 heavy-rain rows. The shifted dataset had 598, which is exactly 25% of 2,392 rows. Therefore, 414 rows were relabelled as `heavy_rain`.

### Results and interpretation

The original training and test datasets did not show significant drift. All seven PSI values were below 0.10.

The deliberately shifted dataset produced a distance PSI of 4.9036 and a weather PSI of 0.2326. Both exceeded the 0.20 threshold. This confirms that the drift detection script identified the changes introduced in the shifted dataset.

### Retraining rule

If a model input feature has PSI above 0.20, I would investigate the cause and monitor whether the change continues in new data before deciding to retrain. Retraining should happen only after checking data quality and validating the new model against the existing model on a suitable evaluation dataset.

### Conclusion

The drift detection implementation successfully compared the original datasets and detected the deliberately introduced numerical and categorical shifts. The original comparison passed the drift threshold checks, and the shifted comparison triggered significant-drift warnings for both `distance_km` and `weather`.

### Task 6(i) — Fairness Evaluation

#### Objective

I evaluated the cancellation-risk model across the five cities using the saved decision threshold of 0.11. The evaluation used the 2,392 rows in `data/test.csv` and the existing trained cancellation pipeline. The model was not retrained and the threshold was not changed.

#### Metrics used

- **Selection rate:** Percentage of orders predicted as high cancellation risk.
- **True Positive Rate (TPR):** Percentage of actual cancellations correctly identified.
- **False Positive Rate (FPR):** Percentage of non-cancelled orders incorrectly flagged as high risk.
- **Precision:** Percentage of orders flagged as high risk that were actually cancelled.

I also calculated three group-level measures:

- **Demographic parity difference:** Difference between the highest and lowest city selection rates.
- **Equal-opportunity difference:** Difference between the highest and lowest city TPRs.
- **Selection ratio:** Lowest city selection rate divided by the highest city selection rate. A value below 0.80 is treated as a warning.

#### City-wise results

| City | Orders | Actual cancellations | Predicted high risk | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 78 | 0.1506 | 0.3636 | 0.1361 | 0.1538 |
| Delhi | 450 | 25 | 60 | 0.1333 | 0.5600 | 0.1082 | 0.2333 |
| Hyderabad | 426 | 29 | 55 | 0.1291 | 0.5172 | 0.1008 | 0.2727 |
| Mumbai | 525 | 29 | 113 | 0.2152 | 0.6207 | 0.1915 | 0.1593 |
| Pune | 473 | 41 | 71 | 0.1501 | 0.4390 | 0.1227 | 0.2535 |

#### Overall fairness measures

| Measure | Result | Interpretation |
|---|---:|---|
| Demographic parity difference | 0.0861 | The highest and lowest city selection rates differ by 0.0861. |
| Equal-opportunity difference | 0.2571 | The highest and lowest city TPRs differ by 0.2571. |
| Selection ratio | 0.5998 | Below the 0.80 warning threshold. |

#### Interpretation

The model does not produce the same selection rate or true positive rate across all five cities. Mumbai has the highest selection rate at 0.2152, while Hyderabad has the lowest at 0.1291. The selection ratio of 0.5998 is below the 0.80 warning threshold.

The equal-opportunity difference is 0.2571, showing a noticeable gap in how well actual cancellations are identified across cities. Bengaluru has the lowest TPR at 0.3636, while Mumbai has the highest at 0.6207.

These results should be treated carefully because each city has only 25 to 41 actual cancellations in the test data. The small number of positive cases makes the city-level TPR estimates less stable. Also, this evaluation compares cities and does not establish fairness across protected demographic groups.

#### Proposed mitigation and trade-off

I would monitor the city-wise error rates and review flagged orders with human support before taking any action that could negatively affect customers. I would also investigate differences in data quality and cancellation patterns between cities before considering changes to the model.

The trade-off is that additional human review requires staff time and may slow down responses. However, it reduces the risk of treating a model prediction as a confirmed cancellation.

#### Conclusion

The fairness evaluation identified differences between city groups, including a selection ratio below 0.80 and a noticeable equal-opportunity gap. These results show why city-wise monitoring and human oversight are important when using cancellation-risk predictions.

### Task 6(ii) — Privacy Audit

#### Objective

The purpose of this audit was to identify fields that could directly identify a person, indirectly identify someone when combined with other information, or do not identify a person.

I inspected the original data generator, `data/generate_data.py`. It creates six CSV files and two JSON files. The privacy table below covers all columns and keys in those eight original generated files.

#### Classification approach

- **Direct identifier:** A field that identifies or links to a particular person or record, such as a customer ID or order ID.
- **Quasi-identifier:** A field that may help identify someone when combined with other information, such as city, timestamp, or a behavioural profile.
- **Non-identifying:** A field that does not directly identify a person on its own.

The IDs in this project are synthetic. They do not represent actual customer identities, but they can still link records within the dataset.

#### Privacy classification table

| File | Column / key | Classification | Reason | Privacy decision |
|---|---|---|---|---|
| `restaurants.csv` | restaurant_id | Direct identifier | Unique identifier linking restaurant records. | Retain for internal joins; do not expose unnecessarily. |
| `restaurants.csv` | cuisine | Non-identifying | Describes restaurant cuisine. | Retain. |
| `restaurants.csv` | rating | Non-identifying | Restaurant rating, not a personal identifier. | Retain. |
| `restaurants.csv` | avg_prep_min | Non-identifying | Average restaurant preparation time. | Retain. |
| `restaurants.csv` | price_tier | Non-identifying | General restaurant price category. | Retain. |
| `customers.csv` | customer_id | Direct identifier | Links customer profile records. | Restrict access; pseudonymise in production. |
| `customers.csv` | city | Quasi-identifier | Location can contribute to identification when combined with other fields. | Use only at the required level of detail. |
| `customers.csv` | monthly_orders | Quasi-identifier | Part of a potentially distinctive customer behaviour pattern. | Retain only when needed for analysis. |
| `customers.csv` | avg_order_value_inr | Quasi-identifier | Spending pattern may contribute to identification when combined with other fields. | Retain only when needed for analysis. |
| `customers.csv` | promo_share | Quasi-identifier | Behavioural information that may contribute to a customer profile. | Retain only when needed for analysis. |
| `customers.csv` | late_night_share | Quasi-identifier | Ordering behaviour that may contribute to a customer profile. | Retain only when needed for analysis. |
| `orders.csv` | order_id | Direct identifier | Unique identifier for an order record. | Restrict access; pseudonymise in production. |
| `orders.csv` | customer_id | Direct identifier | Links an order to a customer record. | Restrict access; pseudonymise in production. |
| `orders.csv` | restaurant_id | Direct identifier | Links an order to a restaurant record. | Retain for internal joins; do not expose unnecessarily. |
| `orders.csv` | order_ts | Quasi-identifier | A precise order timestamp can help distinguish an individual's activity. | Reduce timestamp precision when exact time is unnecessary. |
| `orders.csv` | city | Quasi-identifier | Location information that can contribute to identification. | Retain only at the required geographic level. |
| `orders.csv` | items | Non-identifying | Number of items in an order. | Retain. |
| `orders.csv` | order_value_inr | Quasi-identifier | Transaction value may contribute to a distinctive transaction profile. | Retain only when needed; aggregate for reporting. |
| `orders.csv` | distance_km | Quasi-identifier | Delivery distance may contribute to location-related information. | Retain only when needed for modelling. |
| `orders.csv` | prep_time_min | Non-identifying | Operational preparation-time measurement. | Retain. |
| `orders.csv` | rider_load | Non-identifying | Operational workload measurement. | Retain. |
| `orders.csv` | weather | Non-identifying | General weather category. | Retain. |
| `orders.csv` | payment_mode | Non-identifying | Payment method category; no payment account details are included. | Retain; never store payment credentials. |
| `orders.csv` | promo_used | Non-identifying | Indicates whether a promotion was used. | Retain. |
| `orders.csv` | delivery_time_min | Non-identifying | Delivery-time measurement. | Retain. |
| `orders.csv` | cancelled | Non-identifying | Cancellation outcome. | Retain for model evaluation. |
| `orders.csv` | refund_issued | Non-identifying | Refund outcome indicator. | Retain only for required analysis; avoid unnecessary exposure. |
| `anomaly_truth.csv` | order_id | Direct identifier | Links anomalous orders to their order records. | Restrict access; pseudonymise in production. |
| `interactions.csv` | user_id | Direct identifier | Persistent identifier linking interaction records. | Restrict access; pseudonymise in production. |
| `interactions.csv` | restaurant_id | Direct identifier | Links an interaction to a restaurant record. | Retain for internal joins; do not expose unnecessarily. |
| `interactions.csv` | rating | Non-identifying | Rating value without a personal identifier. | Retain for recommendation analysis. |
| `tickets.csv` | ticket_id | Direct identifier | Unique identifier for a support ticket record. | Restrict access; pseudonymise in production. |
| `tickets.csv` | text | Quasi-identifier | Free text can contain personal details in a real support system. | Mask personal information before storage or analysis. |
| `tickets.csv` | category | Non-identifying | General support-ticket category. | Retain. |
| `help_center.json` | doc_id | Non-identifying | Internal policy-document reference. | Retain. |
| `help_center.json` | text | Non-identifying | General help-centre policy content, not customer-specific text. | Retain; review before adding any real customer information. |
| `golden_set.json` | question | Quasi-identifier | Free-text questions can contain personal details in real user submissions. | Use synthetic questions for evaluation; mask personal information in production. |
| `golden_set.json` | expected_doc_id | Non-identifying | Internal reference to an expected help-centre document. | Retain. |

#### Additional project data files

The data folder also contains derived or additional files that are not among the original eight generator outputs:

- `train.csv`, `test.csv`, `train_imputed.csv`, and `test_imputed.csv` contain derived order data. They retain many of the same identifiers and quasi-identifiers as `orders.csv`.
- `oos_questions.json` contains evaluation questions. Its `category` field is non-identifying, while its free-text `question` field should be treated as potentially identifying if real user questions are used.

These files should follow the same privacy rules as their corresponding source fields.

#### Identifier policy

The project uses synthetic IDs and does not require real customer names, phone numbers, email addresses, or payment credentials for model training.

In a production system, I would use the following policy:

1. Avoid collecting direct personal identifiers unless they are required for the service.
2. Replace customer and user identifiers with pseudonymous IDs before analytics and model training.
3. Keep any mapping between real identities and pseudonymous IDs separate, access-controlled, and encrypted.
4. Mask personal information in support-ticket text before using it for analysis or model training.
5. Avoid including raw request bodies, customer IDs, or other personal information in prediction logs.
6. Restrict access to datasets containing linkable identifiers.

**Pseudonymisation:** Replacing identifying information with artificial identifiers so that a person cannot be identified without separately held additional information.

**Anonymisation:** Removing or transforming identifying information so that a person cannot reasonably be identified again, including by combining the remaining data with other available information.

#### Conclusion

The original datasets contain synthetic record identifiers and several quasi-identifying fields, particularly customer behaviour, city, timestamps, transaction values, and free-text support content. Although the project uses synthetic data, these fields should not automatically be considered anonymous. A production system should apply pseudonymisation, access controls, and masking before using personal or support data for analytics and model training.

## Task 6(iii) — Model Cards and Decision Records

### Model Cards

The project maintains separate model cards for the ETA prediction model and the cancellation-risk model. They document each model's intended use, training data, features, performance, limitations, ethical considerations and monitoring requirements.

**ETA Prediction Model**

The ETA model uses Lasso Regression with `alpha=0.01`. It was trained on 9,568 rows and evaluated on 2,392 test rows. The model predicts delivery time in minutes.

Its test performance was:

| Metric | Test result |
|---|---:|
| RMSE | 6.1110 minutes |
| MAE | 4.6530 minutes |
| R² | 0.8283 |

The baseline RMSE was 14.7496 minutes, so the final model reduced RMSE by 58.57%.

Performance was not identical across all groups. Pune had the highest city-wise RMSE (6.6929), while the missing-weather group had the highest weather-wise RMSE (6.7685). The missing-weather group contained only 46 orders, so its results require cautious interpretation.

The model is intended to provide delivery-time estimates and support operational planning. Its predictions are not guaranteed delivery times. Since it was trained on synthetic data, it requires validation on representative real-world data before production use.

**Order Cancellation-Risk Model**

The cancellation model uses Logistic Regression and predicts the probability that an order will be cancelled. It was trained on 9,568 rows and evaluated on 2,392 test rows. The selected decision threshold is `0.11`.

Its test performance was:

| Metric | Test result |
|---|---:|
| Positive cancellation rate | 0.0656 |
| PR-AUC | 0.2508 |
| Precision at threshold 0.11 | 0.2042 |
| Recall at threshold 0.11 | 0.4904 |

The model identifies potentially at-risk orders for support prioritisation. At the selected threshold, it identifies approximately 49.04% of actual cancellations, with a precision of approximately 20.42%.

Performance varies across cities and weather groups. Bengaluru had the lowest city-wise recall (0.3636), while Mumbai had the highest (0.6207). Some groups have very few positive cases, making their metrics unstable.

The model should not automatically cancel orders or penalise customers. Its predictions are estimates, and the threshold depends on the assumed costs of false negatives and false positives.

Both model cards document that the models use synthetic data, require ongoing monitoring and should not be used beyond their intended purposes.

### Decision Records

The project maintains five decision records to document important modelling and implementation choices.

1. **ETA model selection:** Lasso Regression with `alpha=0.01` was selected because its test RMSE of 6.1110 minutes was lower than the baseline RMSE of 14.7496 minutes.

2. **Cancellation model and threshold:** Logistic Regression was selected with a threshold of `0.11`. The threshold was based on the out-of-fold cost evaluation, using an assumed false-negative cost of INR 120 and false-positive cost of INR 15. The estimated cost was INR 6,161.16 per 1,000 orders.

3. **Feature engineering inside saved pipelines:** The shared `build_features()` function was embedded in both saved pipelines. This keeps feature processing consistent between offline evaluation and API predictions. Five test rows were checked, and both ETA and cancellation predictions matched within a tolerance of `1e-9`.

4. **Human oversight for cancellation-risk actions:** Risk predictions are used to prioritise support, not to make automatic decisions. Human review is required before consequential action because the model can produce false positives and false negatives.

5. **Privacy-conscious prediction logging:** Logs store technical metadata and prediction results without raw request bodies or customer identifiers. Access to logs should still be restricted because timestamps and prediction results may reveal operational information.

These records explain the reasoning behind the project's model selection, serving design, threshold choice, human oversight and logging approach.

## Task 6(iv) — Risk Register and Human Oversight Policy

### Risk Register

The project maintains a risk register covering model reliability, data quality, fairness, privacy and deployment risks.

| Identified risk | Possible impact | Mitigation |
|---|---|---|
| Synthetic training data may not represent real delivery conditions. | Model performance may decrease in production. | Validate using representative real-world data before deployment. |
| Data drift in order features or weather categories. | Predictions may become less reliable over time. | Monitor PSI and KS statistics and investigate significant drift. |
| False positive cancellation predictions. | Unnecessary customer contact and additional support workload. | Use proportionate risk-based actions and monitor precision. |
| False negative cancellation predictions. | At-risk orders may not receive timely assistance. | Monitor recall and review missed cancellations. |
| Different performance across cities. | Some city groups may receive less reliable predictions or more high-risk flags. | Monitor city-wise metrics and investigate differences. |
| Missing or incorrect input values. | Prediction quality may decrease. | Validate incoming requests and monitor missing-value patterns. |
| Exposure of identifiers or sensitive support text. | Customer privacy may be affected. | Minimise stored personal data, pseudonymise identifiers and restrict access. |
| Model or dependency version changes. | Predictions may change or saved models may fail to load. | Pin dependencies and verify the API and model pipelines before release. |

The risk register should be reviewed when new training data becomes available, model performance or data distributions change, business costs change, new model versions are introduced, or privacy and operational requirements change.

### Human Oversight Policy

The cancellation-risk model uses three risk bands based on the predicted cancellation probability. The selected classification threshold is `0.11`, and `0.50` is used as the upper boundary for the high-risk band.

| Risk band | Predicted probability | Recommended action | Test orders | Expected orders per 1,000 |
|---|---|---|---:|---:|
| Low | Below 0.11 | No proactive action | 2,015 | 842.39 |
| Medium | 0.11 to below 0.50 | Send a proactive confirmation message | 367 | 153.43 |
| High | 0.50 or above | Request a human support call | 10 | 4.18 |
| **Total** | | | **2,392** | **1,000.00** |

These volumes come from the saved cancellation pipeline's predictions on the test dataset. The expected volumes per 1,000 orders are scaled using the observed test-set distribution.

**Observed test results by risk band**

| Risk band | Actual cancellations | Actual non-cancellations | Total orders |
|---|---:|---:|---:|
| Low | 80 | 1,935 | 2,015 |
| Medium | 70 | 297 | 367 |
| High | 7 | 3 | 10 |
| **Total** | **157** | **2,235** | **2,392** |

The low-risk group still contains 80 actual cancellations. Therefore, a low predicted probability does not guarantee that an order will be completed. The high-risk group contains only 10 orders, so its observed cancellation rate should not be treated as a stable estimate of future performance.

**Cost implications**

The project assumes a false-negative cost of INR 120 and a false-positive cost of INR 15.

| Risk band | Relevant model errors | Error cost on test data |
|---|---|---:|
| Low | 80 missed cancellations (false negatives) | INR 9,600 |
| Medium | 297 non-cancelled orders flagged (false positives) | INR 4,455 |
| High | 3 non-cancelled orders flagged (false positives) | INR 45 |
| **Total** | **80 false negatives and 300 false positives** | **INR 14,100** |

These figures represent model error costs under the project's assumptions. They are not measured intervention costs. The project does not assign a monetary value to confirmation messages or human support calls because those operational costs were not available.

**Human review requirements**

- A high-risk prediction must lead to a support review, not automatic order cancellation.
- Support staff should verify the order situation before taking action.
- Customers must not be penalised only because the model assigns a high cancellation probability.
- Support staff must be able to override the model's suggested action.
- Risk-band volumes, false positives and missed cancellations should be monitored over time.

The policy has limitations. The test dataset is synthetic, only 10 orders fall into the high-risk band, and intervention costs are not included in the model error-cost calculations. The risk bands and actions should be reviewed when new evaluation data becomes available, the cancellation threshold changes, or business cost assumptions change.

The purpose of this policy is to support human decision-making rather than replace it.

## Task 7 — Version Control and GitHub Submission

### 1. Repository Verification

The project was maintained in a Git repository on the `main` branch. Before the final submission, the repository status, tracked files and commit history were checked.

The verification included:
- Checking the current branch and working-tree status.
- Reviewing tracked project files.
- Confirming that local environment files and generated runtime data were excluded from version control.
- Checking the remote repository configuration and synchronising with the remote branch.

### 2. Excluding Local and Sensitive Files

The `.gitignore` configuration was checked to ensure that local-only files were not included in the GitHub submission.

The following paths were excluded:
- `.venv/` — local Python virtual environment.
- `.env` — environment configuration that may contain sensitive values.
- `__pycache__/` — generated Python cache files.
- `chroma_store/` — locally generated vector database.
- `logs/predictions.jsonl` — generated prediction logs.

This helps keep the repository focused on project source files, required data, saved models, reports and documentation.

### 3. Commit and Push Verification

The final version-control work was recorded in the commit:

- **Commit:** `f817820`
- **Message:** `Add Task 7 version control verification`
- **Branch:** `main`

The commit was successfully pushed to the remote GitHub repository. The push output confirmed that the remote `main` branch was updated from `43773e7` to `f817820`.

### 4. Final Verification

The version-control checks confirmed that the required project files were tracked, local-only files were excluded, and the final Task 7 verification changes were successfully pushed to GitHub.

Detailed commands and execution evidence are available in `docs/verification_log.md`.

**Result:** Task 7 version-control verification completed and the changes were pushed successfully to the remote repository.