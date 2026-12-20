# Model Card: Order Cancellation-Risk Prediction

## 1. Model Overview

| Item | Description |
|---|---|
| Model name | Order Cancellation-Risk Model |
| Problem type | Binary classification |
| Algorithm | Logistic Regression |
| Library | Scikit-learn |
| Model file | `models/cancel_pipeline.joblib` |
| Training data | `data/train.csv` |
| Test data | `data/test.csv` |
| Training rows | 9,568 |
| Test rows | 2,392 |
| Target | `cancelled` |
| Positive class | 1 (order cancelled) |
| Decision threshold | 0.11 |

The model estimates the probability that an order will be cancelled.

## 2. Intended Use

The model is intended to:
- Identify orders that may have a higher cancellation risk.
- Help support teams prioritise potentially at-risk orders.
- Support proactive customer communication.
- Provide information for operational monitoring.

The prediction is a risk estimate. It should not be treated as proof that a customer will cancel an order.

## 3. Training Data and Features

The model was trained using the training split generated from the project's synthetic order dataset.

The pipeline includes:
- Feature engineering using the shared `build_features()` function.
- Restaurant information joined from `data/restaurants.csv`.
- Numeric feature imputation and scaling.
- Categorical feature imputation and one-hot encoding.
- Logistic Regression for cancellation probability estimation.

The model uses the same 19 raw input features and 30 encoded features as the ETA pipeline.

The training cancellation rate was approximately 6.54%.

## 4. Overall Test Performance

Evaluation was performed on 2,392 test rows, including 157 cancelled orders.

| Metric | Test result |
|---|---:|
| Positive cancellation rate | 0.0656 |
| PR-AUC | 0.2508 |
| Precision at threshold 0.11 | 0.2042 |
| Recall at threshold 0.11 | 0.4904 |

The test PR-AUC is higher than the test positive-class rate of 0.0656, indicating that the model provides useful ranking performance compared with a no-skill baseline.

At the selected threshold of 0.11, the model identifies approximately 49.04% of actual cancellations, with a precision of approximately 20.42%.

## 5. Performance by City

| City | Orders | Positive cancellations | PR-AUC | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1288 | 0.1538 | 0.3636 |
| Delhi | 450 | 25 | 0.3338 | 0.2333 | 0.5600 |
| Hyderabad | 426 | 29 | 0.3316 | 0.2727 | 0.5172 |
| Mumbai | 525 | 29 | 0.2401 | 0.1593 | 0.6207 |
| Pune | 473 | 41 | 0.3593 | 0.2535 | 0.4390 |

The results vary across cities. Bengaluru has the lowest recall, while Mumbai has the highest recall. These differences should be monitored rather than assumed to be stable.

## 6. Performance by Weather

| Weather | Orders | Positive cancellations | PR-AUC | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Clear | 1,670 | 102 | 0.2085 | 0.1982 | 0.4216 |
| Heavy rain | 184 | 28 | 0.4413 | 0.2340 | 0.7857 |
| Rain | 492 | 25 | 0.2066 | 0.1864 | 0.4400 |
| Missing | 46 | 2 | 0.5370 | 0.1429 | 0.5000 |

The missing-weather group contains only two positive cancellation cases. Its PR-AUC and other metrics are therefore highly unstable and should not be interpreted as evidence of strong performance.

## 7. Decision Threshold

The selected threshold is 0.11, based on the out-of-fold cost evaluation in Part B.

The cost assumptions used were:
- False negative cost: INR 120.
- False positive cost: INR 15.

The threshold is used to classify an order as high risk or not high risk. It should be reviewed if business costs, cancellation patterns, or data distributions change.

## 8. Limitations

- The model was trained on synthetic data.
- Cancellation is a relatively rare event in the dataset.
- The model produces false positives and false negatives.
- Performance differs across cities and weather groups.
- Small segment sample sizes make some metrics unstable.
- Predicted probabilities are not guarantees of cancellation.
- The selected threshold depends on the assumed costs of false positives and false negatives.

## 9. Ethical Considerations

- A high-risk prediction should not automatically result in order cancellation or customer penalties.
- Customers should not be treated unfairly based only on model predictions.
- Human review should be available before taking consequential action.
- City-wise performance should be monitored for differences in selection rates and error rates.
- The model should not be used to make decisions about customers beyond its intended cancellation-risk use.
- Personal identifiers should not be included in prediction logs.

## 10. Monitoring and Maintenance

The project includes:
- Prediction logging without raw request data.
- Monitoring of prediction counts, errors, latency, and the share of flagged cancellation predictions.
- Data drift monitoring using PSI and the Kolmogorov-Smirnov test.
- Release gates for data quality, model performance, and prediction validity.

