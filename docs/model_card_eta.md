# Model Card: ETA Prediction

## 1. Model Overview

| Item | Description |
|---|---|
| Model name | ETA Prediction Model |
| Problem type | Regression |
| Algorithm | Lasso Regression |
| Library | Scikit-learn |
| Model file | `models/eta_pipeline.joblib` |
| Training data | `data/train.csv` |
| Test data | `data/test.csv` |
| Training rows | 9,568 |
| Test rows | 2,392 |
| Model parameter | `alpha=0.01` |
| Target | `delivery_time_min` |

The model predicts the expected delivery time of an order in minutes.

## 2. Intended Use

The model is intended to:
- Estimate delivery time for an order.
- Support delivery-time information shown to customers.
- Help operations teams understand delivery-time patterns.
- Support planning and monitoring of delivery operations.

The prediction should be treated as an estimate, not a guaranteed delivery time.

## 3. Training Data and Features

The model was trained using the training split generated from the project's synthetic order dataset.

The pipeline includes:
- Feature engineering using the shared `build_features()` function.
- Restaurant information joined from `data/restaurants.csv`.
- Numeric feature imputation and scaling.
- Categorical feature imputation and one-hot encoding.
- Lasso Regression for the final prediction.

The model uses 19 raw input features before preprocessing, resulting in 30 encoded features.

The features include order details, location, weather, restaurant information, time-related features, and operational measurements.

## 4. Overall Test Performance

Evaluation was performed on 2,392 test rows.

| Metric | Test result |
|---|---:|
| RMSE | 6.1110 minutes |
| MAE | 4.6530 minutes |
| R² | 0.8283 |

The baseline test RMSE was 14.7496 minutes. The final model's RMSE was 6.1110 minutes, representing a 58.57% reduction compared with the baseline.

## 5. Performance by City

| City | Orders | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 5.8634 | 4.6384 | 0.8343 |
| Delhi | 450 | 5.9643 | 4.5529 | 0.8212 |
| Hyderabad | 426 | 5.8907 | 4.2577 | 0.8506 |
| Mumbai | 525 | 6.1010 | 4.6938 | 0.8231 |
| Pune | 473 | 6.6929 | 5.0748 | 0.8130 |

Pune has the highest RMSE and MAE among the five cities. This indicates that delivery-time predictions are less accurate there than in the other city groups.

## 6. Performance by Weather

| Weather | Orders | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Clear | 1,670 | 6.1906 | 4.6621 | 0.8112 |
| Heavy rain | 184 | 5.6859 | 4.6066 | 0.8384 |
| Rain | 492 | 5.9250 | 4.6037 | 0.8179 |
| Missing | 46 | 6.7685 | 5.0332 | 0.8276 |

The missing-weather group has the highest RMSE and MAE. However, it contains only 46 orders, so its results should be interpreted cautiously.

## 7. Limitations

- The model was trained on synthetic data and may not represent real-world delivery conditions.
- Actual delivery time can change because of traffic, restaurant delays, rider availability, and unexpected events.
- The model does not provide a guaranteed delivery time.
- The missing-weather segment has a relatively small sample.
- Performance may change when the input data distribution changes.
- The model's regression output does not provide a calibrated confidence score.

## 8. Ethical Considerations

- ETA predictions should not be used to penalise delivery partners without additional evidence.
- City-wise performance should be monitored to identify differences in prediction errors.
- Missing or incorrect input values can affect prediction quality.
- Predictions should be presented as estimates rather than promises.
- Operational decisions should consider real-world conditions and human review.

## 9. Monitoring and Maintenance

The project includes:
- Prediction logging without storing raw request data.
- Latency monitoring.
- Numeric and categorical drift monitoring.
- Release gates for model performance and output validity.

A significant data drift signal should trigger investigation. Retraining should only be considered after checking data quality and validating the updated model against an appropriate evaluation set.

## 10. Final Assessment

The ETA model achieved a test RMSE of 6.1110 minutes and an R² of 0.8283. It performed better than the baseline on the test set. However, the higher errors observed in Pune and in the missing-weather segment should be monitored before using the model in a real delivery system.