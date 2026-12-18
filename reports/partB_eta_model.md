
# Part B — ETA Regression

## Task 1: Problem Framing and Baseline

### Business Objective
The objective is to predict the estimated delivery time of a Zomato order so that customers receive a reliable ETA.

### Problem Definition
- Target variable: `delivery_time_min`
- Machine learning task: Supervised Regression
- Evaluation metric: Root Mean Squared Error (RMSE)
- Unit of prediction: Minutes

### Baseline Model
The baseline predicts the mean delivery time calculated from the training dataset for every test order.

### Baseline Results

The baseline model predicts the mean delivery time calculated from the training dataset for every test order.

| Metric | Result |
|---|---:|
| Training samples | 9,568 |
| Testing samples | 2,392 |
| Training mean delivery time | 53.9166 minutes |
| Baseline test RMSE | 14.7496 minutes |
| Required RMSE for 30% improvement | 10.3247 minutes |

The baseline model achieved a test RMSE of 14.7496 minutes.

To satisfy the assignment, the final ETA model must achieve a test RMSE of 10.3247 minutes or lower, representing at least a 30% reduction compared with the baseline.

The baseline test RMSE is used only as a reporting reference and not for model selection.

### Success Criterion
The final ETA model must reduce test RMSE by at least 30% compared with the baseline model.

## Task 3: Linear Regression and KNN Regression

### Linear Regression

A Linear Regression model was fitted using the engineered features and preprocessing pipeline. Numeric features were standardised, and categorical features were one-hot encoded with the first category dropped.

The three largest coefficients by absolute value were:

| Feature | Coefficient (minutes) | Interpretation |
|---|---:|---|
| Heavy rain | +14.0062 | Heavy rain is associated with approximately 14.01 additional delivery minutes compared with clear weather, holding other features constant. |
| Distance | +11.0979 | A one-standard-deviation increase in distance is associated with approximately 11.10 additional delivery minutes, holding other features constant. |
| Rain | +5.9074 | Rain is associated with approximately 5.91 additional delivery minutes compared with clear weather, holding other features constant. |

The distance coefficient is measured per standard deviation because the numeric features are standardised. It does not represent the effect of one additional kilometre.

For categorical features, the coefficient represents the difference from the dropped reference category. The reference category for weather is `clear`.

### KNN Regression

A K-Nearest Neighbours regressor was evaluated using 5-fold cross-validation. The folds were shuffled with `random_state=42`. Odd values of K from 3 to 31 were tested.

| K | Mean CV RMSE (minutes) |
|---:|---:|
| 3 | 8.2688 |
| 5 | 7.8349 |
| 7 | 7.6666 |
| 9 | 7.5817 |
| 11 | 7.5454 |
| 13 | 7.5303 |
| 15 | 7.5133 |
| 17 | 7.5031 |
| 19 | 7.5212 |
| 21 | 7.5349 |
| 23 | 7.5333 |
| 25 | 7.5488 |
| 27 | 7.5683 |
| 29 | 7.5827 |
| 31 | 7.5945 |

**Selected K: 17**

The lowest mean cross-validated RMSE was 7.5031 minutes at K=17. The error decreased as K increased up to 17, then increased for larger tested values. Therefore, K=17 was the best value among the tested candidates.

### Task 3 Conclusion

The Linear Regression coefficients show that weather conditions and delivery distance have strong associations with predicted delivery time. KNN achieved its lowest cross-validated RMSE at K=17. These results are based on training data and cross-validation; the test set was not used to select K or evaluate either model in this task.


## Task 4: Regularized Regression Models

### Objective

Three regularized regression models were evaluated to understand whether penalizing large coefficients improves delivery-time prediction.

The models used were:

- Ridge Regression
- Lasso Regression
- ElasticNet Regression

### Experimental Setup

- Five-fold cross-validation.
- Shuffling enabled with `random_state=42`.
- Scoring metric: Root Mean Squared Error (RMSE), measured in minutes.
- Preprocessing was included inside each model pipeline to prevent data leakage between cross-validation folds.
- The linear-model preprocessing configuration used one-hot encoding with the first category dropped.
- Twelve initial penalty strengths were tested, followed by an expanded search using 17 logarithmically spaced alpha values between \(10^{-5}\) and \(10^3\).
- ElasticNet used `l1_ratio=0.5`.

### Final Cross-Validation Results

| Model | Selected alpha | Mean CV RMSE (minutes) |
|---|---:|---:|
| Ridge | 3.162278 | 5.9972 |
| Lasso | 0.010000 | 5.9918 |
| ElasticNet | 0.001000 | 5.9967 |

Lasso achieved the lowest mean cross-validation RMSE of 5.9918 minutes. However, the difference between the three models was small.

### Lasso Feature Selection

Lasso produced 30 coefficients in total.

- Exact-zero coefficients: 8
- Non-zero coefficients: 22

The features with exactly zero coefficients were:

1. `numeric__hour_sin`
2. `numeric__hour_cos`
3. `categorical__city_Mumbai`
4. `categorical__city_Pune`
5. `categorical__payment_mode_cod`
6. `categorical__payment_mode_wallet`
7. `categorical__is_value_outlier_1`
8. `categorical__distance_band_Medium`

Lasso can reduce coefficients to exactly zero, effectively removing their contribution from the model. Ridge generally shrinks coefficients towards zero without setting them exactly to zero. ElasticNet combines L1 and L2 regularization.

### Experiment Correction and Rationale

During the initial experiment, 12 alpha values between \(10^{-3}\) and \(10^3\) were tested. ElasticNet selected the smallest tested value, 0.001.

This indicated that the lower end of the search range needed further investigation. The alpha grid was expanded to 17 values between \(10^{-5}\) and \(10^3\).

After rerunning cross-validation:

- Ridge selected alpha = 3.162278.
- Lasso selected alpha = 0.010000.
- ElasticNet selected alpha = 0.001000.

The expanded search results are used as the final Task 4 results.

### Conclusion

Among the three regularized models, Lasso achieved the lowest mean cross-validation RMSE. It also reduced eight coefficients to exactly zero, demonstrating its feature-selection effect.

These results are based on training data cross-validation only. The test dataset was not used for model selection or evaluation in this task.


## Task 5: Tree-Based Regression Models

### Objective

Random Forest and XGBoost regression models were evaluated to study whether tree-based methods could improve delivery-time prediction.

The experiments also compare Random Forest out-of-bag performance with validation performance, identify important features, and use early stopping for XGBoost.

### Experimental Setup

- The training dataset contained 9,568 rows.
- A fixed 80/20 validation split was created using `random_state=42`.
- Model-fitting data: 7,654 rows.
- Validation data: 1,914 rows.
- The shared function `create_eta_validation_split()` in `src/validation.py` was used to create the split.
- Both models used the same fitting and validation rows.
- Restaurant frequency counts were calculated from training data only.
- Feature engineering was applied before preprocessing.
- Preprocessing was fitted only on the 80% model-fitting portion.
- Tree-based models used full one-hot encoding.

### Random Forest Results

A Random Forest Regressor with 500 trees was trained. Out-of-bag scoring was enabled.

| Metric | Result |
|---|---:|
| OOB R² | 0.8090 |
| Validation R² | 0.8034 |
| Validation RMSE | 6.3438 minutes |

The OOB R² and validation R² were close, with a difference of approximately 0.0056. This indicates that the internal out-of-bag estimate was reasonably consistent with performance on the separate validation set.

### Random Forest Feature Importance

Two methods were used to identify the five most important features.

**1. Impurity-based importance**

| Feature | Importance |
|---|---:|
| `numeric__distance_km` | 0.632326 |
| `numeric__avg_prep_min` | 0.129366 |
| `numeric__distance_rain_interaction` | 0.055952 |
| `numeric__order_value_inr` | 0.022630 |
| `categorical__weather_clear` | 0.016088 |

**2. Permutation importance**

Permutation importance was calculated on the validation dataset using negative RMSE as the scoring metric. Each feature was shuffled 10 times.

| Feature | Mean importance |
|---|---:|
| `numeric__distance_km` | 9.618060 |
| `numeric__avg_prep_min` | 2.687998 |
| `numeric__distance_rain_interaction` | 1.324843 |
| `categorical__weather_clear` | 0.339024 |
| `categorical__weather_heavy_rain` | 0.237765 |

**Why the rankings differ**

Impurity importance measures how much a feature contributes to reducing errors within the decision trees. Permutation importance measures how much validation performance worsens when a feature's values are shuffled. Since they measure different aspects of feature contribution, their rankings can differ.

Both methods identified delivery distance, historical average preparation time, and the distance-rain interaction as the three leading features.

### XGBoost Results

XGBoost was trained using the same fitting and validation split.

Early stopping was enabled with a patience of 50 rounds. The validation dataset was used to monitor performance during training.

| Metric | Result |
|---|---:|
| Best iteration | 103 |
| Validation RMSE | 6.1634 minutes |
| Validation R² | 0.8144 |

The model stopped adding useful trees after the validation performance stopped improving for the specified patience period.

### Model Comparison

| Model | Validation RMSE (minutes) | Validation R² |
|---|---:|---:|
| Random Forest | 6.3438 | 0.8034 |
| XGBoost | 6.1634 | 0.8144 |

XGBoost achieved a lower validation RMSE and a higher validation R² than Random Forest in this experiment.

### Conclusion

Both tree-based models achieved strong validation performance. XGBoost performed slightly better than Random Forest on the shared validation split, with a validation RMSE of 6.1634 minutes.

Distance and historical average preparation time were the most influential features across both Random Forest importance methods.

The validation split will be reused in Task 6 for consistent model comparison. The test dataset was not loaded or evaluated during Task 5, so no test-set result is claimed here.
