# Part C – Customer Intelligence

## Task 1 – Customer Segmentation

### Standardisation and K-Means

The four behavioural features were standardised using StandardScaler before applying K-Means clustering.

K-Means was evaluated for K=2 to K=7 using 10 initialisations and random seed 42.

The WCSS represents the within-cluster sum of squares. The Dunn index is calculated as the minimum distance between points in different clusters divided by the maximum distance between two points in the same cluster.

| K | WCSS | Dunn Index |
| --- | --- | --- |
| 2.0000 | 3587.0425 | 0.1740 |
| 3.0000 | 900.6426 | 0.3342 |
| 4.0000 | 811.7905 | 0.0108 |
| 5.0000 | 741.7513 | 0.0138 |
| 6.0000 | 702.1487 | 0.0282 |
| 7.0000 | 667.2131 | 0.0282 |

### Selected number of clusters

The selected number of clusters is **K=3**.

K=3 is selected because the WCSS decreases sharply from 3587.04 at K=2 to 900.64 at K=3, after which the reductions become smaller, indicating an elbow. K=3 also has the highest Dunn Index of 0.334182, showing better cluster separation relative to within-cluster diameter than the other tested values.

## Task 2 – Segment Profiles and Dimensionality Reduction

### Segment profiles

The following table reports the size and means of all four original, unscaled behavioural features for each segment. Business names and actions are based on the relative feature profiles.

| Segment | Business name | Customer count | Monthly orders | Average order value (INR) | Promo share | Late-night share | Recommended action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | Late-Night Customers | 338.0000 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Promote late-night offers and plan restaurant and rider availability during late hours. |
| 1.0000 | Balanced-Profile Customers | 842.0000 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Use general engagement campaigns and monitor future ordering behaviour before targeting a specialised offer. |
| 2.0000 | Promotion-Using Customers | 620.0000 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Use targeted coupons and limited-time offers to encourage orders. |

### PCA explained variance

PCA was fitted on all four standardised behavioural features.

| Component | Explained variance ratio | Cumulative explained variance |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The number of principal components needed to retain at least 95% of the variance is **3**.

### Two-dimensional PCA coordinates of cluster centroids

The selected K-Means centroids were transformed using the fitted PCA model. The table reports their PC1 and PC2 coordinates.

| Segment | PC1 | PC2 |
| --- | --- | --- |
| 0.0000 | 1.4340 | 2.2305 |
| 1.0000 | -1.5106 | 0.0398 |
| 2.0000 | 1.2697 | -1.2700 |

### PCA limitation

PCA is a linear method, so it may not preserve complex non-linear relationships in customer behaviour. Representing the data in two dimensions also loses information from the remaining components.

### Reproducibility

- Number of customer records: 1800
- Features: monthly_orders, avg_order_value_inr, promo_share, late_night_share
- Scaling: StandardScaler
- K-Means initialisations: 10
- Random seed: 42
- Selected K: 3
- PCA input: all four standardised features

## Task 3 – Anomaly Detection

### Anomaly Detection Results

Three methods were evaluated against the injected anomaly IDs in `anomaly_truth.csv`.

The Z-Score method flagged an order when its absolute z-score exceeded 3. The IQR method used the standard 1.5 × IQR boundaries. Isolation Forest was fitted with contamination set to 0.01 and random state 42, using items, order value, distance, preparation time and rider load.

| Method | Flagged Count | True Positives | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Z-Score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The Z-Score method identified all 120 injected anomalies without flagging any additional orders. IQR also detected all 120 anomalies but flagged 36 additional orders. Isolation Forest flagged 120 orders and correctly identified 117 anomalies.

## Task 4 – Sensitivity and Limits


### Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated using three contamination values: 0.005, 0.01 and 0.02.

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

The contamination value of 0.01 provides the best balance between precision and recall among the three Isolation Forest settings.

### Deployment Recommendation and Limitations

I would deploy the Z-Score method for this dataset because it achieved an F1 score of 1.0000, with perfect precision and recall. IQR achieved 0.8696, while Isolation Forest achieved 0.9750 at contamination 0.01. 
The sensitivity analysis also supports 0.01 as the best Isolation Forest setting: 0.005 missed half the anomalies, while 0.02 produced many false positives. 
The original order_value_inr skewness was 10.5778, so strong skew is present and is a known risk for Z-Score. However, masking by extreme values was not evident in this evaluation: Z-Score detected all 120 injected anomalies without false positives. 
This result does not guarantee the method will work equally well on future data.

## Task 5 – Item-Based Collaborative Filtering

### Interaction Matrix and Sparsity

The interaction dataset contains 19,694 ratings from 2,996 users across 80 restaurants. The user-restaurant matrix has 239,680 possible entries, of which 19,694 contain ratings. The resulting matrix sparsity is **91.7832%**, meaning most users have not rated most restaurants.

### Model Implementation

The ratings were randomly divided into 80% training data and 20% testing data using random state 42. User ratings were mean-centred using each user's training mean. Item-item cosine similarity was calculated using the mean-centred restaurant columns, with unrated entries treated as zero.

For each prediction, the model considers restaurants already rated by the user that have positive similarity with the target restaurant. It selects up to 10 neighbours with the highest similarity, using the smaller restaurant ID to break similarity ties. The predicted rating is calculated using the weighted sum of mean-centred neighbour ratings divided by the sum of absolute similarities, added to the user's mean. If no positive-similarity neighbour exists, the user's mean is used. For a user with no training ratings, the global training mean is used.

### Model Evaluation

| Evaluation Metric | RMSE |
|---|---:|
| Global Mean Predictor | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

The item-based collaborative filtering model achieved a lower RMSE than the global mean predictor. This indicates that item-item similarities provide useful information for predicting ratings.

### Recommendation Results

After evaluation, the recommender was refitted using all available ratings. The top five restaurants were generated for users 1, 2 and 3. Restaurants already rated by each user in the complete interaction dataset were excluded.

| User ID | Rank | Restaurant ID | Predicted Rating |
|---|---:|---:|---:|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

Recommendations were ranked using predicted ratings rounded to six decimal places. Ties were resolved using the smaller restaurant ID.

### Observation

The high matrix sparsity of 91.7832% means that most user-restaurant combinations have no recorded rating. This limits the number of available neighbours for some predictions and can reduce recommendation quality. Despite this limitation, the item-based model performed better than the global mean baseline.

### Output Files

- `reports/partC_recommender_metrics.csv`
- `reports/partC_recommendations.csv`