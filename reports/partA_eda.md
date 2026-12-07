# Part A – Exploratory Data Analysis

**Data source:** `data/train_imputed.csv`

**Scope:** All statistical analysis uses training data only.

## 1. Skewness before and after log transformation

| Feature           |   Skewness Before |   Skewness After log1p |
|:------------------|------------------:|-----------------------:|
| delivery_time_min |            0.7173 |                -0.073  |
| order_value_inr   |           10.5778 |                 0.6741 |

A positive skew indicates a longer right tail. Log transformation can reduce right skewness.

## 2. Top three features correlated with delivery time

| Feature       |   Correlation with Delivery Time |
|:--------------|---------------------------------:|
| distance_km   |                           0.782  |
| prep_time_min |                           0.3703 |
| rider_load    |                           0.1915 |

Correlation ranges from -1 to +1. The sign indicates direction; absolute value indicates strength. Correlation does not establish causation.

## 3. Data quality assessment

| Dimension    | Defect                                                     | Affected Rows                                           | Cleaning Step                                                    |
|:-------------|:-----------------------------------------------------------|:--------------------------------------------------------|:-----------------------------------------------------------------|
| Accuracy     | Zero items or negative delivery distance                   | 40                                                      | Step 4: Removed impossible rows                                  |
| Completeness | 1245 missing cells and 246 text NA weather entries         | 1432                                                    | Step 2: Converted text NA to missing; imputation performed later |
| Consistency  | 400 duplicate rows and 76 Bangalore city labels            | 400 duplicate rows removed; 76 city labels standardised | Step 1: Removed duplicates; Step 2: Standardised city names      |
| Timeliness   | Timestamps outside the required date window or unparseable | 0                                                       | Step 3: Parsed timestamps and validated date range               |

Timeliness was checked against the required date window of 1 January 2026 to 30 April 2026.
