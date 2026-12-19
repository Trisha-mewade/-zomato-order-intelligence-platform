# Part B Task 2: Feature Engineering and Leakage Register

## 1. Feature Engineering

The build_features() function performs:
- Joins restaurant information using restaurant_id.
- Extracts hour from order_ts.
- Creates a peak-hour flag for 19:00–21:00 inclusive.
- Creates cyclical hour_sin and hour_cos features.
- Frequency-encodes restaurant_id.
- Creates distance_rain_interaction.
- Creates distance_band with Short, Medium and Long categories.

## 2. Restaurant Frequency Encoding

Frequency counts are calculated once using:

train["restaurant_id"].value_counts().to_dict()

Only training data is used. These counts do not use the target variable, so calculating them on the complete training set is acceptable.

The counts are passed to FunctionTransformer through kw_args and remain part of the fitted pipeline. New data does not trigger recalculation. Unseen restaurant IDs receive 0.

## 3. Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier. |
| customer_id | Excluded | Raw customer ID may cause memorisation. |
| restaurant_id | Raw column excluded | Used for joining and frequency encoding, not directly as a model feature. |
| order_ts | Raw column excluded | Converted into hour and cyclical time features. |
| prep_time_min | Excluded | Actual preparation duration is not assumed to be known when the ETA is displayed. |
| rider_load | Excluded | Availability at ETA display time has not been established. |
| delivery_time_min | Target | Prediction target, never an input feature. |
| cancelled | Excluded | Future order outcome. |
| refund_issued | Excluded | Post-order outcome. |

## 4. Serving-Time Decisions

prep_time_min is excluded because actual preparation duration may only be known after preparation takes place.

rider_load is excluded because its availability at the moment of ETA generation has not been established.

Historical restaurant attributes such as avg_prep_min, rating, cuisine and price_tier are retained.

## 5. Leakage Prevention

- Frequency counts use training data only.
- Imputation and scaling are fitted on training data.
- OneHotEncoder uses handle_unknown="ignore".
- Linear-family models use drop="first".
- The linear design matrix is checked for full column rank, including the intercept.

## 6. Serving Consistency

The serving pipeline must use the same feature engineering and preprocessing steps as training.

Neither prep_time_min nor rider_load is required as an ETA serving input.

## Stage 2: Cancellation-risk feature availability

| Feature | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | It is a post-order outcome and is directly linked to cancellation in the generated data. |
| delivery_time_min | Excluded | Actual delivery duration is not available when the order is placed. |
| prep_time_min | Excluded | Actual preparation duration is not assumed to be available at the prediction time. |
| rider_load | Excluded | Its availability at the prediction time has not been established. |

The cancellation model uses only information available at order time.
