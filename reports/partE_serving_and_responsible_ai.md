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