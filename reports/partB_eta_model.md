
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
