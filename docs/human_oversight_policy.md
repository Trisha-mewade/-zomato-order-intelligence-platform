# Human Oversight Policy for Cancellation-Risk Predictions

## 1. Purpose

The cancellation-risk model helps identify orders that may need attention. Its predictions are risk estimates and must not independently trigger order cancellation, customer penalties, or other harmful actions.

This policy maps the model's predicted cancellation probability to a proportionate support action.

## 2. Risk Bands and Actions

The selected cancellation threshold from Part B Stage 2 is 0.11. The default classification threshold of 0.50 is used as the upper boundary for the high-risk band.

| Risk band | Predicted cancellation probability | Action | Test orders | Expected orders per 1,000 |
|---|---|---|---:|---:|
| Low | Below 0.11 | No proactive action | 2,015 | 842.39 |
| Medium | 0.11 to below 0.50 | Send a proactive confirmation message | 367 | 153.43 |
| High | 0.50 or above | Request a human support call | 10 | 4.18 |
| **Total** | | | **2,392** | **1,000.00** |

The order volumes are calculated from the saved cancellation pipeline's predictions on the test dataset. They are scaled to 1,000 orders using the observed test-set distribution.

## 3. Observed Test Results by Risk Band

| Risk band | Actual cancellations | Actual non-cancellations | Total orders |
|---|---:|---:|---:|
| Low | 80 | 1,935 | 2,015 |
| Medium | 70 | 297 | 367 |
| High | 7 | 3 | 10 |
| **Total** | **157** | **2,235** | **2,392** |

The low-risk group still contains 80 actual cancellations. A low predicted probability does not guarantee that an order will be completed.

The high-risk group contains 7 cancellations among 10 orders. This is a small group, so its observed cancellation rate should not be treated as a stable estimate of future performance.

## 4. Cost Implications

Part B used the following assumed costs:

- False negative: INR 120.
- False positive: INR 15.

The observed test results can be used to estimate model error costs within each band.

| Risk band | Relevant model errors | Error cost on test data |
|---|---|---:|
| Low | 80 missed cancellations (false negatives) | INR 9,600 |
| Medium | 297 non-cancelled orders flagged (false positives) | INR 4,455 |
| High | 3 non-cancelled orders flagged (false positives) | INR 45 |
| **Total** | **80 false negatives and 300 false positives** | **INR 14,100** |

These figures use the Part B model error-cost assumptions. They are not measured intervention costs.

The operational cost of sending confirmation messages and arranging human support calls was not provided in the project data, so it has not been assigned an invented monetary value.

Expected operational trade-offs:

- **Low risk:** No proactive intervention cost, but some cancellations may be missed.
- **Medium risk:** Confirmation messages require communication resources and may contact customers who would not have cancelled.
- **High risk:** Human calls require the most staff time, but the test results suggest this small group deserves closer attention.

## 5. Human Review Requirements

- A high-risk prediction should lead to a support review, not automatic order cancellation.
- Support staff should verify the order situation before taking action.
- Customers must not be penalised only because the model assigns a high cancellation probability.
- The support team should be able to override the model's suggested action.
- Risk-band volumes, false positives, and missed cancellations should be monitored over time.

## 6. Limitations

- The order volumes are based on a synthetic test dataset and may not represent real operational demand.
- Only 10 test orders fall into the high-risk band, so its observed performance is uncertain.
- Intervention costs were not available and are not included in the model error-cost calculations.
- The policy should be reviewed if cancellation patterns, business costs, or model performance change.

## 7. Review Policy

The risk bands and actions should be reviewed when new evaluation data becomes available, when the cancellation threshold changes, or when the business cost assumptions change.

The policy is intended to support human decision-making rather than replace it.