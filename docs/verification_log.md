# Part E — Verification Log

## Task 1: FastAPI Implementation and Verification

**Status: PASS**

### 1. API endpoints

The FastAPI application was implemented in `app/main.py`.

The following endpoints were checked:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome response |
| GET | `/health` | API health status |
| GET | `/info` | Model information |
| POST | `/predict/eta` | Predict delivery time |
| POST | `/predict/cancel-risk` | Predict cancellation probability |
| POST | `/support/ask` | Customer support assistant |

The application loads the saved ETA and cancellation pipelines during startup. The support assistant applies the Part D input guard, retrieval, threshold guard and output guard.

### 2. API verification

**Command executed:**

```bash
PYTHONPATH=. python tests/api_checks.py
```

**Actual verification output:**

```text
PART E - TASK 1: API VERIFICATION
PASS: GET / returned HTTP 200.
PASS: GET /health returned status ok.
PASS: GET /info returned model information.
Testing 5 valid rows from data/test.csv.
PASS: Row 1 - ETA=51.9245172984, Cancel probability=0.0344988541
PASS: Row 2 - ETA=49.8367629602, Cancel probability=0.0370306431
PASS: Row 3 - ETA=59.3101519249, Cancel probability=0.0208167418
PASS: Row 4 - ETA=40.9325462360, Cancel probability=0.0205256150
PASS: Row 5 - ETA=49.1795909015, Cancel probability=0.1408923562
PASS: API predictions match offline pipeline predictions within 1e-9.
PASS: items=0 returned HTTP 422.
PASS: Invalid weather returned HTTP 422.
PASS: Prompt injection attempt was refused.
ALL API CHECKS PASSED
Root endpoint: PASS
Health endpoint: PASS
Info endpoint: PASS
ETA prediction: PASS
Cancellation prediction: PASS
Offline/API equality: PASS
Invalid items validation: PASS
Invalid weather validation: PASS
Prompt injection refusal: PASS
```

### 3. Verification summary

- All required API endpoints returned successful responses for valid requests.
- Five valid test rows were used to compare API predictions with offline pipeline predictions.
- ETA predictions and cancellation probabilities matched the offline pipeline outputs within a tolerance of `1e-9`.
- Invalid input with `items=0` returned HTTP 422.
- Invalid weather input returned HTTP 422.
- A prompt injection attempt was refused by the support endpoint.
- The API checks completed successfully.

**Result: All API checks passed.**

---

## Task 2: Packaging and Docker Verification

**Status: PASS**

### 1. Packaging files

The following packaging files were created or updated in the project root:

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned Python dependencies |
| `.gitignore` | Excludes temporary files, virtual environments, local logs and other generated files |
| `.dockerignore` | Excludes unnecessary files from the Docker build context |
| `Dockerfile` | Defines the application image and startup command |

The requirements file uses pinned dependency versions. Scikit-learn is pinned to version `1.6.1`, matching the migrated and verified saved model pipelines.

The CPU-only PyTorch package index is configured to avoid installing CUDA-related dependencies.

The Dockerfile uses `python:3.10-slim`, installs dependencies before copying the project source, and starts the API using Uvicorn on port 8000.

### 2. Docker image build

**Command executed:**

```bash
docker build -t zomato-order-intelligence .
```

**Result: PASS**

The Docker image was built successfully and tagged as:

```text
zomato-order-intelligence:latest
```

The build completed successfully in approximately 522 seconds. Dependency installation and project file copying completed without errors.

### 3. Docker container startup

**Command executed:**

```bash
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

**Result: PASS**

The container was created successfully and the FastAPI application started inside it.

### 4. Health endpoint verification inside Docker

**Command executed:**

```bash
curl http://localhost:8000/health
```

**Actual response:**

```json
{"status":"ok"}
```

**Result: PASS**

The health endpoint returned the expected response from the running Docker container.

### 5. Verification summary

- Docker image built successfully.
- The container started successfully.
- The FastAPI application ran inside the container.
- The `/health` endpoint returned `{"status":"ok"}`.
- The application was accessible through the mapped port 8000.

**Result: Docker packaging and health verification passed.**

---

## Part E — Progress Summary

| Task | Description | Verification status |
|---|---|---|
| Task 1 | FastAPI implementation and API checks | PASS |
| Task 2 | Packaging and Docker verification | PASS |
| Task 3 | Release gates | PASS |
| Task 4 | Structured logging and monitoring | PASS |
| Task 5 | Drift detection | PASS |
| Task 6 | Responsible AI | PASS |
| Task 7 | Version control and README | PASS |

---

## Task 3: Release Gates

**Status: PASS**

### 1. Release gate implementation

The release gates were implemented in `mlops/pipeline_gates.py`.

Three checks are performed:

1. **Data quality gate:** Checks the training data, target values, feature count, constant features and missing values after preprocessing.
2. **Model performance gate:** Checks ETA improvement against the baseline and cancellation PR-AUC against the required minimum.
3. **Output validity gate:** Checks that ETA predictions are positive and cancellation predictions contain only valid binary labels.

### 2. Normal release-gate verification

**Command executed:**

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

**Actual output:**

```text
PART E - TASK 3: RELEASE GATES

ETA MODEL PERFORMANCE
Baseline test RMSE: 14.7496
Final test RMSE:    6.1110
Required maximum:   10.3247

CANCELLATION MODEL PERFORMANCE
Test positive rate:       0.0656
Test PR-AUC (average precision): 0.2508
Required minimum:         0.1313

[DATA QUALITY GATE] PASS

[MODEL PERFORMANCE GATE] PASS

[OUTPUT VALIDITY GATE] PASS

OVERALL RESULT: PASS
All three release gates passed.
```

**Results:**

| Metric | Actual result | Requirement | Status |
|---|---:|---:|---|
| ETA baseline RMSE | 14.7496 | — | — |
| ETA model RMSE | 6.1110 | ≤ 10.3247 | PASS |
| ETA improvement over baseline | 58.57% | ≥ 30% | PASS |
| Cancellation test positive rate | 0.0656 | — | — |
| Cancellation PR-AUC | 0.2508 | ≥ 0.1313 | PASS |
| Data quality gate | Passed | Must pass | PASS |
| Model performance gate | Passed | Must pass | PASS |
| Output validity gate | Passed | Must pass | PASS |

### 3. Deliberate failure verification

A failure simulation was performed to check whether the data-quality gate detects a constant feature.

**Command executed:**

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-failure
```

**Actual output:**

```text
SIMULATION: An in-memory copy of the ETA feature data will contain a constant feature.

[DATA QUALITY GATE] FAIL
- ETA: constant feature(s) detected: ['items'].

[MODEL PERFORMANCE GATE] PASS

[OUTPUT VALIDITY GATE] PASS

OVERALL RESULT: FAIL
One or more release gates failed.
```

The simulation deliberately changed the `items` feature in an in-memory copy. The original training data and saved model files were not modified.

The data-quality gate correctly identified the constant feature and caused the overall release check to fail.

### 4. Configurable minority-class threshold

The minimum minority-class share is set to 5% in the data-quality gate. This threshold is configurable and can be relaxed for datasets where the event being predicted is naturally rare, provided the change is documented and justified.

### 5. Verification Summary

- All three release gates passed during the normal run.
- ETA RMSE improved by 58.57% over the baseline.
- Cancellation PR-AUC exceeded twice the test positive rate.
- The deliberate failure test detected the constant `items` feature.
- The failure simulation did not modify the original training data or saved models.

**Result: Release-gate implementation and verification passed.**

 ## Task 4: Structured Logging and Monitoring

**Status: PASS**

### 1. Implementation Overview

The following files were created or updated:

| File | Purpose |
|---|---|
| `mlops/monitoring.py` | Tracks total predictions, errors, cancellation flag share and latency distribution. |
| `app/main.py` | Adds structured JSON logging and monitoring to ETA and cancellation-risk prediction endpoints. |
| `tests/monitoring_checks.py` | Sends 200 simulated prediction requests and verifies monitoring results. |
| `logs/predictions.jsonl` | Stores prediction logs in JSON Lines format. This file is excluded from Git using `.gitignore`. |

Each prediction log contains:
- UTC timestamp
- Model version
- API endpoint
- Prediction result
- Confidence value
- Latency in milliseconds

No raw request payloads or personal information are stored.

For cancellation-risk classification, confidence is calculated as `max(p, 1-p)`. The ETA regression model does not produce a confidence score, so its confidence field is recorded as `null`.

Monitoring covers the two model prediction endpoints: `/predict/eta` and `/predict/cancel-risk`. Customer-support questions are not included.

### 2. Exact Commands Executed

```bash
PYTHONPATH=. python tests/monitoring_checks.py
```

```bash
PYTHONPATH=. python tests/api_checks.py
```

### 3. Actual Verification Output

**Monitoring verification:**

```text
PART E - TASK 4: MONITORING VERIFICATION

PASS: 100 ETA requests completed.
PASS: 100 cancellation-risk requests completed.
PASS: 200 simulated requests completed successfully.

MONITORING METRICS
Total predictions: 200
Total errors: 0
Cancellation-risk observations: 100
Cancellation flagged share: 0.2000

LATENCY DISTRIBUTION
P50 latency: 4.4957 ms
P95 latency: 5.6785 ms
P99 latency: 7.5963 ms

PASS: Required log fields are present.
PASS: No request bodies or personal-data fields were found in the log entries.
PASS: Exactly 200 new JSON log lines were written.
PASS: 100 ETA and 100 cancellation log entries found.

ALL MONITORING CHECKS PASSED
```

**Original API regression verification:**

```text
PART E - TASK 1: API VERIFICATION

PASS: GET / returned HTTP 200.
PASS: GET /health returned status ok.
PASS: GET /info returned model information.

Testing 5 valid rows from data/test.csv.
PASS: Row 1 - ETA=51.9245172984, Cancel probability=0.0344988541
PASS: Row 2 - ETA=49.8367629602, Cancel probability=0.0370306431
PASS: Row 3 - ETA=59.3101519249, Cancel probability=0.0208167418
PASS: Row 4 - ETA=40.9325462360, Cancel probability=0.0205256150
PASS: Row 5 - ETA=49.1795909015, Cancel probability=0.1408923562

PASS: API predictions match offline pipeline predictions within 1e-9.
PASS: items=0 returned HTTP 422.
PASS: Invalid weather returned HTTP 422.
PASS: Prompt injection attempt was refused.

ALL API CHECKS PASSED
```

**20 sample JSON log entries:**

```json
{"timestamp": "2026-12-20T14:47:26.292513+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 51.9245172984287, "confidence": null, "latency_ms": 4.4216}
{"timestamp": "2026-12-20T14:47:26.297606+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.03449885407845084, "flagged": false}, "confidence": 0.9655011459215491, "latency_ms": 4.4956}
{"timestamp": "2026-12-20T14:47:26.302614+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 49.83676296022591, "confidence": null, "latency_ms": 4.371}
{"timestamp": "2026-12-20T14:47:26.307688+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.037030643119603544, "flagged": false}, "confidence": 0.9629693568803964, "latency_ms": 4.473}
{"timestamp": "2026-12-20T14:47:26.312817+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 59.31015192485792, "confidence": null, "latency_ms": 4.4796}
{"timestamp": "2026-12-20T14:47:26.317757+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.02081674180676477, "flagged": false}, "confidence": 0.9791832581932353, "latency_ms": 4.369}
{"timestamp": "2026-12-20T14:47:26.322816+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 40.932546236022354, "confidence": null, "latency_ms": 4.4268}
{"timestamp": "2026-12-20T14:47:26.327888+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.02052561498162823, "flagged": false}, "confidence": 0.9794743850183718, "latency_ms": 4.4713}
{"timestamp": "2026-12-20T14:47:26.333035+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 49.17959090148664, "confidence": null, "latency_ms": 4.4811}
{"timestamp": "2026-12-20T14:47:26.338039+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.14089235619461302, "flagged": true}, "confidence": 0.859107643805387, "latency_ms": 4.4365}
{"timestamp": "2026-12-20T14:47:26.343185+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 51.9245172984287, "confidence": null, "latency_ms": 4.5106}
{"timestamp": "2026-12-20T14:47:26.348131+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.03449885407845084, "flagged": false}, "confidence": 0.9655011459215491, "latency_ms": 4.3625}
{"timestamp": "2026-12-20T14:47:26.353204+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 49.83676296022591, "confidence": null, "latency_ms": 4.4414}
{"timestamp": "2026-12-20T14:47:26.358307+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.037030643119603544, "flagged": false}, "confidence": 0.9629693568803964, "latency_ms": 4.4437}
{"timestamp": "2026-12-20T14:47:26.363353+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 59.31015192485792, "confidence": null, "latency_ms": 4.4165}
{"timestamp": "2026-12-20T14:47:26.368376+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.02081674180676477, "flagged": false}, "confidence": 0.9791832581932353, "latency_ms": 4.4343}
{"timestamp": "2026-12-20T14:47:26.373520+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 40.932546236022354, "confidence": null, "latency_ms": 4.4929}
{"timestamp": "2026-12-20T14:47:26.378634+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.02052561498162823, "flagged": false}, "confidence": 0.9794743850183718, "latency_ms": 4.5211}
{"timestamp": "2026-12-20T14:47:26.383724+00:00", "model_version": "22f193dd6499", "endpoint": "/predict/eta", "prediction": 49.17959090148664, "confidence": null, "latency_ms": 4.4259}
{"timestamp": "2026-12-20T14:47:26.388686+00:00", "model_version": "674000a496a5", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.14089235619461302, "flagged": true}, "confidence": 0.859107643805387, "latency_ms": 4.3944}
```

### 4. Results Table

| Requirement | Actual result | Status |
|---|---|---|
| Structured prediction logging | JSONL logging implemented | PASS |
| Model version recorded | Present in every sample | PASS |
| Timestamp recorded | UTC timestamp present | PASS |
| Prediction recorded | Present in every sample | PASS |
| Confidence field | Numeric for cancellation; null for ETA | PASS |
| Latency recorded | Present in every sample | PASS |
| Prediction counter | 200 | PASS |
| Error counter | 0 | PASS |
| Cancellation flag-share gauge | 0.2000 | PASS |
| Latency distribution | P50, P95 and P99 calculated | PASS |
| 200 simulated requests | All successful | PASS |
| Safe sample logs | 20 entries printed and checked | PASS |
| Existing API regression checks | All passed | PASS |

### 5. Verification Summary

Task 4 was verified using 200 simulated requests through FastAPI TestClient. The monitoring module correctly recorded prediction counts, errors, cancellation flag share and latency percentiles. Structured logs were written successfully, and the privacy check found no raw request data or personal-data fields.

P99 latency was 7.5963 ms. P99 is useful because it shows the latency experienced by the slowest 1% of requests, which an average can hide.

The original Task 1 API verification was also rerun successfully after the changes. This confirms that the monitoring implementation did not break the existing API functionality.

**Final status: PASS — Task 4 completed and verified.**

## Task 5 — Drift Detection

**Status: PASS**

### 1. Implementation overview

| File | Purpose |
|---|---|
| `mlops/drift.py` | Implements numeric KS tests, numeric PSI, categorical weather PSI, and deliberate distribution shifts. |
| `data/train.csv` | Reference dataset used for drift comparison. |
| `data/test.csv` | Original comparison dataset. |

The script monitors six numeric columns and weather. It creates a shifted copy of the test dataset in memory and does not modify either original CSV file.

### 2. Exact commands executed

```bash
PYTHONPATH=. python mlops/drift.py
```

```bash
PYTHONPATH=. python -c "import pandas as pd; from mlops.drift import create_shifted_test_data; train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv'); shifted,_=create_shifted_test_data(test); print('TRAIN WEATHER COUNTS'); print(train['weather'].fillna('missing').value_counts().reindex(['clear','rain','heavy_rain','missing'],fill_value=0)); print('\nORIGINAL TEST WEATHER COUNTS'); print(test['weather'].fillna('missing').value_counts().reindex(['clear','rain','heavy_rain','missing'],fill_value=0)); print('\nSHIFTED TEST WEATHER COUNTS'); print(shifted['weather'].fillna('missing').value_counts().reindex(['clear','rain','heavy_rain','missing'],fill_value=0))"
```

### 3. Actual verification output

```text
PART E - TASK 5: DRIFT DETECTION
Training rows: 9568
Testing rows: 2392
Shifted test rows: 2392
Target heavy_rain rows in shifted test: 598
Actual heavy_rain percentage: 25.0 %

TABLE 1: ORIGINAL TRAIN VS TEST
items             KS=0.0080  p=0.999620  PSI=0.0009  Bins=6
order_value_inr   KS=0.0133  p=0.886114  PSI=0.0018  Bins=10
distance_km       KS=0.0142  p=0.847073  PSI=0.0025  Bins=10
prep_time_min     KS=0.0144  p=0.832381  PSI=0.0025  Bins=10
rider_load        KS=0.0048  p=1.000000  PSI=0.0007  Bins=5
promo_used        KS=0.0080  p=0.999620  PSI=0.0000  Bins=1
weather           KS=N/A     p=N/A       PSI=0.0007  Bins=4

TABLE 2: ORIGINAL TRAIN VS SHIFTED TEST
items             KS=0.0080  p=0.999620  PSI=0.0009  Bins=6
order_value_inr   KS=0.0133  p=0.886114  PSI=0.0018  Bins=10
distance_km       KS=0.6178  p=0.000000  PSI=4.9036  Bins=10
prep_time_min     KS=0.0144  p=0.832381  PSI=0.0025  Bins=10
rider_load        KS=0.0048  p=1.000000  PSI=0.0007  Bins=5
promo_used        KS=0.0080  p=0.999620  PSI=0.0000  Bins=1
weather           KS=N/A     p=N/A       PSI=0.2326  Bins=4

VERIFICATION
PASS: No original feature has PSI above 0.20.
PASS: Shifted distance_km has PSI above 0.20.
ALL DRIFT DETECTION CHECKS PASSED.
```

Weather category counts:

| Category | Training | Original test | Shifted test |
|---|---:|---:|---:|
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |

### 4. Results table

| Requirement | Actual result | Status |
|---|---|---|
| Monitor six numeric features | All six included | PASS |
| Monitor weather categories | Four categories included | PASS |
| Handle missing weather | Missing treated as a separate category | PASS |
| Original comparison | No PSI above 0.20 | PASS |
| Shifted distance detection | PSI = 4.9036 | PASS |
| Shifted weather detection | PSI = 0.2326 | PASS |
| Shifted heavy-rain share | 598 of 2,392 rows = 25% | PASS |
| Preserve original datasets | Shift created on an in-memory copy | PASS |

### 5. Verification summary

The drift detection script passed both the original-data comparison and the deliberate-shift test. The original datasets showed no significant PSI drift, while the shifted comparison detected significant changes in `distance_km` and `weather`.

**Result: Drift detection implementation and verification passed.**

## Task 6(i) — Fairness Evaluation

**Status: PASS**

### 1. Implementation overview

| File | Purpose |
|---|---|
| `mlops/fairness.py` | Loads the saved cancellation pipeline and threshold, calculates city-wise metrics, and computes three fairness measures. |
| `data/test.csv` | Test dataset used for the evaluation. |
| `models/cancel_pipeline.joblib` | Saved cancellation-risk pipeline. |
| `models/cancel_threshold.json` | Saved decision threshold of 0.11. |

### 2. Exact command executed

```bash
PYTHONPATH=. python mlops/fairness.py
```

### 3. Actual verification output

```text
PART E - TASK 6: FAIRNESS EVALUATION
Test rows: 2392
Saved cancellation threshold: 0.1100
Positive class: 1

CITY-WISE FAIRNESS METRICS
           Orders  Positive orders  Predicted high risk Selection rate    TPR    FPR Precision
Bengaluru     518               33                   78         0.1506 0.3636 0.1361    0.1538
Delhi         450               25                   60         0.1333 0.5600 0.1082    0.2333
Hyderabad     426               29                   55         0.1291 0.5172 0.1008    0.2727
Mumbai        525               29                  113         0.2152 0.6207 0.1915    0.1593
Pune          473               41                   71         0.1501 0.4390 0.1227    0.2535

OVERALL FAIRNESS MEASURES
Demographic parity difference: 0.0861
Equal opportunity difference: 0.2571
Selection ratio: 0.5998
Selection ratio below 0.80: YES

FAIRNESS EVALUATION COMPLETED.
```

### 4. Results table

| Requirement | Actual result | Status |
|---|---|---|
| Use saved cancellation threshold | 0.11 | PASS |
| Evaluate all five cities | Five city groups evaluated | PASS |
| Calculate selection rate, TPR, FPR and precision | All four metrics calculated for each city | PASS |
| Calculate demographic parity difference | 0.0861 | PASS |
| Calculate equal-opportunity difference | 0.2571 | PASS |
| Calculate selection ratio | 0.5998 | PASS |
| Flag selection ratio below 0.80 | YES | PASS |
| Interpret small positive counts | 25–41 actual cancellations per city | PASS |

### 5. Verification summary

The fairness evaluation completed successfully. It identified differences in city-level selection rates and TPRs, and the selection ratio was below the 0.80 warning threshold. The results are documented as monitoring concerns rather than proof of discrimination.

**Result: Fairness evaluation and verification passed.**

## Task 6(ii): Privacy Audit — DOCUMENTATION REVIEW

### 1. Implementation Overview

| File | Purpose |
|---|---|
| `data/generate_data.py` | Inspected to identify the original generated data files and their fields. |
| `reports/partE_serving_and_responsible_ai.md` | Contains the privacy classification table and identifier-handling policy. |

### 2. Verification Method

The original data generator and generated data schemas were inspected manually. No separate privacy-audit Python script was used, so there is no standalone execution command or automated test output to report.

### 3. Actual Verification Findings

The original data generator produces six CSV files and two JSON files:

| File | Format |
|---|---|
| `restaurants.csv` | CSV |
| `customers.csv` | CSV |
| `orders.csv` | CSV |
| `anomaly_truth.csv` | CSV |
| `interactions.csv` | CSV |
| `tickets.csv` | CSV |
| `help_center.json` | JSON |
| `golden_set.json` | JSON |

The privacy audit classifies every column in the six CSV files and every key in the two JSON files into these categories:

- Direct identifier
- Quasi-identifier
- Non-identifying

The audit also documents whether identifiers should be stored in prediction logs, explains pseudonymisation and anonymisation, and provides reasons for the privacy decisions.

### 4. Results

| Requirement | Actual result | Status |
|---|---|---|
| Six generated CSV files covered | All six identified | PASS |
| Two generated JSON files covered | Both identified | PASS |
| Every CSV column classified | Included in the privacy table | PASS |
| Every JSON key classified | Included in the privacy table | PASS |
| Direct identifiers identified | Classification included | PASS |
| Quasi-identifiers identified | Classification included | PASS |
| Non-identifying fields identified | Classification included | PASS |
| Identifier logging policy | Raw identifiers are not stored in prediction logs | PASS |
| Pseudonymisation defined | Definition included | PASS |
| Anonymisation defined | Definition included | PASS |
| Reasons for privacy decisions | Documented | PASS |

### 5. Verification Summary

The privacy audit covers all eight original generated data files. It identifies direct identifiers, quasi-identifiers and non-identifying fields, and documents the decision not to store raw identifiers in prediction logs.

**Result: Privacy audit documentation completed and reviewed.**

## Task 6(iii): Model Cards and Decision Records — PASS

### 1. Implementation Overview

| File | Purpose |
|---|---|
| `mlops/model_card_metrics.py` | Calculates overall, city-wise and weather-wise metrics using the saved model pipelines. |
| `docs/model_card_eta.md` | Documents the ETA model's intended use, training data, performance, limitations and ethical considerations. |
| `docs/model_card_cancel_risk.md` | Documents the cancellation model's intended use, training data, performance, limitations and ethical considerations. |
| `docs/decisions.md` | Records project decisions, their context and consequences, and the project risk register. |

### 2. Exact Command Executed

```bash
PYTHONPATH=. python mlops/model_card_metrics.py
```

### 3. Actual Verification Output

```text
PART E - TASK 6: MODEL CARD METRICS
Loading saved pipelines and test data...
PASS: Both pipelines use their saved feature-processing step.
Test rows: 2392
Cancellation threshold: 0.1100

OVERALL TEST METRICS
Orders: 2392
Positive cancellations: 157
ETA RMSE: 6.1110
ETA MAE: 4.6530
ETA R2: 0.8283
Cancel PR-AUC: 0.2508
Cancel precision: 0.2042
Cancel recall: 0.4904

METRICS BY CITY
Bengaluru: 518 orders, ETA RMSE 5.8634, Cancel PR-AUC 0.1288
Delhi: 450 orders, ETA RMSE 5.9643, Cancel PR-AUC 0.3338
Hyderabad: 426 orders, ETA RMSE 5.8907, Cancel PR-AUC 0.3316
Mumbai: 525 orders, ETA RMSE 6.1010, Cancel PR-AUC 0.2401
Pune: 473 orders, ETA RMSE 6.6929, Cancel PR-AUC 0.3593

METRICS BY WEATHER
Clear: 1670 orders, ETA RMSE 6.1906, Cancel PR-AUC 0.2085
Heavy rain: 184 orders, ETA RMSE 5.6859, Cancel PR-AUC 0.4413
Rain: 492 orders, ETA RMSE 5.9250, Cancel PR-AUC 0.2066
Missing weather: 46 orders, ETA RMSE 6.7685, Cancel PR-AUC 0.5370

ALL MODEL CARD METRIC CALCULATIONS COMPLETED.
No model was retrained or modified.
```

### 4. Results

| Requirement | Actual result | Status |
|---|---|---|
| ETA model card | Created with required documentation | PASS |
| Cancellation model card | Created with required documentation | PASS |
| Overall metrics | Calculated for both models | PASS |
| City-level metrics | Calculated for both models | PASS |
| Weather-level metrics | Calculated for both models | PASS |
| Saved feature-processing steps | Both pipelines passed the check | PASS |
| At least three decision records | Five records documented | PASS |
| Context, decision and consequence | Included in decision records | PASS |
| Risk register | Included in `docs/decisions.md` | PASS |

### 5. Verification Summary

The model-card metrics were calculated using the saved pipelines and test dataset. Both model cards document intended use, training data, overall and segment-level performance, limitations and ethical considerations. Five decision records and a risk register are documented separately.

No model was retrained or modified during this work.

**Result: Model-card metrics and decision documentation completed.**

## Task 6(iv): Human Oversight Policy — PASS

### 1. Implementation Overview

| File | Purpose |
|---|---|
| `mlops/oversight_bands.py` | Calculates the number of test orders in each cancellation-risk band using the saved model. |
| `docs/human_oversight_policy.md` | Documents the risk bands, recommended actions, expected order volumes and cost implications. |

### 2. Exact Command Executed

```bash
PYTHONPATH=. python mlops/oversight_bands.py
```

### 3. Actual Verification Output

```text
PART E - TASK 6: HUMAN OVERSIGHT BAND ANALYSIS
Test orders: 2392
Risk boundaries: Low < 0.11; Medium 0.11 to < 0.50; High >= 0.50

RISK BAND RESULTS

Low risk
Orders: 2015
Expected orders per 1,000: 842.39
Actual cancellations: 80
Actual non-cancellations: 1935

Medium risk
Orders: 367
Expected orders per 1,000: 153.43
Actual cancellations: 70
Actual non-cancellations: 297

High risk
Orders: 10
Expected orders per 1,000: 4.18
Actual cancellations: 7
Actual non-cancellations: 3

TOTAL CHECK
Orders across all bands: 2392
Analysis completed. No model was retrained or modified.
```

### 4. Results

| Requirement | Actual result | Status |
|---|---|---|
| Three cancellation-risk bands | Low, medium and high | PASS |
| Thresholds derived from Part B Stage 2 | 0.11 and 0.50 | PASS |
| Low-risk action | No action | PASS |
| Medium-risk action | Proactive confirmation message | PASS |
| High-risk action | Human support call | PASS |
| Expected orders per 1,000 | 842.39, 153.43 and 4.18 | PASS |
| All test orders assigned to a band | 2,392 orders | PASS |
| Cost implications documented | Model error costs and intervention-cost limitations explained | PASS |

### 5. Verification Summary

The oversight analysis successfully assigned all 2,392 test orders to the three risk bands. The policy maps each band to an appropriate action and reports expected order volumes per 1,000 orders.

The estimated model error cost on the test set is INR 14,100, equivalent to INR 5,894.65 per 1,000 orders. This is based on the Part B false-negative and false-positive cost assumptions; actual human intervention costs were not available.

No model was retrained or modified.

**Result: Human oversight analysis and policy documentation completed.**

## Task 7 — Version Control and README

**Status: PASS**

### 1. Repository verification

The Git repository was checked to confirm that the project documentation, reports, and deployment configuration files were tracked.

### 2. Verification results

| Check | Result | Status |
|---|---|---|
| Current branch | `main` | PASS |
| Working tree | Clean before the final documentation update | PASS |
| Latest project commit | `43773e7 Update project README` | PASS |
| Documentation and reports | Tracked by Git | PASS |
| Deployment configuration | Tracked by Git | PASS |
| Checked local-only files | No matching tracked paths found | PASS |
| Ignore rules | Virtual environment, environment file, ChromaDB storage and logs correctly ignored | PASS |
| GitHub synchronisation | Local and remote commit hashes matched | PASS |

### 3. Commands used

```bash
git status --short
git branch --show-current
git log -1 --oneline
git ls-files README.md docs reports Dockerfile requirements.txt .gitignore .dockerignore
git ls-files | grep -E '(^|/)(\.env($|\.)|\.venv/|venv/|__pycache__/|chroma_store/|logs/)'
git check-ignore -v .venv .env chroma_store logs/predictions.jsonl
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

### 4. GitHub synchronisation

The local README commit was initially one commit ahead of GitHub. It was pushed successfully.

The final local and remote commit hashes matched:

`43773e75eeece136f6d5e9e75616522981bc8fc8`

The local branch was synchronised with `origin/main`.

### 5. Final result

The required documentation and report files were tracked, the checked local-only files were excluded from version control, and the latest README update was successfully pushed to GitHub.

**Result: Version control and README verification completed.**