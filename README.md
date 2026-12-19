# Zomato Order Intelligence Platform

## About the Project

This project is based on a fictional food delivery platform. The aim is to use data science and machine learning to understand food delivery operations and build features for delivery-time prediction, cancellation-risk prediction, customer intelligence and customer support.

The project uses synthetic datasets generated through the provided `data/generate_data.py` script with seed `2026`. The generator has not been modified.

The project is divided into five parts, covering data preparation, predictive modelling, customer intelligence, customer support and deployment.

## Project Structure

The following is the current structure of the repository.

```text
Zomato Order Intelligence Platform/
│
├── app/                              # Application folder (not implemented yet)
│
├── chroma_store/                     # Local vector-store directory
│
├── data/
│   ├── anomaly_truth.csv
│   ├── customers.csv
│   ├── generate_data.py
│   ├── golden_set.json
│   ├── help_center.json
│   ├── interactions.csv
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── test.csv
│   ├── test_imputed.csv
│   ├── tickets.csv
│   ├── train.csv
│   └── train_imputed.csv
│
├── docs/                             # Documentation folder (currently empty)
│
├── experiments/
│   └── experiment_log.csv
│
├── guardrails/                       # Guardrail implementation (currently empty)
│
├── logs/                             # Runtime logs directory
│
├── mlops/                            # MLOps implementation (currently empty)
│
├── models/
│   ├── cancel_mlp.pt
│   ├── cancel_mlp_final.pt
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── eta_pipeline.joblib
│
├── prompts/                          # Support assistant prompts (currently empty)
│
├── reports/
│   ├── city_late_orders.csv
│   ├── city_weather_summary.csv
│   ├── eta_final_evaluation_started.txt
│   ├── eta_test_predictions.csv
│   ├── partA_data_audit.md
│   ├── partA_eda.md
│   ├── partA_hypothesis_testing.md
│   ├── partB_cancel_risk.md
│   ├── partB_eta_model.md
│   ├── partB_feature_leakage_register.md
│   └── partB_neural_challenger.md
│
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partA_eda.py
│   ├── partA_hypothesis_testing.py
│   ├── partA_merge_analysis.py
│   ├── partA_numpy_analysis.py
│   ├── partB_cancel_risk.py
│   ├── partB_eta_baseline.py
│   ├── partB_eta_experiments.py
│   ├── partB_eta_final_evaluation.py
│   ├── partB_eta_lasso_comparison.py
│   ├── partB_eta_linear_knn.py
│   ├── partB_eta_regularization.py
│   ├── partB_eta_residual_analysis.py
│   ├── partB_eta_tree_models.py
│   ├── partB_neural_challenger.py
│   ├── task13_validation_check.py
│   └── test_partB_preprocessing.py
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── features.py
│   └── validation.py
│
├── tests/                            # Additional tests (currently empty)
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

The `.git`, `.venv`, Python cache folders and operating-system files are not included in this structure.

## Dataset

The main dataset is `orders.csv`. It contains order information such as customer ID, restaurant ID, city, order value, delivery distance, preparation time, weather, delivery time and cancellation status.

Other datasets include:

- `restaurants.csv` – Restaurant information.
- `customers.csv` – Customer information.
- `interactions.csv` – Customer and restaurant ratings.
- `tickets.csv` – Customer support tickets.
- `anomaly_truth.csv` – Ground-truth IDs for anomalous orders.
- `help_center.json` – Customer support information.
- `golden_set.json` – Questions and expected documents for retrieval evaluation.

The `train.csv` and `test.csv` files are created during data preparation. The imputed versions are also stored in the `data/` folder.

## Work Completed

### Part A – Data Foundation and Statistical Analysis

Part A is completed. It focused on cleaning the data, checking its quality and understanding the dataset before modelling.

Work completed:

- Removed duplicate and invalid records.
- Standardised text values and corrected data types.
- Handled missing values and performed imputation.
- Created training and testing datasets.
- Detected outliers.
- Combined order, customer and restaurant data.
- Performed exploratory data analysis.
- Compared selected calculations using Pandas and NumPy.
- Conducted statistical hypothesis tests.

The original dataset contained 12,400 rows. After cleaning, 11,960 rows remained.

| Dataset | Rows |
|---|---:|
| Training | 9,568 |
| Testing | 2,392 |

The detailed results are available in the `reports/` folder.

### Part B – Predictive Modelling

#### 1. ETA Regression

The ETA regression work is completed.

Models and techniques used:

- Mean-based baseline.
- Linear Regression and KNN Regression.
- Ridge, Lasso and ElasticNet.
- Random Forest and XGBoost.
- Cross-validation and experiment comparison.
- Residual and segment analysis.

The selected model is Lasso Regression with an alpha value of `0.01`.

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.7496 minutes |
| Test RMSE | 6.1110 minutes |
| Test MAE | 4.6530 minutes |
| Test R² | 0.8283 |
| RMSE reduction | 58.57% |

The RMSE reduction is above the assignment target of 30%.

The trained pipeline is saved as `models/eta_pipeline.joblib`. Final test predictions are stored in `reports/eta_test_predictions.csv`.

Detailed results are available in:

- `reports/partB_eta_model.md`
- `reports/partB_feature_leakage_register.md`

The final ETA test evaluation has already been performed. The test set should not be reused for further model selection.

#### 2. Cancellation-Risk Classification

The cancellation-risk classification work has been implemented and evaluated.

It includes:

- Classification feature preparation.
- Model training and evaluation.
- Handling class imbalance.
- Comparing classification metrics.
- Selecting a decision threshold using training out-of-fold predictions.
- Comparing false-positive and false-negative errors and operating costs.

The saved model pipeline is `models/cancel_pipeline.joblib`. The selected decision threshold is stored in `models/cancel_threshold.json`.

The results are documented in `reports/partB_cancel_risk.md`.

**Methodology note:** An earlier version of Task 13 used test PR-AUC for pruning selection. This was corrected to use a validation split from the training data. However, the earlier test-set exposure cannot be reversed, so the test set is not an untouched final holdout. This limitation is disclosed in the report.

#### 3. Neural-Network Challenger

A Multilayer Perceptron (MLP) was developed using PyTorch and compared with the Stage 2 Logistic Regression model.

The implementation includes:

- A neural network with two hidden layers.
- Adam optimiser.
- Weighted binary cross-entropy loss.
- Mini-batch training.
- Validation-based model selection and early stopping.
- Saving and reloading the best model.
- Retraining on the complete training dataset.
- Comparison using classification metrics and operating cost.

In the validation comparison, Logistic Regression performed better in PR-AUC, accuracy and operating cost. The MLP achieved higher recall but also produced many more false positives.

The model files are:

- `models/cancel_mlp.pt`
- `models/cancel_mlp_final.pt`

The methodology and results are documented in `reports/partB_neural_challenger.md`.

The Stage 2 preprocessing used in the validation comparison was fitted on the complete training dataset, including validation rows. This limitation is disclosed in the report.

## Remaining Work

The following parts are not yet completed.

### Part C – Customer Intelligence

- Customer segmentation.
- Anomaly detection.
- Restaurant recommendation.

### Part D – Customer Support Assistant

- Ticket classification.
- Information retrieval.
- Retrieval-augmented generation and answer evaluation.
- Guardrails and response validation.

### Part E – Serving and Responsible AI

- Model API and input validation.
- Docker build and deployment.
- API testing.
- Monitoring and drift detection.
- Latency evaluation.
- Model documentation and responsible AI considerations.

Some folders for these parts have already been created, but their implementation and required testing are still pending.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- PyTorch
- Joblib

## Setup

Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Scripts

Run commands from the project root with the virtual environment activated.

Part A scripts:

```bash
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partA_eda.py
PYTHONPATH=. python scripts/partA_merge_analysis.py
PYTHONPATH=. python scripts/partA_numpy_analysis.py
PYTHONPATH=. python scripts/partA_hypothesis_testing.py
```

Part B scripts are available in the `scripts/` folder for ETA regression, cancellation-risk classification and neural-network experiments.

**Important:** The final ETA test evaluation has already been performed. Do not rerun `partB_eta_final_evaluation.py` after its results have been recorded.

## Reports and Experiment Tracking

The `reports/` folder contains the data audit, EDA, hypothesis testing, ETA modelling, cancellation-risk and neural-network reports.

The `experiments/experiment_log.csv` file records the ETA experiments.

The `models/` folder contains the saved ETA pipeline, cancellation pipeline, cancellation threshold and neural-network model files.

## Project Status

| Part | Status |
|---|---|
| Part A – Data Foundation | Completed |
| Part B – Predictive Modelling | Implemented and evaluated |
| Part C – Customer Intelligence | Pending |
| Part D – Customer Support Assistant | Pending |
| Part E – Serving and Responsible AI | Pending |

This README will be updated as the remaining parts are implemented and tested.