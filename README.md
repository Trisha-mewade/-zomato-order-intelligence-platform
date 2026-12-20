# Zomato Order Intelligence Platform

## About the Project

I developed this project as part of my AI/ML capstone. The project is based on a fictional food delivery platform and uses synthetic data to study food delivery operations.

The main objectives were to:

- Analyse and prepare order data.
- Predict food delivery time.
- Estimate the risk of order cancellation.
- Identify customer segments and unusual orders.
- Recommend restaurants.
- Build an AI-powered customer support assistant.
- Serve the models through an API and evaluate responsible AI considerations.

The project is divided into five parts, from data preparation to model deployment and monitoring.

The datasets were generated using `data/generate_data.py` with seed `2026`.

## Project Structure

The following is the project structure included in this repository:

```text
Zomato_Order_Intelligence_Platform/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── anomaly_truth.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── oos_questions.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
│
├── docs/
│   ├── decisions.md
│   ├── human_oversight_policy.md
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   └── verification_log.md
│
├── experiments/
│   └── experiment_log.csv
│
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
│
├── mlops/
│   ├── __init__.py
│   ├── drift.py
│   ├── fairness.py
│   ├── model_card_metrics.py
│   ├── monitoring.py
│   ├── oversight_bands.py
│   └── pipeline_gates.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   ├── cancel_mlp.pt
│   ├── cancel_mlp_final.pt
│   └── backup_before_migration/
│       ├── eta_pipeline.joblib
│       └── cancel_pipeline.joblib
│
├── prompts/
│   ├── judge_rubric.txt
│   ├── rag_answer.txt
│   ├── triage_few_shot.txt
│   └── triage_zero_shot.txt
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
│   ├── partB_neural_challenger.md
│   ├── partC_anomaly_detection_results.csv
│   ├── partC_customer_intelligence.md
│   ├── partC_recommendations.csv
│   ├── partC_recommender_metrics.csv
│   ├── partC_sensitivity_results.csv
│   ├── partD_component_failure_analysis.csv
│   ├── partD_few_shot_confusion_matrix.csv
│   ├── partD_few_shot_metrics.csv
│   ├── partD_few_shot_predictions.csv
│   ├── partD_golden_answers.csv
│   ├── partD_guardrail_scores.csv
│   ├── partD_harmful_content_results.csv
│   ├── partD_human_grading.csv
│   ├── partD_input_guard_metrics.csv
│   ├── partD_input_guard_results.csv
│   ├── partD_judge_scores.csv
│   ├── partD_judge_scores.json
│   ├── partD_output_guard_results.csv
│   ├── partD_retrieval_metrics.csv
│   ├── partD_retrieval_ranks.csv
│   ├── partD_support_assistant.md
│   ├── partD_task1_summary.csv
│   ├── partD_task6_summary.md
│   ├── partD_threshold_sweep.csv
│   ├── partD_zero_shot_confusion_matrix.csv
│   ├── partD_zero_shot_metrics.csv
│   ├── partD_zero_shot_predictions.csv
│   └── partE_serving_and_responsible_ai.md
│
├── scripts/
│   ├── migrate_models.py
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
│   ├── partC_anomaly_detection.py
│   ├── partC_customer_intelligence.py
│   ├── partC_sensitivity_analysis.py
│   ├── partC_task5_recommender.py
│   ├── partD_build_index.py
│   ├── partD_compare_retrievers.py
│   ├── partD_task1_triage.py
│   ├── partD_task4_guardrail.py
│   ├── partD_task6_evaluation.py
│   ├── task13_validation_check.py
│   └── test_partB_preprocessing.py
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── features.py
│   ├── retrieval_utils.py
│   ├── support_service.py
│   └── validation.py
│
├── tests/
│   ├── __init__.py
│   ├── api_checks.py
│   └── monitoring_checks.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── README.md
└── partD_review_bundle.zip
```

## Part A – Data Foundation and Statistical Analysis

I started by understanding the generated datasets and checking their quality before building any models.

The data preparation work included:

- Checking missing values, duplicate records and invalid values.
- Standardising text fields and correcting data types.
- Removing duplicate and impossible records.
- Detecting outliers and handling missing values.
- Creating training and testing datasets.
- Combining order, customer and restaurant information for analysis.
- Performing exploratory data analysis.
- Comparing selected calculations using Pandas and NumPy.
- Conducting statistical hypothesis tests.

The original orders dataset contained 12,400 rows. After cleaning, 11,960 rows remained.

| Dataset | Rows |
|---|---:|
| Training | 9,568 |
| Testing | 2,392 |

The data audit, EDA and hypothesis-testing results are available in the `reports/` folder.

## Part B – Predictive Modelling

### 1. ETA Prediction

I experimented with multiple regression approaches, including a baseline model, Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest and XGBoost.

After comparing the models, I selected Lasso Regression with an alpha value of `0.01`.

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.7496 minutes |
| Test RMSE | 6.1110 minutes |
| Test MAE | 4.6530 minutes |
| Test R² | 0.8283 |
| RMSE reduction | 58.57% |

The final RMSE reduction was above the assignment target of 30%.

The trained pipeline is saved as `models/eta_pipeline.joblib`, and the final test predictions are saved in `reports/eta_test_predictions.csv`.

### 2. Cancellation-Risk Prediction

I built a cancellation-risk classification pipeline and compared classification performance using metrics such as PR-AUC, precision and recall.

I also considered the different costs of false positives and false negatives when selecting the decision threshold.

The selected threshold is `0.11`, stored in `models/cancel_threshold.json`. The trained pipeline is saved as `models/cancel_pipeline.joblib`.

One limitation is that an earlier version of the work used test PR-AUC during a model-selection step. I corrected the selection process to use a validation split from the training data. However, the earlier test-set exposure cannot be reversed, so the test set is not an untouched final holdout.

### 3. Neural-Network Challenger

I also developed a Multilayer Perceptron using PyTorch and compared it with the Logistic Regression cancellation model.

The MLP used two hidden layers, an Adam optimiser, weighted binary cross-entropy loss and validation-based model selection.

The comparison showed that Logistic Regression performed better in PR-AUC, accuracy and operating cost. The MLP achieved higher recall but also produced more false positives.

The neural-network models are saved in the `models/` folder.

The validation comparison also has a limitation: preprocessing was fitted on the complete training dataset, including validation rows. This is disclosed in the modelling report.

## Part C – Customer Intelligence

In this part, I worked on using customer and order data for additional business insights.

The implementation covers:

- Customer intelligence and segmentation.
- Anomaly detection in order data.
- Sensitivity analysis.
- Restaurant recommendations using customer-restaurant interactions.

The results and generated recommendation files are available in the `reports/` folder. The corresponding implementation scripts are in `scripts/`.

## Part D – Customer Support Assistant

I developed a customer support assistant that combines ticket classification, information retrieval, response generation and guardrails.

The work includes:

- Zero-shot and few-shot ticket classification.
- Prompt design and evaluation.
- Building a retrieval index from the help-centre information.
- Comparing retrieval approaches.
- Generating answers using retrieved information.
- Evaluating answers against a golden set.
- Input and output guardrails.
- Evaluating harmful content and failure cases.

The prompt files are stored in `prompts/`, guardrail implementations are in `guardrails/`, and shared support and retrieval code is in `src/`.

The evaluation outputs and summaries are stored in `reports/`.

## Part E – Serving and Responsible AI

In the final part, I worked on making the trained models usable through an API and adding monitoring and responsible AI checks.

### API and deployment

I implemented a FastAPI application in `app/main.py` with endpoints for:

- API welcome and health checks.
- Model information.
- ETA prediction.
- Cancellation-risk prediction.
- Customer support queries.

I added request validation and checked that API predictions matched the saved offline pipelines.

I also created a Dockerfile and verified the container health endpoint.

### Monitoring and release gates

The MLOps implementation includes:

- Release gates for data quality, model performance and output validity.
- Structured prediction logging.
- Prediction and error counters.
- Cancellation-risk monitoring.
- Latency tracking.
- Data drift checks using PSI and the Kolmogorov–Smirnov test.

### Responsible AI

I evaluated cancellation-risk performance across cities and documented fairness measures, including demographic parity difference, equal-opportunity difference and selection ratio.

I also prepared:

- Privacy classifications for generated data fields.
- ETA and cancellation-risk model cards.
- Model and implementation decision records.
- A human-oversight policy for different cancellation-risk bands.

The detailed results and verification evidence are available in `docs/verification_log.md` and `reports/partE_serving_and_responsible_ai.md`.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn and Imbalanced-learn
- XGBoost
- PyTorch
- FastAPI and Pydantic
- ChromaDB and Sentence Transformers
- Docker
- Git

## Setup

Run the following commands from the project root.

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the API

After installing the dependencies and ensuring the saved model files are present, start the API from the project root:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API will be available at:

```text
http://localhost:8000
```

The health endpoint can be checked at:

```text
http://localhost:8000/health
```

## Verification

The project includes verification scripts for the API and monitoring components:

```bash
PYTHONPATH=. python tests/api_checks.py
```

```bash
PYTHONPATH=. python tests/monitoring_checks.py
```

The MLOps scripts can also be run from the project root:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. python mlops/fairness.py
PYTHONPATH=. python mlops/model_card_metrics.py
PYTHONPATH=. python mlops/oversight_bands.py
```

The verification log records the checks performed and their actual outputs.

**Important:** The final ETA test evaluation has already been performed. I have kept its results as recorded and do not recommend rerunning the final evaluation simply as part of setup or verification.

## Reports and Documentation

The `reports/` folder contains the analysis, modelling and evaluation outputs from the five parts.

The `docs/` folder contains the model cards, decision records, human-oversight policy and verification log.

The `models/` folder contains the saved model pipelines, decision threshold and neural-network models.

The `experiments/` folder contains the experiment log.

## Project Status

| Part | Work |
|---|---|
| Part A | Data preparation and statistical analysis |
| Part B | ETA and cancellation-risk modelling |
| Part C | Customer intelligence and recommendations |
| Part D | Customer support assistant and evaluation |
| Part E | API serving, monitoring and responsible AI |

This repository contains the implementation, reports, saved models and documentation developed during the capstone.