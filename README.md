# Customer Intelligence AI Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker%20XGBoost-FF9900.svg)](https://aws.amazon.com/sagemaker/)
[![Amazon Bedrock](https://img.shields.io/badge/Amazon-Bedrock%20Nova%20Lite-232F3E.svg)](https://aws.amazon.com/bedrock/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-success.svg)](https://shap.readthedocs.io/)

An enterprise-grade Customer Churn Prediction and Retention Intelligence platform built on **AWS SageMaker**, **Amazon Bedrock (Nova Lite)**, **XGBoost**, and **Streamlit**.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Data Layer ["Data & Preprocessing Layer"]
        RAW["Raw Telco CSV (data/raw/)"] --> PREP["scripts/02_prepare_data.py"]
        PREP --> PROC["Cleaned & Encoded Splits (data/processed/)"]
        PREP --> S3DATA["Headerless CSVs (data/sagemaker/)"]
    end

    subgraph AWS Cloud ["AWS Cloud Services (ap-south-1)"]
        S3DATA --> SM_TRAIN["SageMaker XGBoost Training"]
        SM_TRAIN --> SM_EP["SageMaker Real-Time Endpoint\n(customer-churn-endpoint)"]
        BEDROCK["Amazon Bedrock\n(apac.amazon.nova-lite-v1:0)"]
    end

    subgraph Streamlit App ["Streamlit Application (app.py)"]
        UI_SELECT["Cohort Selector / Upload / Single Form"] --> BATCH_ENG["Fast Batched Inference Engine\n(200+ rows/sec)"]
        BATCH_ENG --> SM_EP
        SM_EP --> RESULTS["Predictions & Risk Categorization\n(Low < 30%, Med 30-60%, High >= 60%)"]
        RESULTS --> SHAP_ENG["Local SHAP Feature Importance\n(models/xgboost_model.json)"]
        SHAP_ENG --> BEDROCK
        BEDROCK --> UI_OUT["Executive Retention Advisory & Next Best Action"]
    end
```

---

## Project Structure

The project has been organized into a modular directory hierarchy:

```
aws/
├── .streamlit/
│   ├── config.toml                     # Streamlit theme & server configuration
│   ├── secrets.toml                    # Local AWS credentials & endpoints (gitignored)
│   └── secrets.toml.example            # Template for environment configuration
├── data/
│   ├── raw/                            # Original source datasets
│   │   └── Telco-Customer-Churn.csv
│   ├── processed/                      # Cleaned splits and evaluation labels
│   │   ├── telco_cleaned.csv
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── test_labels.csv
│   ├── sagemaker/                      # Headerless S3 ingestion datasets
│   │   ├── train_sagemaker.csv
│   │   ├── test_sagemaker.csv
│   │   └── test_features_sagemaker.csv
│   └── evaluation/                     # Endpoint outputs & benchmark exports
│       ├── test_sagemaker.csv.out
│       └── churn_evaluation_results.csv
├── models/
│   ├── artifacts/                      # Cloud model binary archives
│   │   ├── xgboost-model
│   │   └── model.tar.gz
│   └── xgboost_model.json              # Modern JSON XGBoost Booster for SHAP & offline mode
├── scripts/                            # Ordered ML lifecycle pipeline scripts
│   ├── 01_inspect_data.py              # Exploratory data analysis & null checks
│   ├── 02_prepare_data.py              # Data cleansing, one-hot encoding & splits
│   ├── 03_test_data_prep.py            # Feature extraction for SageMaker testing
│   ├── 04_convert_model.py             # Binary model conversion to JSON
│   ├── 05_evaluate_model.py            # Diagnostic metrics (AUC, F1, Precision, CM)
│   ├── 06_churn_ai_explainer.py        # CLI Bedrock Nova Lite retention generator
│   └── 07_bedrock_test.py              # Bedrock connection sanity test
├── app.py                              # Main Streamlit web application
├── requirements.txt                    # Project Python dependencies
├── .gitignore                          # Comprehensive Git ignore rules
└── README.md                           # Documentation & user guide
```

---

## Key Enhancements & Performance Upgrades

### 1. High-Performance SageMaker Batch Inference
* **Fast Multi-Row Chunking**: Formats customer records into 250-row CSV chunks sent to the SageMaker endpoint via a single HTTP request.
* **Over 20x Latency Reduction**: Scores the full 1,407 benchmark cohort in **~2-6 seconds** (~230 rows/sec) compared to ~70+ seconds in previous row-by-row loops.
* **Automatic Fallback Mechanism**: If the cloud endpoint is unreachable, automatically falls back to local XGBoost inference with zero downtime.

### 2. Zero-Emoji, Enterprise Iconography
* Removed all Unicode emojis from headings, buttons, and metrics.
* Fully transitioned to Google Material Symbols (`:material/analytics:`, `:material/bolt:`, `:material/auto_awesome:`, `:material/download:`, `:material/warning:`, etc.).
* Integrated clean corporate color palettes (Emerald `#10b981`, Amber `#f59e0b`, Crimson `#ef4444`).

### 3. Business-First SageMaker Output Presentation
* **Interactive Risk Gauge**: Real-time visual dial showing churn probability against defined risk bands.
* **Financial Impact Modeling**: Calculates **Monthly and Annual Revenue at Risk** ($) based on high-risk customers.
* **Prescriptive Retention Checklists**: Rule-based immediate actions (e.g. contract upgrades, auto-pay incentives, tech support credits).
* **SHAP Horizontal Impact Plot**: Interactive visual breakdown of which features increase or decrease churn risk.
* **Amazon Bedrock (Nova Lite) Advisory**: Generates 3-part executive action plans and customer outreach scripts in seconds.

---

## Quickstart Guide

### 1. Prerequisites
* Python 3.10+
* AWS Account with configured credentials (`~/.aws/credentials` or environment variables)
* Active SageMaker real-time endpoint (`customer-churn-endpoint`)
* Amazon Bedrock model access granted to `apac.amazon.nova-lite-v1:0` in `ap-south-1`

### 2. Installation
```powershell
# Clone or navigate to the repository directory
cd d:\02_Visual_Studio\aws

# Install required dependencies
pip install -r requirements.txt
```

### 3. Configuration
Copy the secrets template and configure your AWS endpoints:
```powershell
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Ensure `.streamlit/secrets.toml` contains:
```toml
[aws]
region = "ap-south-1"

[bedrock]
model_id = "apac.amazon.nova-lite-v1:0"

[sagemaker]
endpoint_name = "customer-churn-endpoint"

[explainability]
local_model_path = "models/xgboost_model.json"
```

### 4. Running the Streamlit App
```powershell
streamlit run app.py
```

---

## Pipeline Execution (Reproducing Model & Benchmarks)

Each step of the ML lifecycle is modularized in the `scripts/` folder:

```powershell
# 1. Inspect raw Telco dataset
python scripts/01_inspect_data.py

# 2. Prepare cleaned data, one-hot encoding, and train/test splits
python scripts/02_prepare_data.py

# 3. Format headerless features for SageMaker testing
python scripts/03_test_data_prep.py

# 4. Convert SageMaker binary booster to modern JSON
python scripts/04_convert_model.py

# 5. Evaluate predictions vs ground truth (Accuracy: 77.3%, ROC-AUC: 0.819)
python scripts/05_evaluate_model.py

# 6. Test Bedrock Nova Lite retention explainer on top-risk customer
python scripts/06_churn_ai_explainer.py

# 7. Bedrock connectivity test
python scripts/07_bedrock_test.py
```

---

## Model Benchmark Results

On the held-out test split of 1,407 customers:

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **ROC-AUC** | **0.8188** | Strong discriminatory ability across risk tiers |
| **Accuracy** | **77.33%** | Balanced performance across classes |
| **Precision** | **58.46%** | High certainty on churn alerts |
| **Recall** | **50.80%** | Captures majority of churners at 0.5 threshold |
| **F1-Score** | **0.5436** | Harmonic mean of precision and recall |

---

## Security & Best Practices
* **Secrets Protection**: `.streamlit/secrets.toml` is ignored in `.gitignore`. Never commit AWS credentials.
* **Cached Connections**: AWS clients are cached via `@st.cache_resource` to avoid repeated handshakes.
* **Deterministic Feature Ordering**: Reference schema in `data/processed/test.csv` guarantees strict feature alignment with the model.

