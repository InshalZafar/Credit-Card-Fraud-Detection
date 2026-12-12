# Credit Card Fraud Detection — Task 2

## Project Overview

This project focuses on data preparation, exploratory data
analysis, feature engineering, and leakage-aware preprocessing
for a machine learning-based credit card fraud detection system.

The objective of Task 2 is to establish a reliable, reproducible,
and model-ready data pipeline for subsequent fraud detection
model development.

**Intern:** Inshal Zafar  
**Organization:** GM Digital Studio  
**Task:** Week 2 — Data Analysis and Preprocessing

---

## Project Objectives

- Investigate dataset quality and inconsistencies.
- Analyze transaction patterns and fraudulent behavior.
- Understand the severity of class imbalance.
- Perform chronological dataset partitioning.
- Engineer meaningful transaction features.
- Justify individual feature selection and removal.
- Establish a leakage-aware preprocessing pipeline.
- Prepare chronological cross-validation for model tuning.
- Generate reproducible reports and visualizations.

## Dataset

The project uses a publicly available synthetic credit card
transaction dataset distributed through Kaggle.

- Dataset: Credit Card Fraud Detection
- Source: https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection
- Target variable: `is_fraud`
- Legitimate transaction: 0
- Fraudulent transaction: 1
- Original columns: 23
- Total transactions: 1,852,394

The dataset is not bundled with this repository.

The exact dataset provenance, attribution, and applicable
license must be verified against the Kaggle dataset listing
before redistribution.

## Dataset Partitioning

A chronological splitting strategy is used instead of random
splitting to preserve the temporal nature of financial
transactions and reduce future information leakage.

| Partition | Transactions | Purpose |
|---|---:|---|
| Training | 1,037,340 | Feature analysis and preprocessing fitting |
| Validation | 259,335 | Subsequent model validation |
| Independent Test | 555,719 | Final model evaluation |

The original training dataset is divided into chronological
training and validation partitions using an approximately
80:20 ratio.

The independent test partition is reserved for final model
evaluation.

## Data Quality and Integrity

The data preparation process includes:

- Duplicate record checks.
- Missing value investigation.
- Transaction amount validation.
- Timestamp consistency analysis.
- Unique transaction identifier verification.
- Chronological partition integrity checks.
- Cross-partition transaction overlap prevention.

An inconsistency was identified between the Unix timestamp
and the readable transaction timestamp.

The readable transaction timestamp was selected as the
consistent temporal reference, while `unix_time` was excluded
from model inputs.

## Exploratory Data Analysis

All exploratory findings were derived exclusively from the
chronological training partition.

The analysis covers:

- Fraud and legitimate transaction distribution.
- Transaction amount statistics.
- Category-wise fraud patterns.
- Hourly fraud distribution.
- Monthly fraud trends.
- Day-of-week fraud patterns.
- Weekday and weekend comparisons.

### Key Findings

| Metric | Result |
|---|---:|
| Training transactions | 1,037,340 |
| Legitimate transactions | 1,031,372 |
| Fraudulent transactions | 5,968 |
| Training fraud rate | 0.5753% |
| Class imbalance ratio | 172.82:1 |
| Highest fraud-rate category | shopping_net |
| Highest fraud-rate hour | 22:00 |
| Highest fraud-rate weekday | Friday |
| Weekday fraud rate | 0.5936% |
| Weekend fraud rate | 0.5432% |

The findings demonstrate substantial class imbalance and
variations in fraudulent behavior across transaction amounts,
categories, and temporal characteristics.

## Feature Engineering

The original dataset is transformed into 11 engineered
features.

| Feature | Description |
|---|---|
| log_amount | Logarithmic transaction amount |
| age | Customer age at transaction time |
| log_city_pop | Logarithmic city population |
| distance_km | Customer-to-merchant geographical distance |
| hour_sin | Cyclical hour sine component |
| hour_cos | Cyclical hour cosine component |
| category | Transaction category |
| day_of_week | Day of the transaction |
| month | Transaction month |
| is_weekend | Weekend transaction indicator |
| is_night | Nighttime transaction indicator |

### Feature Selection Summary

| Classification | Count |
|---|---:|
| Excluded original columns | 13 |
| Transformed original columns | 8 |
| Directly retained columns | 1 |
| Target column | 1 |
| Total original columns | 23 |

Individual feature selection and removal decisions are
documented in the notebook and generated reports.

## Preprocessing Pipeline

The preprocessing pipeline is implemented using
Scikit-learn's ColumnTransformer and Pipeline utilities.

### Numerical Features

- Median imputation.
- Standard scaling.

### Categorical Features

- Most frequent value imputation.
- One-hot encoding.
- Handling of previously unseen categories.

The 11 engineered features are converted into 43 model-ready
input columns by the fitted preprocessing pipeline.

## Data Leakage Prevention

The following safeguards are implemented:

- Chronological dataset partitioning.
- Training-only exploratory data analysis.
- Training-only preprocessing fitting.
- Explicit target exclusion.
- Independent test isolation during model development.
- Chronological cross-validation preparation.
- Transaction identifier overlap checks.
- Fold-specific class weight calculation.

During subsequent model tuning, preprocessing must be fitted
independently within each cross-validation training fold.

## Model Tuning Preparation

A development sample of 150,000 transactions is prepared for
subsequent model tuning.

Three chronological cross-validation folds are established
to preserve temporal ordering.

Class imbalance statistics and fold-specific class weights
are calculated for subsequent model development.

No predictive models are trained or evaluated during Task 2.

## Project Structure

```text
Credit-Card-Fraud-Detection/
|
|-- Task_2.ipynb
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- src/
|   |-- preprocessing.py
|
|-- figures/
|   |-- Generated EDA visualizations
|
|-- reports/
|   |-- Generated analytical and verification reports
|
|-- artifacts/
|   |-- Locally generated preprocessing artifacts
|
|-- data/
    |-- Locally generated dataset files
```

The data and artifacts directories may be generated during
execution and are excluded from the standard submission
unless explicitly requested.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- PyArrow
- KaggleHub
- Jupyter Notebook

## Installation and Execution

### 1. Open the project directory

Extract the project archive and open a terminal inside
the extracted directory.

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

Optionally place the original `archive.zip` in the project
root to avoid downloading the dataset again.

Otherwise, the notebook attempts to obtain the dataset
through KaggleHub.

### 5. Launch Jupyter Notebook

```bash
python -m jupyter notebook
```

Open `Task_2.ipynb`, select the appropriate Python kernel,
restart the kernel, and execute all cells sequentially.

### 6. Verify the results

- Confirm all notebook cells execute successfully.
- Review generated figures and reports.
- Inspect preprocessing and integrity verification results.
- Save the executed notebook with its outputs.

Several gigabytes of available RAM and disk space may be
required.

## Generated Deliverables

The notebook generates:

- Data quality and timestamp consistency reports.
- Dataset partition summaries.
- Partition integrity verification reports.
- Exploratory data analysis visualizations.
- Fraud distribution statistics.
- Individual feature justification reports.
- Transformed feature descriptions.
- Missing value and preprocessing integrity reports.
- Chronological tuning fold summaries.
- Preprocessing artifacts.
- Final execution summary.

## Limitations

- The dataset is synthetic and may not fully represent
  real-world financial fraud behavior.
- Significant class imbalance requires appropriate
  evaluation metrics and modeling strategies.
- Derived demographic and geographic attributes may
  introduce fairness considerations.
- Feature usefulness must be validated during subsequent
  model development.
- Exact dataset attribution and licensing require
  verification against the original dataset source.

## Task Status

Task 2 implementation and local notebook execution
have been completed successfully.

The project is prepared for subsequent machine learning
model development, hyperparameter tuning, and evaluation.

## Author

**Inshal Zafar**  
Intern — GM Digital Studio