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

**The data is simulated, not real.** The transactions were
generated with the Sparkov Data Generation tool. They are not
real customer or bank records, so no real person's card data
is used, and results should not be read as real-world
performance.

- Dataset: Credit Card Fraud Detection
- Source used: https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection
  (files `train.csv` and `test.csv`)
- Likely original: https://www.kaggle.com/datasets/kartik2112/fraud-detection
  (CC0: Public Domain), generated with
  https://github.com/namebrandon/Sparkov_Data_Generation
- Target variable: `is_fraud`
- Legitimate transaction: 0
- Fraudulent transaction: 1
- Original columns: 23
- Total transactions: 1,852,394 (1,296,675 in `train.csv`,
  555,719 in `test.csv`)

The dataset is not bundled with this repository. The licence
of the redistributed copy should be confirmed on its Kaggle
page before the data itself is shared.

## Dataset Partitioning

A chronological splitting strategy is used instead of random
splitting to preserve the temporal nature of financial
transactions and reduce future information leakage.

`train.csv` was sorted by `trans_date_trans_time`. The row at
position 80% gives the cutoff **2020-03-06 07:16:43**: earlier
rows form the training partition, the rest form validation.
`test.csv` is kept exactly as supplied.

| Partition | Transactions | Fraud | Fraud rate | First transaction | Last transaction | Purpose |
|---|---:|---:|---:|---|---|---|
| Training | 1,037,340 | 5,968 | 0.5753% | 2019-01-01 00:00:18 | 2020-03-06 07:15:17 | EDA, preprocessing fit, model training |
| Validation | 259,335 | 1,538 | 0.5931% | 2020-03-06 07:16:43 | 2020-06-21 12:13:37 | Model selection and threshold choice |
| Independent Test | 555,719 | 2,145 | 0.3860% | 2020-06-21 12:14:25 | 2020-12-31 23:59:34 | Final evaluation only (Task 4) |

The partitions do not overlap in time or in transaction IDs
(checked in `reports/partition_integrity.csv`).

### Why the training fraud rate is 0.5753% and not 0.579%

The project plan reported 0.579%. That is the fraud rate of the
**whole** `train.csv` file: 7,506 fraud cases in 1,296,675 rows.

**No rows were removed or edited.** The audit found no
duplicates, missing values or invalid labels, so every row was
kept. The only change is that the latest 259,335 rows
(2020-03-06 07:16:43 to 2020-06-21 12:13:37, including 1,538
fraud cases) moved into the validation partition. That period
has a slightly higher fraud rate (0.5931%), so the remaining
first 80% has a slightly lower one: 5,968 / 1,037,340 = 0.5753%.

| Rows | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|
| Whole `train.csv` (plan) | 1,296,675 | 7,506 | 0.5789% |
| Training partition (first 80%) | 1,037,340 | 5,968 | 0.5753% |
| Validation partition (last 20%) | 259,335 | 1,538 | 0.5931% |

### Use of the test file

The test file was **not used for any decision**. In Task 2 it was
opened only for integrity checks: schema, missing values,
duplicates, label and timestamp validity, and a check that it
starts after the validation period with no shared transaction
IDs. No statistic from it was used for EDA, feature choice,
preprocessing, class weights or the split. No test feature file
is produced. An older `data/processed/test.parquet` from an
earlier run may exist locally; it is obsolete and is never read.

## Data Quality and Integrity

The data preparation process includes:

- Duplicate record checks.
- Missing value investigation.
- Transaction amount validation.
- Timestamp consistency analysis.
- Unique transaction identifier verification.
- Chronological partition integrity checks.
- Cross-partition transaction overlap prevention.

### Timestamp inconsistency and how it was fixed

Every row has two timestamps: the readable
`trans_date_trans_time` and the numeric `unix_time`. They never
agree. When `unix_time` is converted to a date it falls about
seven years earlier (2012–2013 instead of 2019–2020), with the
same time of day:

| File | Offset (readable − unix) | Rows |
|---|---:|---:|
| train.csv | 2,557 days | 372,364 |
| train.csv | 2,556 days | 924,311 |
| test.csv | 2,557 days | 555,719 |

A follow-up check showed that `unix_time` is the readable time
shifted back by exactly seven calendar years for 99.86% of
rows. The remaining 1,859 rows all fall on 2019-02-28 and map
to the leap day 2012-02-29. That leap day is why there are two
offsets (2,556 and 2,557 days). So `unix_time` is a shifted copy
of the readable time and adds no information.

The fix:

1. `trans_date_trans_time` is the single time reference. It
   matches the 2019–2020 period of the data and is used for
   sorting, the chronological split, the folds and all time
   features (hour, day of week, month, weekend, night).
2. `unix_time` is dropped from the model inputs and never used
   for ordering.
3. The raw files are not edited; the choice is applied in code
   (`clean()` in the notebook and `engineer_features()` in
   `src/preprocessing.py`).

The analysis is in `reports/timestamp_offset_analysis.csv`.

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
Task 2 Fraud Detection/
|
|-- Task_2_Final.ipynb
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

Clone the repository and open a terminal inside the
`Task 2 Fraud Detection` folder:

```bash
git clone <repository-url>
cd "Credit-Card-Fraud-Detection/Task 2 Fraud Detection"
```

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

Optionally place the original Kaggle `archive.zip` (containing
`train.csv` and `test.csv`) in this folder to avoid downloading
the dataset again.

Otherwise, the notebook attempts to obtain the dataset
through KaggleHub.

### 5. Launch Jupyter Notebook

```bash
python -m jupyter notebook
```

Open `Task_2_Final.ipynb`, select the `.venv` kernel, restart
the kernel and run all cells. The notebook writes the processed
files to `data/processed/`, which the Task 3 notebook reads.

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