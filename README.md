# Credit Card Fraud Detection System

Machine Learning Internship project at GM Digital Studio by **Inshal Zafar**.

The goal is a supervised binary classifier that flags potentially fraudulent card
transactions (`is_fraud = 1`) while limiting false alerts, followed by a small
web demo. The work is split into weekly tasks; each task has its own folder,
notebook and README.

| Task | Folder | Status |
|---|---|---|
| 1. Project plan | (submitted as a document) | Done |
| 2. Data audit, EDA, features, preprocessing | [`Task 2 Fraud Detection/`](Task%202%20Fraud%20Detection/) | Done |
| 3. Baseline models | [`Task 3 Baseline Models/`](Task%203%20Baseline%20Models/) | Done |
| 4. Advanced models and final test evaluation | [`Task 4 Advanced Models/`](Task%204%20Advanced%20Models/) | Done |
| 5. Web application | [`Task 5 Web App/`](Task%205%20Web%20App/) | Done |
| 6. Deployment | — | Planned |

## Dataset

**The data is simulated, not real.** It was generated with the
[Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation)
tool, so it contains no real customer or bank records. Results on it should not
be read as real-world performance.

- Source used: [kaushalnandania/credit-card-fraud-detection](https://www.kaggle.com/datasets/kaushalnandania/credit-card-fraud-detection)
  on Kaggle (`train.csv`, `test.csv`)
- Likely original: [kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
  (CC0: Public Domain)
- 1,852,394 transactions, 23 columns, target `is_fraud`
- `train.csv`: 1,296,675 rows, 7,506 fraud (0.579%); `test.csv`: 555,719 rows

The data is **not stored in this repository**. The Task 2 notebook downloads it
(or reads a local `archive.zip`) and writes the processed files locally.
`.gitignore` excludes all data, parquet files, fitted models and virtual
environments.

## Timestamp inconsistency and how it was fixed

Each row has a readable timestamp (`trans_date_trans_time`) and a numeric
`unix_time`, and they never agree. Converted to a date, `unix_time` falls about
seven years earlier (2012–2013 instead of 2019–2020), with the same time of day.
The gap is 2,556 days for rows dated 2019-02-28 to 2020-02-28 (924,311 rows) and
2,557 days for all other rows, including the whole test file. For 99.86% of rows it is exactly seven calendar years. The remaining
1,859 rows all fall on 2019-02-28 and map to the leap day 2012-02-29, which
explains the two offsets.

**Fix:** `trans_date_trans_time` is the only time reference. It is used for
sorting, the chronological split, the tuning folds and all time features.
`unix_time` is a shifted copy that adds nothing, so it is dropped from the model
inputs. The raw files are not edited.

## Chronological split

`train.csv` was sorted by time and split 80/20 at **2020-03-06 07:16:43**.
`test.csv` is kept as supplied.

| Partition | Rows | Fraud | Fraud rate | From | To | Use |
|---|---:|---:|---:|---|---|---|
| Training | 1,037,340 | 5,968 | 0.5753% | 2019-01-01 00:00:18 | 2020-03-06 07:15:17 | EDA, preprocessing fit, training |
| Validation | 259,335 | 1,538 | 0.5931% | 2020-03-06 07:16:43 | 2020-06-21 12:13:37 | Model selection, threshold choice |
| Test | 555,719 | 2,145 | 0.3860% | 2020-06-21 12:14:25 | 2020-12-31 23:59:34 | Final evaluation only (Task 4) |

A 150,000-row tuning sample (drawn from the training partition with the same
fraud rate) and three expanding time-based folds are used for quick experiments.

### Why the training fraud rate is 0.5753% and not 0.579%

The plan's 0.579% is the rate of the **whole** `train.csv` (7,506 / 1,296,675).
**No rows were removed or edited.** The audit found no duplicates, missing
values or invalid labels. The split moved the latest 259,335 rows
(2020-03-06 07:16:43 to 2020-06-21 12:13:37, including 1,538 fraud cases) into
validation. That period has a slightly higher fraud rate (0.5931%), so the
earlier 80% left for training has a slightly lower one:
5,968 / 1,037,340 = 0.5753%.

### Use of the test file

The test file was **not used for any decision**. In Task 2 it was opened only
for integrity checks: schema, missing values, duplicates, timestamp format, and
confirming that it starts after validation with no shared IDs. Task 3 did not open
it. In Task 4 it was used **once**, after the final model and threshold had been
saved to disk, to produce the final results below. Nothing was changed after
that.

## Task 3 baseline results (validation)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (majority) | 99.41% | 0.000 | 0.000 | 0.000 | 0.006 | 0.500 |
| Logistic Regression, no weights | 99.50% | 0.835 | 0.204 | 0.327 | **0.433** | 0.900 |
| Logistic Regression, balanced weights | 81.16% | 0.025 | 0.813 | 0.049 | 0.296 | 0.917 |

Precision, recall and F1 use threshold 0.5. The final model will be selected by
**average precision (PR-AUC) on validation**. Details, cross-validation results,
threshold choice and the precision–recall curve are in the
[Task 3 README](Task%203%20Baseline%20Models/README.md).

## Task 4 final results

Random Forest was selected by validation PR-AUC (**0.920**, against 0.433 for the
baseline and 0.906 for XGBoost). Its alert threshold (**0.135**) was chosen on the
first half of validation by weighing the cost of a missed fraud (the transaction
amount) against a false alert ($25). Evaluated once on the test file
(**simulated data**):

| Precision | Recall | F1 | PR-AUC | Fraud caught | Missed | False alerts |
|---:|---:|---:|---:|---:|---:|---:|
| 0.686 | 0.849 | 0.758 | 0.879 | 1,820 | 325 | 835 |

The fitted pipeline for the web app is
[`Task 4 Advanced Models/models/fraud_pipeline.joblib`](Task%204%20Advanced%20Models/models/).
All models, the threshold choice and the monthly analysis are in the
[Task 4 README](Task%204%20Advanced%20Models/README.md).

## How to run

Requires Python 3.10+ and several GB of free RAM and disk space.

```bash
git clone https://github.com/InshalZafar/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

1. **Task 2 (data preparation).** In `Task 2 Fraud Detection/`, create a virtual
   environment, run `pip install -r requirements.txt`, then open
   `Task_2_Final.ipynb`, restart the kernel and run all cells. It downloads the
   dataset through KaggleHub (or reads `archive.zip` placed in that folder) and
   writes `data/processed/`.
2. **Task 3 (baselines).** In `Task 3 Baseline Models/`, install that folder's
   `requirements.txt` and run `Task_3_Baseline_Models.ipynb`. It reads the
   Task 2 processed files and takes under a minute.
3. **Task 4 (advanced models).** In `Task 4 Advanced Models/`, install that folder's
   `requirements.txt` and run `Task_4_Advanced_Models.ipynb` (about 30 minutes).
   Section 9 reads the test file from the original Kaggle `archive.zip`.
4. **Task 5 (web app).** From the repository root, install
   `Task 5 Web App/requirements.txt` and run
   `streamlit run "Task 5 Web App/app.py"`. It uses the saved Task 4 pipeline and
   does not need the dataset.

See each task's README for step-by-step commands.

## Repository structure

```text
Credit-Card-Fraud-Detection/
|-- README.md                      this file
|-- Task 2 Fraud Detection/
|   |-- Task_2_Final.ipynb         audit, EDA, features, split, preprocessing
|   |-- src/preprocessing.py       feature engineering + preprocessing pipeline
|   |-- figures/  reports/         EDA charts and audit reports
|   |-- README.md  requirements.txt
|-- Task 3 Baseline Models/
|   |-- Task_3_Baseline_Models.ipynb   Dummy and Logistic Regression baselines
|   |-- figures/  reports/             PR curve and results tables
|   |-- README.md  requirements.txt
|-- Task 4 Advanced Models/
|   |-- Task_4_Advanced_Models.ipynb   Random Forest, XGBoost, threshold, test evaluation
|   |-- models/                        saved pipeline + model card (web app)
|   |-- figures/  reports/             comparison, test and monthly results
|   |-- README.md  requirements.txt
|-- Task 5 Web App/
    |-- app.py                         Streamlit app: single and batch prediction
    |-- fraud_service.py               model loading, input validation, scoring
    |-- sample_transactions.csv        example batch file
    |-- tests/                         validation and app tests
    |-- README.md  requirements.txt
```
