# Credit Card Fraud Detection — Task 4: Advanced Models and Final Evaluation

**Intern:** Inshal Zafar  
**Organization:** GM Digital Studio  
**Task:** Week 4 — Advanced models and final evaluation (21–27 December 2026)

> **The data is simulated** (Sparkov Data Generation). The results describe this
> synthetic dataset and are not evidence of real-world performance.

## Result

**Random Forest is the final model.** It reaches a validation PR-AUC of **0.920**,
against the Task 3 baseline of 0.433. Its alert threshold (**0.135**) was chosen on
the first half of validation from the cost of errors. Evaluated once on the
untouched test file, it scored:

| Test metric (555,719 rows, 2,145 fraud) | Value |
|---|---:|
| Precision | **0.686** |
| Recall | **0.849** |
| F1-score | **0.758** |
| PR-AUC | **0.879** |
| ROC-AUC | 0.996 |
| Alerts per 1,000 transactions | 4.8 |

| Test confusion matrix | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| **Actual legitimate** | 552,739 | 835 (false alerts) |
| **Actual fraud** | 325 (missed) | 1,820 (caught) |

Missed fraud ($50,305) plus false alerts ($20,875) cost $71,180, which is 93.7% less
than the $1,133,325 of fraud with no model. Recall held up against validation B
(0.849 against 0.887). Precision fell (0.686 against 0.766) because the test period
has fewer frauds per transaction, especially in December (see below).

## Results table for all models (validation)

PR-AUC is measured on the full validation partition (259,335 rows, 6 March to
21 June 2020). Each threshold was chosen on validation A (first half). Precision,
recall and F1 at that threshold are measured on validation B (second half), which
was not used to choose it.

| Model | Validation PR-AUC | vs 0.433 baseline | Fold PR-AUC (mean ± std) | Precision at 0.5 | Recall at 0.5 | Threshold | B precision | B recall | B F1 | Training time | Saved size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.920** | +0.487 | 0.849 ± 0.031 | 0.934 | 0.785 | 0.135 | **0.766** | 0.887 | **0.822** | 745 s | 11 MB |
| XGBoost | 0.906 | +0.473 | 0.847 ± 0.026 | 0.705 | 0.885 | 0.344 | 0.596 | 0.925 | 0.725 | 37 s | 2 MB |
| LogReg, no weights | 0.433 | +0.000 | 0.411 ± 0.083 | 0.835 | 0.204 | 0.056 | 0.306 | 0.636 | 0.413 | 7 s | <0.1 MB |
| LogReg, balanced weights | 0.296 | −0.137 | 0.339 ± 0.042 | 0.025 | 0.813 | 0.891 | 0.421 | 0.481 | 0.449 | 9 s | <0.1 MB |
| Dummy (majority) | 0.006 | −0.427 | 0.005 ± 0.001 | 0.000 | 0.000 | – | – | – | – | 5 s | <0.1 MB |

The full table is in `reports/model_comparison.csv`.

## Why Random Forest

- It has the highest validation PR-AUC, the selection metric fixed in Task 3.
- At its cost-based threshold on validation B it catches 89% of fraud with 963
  alerts, and 77% of them are real fraud. XGBoost needs 1,293 alerts (60% real fraud)
  to catch 93%. Random Forest's total cost on B is 31% lower.
- Training takes about 12 minutes against 37 seconds for XGBoost. Training runs offline,
  so this does not affect the web app. Scoring is fast for both (2.2 s for 259,335
  rows). XGBoost is the fallback if retraining has to be fast.

## Alert threshold and its business reason

| Error | Cost used |
|---|---|
| Missed fraud | The transaction amount (on average $531 for a fraud in the training data) |
| False alert | $25 (assumption: about 10 minutes of analyst review plus customer friction) |

A missed fraud costs about 21 times as much as a false alert. The threshold with
the **lowest total cost on validation A** is 0.135. On validation B the same
threshold gives precision 0.766 and recall 0.887, close to validation A (0.738 /
0.890), so the estimate is not optimistic. For a false-alert cost anywhere from $10
to $100 the threshold stays between 0.096 and 0.197.

## Performance over time

![Monthly performance](figures/monthly_performance.png)

- **Recall is stable:** 81–90% in every month from March to December 2020, up to
  nearly 10 months after the training data ends.
- **Precision follows the fraud rate:** 0.70–0.77 on validation and 0.71–0.73 from June
  to November. In **December** it drops to 0.50: volume doubles (139,538
  transactions) and the fraud rate is the lowest (0.18%), so about half of the
  alerts are false. The training data shows the same holiday pattern.
- **PR-AUC drifts down slowly:** 0.90–0.94 on validation and 0.84–0.91 on test.
- **Action:** retrain regularly on recent data, track monthly precision and alert
  volume, and review the threshold before the holiday season. Choose any new
  threshold on validation data only.

Monthly figures are in `reports/monthly_performance.csv`.

## Tuning

Random Forest (12 settings) and XGBoost (20 settings) were tuned by random search
on the 150,000-row tuning sample with the three time-based folds from Task 2.
Preprocessing and class weights were refitted inside each fold.

| Model | Chosen settings |
|---|---|
| Random Forest | 300 trees, `max_depth=16`, `min_samples_leaf=3`, `max_features=0.5`, no class weights |
| XGBoost | 300 trees, `max_depth=8`, `learning_rate=0.03`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=1.0`, `scale_pos_weight` = √(legitimate/fraud) |

## How the test file was protected

1. Model choice used validation PR-AUC. Threshold choice used validation A only.
2. The pipeline and threshold were saved to `models/` **before** the test file was
   opened. The notebook records the file's SHA-256 hash.
3. The test cell loads the saved file, checks the hash, and only then reads the
   test file from the original Kaggle archive. A guard prevents a second read.
4. Nothing was changed after the test result was seen.

## Saved pipeline for the web app

| File | Contents |
|---|---|
| `models/fraud_pipeline.joblib` | Fitted scikit-learn pipeline: Task 2 preprocessing + Random Forest |
| `models/model_card.json` | Threshold, feature list, training period, library versions, validation and test results, file hash |

```python
import json, joblib, sys
sys.path.insert(0, "../Task 2 Fraud Detection")
from src.preprocessing import engineer_features

pipeline = joblib.load("models/fraud_pipeline.joblib")
card = json.load(open("models/model_card.json"))

features = engineer_features(raw_transactions)      # raw columns as in the Kaggle CSV
score = pipeline.predict_proba(features)[:, 1]
flagged = score >= card["threshold"]
```

Load it with the pinned versions in `requirements.txt` (scikit-learn 1.9.0).

## Files

```text
Task 4 Advanced Models/
|-- Task_4_Advanced_Models.ipynb   executed notebook with all outputs
|-- README.md
|-- requirements.txt
|-- models/
|   |-- fraud_pipeline.joblib      saved pipeline (web app)
|   |-- model_card.json
|-- figures/                       PR curves, feature importance, test confusion matrix, monthly chart
|-- reports/                       tuning, model comparison, thresholds, test and monthly results
```

## How to run

Run the Task 2 notebook first (it writes `../Task 2 Fraud Detection/data/processed/`).
Section 9 reads the test file from the original Kaggle `archive.zip`. It looks in
this folder, the Task 2 folder, the repository root and `~/Downloads`, and
otherwise downloads the data with KaggleHub.

```bash
cd "Credit-Card-Fraud-Detection/Task 4 Advanced Models"
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
python -m pip install -r requirements.txt
python -m jupyter notebook Task_4_Advanced_Models.ipynb
```

Restart the kernel and run all cells. A full run takes about 30 minutes on a
12-core laptop; most of it is tuning and fitting Random Forest. Running it again
re-reads the test file, so treat the committed notebook as the record of the
single evaluation.
