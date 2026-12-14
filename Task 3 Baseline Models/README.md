# Credit Card Fraud Detection — Task 3: Baseline Models

**Intern:** Inshal Zafar  
**Organization:** GM Digital Studio  
**Task:** Week 3 — Baseline models (14–20 December 2026)

This task trains simple baseline models on the Task 2 pipeline to measure how
hard the problem is before moving to stronger models in Task 4.

## What was done

1. **Dummy classifier** (`DummyClassifier(strategy="prior")`), which always
   predicts "legitimate".
2. **Logistic Regression without class weights** and **with
   `class_weight="balanced"`**, each on the Task 2 preprocessing (median
   imputation, scaling, one-hot encoding) inside one scikit-learn `Pipeline`.
3. **Quick experiments** on the 150,000-row tuning sample with the three
   time-based folds from Task 2: default settings first, then a short search over
   the regularisation strength `C`. Preprocessing and class weights are refitted
   inside every training fold.
4. **Final baseline check**: each model refitted on the full training partition
   (1,037,340 rows) and scored once on the validation partition (259,335 rows).
5. **Metrics**: precision, recall, F1-score, average precision (PR-AUC) and
   ROC-AUC, plus confusion matrices and the precision–recall curve.
6. **Alert threshold** chosen on validation data only (best F1, plus a table of
   recall targets).

The independent test file was **not opened** in this task. The notebook's loader
refuses any file other than `train`, `validation` and `tuning_sample`, and
`reports/run_info.json` records the files that were opened.

## Results (validation partition)

259,335 transactions from 2020-03-06 07:16:43 to 2020-06-21 12:13:37, of which
1,538 are fraud (0.593%). Precision, recall, F1 and the counts use threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | Alerts | Fraud caught | False alerts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (majority) | 99.41% | 0.000 | 0.000 | 0.000 | 0.006 | 0.500 | 0 | 0 | 0 |
| LogReg, no weights (C = 10) | 99.50% | 0.835 | 0.204 | 0.327 | **0.433** | 0.900 | 375 | 313 | 62 |
| LogReg, balanced weights (C = 0.001) | 81.16% | 0.025 | 0.813 | 0.049 | 0.296 | 0.917 | 49,832 | 1,250 | 48,582 |

Cross-validation on the tuning sample (mean of three time-based folds):

| Model | Precision | Recall | F1 | PR-AUC (± std) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy (majority) | 0.000 | 0.000 | 0.000 | 0.005 ± 0.001 | 0.500 |
| LogReg, no weights (C = 10) | 0.738 | 0.274 | 0.397 | 0.411 ± 0.083 | 0.905 |
| LogReg, balanced weights (C = 0.001) | 0.020 | 0.797 | 0.039 | 0.339 ± 0.042 | 0.922 |

Alert threshold chosen on validation (best F1):

| Model | Threshold | Precision | Recall | F1 | Alerts per 1,000 transactions |
|---|---:|---:|---:|---:|---:|
| LogReg, no weights | 0.135 | 0.502 | 0.498 | 0.500 | 5.9 |
| LogReg, balanced weights | 0.924 | 0.480 | 0.411 | 0.443 | 5.1 |

![Precision–recall curve](figures/pr_curve_validation.png)

## Summary

- **Accuracy is misleading.** The Dummy model gets 99.41% accuracy and catches
  no fraud at all. Its PR-AUC (0.006) equals the fraud rate, the no-skill level.
- **Logistic Regression learns real signal.** PR-AUC 0.433 is about 73 times the
  no-skill level.
- **Class weights move the threshold; they do not improve the ranking.** At
  0.5 the weighted model catches 81% of fraud but flags 19% of all transactions,
  and only 2.5% of its alerts are fraud. With each model at its own best
  threshold the unweighted one is still better (F1 0.500 vs 0.443), and its
  PR-AUC is higher on every fold and on validation.
- **A linear model hits a ceiling.** About 50% recall costs 50% precision, but
  80% recall drops precision to 2%. Fraud depends on combinations of hour,
  amount and category that a linear score cannot capture, which motivates the
  tree-based models in Task 4.
- **Selection metric:** the final model will be chosen by **average precision
  (PR-AUC) on the validation partition**. Its alert threshold will then be set on
  validation by maximising F1, with precision, recall and alert volume
  reported. The test file is used once, in Task 4, for the final evaluation.

**Baseline to beat in Task 4:** validation PR-AUC 0.433.

## Files

```text
Task 3 Baseline Models/
|-- Task_3_Baseline_Models.ipynb   executed notebook with all outputs
|-- README.md
|-- requirements.txt
|-- figures/
|   |-- pr_curve_validation.png
|-- reports/
    |-- baseline_results.csv / .md       validation results table
    |-- cv_default_by_fold.csv           folds, default settings
    |-- cv_c_search_by_fold.csv          folds, C search
    |-- cv_c_search_summary.csv          C search, mean over folds
    |-- cv_summary.csv                   with vs without class weights (folds)
    |-- threshold_operating_points.csv   thresholds chosen on validation
    |-- fraud_rate_reconciliation.csv    0.579% vs 0.5753% explanation
    |-- run_info.json                    versions, files opened, chosen C
```

Fitted models are saved to `artifacts/` when the notebook runs; that folder is
not committed.

## How to run

The notebook reads the processed files written by the Task 2 notebook, so run
Task 2 first (see `../Task 2 Fraud Detection/README.md`). This creates
`../Task 2 Fraud Detection/data/processed/{train,validation,tuning_sample}.parquet`.

```bash
cd "Credit-Card-Fraud-Detection/Task 3 Baseline Models"
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
python -m pip install -r requirements.txt
python -m jupyter notebook Task_3_Baseline_Models.ipynb
```

Restart the kernel and run all cells. Alternatively, run it headless:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace Task_3_Baseline_Models.ipynb
```

A full run takes under a minute on a laptop. Tested with Python 3.14,
pandas 3.0, scikit-learn 1.9 and matplotlib 3.11.
