Validation partition (259,335 rows, 1,538 fraud). Precision, recall, F1 and the confusion counts use threshold 0.5.

| Model | accuracy | precision | recall | f1 | pr_auc | roc_auc | alerts | tp | fp | fn | best_f1_threshold | best_f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (majority) | 99.41% | 0.000 | 0.000 | 0.000 | 0.006 | 0.500 | 0 | 0 | 0 | 1,538 | – | – |
| LogReg (no weights) | 99.50% | 0.835 | 0.204 | 0.327 | 0.433 | 0.900 | 375 | 313 | 62 | 1,225 | 0.135 | 0.500 |
| LogReg (balanced weights) | 81.16% | 0.025 | 0.813 | 0.049 | 0.296 | 0.917 | 49,832 | 1,250 | 48,582 | 288 | 0.924 | 0.443 |
