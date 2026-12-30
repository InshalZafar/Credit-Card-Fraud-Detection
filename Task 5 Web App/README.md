# Task 5 – Fraud Detection Web App

A Streamlit app that scores card transactions with the final Random Forest model
from Task 4. It supports **single** and **batch (CSV)** prediction, checks every
input before scoring, and shows a clear warning that **predictions are not
guaranteed**.

> **The model was trained and tested on simulated data** (the Sparkov dataset), not
> real bank transactions. On the test period it missed 15% of frauds, and 31% of
> its alerts were not fraud. The app is a demo of decision support: every alert
> needs review by a person.

## What the app does

| Part | What it does |
|---|---|
| **Single transaction** | A form for one transaction: date and time, amount, merchant category, cardholder date of birth, city population, cardholder and merchant location. It shows the fraud score, the threshold, the decision (alert / no alert) and the 11 features the model used. |
| **Batch (CSV upload)** | Upload a CSV with up to 100,000 rows (50 MB). Each row gets a score and a decision, or a reason why it was not scored. Results are sorted with alerts first and can be downloaded as a CSV. Extra columns, such as a transaction ID, are kept. A sample CSV can be downloaded in the app. |
| **Warning** | A warning at the top of the page, a note under every result and a caption under batch results say that predictions are not guaranteed and that the data is simulated. The sidebar shows the model, the threshold rule and the test results. |

## Model and threshold

The app does not train anything and does not change the model.

- **Pipeline:** `../Task 4 Advanced Models/models/fraud_pipeline.joblib` (11.2 MB),
  loaded only if its SHA-256 hash matches `model_card.json`. A changed or damaged
  file is refused.
- **Threshold:** 0.135, from `model_card.json`. A transaction is an alert when its
  score is at or above it.
- **Features:** built with `engineer_features()` from
  `Task 2 Fraud Detection/src/preprocessing.py`, the same function used in
  training, so the app cannot drift from the training features.
- **Score:** a model score from 0 to 1, not a guaranteed probability of fraud.

## Input validation

Every row goes through the same checks, in single and batch mode.

**Rejected (not scored, with the reason shown):**

| Check | Rule |
|---|---|
| Required columns | `trans_date_trans_time, dob, amt, category, lat, long, merch_lat, merch_long, city_pop`; a missing column stops the whole file |
| Missing or unreadable value | any required value that is empty or not a valid date or number |
| Amount | greater than 0 and at most 1,000,000 |
| Category | one of the 14 categories in the data (case and spaces ignored) |
| Coordinates | latitude −90 to 90, longitude −180 to 180 |
| City population | at least 1 |
| Date of birth | before the transaction; age at most 120 years |
| File | not empty, valid UTF-8 CSV, at most 100,000 rows and 50 MB |

**Scored with a warning:** values that are valid but outside the range the model saw
in training, because the score is less reliable there. These are amounts outside
$1.00 to $28,948.90, ages outside 14 to 95, city populations outside 23 to 2,906,700,
and cardholder–merchant distances above 152 km. The ranges come from the Task 2
training partition only and are saved in `training_ranges.json` (made by
`make_training_ranges.py`).

## How to run

From the repository root (Python 3.10+):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r "Task 5 Web App/requirements.txt"
streamlit run "Task 5 Web App/app.py"
```

The app opens at http://localhost:8501. It needs the Task 2 `src/` folder and the
Task 4 `models/` folder from this repository; it does not need the dataset.

### Tests

```bash
cd "Task 5 Web App"
python -m pytest tests -q
```

The 22 tests cover the model hash check, every validation rule, out-of-range
warnings, file-level errors (missing columns, empty file, too many rows), and the
app itself through Streamlit's `AppTest`: the warning is shown, a single
transaction is scored, a high-risk transaction raises an alert, and CSV uploads
are scored or rejected correctly.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (single and batch prediction, warning, sidebar) |
| `fraud_service.py` | Model loading with hash check, input validation, feature building, scoring |
| `training_ranges.json` | Input ranges seen in training, for out-of-range warnings |
| `make_training_ranges.py` | Rebuilds `training_ranges.json` from the Task 2 training partition |
| `sample_transactions.csv` | 8 made-up transactions in the batch format |
| `tests/test_app.py` | Validation, model and app tests |
| `requirements.txt` | Dependencies (scikit-learn pinned to 1.9.0, the version the model was saved with) |
