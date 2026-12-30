"""Model loading, input validation and prediction for the fraud detection app.

The app never changes the model or the threshold: both come from Task 4
(models/fraud_pipeline.joblib and models/model_card.json), and the file hash
is checked before the model is used.
"""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
REPO = APP_DIR.parent
MODEL_DIR = REPO / "Task 4 Advanced Models" / "models"
PIPELINE_FILE = MODEL_DIR / "fraud_pipeline.joblib"
CARD_FILE = MODEL_DIR / "model_card.json"
RANGES_FILE = APP_DIR / "training_ranges.json"

# Feature engineering is imported from Task 2, so the app builds features
# exactly as they were built for training.
sys.path.insert(0, str(REPO / "Task 2 Fraud Detection"))
from src.preprocessing import FEATURES, engineer_features  # noqa: E402

REQUIRED_COLUMNS = [
    "trans_date_trans_time", "dob", "amt", "category",
    "lat", "long", "merch_lat", "merch_long", "city_pop",
]
COLUMN_HELP = {
    "trans_date_trans_time": "transaction date and time, e.g. 2020-07-02 14:23:10",
    "dob": "cardholder date of birth, e.g. 1980-04-12",
    "amt": "transaction amount in USD, greater than 0",
    "category": "merchant category, one of the 14 categories in the data",
    "lat": "cardholder latitude, -90 to 90",
    "long": "cardholder longitude, -180 to 180",
    "merch_lat": "merchant latitude, -90 to 90",
    "merch_long": "merchant longitude, -180 to 180",
    "city_pop": "population of the cardholder's city, at least 1",
}
MAX_AMOUNT = 1_000_000
MAX_BATCH_ROWS = 100_000


class InputError(ValueError):
    """The input as a whole cannot be scored (for example, a missing column)."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model():
    """Return (pipeline, model card, training ranges); refuse a changed file."""
    card = json.loads(CARD_FILE.read_text(encoding="utf-8"))
    if sha256(PIPELINE_FILE) != card["pipeline_sha256"]:
        raise RuntimeError(
            "fraud_pipeline.joblib does not match the hash in model_card.json; "
            "the saved model has changed and will not be used."
        )
    pipeline = joblib.load(PIPELINE_FILE)
    ranges = json.loads(RANGES_FILE.read_text(encoding="utf-8"))
    return pipeline, card, ranges


def _haversine_km(lat1, lon1, lat2, lon2):
    a, b, c, d = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    q = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def validate(raw, ranges):
    """Check every row.

    Returns (clean, errors, warnings):
      clean    - the required columns, parsed (dates and numbers)
      errors   - per row, the reasons it cannot be scored ("" = valid)
      warnings - per row, values outside the training range ("" = none);
                 such rows are scored, but the score is less reliable
    Raises InputError when the table itself is unusable.
    """
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise InputError("The file has no rows.")
    cols = {c: str(c).strip() for c in raw.columns}
    raw = raw.rename(columns=cols)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise InputError("Missing required column(s): " + ", ".join(missing))
    if len(raw) > MAX_BATCH_ROWS:
        raise InputError(
            f"The file has {len(raw):,} rows; the limit is {MAX_BATCH_ROWS:,} per upload."
        )

    clean = pd.DataFrame(index=raw.index)
    for c in ("trans_date_trans_time", "dob"):
        clean[c] = pd.to_datetime(raw[c], errors="coerce", format="mixed")
    for c in ("amt", "lat", "long", "merch_lat", "merch_long", "city_pop"):
        clean[c] = pd.to_numeric(raw[c], errors="coerce")
    clean["category"] = raw["category"].astype("string").str.strip().str.lower()

    errors = [[] for _ in range(len(clean))]
    warns = [[] for _ in range(len(clean))]

    def flag(mask, message, target):
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            target[i].append(message)

    # 1. Missing or unreadable values
    for c in REQUIRED_COLUMNS:
        flag(clean[c].isna(), f"{c} is missing or not a valid value", errors)

    t, dob, amt = clean["trans_date_trans_time"], clean["dob"], clean["amt"]
    age = (t - dob).dt.days / 365.25

    # 2. Values that are impossible or that the model cannot use
    flag(amt.le(0), "amt must be greater than 0", errors)
    flag(amt.gt(MAX_AMOUNT), f"amt must be at most {MAX_AMOUNT:,}", errors)
    known = set(ranges["categories"])
    flag(clean["category"].notna() & ~clean["category"].isin(known),
         "category is not one of the 14 known categories", errors)
    for c in ("lat", "merch_lat"):
        flag(~clean[c].between(-90, 90) & clean[c].notna(), f"{c} must be between -90 and 90", errors)
    for c in ("long", "merch_long"):
        flag(~clean[c].between(-180, 180) & clean[c].notna(), f"{c} must be between -180 and 180", errors)
    flag(clean["city_pop"].lt(1), "city_pop must be at least 1", errors)
    flag(dob.notna() & t.notna() & (dob >= t), "dob must be before the transaction time", errors)
    flag(age.gt(120), "cardholder age must be at most 120 years", errors)

    # 3. Valid but outside what the model saw in training: scored with a warning
    r = ranges["numeric"]

    def outside(series, name, label, fmt):
        lo, hi = r[name]["min"], r[name]["max"]
        flag(series.notna() & ~series.between(lo, hi),
             f"{label} outside training range ({fmt(lo)} to {fmt(hi)})", warns)

    outside(amt, "amount", "amount", lambda v: f"${v:,.2f}")
    outside(age, "age", "age", lambda v: f"{v:.0f} years")
    outside(clean["city_pop"], "city_pop", "city population", lambda v: f"{v:,.0f}")
    dist = _haversine_km(clean["lat"], clean["long"], clean["merch_lat"], clean["merch_long"])
    outside(dist, "distance_km", "cardholder-merchant distance", lambda v: f"{v:.0f} km")

    errors = pd.Series(["; ".join(e) for e in errors], index=clean.index, name="errors")
    warns = pd.Series(["; ".join(w) for w in warns], index=clean.index, name="warnings")
    warns[errors.ne("")] = ""  # an invalid row reports its errors only
    return clean, errors, warns


def build_features(clean):
    """The 11 model features, built by the Task 2 function used in training."""
    df = clean.copy()
    df["category"] = df["category"].astype(object)
    return engineer_features(df)[FEATURES]


def predict(pipeline, threshold, clean):
    """Fraud scores and alert flags for rows that passed validation."""
    if clean.empty:
        return pd.DataFrame({"fraud_score": [], "alert": []})
    scores = pipeline.predict_proba(build_features(clean))[:, 1]
    return pd.DataFrame(
        {"fraud_score": scores, "alert": scores >= threshold}, index=clean.index
    )


def score_table(pipeline, card, ranges, raw):
    """Validate and score a whole table; invalid rows get errors, not scores."""
    clean, errors, warns = validate(raw, ranges)
    ok = errors.eq("")
    preds = predict(pipeline, card["threshold"], clean[ok])
    out = raw.copy()
    out["fraud_score"] = preds["fraud_score"].reindex(out.index)
    out["decision"] = np.where(
        ~ok, "not scored",
        np.where(preds["alert"].reindex(out.index).fillna(False).astype(bool),
                 "ALERT - review", "no alert"),
    )
    out["warnings"] = warns
    out["errors"] = errors
    return out
