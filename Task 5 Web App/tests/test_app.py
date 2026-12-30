"""Run from the Task 5 folder:  python -m pytest tests -q"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
import fraud_service as fs  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return fs.load_model()


@pytest.fixture
def sample():
    return pd.read_csv(APP_DIR / "sample_transactions.csv", dtype=str)


def test_model_matches_task4(model):
    pipeline, card, ranges = model
    assert card["model"] == "Random Forest"
    assert round(card["threshold"], 3) == 0.135
    assert len(ranges["categories"]) == 14


def test_sample_rows_are_all_scored(model, sample):
    out = fs.score_table(*model, sample)
    assert out["errors"].eq("").all()
    assert out["fraud_score"].between(0, 1).all()
    assert set(out["decision"]) <= {"ALERT - review", "no alert"}
    assert list(out["transaction_id"]) == list(sample["transaction_id"])  # extra columns kept


@pytest.mark.parametrize("column, value, message", [
    ("amt", "-5", "amt must be greater than 0"),
    ("amt", "0", "amt must be greater than 0"),
    ("amt", "abc", "amt is missing or not a valid value"),
    ("category", "casino", "category is not one of the 14 known categories"),
    ("dob", "2030-01-01", "dob must be before the transaction time"),
    ("dob", "1850-01-01", "cardholder age must be at most 120 years"),
    ("lat", "200", "lat must be between -90 and 90"),
    ("merch_long", "-500", "merch_long must be between -180 and 180"),
    ("city_pop", "0", "city_pop must be at least 1"),
    ("trans_date_trans_time", "not a date", "trans_date_trans_time is missing or not a valid value"),
    ("merch_lat", None, "merch_lat is missing or not a valid value"),
])
def test_invalid_values_are_rejected(model, sample, column, value, message):
    bad = sample.copy()
    bad.loc[0, column] = value
    out = fs.score_table(*model, bad)
    assert message in out.loc[0, "errors"]
    assert out.loc[0, "decision"] == "not scored"
    assert pd.isna(out.loc[0, "fraud_score"])
    assert out.loc[1:, "errors"].eq("").all()  # other rows are unaffected


def test_out_of_range_values_are_scored_with_warning(model, sample):
    odd = sample.copy()
    odd.loc[0, "amt"] = "50000"
    odd.loc[1, "merch_lat"] = "40.0"  # about 700 km from the cardholder
    out = fs.score_table(*model, odd)
    assert "amount outside training range" in out.loc[0, "warnings"]
    assert "distance outside training range" in out.loc[1, "warnings"]
    assert out.loc[[0, 1], "fraud_score"].notna().all()


def test_category_case_and_spaces_are_accepted(model, sample):
    s = sample.copy()
    s.loc[0, "category"] = "  Grocery_POS "
    assert fs.score_table(*model, s).loc[0, "errors"] == ""


def test_table_level_errors(model, sample):
    with pytest.raises(fs.InputError, match="Missing required column"):
        fs.score_table(*model, sample.drop(columns=["amt", "dob"]))
    with pytest.raises(fs.InputError, match="no rows"):
        fs.score_table(*model, sample.iloc[0:0])
    big = pd.concat([sample] * (fs.MAX_BATCH_ROWS // len(sample) + 1), ignore_index=True)
    with pytest.raises(fs.InputError, match="limit"):
        fs.score_table(*model, big)


def test_changed_model_file_is_refused(monkeypatch, tmp_path):
    fake = tmp_path / "fraud_pipeline.joblib"
    fake.write_bytes(b"not the model")
    monkeypatch.setattr(fs, "PIPELINE_FILE", fake)
    with pytest.raises(RuntimeError, match="does not match the hash"):
        fs.load_model()


def test_app_shows_warning_and_scores_single_transaction():
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Predictions are not guaranteed" in w.value for w in at.warning)
    at.button[0].click().run()  # the form's "Check transaction" button
    assert not at.exception
    assert any(m.label == "Fraud score" for m in at.metric)
    assert at.success or at.error


def test_app_flags_a_high_risk_transaction():
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()
    amount = next(n for n in at.number_input if n.label == "Amount (USD)")
    amount.set_value(985.20)
    at.selectbox[0].set_value("shopping_net")
    at.time_input[0].set_value(dt.time(23, 41))
    at.button[0].click().run()
    assert not at.exception
    assert any("Alert: review this transaction" in e.value for e in at.error)


def _upload(content):
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()
    at.file_uploader[0].upload("batch.csv", content, "text/csv").run()
    assert not at.exception
    return at


def test_app_batch_upload_scores_sample():
    at = _upload((APP_DIR / "sample_transactions.csv").read_bytes())
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows"] == "8" and metrics["Scored"] == "8"
    assert metrics["Not scored (invalid)"] == "0"
    assert len(at.dataframe) == 1


def test_app_batch_upload_reports_invalid_rows():
    text = (APP_DIR / "sample_transactions.csv").read_text().replace("42.50", "-1", 1)
    at = _upload(text.encode())
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Not scored (invalid)"] == "1" and metrics["Scored"] == "7"
    assert any("not scored because of invalid values" in e.value for e in at.error)


def test_app_batch_upload_missing_column():
    at = _upload(b"amt,category\n10,travel\n")
    assert any("Missing required column" in e.value for e in at.error)
