"""Credit Card Fraud Detection - Streamlit web app (Task 5).

Run from the repo root:
    streamlit run "Task 5 Web App/app.py"
"""
import datetime as dt

import pandas as pd
import streamlit as st

import fraud_service as fs

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

MAX_UPLOAD_MB = 50

CATEGORY_LABELS = {
    "entertainment": "Entertainment",
    "food_dining": "Food & dining",
    "gas_transport": "Gas & transport",
    "grocery_net": "Grocery (online)",
    "grocery_pos": "Grocery (in store)",
    "health_fitness": "Health & fitness",
    "home": "Home",
    "kids_pets": "Kids & pets",
    "misc_net": "Miscellaneous (online)",
    "misc_pos": "Miscellaneous (in store)",
    "personal_care": "Personal care",
    "shopping_net": "Shopping (online)",
    "shopping_pos": "Shopping (in store)",
    "travel": "Travel",
}


@st.cache_resource
def get_model():
    return fs.load_model()


try:
    pipeline, card, ranges = get_model()
except Exception as exc:  # the app must not run with a missing or changed model
    st.error(f"The model could not be loaded: {exc}")
    st.stop()

threshold = card["threshold"]
test = card["test"]

# ---------------------------------------------------------------- header
st.title("Credit Card Fraud Detection")
st.caption(
    "Scores card transactions with the Random Forest model from Task 4 and flags "
    "those that need review."
)
st.warning(
    "**Predictions are not guaranteed.** The model was trained and tested on "
    "**simulated** transactions (the Sparkov dataset), not real bank data. "
    f"In the test period it missed {1 - test['recall']:.0%} of frauds, and "
    f"{1 - test['precision']:.0%} of its alerts were not fraud. Use the result only "
    "to decide which transactions a person should review, never as the final "
    "decision on a transaction or a customer.",
    icon="⚠️",
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    st.markdown(
        f"""
- **Model:** {card['model']} (Task 4)
- **Alert threshold:** {threshold:.3f}
- **Threshold rule:** lowest total cost on validation, where a missed fraud costs
  the transaction amount and a false alert costs $25
- **Trained on:** {card['trained_on']['rows']:,} transactions,
  {card['trained_on']['from'][:10]} to {card['trained_on']['to'][:10]}
"""
    )
    st.subheader("Test results (used once)")
    st.markdown(
        f"""
| Metric | Value |
|---|---:|
| Precision | {test['precision']:.3f} |
| Recall | {test['recall']:.3f} |
| F1 | {test['f1']:.3f} |
| PR-AUC | {test['pr_auc']:.3f} |
| Alerts per 1,000 | {test['alerts_per_1000_tx']:.1f} |
"""
    )
    st.caption("All figures come from simulated data.")


def show_decision(row):
    score = row["fraud_score"]
    c1, c2 = st.columns(2)
    c1.metric("Fraud score", f"{score:.3f}", help="Model score from 0 to 1. It is not a guaranteed probability of fraud.")
    c2.metric("Alert threshold", f"{threshold:.3f}")
    if row["decision"].startswith("ALERT"):
        st.error(
            f"**Alert: review this transaction.** The score {score:.3f} is at or above "
            f"the threshold {threshold:.3f}."
        )
    else:
        st.success(
            f"**No alert.** The score {score:.3f} is below the threshold "
            f"{threshold:.3f}. This does not prove the transaction is genuine."
        )
    if row["warnings"]:
        st.warning(
            "Some values are outside what the model saw in training, so this score is "
            "less reliable: " + row["warnings"] + "."
        )


# ---------------------------------------------------------------- tabs
single_tab, batch_tab = st.tabs(["Single transaction", "Batch (CSV upload)"])

with single_tab:
    st.subheader("Check one transaction")
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Transaction**")
            t_date = st.date_input(
                "Date", value=dt.date(2020, 7, 2),
                min_value=dt.date(2000, 1, 1), max_value=dt.date(2035, 12, 31),
            )
            t_time = st.time_input("Time", value=dt.time(14, 23), step=60)
            amount = st.number_input(
                "Amount (USD)", min_value=0.01, max_value=float(fs.MAX_AMOUNT),
                value=42.50, step=1.0, format="%.2f",
            )
            category = st.selectbox(
                "Merchant category", ranges["categories"],
                index=ranges["categories"].index("grocery_pos"),
                format_func=lambda c: CATEGORY_LABELS.get(c, c),
            )
        with c2:
            st.markdown("**Cardholder**")
            dob = st.date_input(
                "Date of birth", value=dt.date(1980, 4, 12),
                min_value=dt.date(1900, 1, 1), max_value=dt.date(2035, 12, 31),
            )
            city_pop = st.number_input(
                "City population", min_value=1, max_value=100_000_000, value=85_000, step=1000,
            )
            lat = st.number_input("Cardholder latitude", -90.0, 90.0, 40.7128, format="%.4f")
            long = st.number_input("Cardholder longitude", -180.0, 180.0, -74.0060, format="%.4f")
        with c3:
            st.markdown("**Merchant**")
            merch_lat = st.number_input("Merchant latitude", -90.0, 90.0, 40.9512, format="%.4f")
            merch_long = st.number_input("Merchant longitude", -180.0, 180.0, -73.8021, format="%.4f")
        submitted = st.form_submit_button("Check transaction", type="primary")

    if submitted:
        one = pd.DataFrame([{
            "trans_date_trans_time": dt.datetime.combine(t_date, t_time).strftime("%Y-%m-%d %H:%M:%S"),
            "dob": dob.isoformat(),
            "amt": amount,
            "category": category,
            "lat": lat, "long": long,
            "merch_lat": merch_lat, "merch_long": merch_long,
            "city_pop": city_pop,
        }])
        result = fs.score_table(pipeline, card, ranges, one).iloc[0]
        if result["errors"]:
            st.error("This transaction cannot be checked: " + result["errors"] + ".")
        else:
            show_decision(result)
            with st.expander("Features the model used"):
                clean, _, _ = fs.validate(one, ranges)
                st.dataframe(fs.build_features(clean).T.rename(columns={0: "value"}))

with batch_tab:
    st.subheader("Check many transactions from a CSV file")
    st.markdown(
        f"Upload a CSV with one row per transaction (up to {fs.MAX_BATCH_ROWS:,} rows "
        f"and {MAX_UPLOAD_MB} MB). "
        "Other columns, such as a transaction ID, are kept in the results."
    )
    st.table(pd.DataFrame(
        {"Required column": list(fs.COLUMN_HELP), "What it holds": list(fs.COLUMN_HELP.values())}
    ).set_index("Required column"))
    st.download_button(
        "Download a sample CSV",
        data=(fs.APP_DIR / "sample_transactions.csv").read_bytes(),
        file_name="sample_transactions.csv", mime="text/csv",
    )

    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Split it into smaller files.")
            st.stop()
        try:
            raw = pd.read_csv(upload, dtype=str, skipinitialspace=True)
        except UnicodeDecodeError:
            st.error("The file could not be read. Save it as a UTF-8 CSV and try again.")
            st.stop()
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(f"The file is not a valid CSV: {exc}")
            st.stop()

        try:
            with st.spinner("Scoring transactions..."):
                results = fs.score_table(pipeline, card, ranges, raw)
        except fs.InputError as exc:
            st.error(str(exc))
            st.stop()

        scored = results["decision"].ne("not scored")
        alerts = results["decision"].str.startswith("ALERT")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows", f"{len(results):,}")
        k2.metric("Scored", f"{scored.sum():,}")
        k3.metric("Not scored (invalid)", f"{(~scored).sum():,}")
        k4.metric("Alerts to review", f"{alerts.sum():,}")
        n_warn = results["warnings"].ne("").sum()
        if n_warn:
            st.warning(
                f"{n_warn:,} scored row(s) have values outside the training range; "
                "their scores are less reliable (see the warnings column)."
            )
        if (~scored).any():
            st.error(
                f"{(~scored).sum():,} row(s) were not scored because of invalid values. "
                "The reason for each is in the errors column."
            )

        view = results.assign(_alert=alerts).sort_values(
            ["_alert", "fraud_score"], ascending=[False, False], na_position="last"
        ).drop(columns="_alert")
        st.dataframe(
            view, hide_index=True,
            column_config={"fraud_score": st.column_config.NumberColumn("fraud_score", format="%.3f")},
        )
        st.download_button(
            "Download results (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv", mime="text/csv", type="primary",
        )
        st.caption(
            "Results are not guaranteed: every alert needs review by a person, and "
            "transactions without an alert can still be fraud."
        )
