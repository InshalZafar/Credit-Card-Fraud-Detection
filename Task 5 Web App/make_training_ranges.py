"""Save the range of each input the model saw in training (train partition only).

The app warns when an input falls outside these ranges. Run once from the repo
root after Task 2 has created data/processed/train.parquet:

    python "Task 5 Web App/make_training_ranges.py"
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
TRAIN = APP_DIR.parent / "Task 2 Fraud Detection" / "data" / "processed" / "train.parquet"

df = pd.read_parquet(TRAIN)
values = {
    "amount": np.expm1(df["log_amount"]),
    "age": df["age"],
    "city_pop": np.expm1(df["log_city_pop"]),
    "distance_km": df["distance_km"],
}
ranges = {
    "source": "Task 2 train partition (2019-01-01 to 2020-03-06), simulated data",
    "rows": int(len(df)),
    "numeric": {
        name: {
            "min": round(float(s.min()), 2),
            "p01": round(float(s.quantile(0.01)), 2),
            "median": round(float(s.median()), 2),
            "p99": round(float(s.quantile(0.99)), 2),
            "max": round(float(s.max()), 2),
        }
        for name, s in values.items()
    },
    "categories": sorted(df["category"].unique().tolist()),
}
(APP_DIR / "training_ranges.json").write_text(json.dumps(ranges, indent=2), encoding="utf-8")
print(json.dumps(ranges, indent=2))
