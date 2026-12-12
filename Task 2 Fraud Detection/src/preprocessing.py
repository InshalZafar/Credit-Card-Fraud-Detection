import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUM = ["log_amount","age","log_city_pop","distance_km","hour_sin","hour_cos"]
CAT = ["category","day_of_week","month","is_weekend","is_night"]
FEATURES = NUM + CAT

def engineer_features(df):
    t = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
    dob = pd.to_datetime(df["dob"], errors="coerce")
    h = t.dt.hour
    age = (t-dob).dt.days / 365.25
    a,b,c,d = [np.radians(df[k]) for k in ["lat","long","merch_lat","merch_long"]]
    q = np.sin((c-a)/2)**2 + np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    valid = df.lat.between(-90,90)&df.long.between(-180,180)&df.merch_lat.between(-90,90)&df.merch_long.between(-180,180)
    return pd.DataFrame({
        "log_amount":np.log1p(df.amt.where(df.amt>=0)),
        "age":age.where(age.between(0,120)),
        "log_city_pop":np.log1p(df.city_pop.where(df.city_pop>=0)),
        "distance_km":(6371*2*np.arcsin(np.sqrt(q.clip(0,1)))).where(valid),
        "hour_sin":np.sin(2*np.pi*h/24),
        "hour_cos":np.cos(2*np.pi*h/24),
        "category":df.category,
        "day_of_week":t.dt.dayofweek,
        "month":t.dt.month,
        "is_weekend":t.dt.dayofweek.isin([5,6]).astype(int).where(t.notna()),
        "is_night":((h>=22)|(h<=5)).astype(int).where(t.notna())
    },index=df.index)[FEATURES]

def build_preprocessor():
    return ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),CAT)
    ])
