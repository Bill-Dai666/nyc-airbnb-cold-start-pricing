"""Forward addition of feature groups for the tuned RF, in the same order as Ridge and LightGBM
(size, type, location, amenities, rental length). June validation (Stage A)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "clean_all.csv", low_memory=False)
for c in ["bedrooms_imputed", "beds_missing", "bath_shared", "long_term"]:
    d[c] = d[c].astype(float)
amen = [c for c in d.columns if c.startswith("amen_")]
CAT = ["room_type", "property_type", "neighbourhood_group_cleansed", "neighbourhood_cleansed", "min_nights_tier"]
BIN = ["bath_shared"]
GROUPS = {
    "size": ["accommodates", "bedrooms_f", "bedrooms_imputed", "beds", "beds_missing", "bath_num", "bath_shared"],
    "type": ["room_type", "property_type"],
    "location": ["neighbourhood_group_cleansed", "neighbourhood_cleansed", "latitude", "longitude", "dist_center"],
    "amenities": ["n_amenities"] + amen,
    "rental_length": ["minimum_nights", "maximum_nights", "min_nights_tier", "long_term"],
}
train = d[d.split_A == "train"]; valid = d[d.split_A == "valid"]
rows, cols = [], []
for g, c in GROUPS.items():
    cols += c
    num = [x for x in cols if x not in CAT + BIN]
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                             ("bin", SimpleImputer(strategy="most_frequent"), [x for x in cols if x in BIN]),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), [x for x in cols if x in CAT])])
    m = Pipeline([("p", pre), ("m", RandomForestRegressor(n_estimators=100, max_features=0.3, min_samples_leaf=2,
                                                          max_depth=None, random_state=42, n_jobs=-1))])
    m.fit(train[cols], train.y); p = m.predict(valid[cols])
    rows.append({"Added Group": g, "Features": len(cols), "Log RMSE": float(np.sqrt(np.mean((valid.y - p) ** 2))),
                 "MAE ($)": float(mean_absolute_error(np.exp(valid.y), np.exp(p))),
                 "MAPE (%)": float(mean_absolute_percentage_error(np.exp(valid.y), np.exp(p)) * 100)})
    print(rows[-1])
out = pd.DataFrame(rows)
out["RMSE Reduction"] = -out["Log RMSE"].diff()
out.to_csv(ROOT / "team_results" / "RF_results" / "rf_forward_addition_common_order.csv", index=False)
