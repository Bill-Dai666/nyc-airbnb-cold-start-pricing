"""Shared utilities for all modeling work. Everyone must import from here."""
import numpy as np
import pandas as pd

SEED = 42
DATA_PATH = "data/clean/clean_all.csv"

CAT_COLS = ["room_type", "property_type", "neighbourhood_group_cleansed", "neighbourhood_cleansed", "min_nights_tier"]
NUM_COLS = ["accommodates", "bedrooms_f", "bedrooms_imputed", "beds", "beds_missing", "bath_num", "bath_shared",
            "minimum_nights", "maximum_nights", "long_term", "latitude", "longitude", "dist_center", "n_amenities"]
TEXT_COLS = ["name_clean", "desc_clean", "desc_len", "non_english"]  # not used by the base models
FEATURE_GROUPS = {  # order used for stepwise feature addition (step 7b)
    "size": ["accommodates", "bedrooms_f", "bedrooms_imputed", "beds", "beds_missing", "bath_num", "bath_shared"],
    "type": ["room_type", "property_type"],
    "location": ["neighbourhood_group_cleansed", "neighbourhood_cleansed", "latitude", "longitude", "dist_center"],
    "amenities": ["n_amenities", "AMEN"],  # "AMEN" expands to all columns starting with amen_
    "rental_length": ["minimum_nights", "maximum_nights", "min_nights_tier", "long_term"],
}


def load(path=DATA_PATH):
    d = pd.read_csv(path, low_memory=False)
    for c in ["bedrooms_imputed", "beds_missing", "bath_shared", "long_term", "nights_mismatch"]:
        d[c] = d[c].astype(float)
    return d


def amen_cols(d):
    return [c for c in d.columns if c.startswith("amen_")]


def expand_group(d, names):
    out = []
    for n in names:
        out += amen_cols(d) if n == "AMEN" else [n]
    return out


def get_split(d, stage, part):
    """stage 'A' with part 'train'|'valid'; stage 'B' with part 'train'|'test'."""
    col = {"A": "split_A", "B": "split_B"}[stage]
    assert part in ("train", "valid", "test")
    return d[d[col] == part].copy()


def _metrics(y, p, price):
    err = y - p
    pr = np.exp(p)
    return dict(n=len(y), rmse_log=float(np.sqrt(np.mean(err ** 2))), mae_usd=float(np.mean(np.abs(pr - price))),
                mape=float(np.mean(np.abs(pr - price) / price)))


def evaluate(df, pred_log, model_name, split_name, n_boot=1000):
    """df: rows being scored (needs y, price_num, long_term, neighbourhood_group_cleansed, room_type, host_seen).
    pred_log: predictions of y = ln(price), same length as df. Returns a tidy DataFrame."""
    df = df.reset_index(drop=True); p = np.asarray(pred_log, dtype=float)
    assert len(df) == len(p) and not np.isnan(p).any(), "predictions must be complete"
    rng = np.random.default_rng(SEED)
    rows = []
    groups = [("overall", "all", np.ones(len(df), bool))]
    groups += [("tier", "long" if v else "short", (df.long_term == v).values) for v in (1.0, 0.0)]
    groups += [("borough", b, (df.neighbourhood_group_cleansed == b).values) for b in sorted(df.neighbourhood_group_cleansed.unique())]
    groups += [("room_type", r, (df.room_type == r).values) for r in sorted(df.room_type.unique())]
    if df.host_seen.notna().any():
        groups += [("host_seen", str(bool(v)), (df.host_seen == v).values) for v in (1.0, 0.0)]
    y = df.y.values; price = df.price_num.values
    for gtype, g, m in groups:
        if m.sum() == 0: continue
        r = _metrics(y[m], p[m], price[m]); idx = np.where(m)[0]
        boots = [np.sqrt(np.mean((y[b] - p[b]) ** 2)) for b in (rng.choice(idx, len(idx)) for _ in range(n_boot))]
        r["rmse_ci_lo"], r["rmse_ci_hi"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        rows.append(dict(split=split_name, model=model_name, group_type=gtype, group=g, **r))
    return pd.DataFrame(rows)
