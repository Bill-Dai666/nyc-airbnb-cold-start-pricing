"""Baselines. Usage: python baseline.py [--data data/clean/clean_all.csv] [--include-test] [--out-dir results]"""
import argparse, os
import numpy as np, pandas as pd
from common import load, get_split, evaluate, DATA_PATH

MIN_N = 10
LEVELS = [["neighbourhood_cleansed", "room_type", "bedrooms_f"],
          ["neighbourhood_group_cleansed", "room_type", "bedrooms_f"],
          ["neighbourhood_group_cleansed", "room_type"],
          ["room_type"]]


def global_median(train, target):
    return np.full(len(target), train.y.median())


def hierarchical_median(train, target, levels=LEVELS, min_n=MIN_N, extra=None):
    """Median of y over comparable training listings; fall back to a coarser group when fewer than min_n.
    Returns (predictions, level_used) where level_used is 1..len(levels), or len(levels)+1 for the global fallback."""
    pred = np.full(len(target), np.nan); used = np.zeros(len(target), int)
    t = target.reset_index(drop=True)
    for i, keys in enumerate(levels, start=1):
        k = keys + (extra or [])
        g = train.groupby(k).y.agg(["median", "count"]).reset_index()
        g = g[g["count"] >= min_n].rename(columns={"median": "_m"})[k + ["_m"]]
        m = t[k].merge(g, on=k, how="left")["_m"].values
        todo = np.isnan(pred) & ~np.isnan(m)
        pred[todo] = m[todo]; used[todo] = i
    rest = np.isnan(pred); pred[rest] = train.y.median(); used[rest] = len(levels) + 1
    return pred, used


def run(d, stage, part, name):
    train = get_split(d, stage, "train"); target = get_split(d, stage, part)
    out, cover = [], []
    p0 = global_median(train, target); out.append(evaluate(target, p0, "global_median", name))
    p1, used = hierarchical_median(train, target); out.append(evaluate(target, p1, "hier_median", name))
    cover.append(pd.Series(used).value_counts(normalize=True).sort_index().rename(name))
    p2, used2 = hierarchical_median(train, target, extra=["long_term"]); out.append(evaluate(target, p2, "hier_median_by_tier", name))
    return pd.concat(out, ignore_index=True), cover


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=DATA_PATH); ap.add_argument("--out-dir", default="results")
    ap.add_argument("--include-test", action="store_true"); a = ap.parse_args()
    d = load(a.data); os.makedirs(a.out_dir, exist_ok=True)
    res, cov = run(d, "A", "valid", "A_valid")
    covs = [cov[0]]
    if a.include_test:
        r2, c2 = run(d, "B", "test", "B_test"); res = pd.concat([res, r2], ignore_index=True); covs.append(c2[0])
    res.to_csv(os.path.join(a.out_dir, "baseline_results.csv"), index=False)
    pd.concat(covs, axis=1).fillna(0).to_csv(os.path.join(a.out_dir, "baseline_coverage.csv"))
    show = res[(res.group_type.isin(["overall", "tier"]))][["split", "model", "group", "n", "rmse_log", "mae_usd", "mape", "rmse_ci_lo", "rmse_ci_hi"]]
    print(show.round(3).to_string(index=False)); print(pd.concat(covs, axis=1).round(4))
