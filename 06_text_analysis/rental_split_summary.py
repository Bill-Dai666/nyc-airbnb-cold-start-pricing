"""Paired Stage A comparisons of separate and shared rental-tier models."""

import numpy as np
import pandas as pd

from compare_predictions import OUT, paired_scores


SPECS = [
    ("structured", "unified_struct", "split_struct"),
    ("split_both", "unified_text", "split_text"),
    ("split_base_only", "unified_text", "split_base_shared_text"),
    ("split_text_only", "unified_text", "shared_base_split_text"),
]
FAMILIES = ["rf", "lightgbm", "ridge", "ridge_joint"]
KEYS = ["snapshot", "id"]


def reference_rows():
    data_file = OUT.parent.parent / "data" / "clean_all.csv"
    cols = [*KEYS, "host_id", "long_term", "minimum_nights", "split_A", "price_num", "y"]
    parts = [c[c.split_A.isin(["train", "valid"])] for c in
             pd.read_csv(data_file, usecols=cols, dtype={"id": str, "host_id": str}, chunksize=8000)]
    rows = pd.concat(parts, ignore_index=True).set_index(KEYS).sort_index()
    assert rows.index.is_unique and (rows.long_term.astype(bool) == rows.minimum_nights.ge(30)).all()
    folds = pd.read_csv(OUT / "rf_march_oof.csv.gz", usecols=[*KEYS, "fold"], dtype={"id": str})
    rows = rows.join(folds.set_index(KEYS), validate="one_to_one")
    assert rows.fold.notna().equals(rows.split_A.eq("train"))
    rows["split"] = "june"
    train = rows.split_A.eq("train")
    rows.loc[train, "split"] = "cv" + rows.loc[train, "fold"].astype(int).astype(str)
    assert len(rows) == 23534 and train.sum() == 21165
    assert rows[train].groupby("host_id").fold.nunique().max() == 1
    return rows


def fold_changes(frame, base, target):
    rows = []
    for fold, cohort in frame.groupby("split", sort=True):
        y = cohort.y.to_numpy()
        p, q = cohort[base].to_numpy(), cohort[target].to_numpy()
        r0, r1 = np.sqrt(np.mean((y - p) ** 2)), np.sqrt(np.mean((y - q) ** 2))
        m0 = np.mean(np.abs(np.exp(p) - cohort.price_num))
        m1 = np.mean(np.abs(np.exp(q) - cohort.price_num))
        rows.append(dict(fold=fold, n=len(cohort), base_rmse=r0, split_rmse=r1,
                         pct_rmse_gain=100*(r0-r1)/r0, base_mae=m0, split_mae=m1))
    return pd.DataFrame(rows)


def run():
    source = reference_rows()
    june_comparisons, march_folds = [], []
    for family in FAMILIES:
        preds = pd.read_csv(OUT / f"rental_split_{family}_predictions.csv.gz",
                            dtype={"id": str, "host_id": str}).set_index(KEYS).sort_index()
        if not source.index.equals(preds.index) or not preds.index.is_unique:
            raise ValueError(f"{family}: rows differ from A's training and validation cohorts")
        if not source.host_id.equals(preds.host_id) or not preds.split.equals(source.split):
            raise ValueError(f"{family}: host or fold alignment differs from A's training protocol")
        np.testing.assert_allclose(source[["y", "price_num", "long_term"]].to_numpy(float),
                                   preds[["y", "price_num", "long_term"]].to_numpy(float))
        specs = [("joint", "unified_joint", "split_joint")] if family == "ridge_joint" else SPECS
        models = list(dict.fromkeys(column for _, base, target in specs for column in [base, target]))
        if not np.isfinite(preds[models].to_numpy()).all():
            raise ValueError(f"{family}: incomplete predictions")
        baseline_of = {target: base for _, base, target in specs}
        ref_index = [models.index(baseline_of.get(m, m)) for m in models]
        for segment, frame in [("short", preds[preds.long_term.eq(0)]),
                               ("long", preds[preds.long_term.eq(1)]), ("overall", preds)]:
            june = frame[frame.split.eq("june")]
            march = frame[frame.split.ne("june")]
            paired = paired_scores(june, segment, models=models, reference_index=ref_index,
                                   with_relative=True).set_index("model")
            for label, base, target in specs:
                cv = fold_changes(march, base, target)
                cv.insert(0, "segment", segment)
                cv.insert(0, "strategy", label)
                cv.insert(0, "family", family)
                march_folds.append(cv)
                row = paired.loc[target].to_dict()
                row.update(family=family, strategy=label, baseline=base, candidate=target,
                           base_rmse=paired.loc[base, "rmse_log"], base_mae=paired.loc[base, "mae_usd"],
                           base_within20=paired.loc[base, "within_20pct"],
                           folds_improved=int((cv.pct_rmse_gain > 0).sum()),
                           folds_over_5pct=int((cv.pct_rmse_gain > 5).sum()),
                           march_mean_pct_gain=cv.pct_rmse_gain.mean())
                june_comparisons.append(row)
    folds = pd.concat(march_folds, ignore_index=True)
    results = pd.DataFrame(june_comparisons)
    folds.to_csv(OUT / "rental_split_march_comparison.csv", index=False)
    results.to_csv(OUT / "rental_split_june_comparison.csv", index=False)
    return results, folds


if __name__ == "__main__":
    result, _ = run()
    print(result.query("segment == 'short' and strategy in ['split_both','joint']")[
        ["family", "base_rmse", "rmse_log", "pct_rmse_gain", "pct_rmse_gain_lo", "pct_rmse_gain_hi",
         "folds_improved", "base_mae", "mae_usd"]].round(4).to_string(index=False))
