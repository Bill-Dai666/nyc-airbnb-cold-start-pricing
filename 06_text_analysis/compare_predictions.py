"""Join Stage A predictions by listing and quantify paired, host-clustered differences."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "outputs"
RF = ["rf_structured", "rf_keywords", "rf_tfidf", "rf_residual_text"]
RIDGE = ["ridge_structured", "ridge_title", "ridge_description", "ridge_words",
         "ridge_words_title_chars", "ridge_host_filtered_words", "ridge_text_only"]
MODELS = RF + RIDGE
REF = np.array([0] * len(RF) + [len(RF)] * len(RIDGE))


def load_predictions():
    keys = ["snapshot", "id"]
    types = {"id": str, "host_id": str}
    rf = pd.read_csv(OUT / "rf_june_predictions.csv", dtype=types).rename(
        columns={"pred_log": "rf_structured", "keywords": "rf_keywords", "tfidf": "rf_tfidf"})
    lexical = pd.read_csv(OUT / "lexical_predictions.csv.gz", dtype=types)
    residual = pd.read_csv(OUT / "residual_predictions.csv.gz", dtype=types)
    data = rf.merge(lexical[keys + ["y"] + RIDGE], on=keys, validate="one_to_one")
    data = data.merge(residual[keys + ["host_seen", "description_seen_march",
                           "empty_description", "rf_residual_text"]],
                      on=keys, validate="one_to_one", suffixes=("", "_residual"))
    if not (len(data) == len(rf) == len(lexical) == len(residual) == 2369):
        raise ValueError("All June validation predictions must contain exactly the same listings.")
    np.testing.assert_allclose(data.actual_log, data.y)
    np.testing.assert_allclose(np.log(data.price_num), data.y)
    if not np.isfinite(data[MODELS]).all().all():
        raise ValueError("Missing or non-finite prediction")
    return data


def paired_scores(frame, segment, repeats=2000, *, models=MODELS, reference_index=REF, with_relative=False):
    actual = frame.y.to_numpy()[:, None]
    prices = frame.price_num.to_numpy()[:, None]
    predictions = frame[models].to_numpy()
    squared = np.square(predictions - actual)
    absolute = np.abs(np.exp(predictions) - prices)
    rmse = np.sqrt(squared.mean(axis=0))
    mae = absolute.mean(axis=0)
    mape = (absolute / prices).mean(axis=0)
    # Resample entire hosts with replacement; held-out labels & all model predictions stay paired.
    hosts, unique_hosts = pd.factorize(frame.host_id, sort=True)
    if (hosts < 0).any():
        raise ValueError("Missing host for a validation listing")
    n_hosts = len(unique_hosts)
    per_host = np.zeros((n_hosts, 1 + 2 * len(models)))
    observations = np.column_stack([np.ones(len(frame)), squared, absolute])
    np.add.at(per_host, hosts, observations)
    rng = np.random.default_rng(4523)
    boot = []
    for start in range(0, repeats, 32):
        sampled = rng.integers(0, n_hosts, size=(min(32, repeats - start), n_hosts))
        totals = per_host[sampled].sum(axis=1)
        mse_boot, mae_boot = np.split(totals[:, 1:] / totals[:, :1], 2, axis=1)
        rmse_boot = np.sqrt(mse_boot)
        gains = [rmse_boot[:, reference_index] - rmse_boot, mae_boot[:, reference_index] - mae_boot]
        if with_relative:
            gains.append(100 * gains[0] / rmse_boot[:, reference_index])
        boot.append(np.stack(gains, axis=1))
    lo, hi = np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0)
    result = pd.DataFrame({
        "segment": segment, "n": len(frame), "hosts": n_hosts, "model": models,
        "reference": np.array(models)[reference_index], "rmse_log": rmse, "mae_usd": mae, "mape": mape,
        "within_20pct": (absolute <= 0.20 * prices).mean(axis=0),
        "rmse_gain": rmse[reference_index] - rmse, "rmse_gain_lo": lo[0], "rmse_gain_hi": hi[0],
        "mae_gain": mae[reference_index] - mae, "mae_gain_lo": lo[1], "mae_gain_hi": hi[1],
    })
    if with_relative:
        result["pct_rmse_gain"] = 100 * result.rmse_gain / rmse[reference_index]
        result["pct_rmse_gain_lo"], result["pct_rmse_gain_hi"] = lo[2], hi[2]
    return result


def run():
    data = load_predictions()
    splits = {"overall": np.ones(len(data), dtype=bool), "short": data.long_term.eq(0),
              "long": data.long_term.eq(1), "unseen_host": data.host_seen.eq(0),
              "seen_host": data.host_seen.eq(1), "exact_description": data.description_seen_march,
              "new_description": ~data.description_seen_march & ~data.empty_description,
              "empty_description": data.empty_description}
    scores = pd.concat([paired_scores(data.loc[index], name) for name, index in splits.items()
                        if index.sum() > 0], ignore_index=True)
    scores.to_csv(OUT / "paired_comparison.csv", index=False)
    features = pd.read_csv(OUT / "text_feature_table.csv.gz", dtype={"id": str},
                           usecols=lambda c: c.startswith("theme_") or c in ["id", "snapshot", "split_A"])
    validation = data.merge(features[features.split_A.eq("valid")], on=["snapshot", "id"],
                            validate="one_to_one")
    if len(validation) != len(data):
        raise ValueError("Missing validation text feature rows")
    themes = []
    for column in features.filter(regex="^theme_"):
        sample = validation[validation[column].eq(1)]
        summary = paired_scores(sample, column.removeprefix("theme_"))
        row = summary.loc[summary.model.eq("rf_residual_text")].copy()
        row["median_adjustment_usd"] = (np.exp(sample.rf_residual_text) - np.exp(sample.rf_structured)).median()
        themes.append(row)
    pd.concat(themes, ignore_index=True).rename(columns={"segment": "theme"}).to_csv(
        OUT / "text_theme_errors.csv", index=False)
    folds = pd.read_csv(OUT / "rf_scores.csv").query("split != 'june'").rename(columns={"split": "fold"})
    nested = pd.read_csv(OUT / "residual_nested_cv.csv").rename(columns={"split": "fold"})
    folds = pd.concat([folds, nested], ignore_index=True)
    folds["model"] = "rf_" + folds["model"]
    folds["fold"] = folds.fold.str.extract(r"(\d+)").astype(int)
    lex = pd.read_csv(OUT / "lexical_cv.csv").rename(columns={"group": "segment"})
    lex["fold"] = lex.fold.str.extract(r"(\d+)").astype(int)
    cols = ["fold", "model", "segment", "n", "rmse_log", "mae_usd"]
    folds = pd.concat([folds[cols], lex[cols]], ignore_index=True)
    folds["segment"] = folds.segment.replace({"all": "overall"})
    folds["reference"] = folds.model.map(dict(zip(MODELS, np.array(MODELS)[REF])))
    folds = folds.merge(folds[cols].rename(columns={"model": "reference",
                          "rmse_log": "base_rmse", "mae_usd": "base_mae"}),
                        on=["fold", "segment", "n", "reference"], validate="many_to_one")
    folds["rmse_gain"] = folds.base_rmse - folds.rmse_log
    folds["mae_gain"] = folds.base_mae - folds.mae_usd
    if len(folds) != 5 * 3 * len(MODELS):
        raise ValueError("Expected five March folds for each model and segment")
    folds.to_csv(OUT / "march_paired_folds.csv", index=False)


if __name__ == "__main__":
    run()
