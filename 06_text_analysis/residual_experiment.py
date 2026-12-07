"""Test whether words explain held-out errors of the frozen structured forest."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from text_features import DATA, prepare_text


OUT = Path(__file__).resolve().parent / "outputs"


def align(rows, predictions, split):
    keys = ["snapshot", "id"]
    joined = rows.merge(predictions[keys + ["actual_log", "pred_log"]], on=keys,
                        how="left", validate="one_to_one")
    if len(joined) != len(predictions) or joined.pred_log.isna().any():
        raise ValueError(f"Incomplete predictions for {split}")
    np.testing.assert_allclose(joined.y, joined.actual_log)
    return joined


def predict_text_adjustments(march_text, heldout_text, training_residual, alphas):
    x_train, x_valid = [], []
    for field, cap in [("title", 8000), ("description", 18000)]:
        encoder = TfidfVectorizer(ngram_range=(1, 2), min_df=6, max_df=0.95,
                                  max_features=cap, sublinear_tf=True, strip_accents="unicode")
        x_train.append(encoder.fit_transform(march_text[field]))
        x_valid.append(encoder.transform(heldout_text[field]))
    training = hstack(x_train, format="csr")
    validation = hstack(x_valid, format="csr")
    values = {}
    for alpha in alphas:
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-5)
        model.fit(training, training_residual)
        values[alpha] = model.predict(validation)
    return values


def predict_text_adjustment(march_text, heldout_text, training_residual):
    return predict_text_adjustments(march_text, heldout_text, training_residual, [12.0])[12.0]


def run():
    cols = ["snapshot", "id", "host_id", "split_A", "name_clean", "desc_clean",
            "non_english", "y", "price_num", "long_term", "host_seen",
            "neighbourhood_group_cleansed", "room_type"]
    data = pd.read_csv(DATA, usecols=cols, dtype={"id": str, "host_id": str, "host_seen": "boolean"},
                       low_memory=False)
    train = data.loc[data.split_A.eq("train")]
    valid = data.loc[data.split_A.eq("valid")]
    oof = pd.read_csv(OUT / "rf_march_oof.csv.gz", dtype={"id": str})
    june = pd.read_csv(OUT / "rf_june_predictions.csv", dtype={"id": str})
    train = align(train, oof, "March OOF")
    valid = align(valid, june, "June")
    if oof["fold"].nunique() != 5 or oof.groupby("host_id")["fold"].nunique().max() != 1:
        raise ValueError("Expected one out-of-fold prediction per March listing, with hosts grouped")
    march_text, june_text = prepare_text(train), prepare_text(valid)
    # March out-of-fold residuals approximate errors on a host unseen in training.
    # The penalty and both channel weights are fixed before viewing June errors.
    correction = predict_text_adjustment(march_text, june_text, train.y - train.pred_log)
    valid["rf_residual_text"] = valid.pred_log + correction
    valid["text_adjustment_log"] = correction
    # Compare exact normalized descriptions only when long enough to be informative.
    known_descriptions = set(march_text.loc[march_text.description.str.split().str.len().ge(10),
                                            "description"])
    valid["description_seen_march"] = june_text.description.isin(known_descriptions)
    valid["empty_description"] = june_text.description.eq("")
    save = ["snapshot", "id", "host_id", "long_term", "host_seen", "y", "price_num",
            "rf_residual_text", "text_adjustment_log", "description_seen_march", "empty_description"]
    valid[save].to_csv(OUT / "residual_predictions.csv.gz", index=False)

    # Negative control: reassign the text adjustment among comparable June homes.
    # Keep each original price/prediction, borough, room type and rental tier in place.
    strata = valid.groupby(["neighbourhood_group_cleansed", "room_type", "long_term"],
                           dropna=False).indices
    baseline = valid.pred_log.to_numpy()
    actual = valid.y.to_numpy()
    rng = np.random.default_rng(4523)
    rmse = lambda prediction: float(np.mean((actual - prediction) ** 2) ** 0.5)
    rows = [("structured", 0, rmse(baseline)), ("matched_text", 0, rmse(baseline + correction))]
    for rep in range(1, 101):
        reassigned = correction.copy()
        for idx in strata.values():
            reassigned[idx] = rng.permutation(correction[idx])
        rows.append(("shuffled_text", rep, rmse(baseline + reassigned)))
    pd.DataFrame(rows, columns=["assignment", "iteration", "rmse_log"]).to_csv(
        OUT / "residual_shuffle.csv", index=False)


def run_nested(jobs=3):
    """Measure stack stability without letting outer validation targets into either layer."""
    from rf_experiment import load_stage_a, fit_predict, score_segments

    march, _ = load_stage_a()
    text = prepare_text(march)
    oof = pd.read_csv(OUT / "rf_march_oof.csv.gz", dtype={"id": str}).set_index("id")
    oof = oof.loc[march.id.astype(str)].reset_index()
    np.testing.assert_allclose(oof.actual_log, march.y)
    scores = []
    with threadpool_limits(limits=1, user_api="blas"):
        for fold in sorted(oof.fold.unique()):
            tr = np.flatnonzero(oof.fold.ne(fold))
            va = np.flatnonzero(oof.fold.eq(fold))
            train, valid = march.iloc[tr], march.iloc[va]
            if set(train.host_id) & set(valid.host_id):
                raise ValueError("The outer test hosts must be unseen")
            inner_predictions = np.full(len(train), np.nan)
            for fit, test in GroupKFold(n_splits=3).split(train, groups=train.host_id):
                inner_predictions[test] = fit_predict(train.iloc[fit], train.iloc[test], "structured", jobs)
            if not np.isfinite(inner_predictions).all():
                raise ValueError("Inner out-of-fold predictions are incomplete")
            correction = predict_text_adjustment(text.iloc[tr], text.iloc[va],
                                                  train.y.to_numpy() - inner_predictions)
            pred = oof.iloc[va].pred_log.to_numpy() + correction
            scores.extend(score_segments(valid, pred, "residual_text", f"cv{fold}"))
            print(f"Residual model: outer March fold {fold} complete", flush=True)
    pd.DataFrame(scores).to_csv(OUT / "residual_nested_cv.csv", index=False)


if __name__ == "__main__":
    run()
    run_nested()
