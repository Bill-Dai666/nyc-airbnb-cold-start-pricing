"""Stage A rental-tier ablation, with fixed structured models and full text corrections.

The outer five host folds and three inner host folds are formed before splitting
by the listing's minimum-stay policy. All model variants predict the same rows.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from residual_experiment import OUT, predict_text_adjustment
from rf_experiment import fit_predict, load_stage_a, score_segments
from text_features import prepare_text


MODES = ["unified_struct", "split_struct", "unified_text", "split_text",
         "split_base_shared_text", "shared_base_split_text"]


def tier_positions(frame):
    return [np.flatnonzero(frame.long_term.eq(tier)) for tier in [0, 1]]


def base_predictions(fit_base, train, test, cached_shared=None):
    shared = fit_base(train, test) if cached_shared is None else cached_shared
    split = np.full(len(test), np.nan)
    for tr, va in zip(tier_positions(train), tier_positions(test)):
        split[va] = fit_base(train.iloc[tr], test.iloc[va])
    both = np.column_stack((shared, split))
    if not np.isfinite(both).all():
        raise ValueError("Non-finite structured forecast")
    return both


def make_folds(frame, n_folds):
    folds = list(GroupKFold(n_folds).split(frame, groups=frame.host_id))
    for tr, va in folds:
        if set(frame.host_id.iloc[tr]) & set(frame.host_id.iloc[va]):
            raise ValueError("Host overlap in a March development fold")
    return folds


def inner_base_oof(fit_base, train):
    oof = np.full((len(train), 2), np.nan)
    for tr, va in make_folds(train, 3):
        oof[va] = base_predictions(fit_base, train.iloc[tr], train.iloc[va])
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete inner OOF forecasts")
    return oof


def predict_stack(train, test, x_train, x_test, oof, base, split):
    # Two independent Ridge targets share the same fold-fitted matrices:
    # the shared structured model's OOF errors and the split models' OOF errors.
    targets = train.y.to_numpy()[:, None] - oof
    pooled = predict_text_adjustment(x_train, x_test, targets)
    separate = np.full_like(pooled, np.nan)
    for tr, va in zip(tier_positions(train), tier_positions(test)):
        separate[va] = predict_text_adjustment(x_train.iloc[tr], x_test.iloc[va], targets[tr])

    output = test[["snapshot", "id", "host_id", "y", "price_num", "long_term"]].copy()
    output["split"] = split
    output["unified_struct"], output["split_struct"] = base.T
    output["unified_text"] = base[:, 0] + pooled[:, 0]
    output["split_text"] = base[:, 1] + separate[:, 1]
    output["split_base_shared_text"] = base[:, 1] + pooled[:, 1]
    output["shared_base_split_text"] = base[:, 0] + separate[:, 0]
    if not np.isfinite(output[MODES]).all().all():
        raise ValueError("Incomplete text-corrected forecasts")
    return output


def stage_a_scores(predictions):
    results = []
    for split, rows in predictions.groupby("split", sort=False):
        for name in MODES:
            pred = rows[name].to_numpy()
            hit = (np.abs(np.exp(pred) - rows.price_num) <= .20 * rows.price_num)
            for score in score_segments(rows, pred, name, split):
                segment = score["segment"]
                eligible = np.ones(len(rows), dtype=bool)
                if segment != "overall":
                    eligible = rows.long_term.eq(int(segment == "long")).to_numpy()
                score["within_20pct"] = hit[eligible].mean()
                results.append(score)
    return pd.DataFrame(results)


def rf_march_cache(march, folds):
    previous = pd.read_csv(OUT / "rf_march_oof.csv.gz", dtype={"id": str}).set_index("id")
    rows = previous.loc[march.id.astype(str)]
    np.testing.assert_allclose(rows.actual_log, march.y)
    for i, (_, va) in enumerate(folds, 1):
        if not rows.iloc[va].fold.eq(i).all():
            raise ValueError("RF cached OOF partition differs from requested host folds")
    return rows.pred_log.to_numpy()


def check_june_control(predictions, family):
    references = {"rf": ("residual_predictions.csv.gz", "rf_residual_text"),
                  "lightgbm": ("lightgbm_text_predictions.csv.gz", "corrected_log"),
                  "ridge": ("ridge_text_predictions.csv.gz", "ridge_residual_text")}
    source, column = references[family]
    prior = pd.read_csv(OUT / source, dtype={"id": str}).set_index("id", verify_integrity=True)
    check = prior.loc[predictions.id.astype(str)]
    np.testing.assert_allclose(predictions.y, check.y)
    np.testing.assert_allclose(predictions.unified_text, check[column], atol=2e-7, rtol=1e-7)


def check_march_control(scores, family):
    references = {"rf": ("residual_nested_cv.csv", "residual_text"),
                  "lightgbm": ("lightgbm_text_scores.csv", "text_residual"),
                  "ridge": ("ridge_text_scores.csv", "ridge_residual_text")}
    source, name = references[family]
    old = pd.read_csv(OUT / source)
    old = old.loc[old.model.eq(name) & old.split.ne("june")]
    new = scores.loc[scores.model.eq("unified_text") & scores.split.ne("june")]
    cols = ["n", "rmse_log", "mae_usd"]
    keys = ["split", "segment"]
    aligned = new.merge(old, on=keys, validate="one_to_one", suffixes=("", "_prior"))
    if len(aligned) != 15:
        raise ValueError("Missing a published March unified comparison")
    np.testing.assert_allclose(aligned[cols], aligned[[c + "_prior" for c in cols]], rtol=1e-6)


def run_experiment(family, fit_base):
    march, june = load_stage_a()
    for frame in (march, june):
        if not np.array_equal(frame.long_term, frame.minimum_nights.ge(30)):
            raise ValueError("Rental segment and minimum-night policy differ")
    folds = make_folds(march, 5)
    cached = rf_march_cache(march, folds) if family == "rf" else None
    xm, xj = prepare_text(march), prepare_text(june)
    oof = np.full((len(march), 2), np.nan)
    with threadpool_limits(limits=1, user_api="blas"):
        for tr, va in folds:
            oof[va] = base_predictions(fit_base, march.iloc[tr], march.iloc[va],
                                       None if cached is None else cached[va])
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete March base forecasts for June text training")
        june_base = base_predictions(fit_base, march, june)
        forecasts = [predict_stack(march, june, xm, xj, oof, june_base, "june")]
        check_june_control(forecasts[0], family)
        print(family, "June short-term log RMSE:",
              stage_a_scores(forecasts[0]).query("segment == 'short'")[["model", "rmse_log"]]
              .set_index("model").rmse_log.to_dict(), flush=True)
        for k, (tr, va) in enumerate(folds, 1):
            train = march.iloc[tr]
            inner = inner_base_oof(fit_base, train)
            forecasts.append(predict_stack(train, march.iloc[va], xm.iloc[tr], xm.iloc[va],
                                           inner, oof[va], f"cv{k}"))
            print(f"{family}: finished outer March fold {k}/5", flush=True)
    predictions = pd.concat(forecasts, ignore_index=True)
    if predictions.duplicated(["snapshot", "id"]).any() or len(predictions) != len(march) + len(june):
        raise ValueError("Every Stage A listing must have exactly one held-out prediction")
    scores = stage_a_scores(predictions)
    check_march_control(scores, family)
    predictions.to_csv(OUT / f"rental_split_{family}_predictions.csv.gz", index=False)
    scores.to_csv(OUT / f"rental_split_{family}_scores.csv", index=False)
    return scores


if __name__ == "__main__":
    run_experiment("rf", lambda tr, va: fit_predict(tr, va, "structured", jobs=5))
