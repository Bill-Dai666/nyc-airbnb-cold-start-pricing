"""Stage A check of the team's fixed LightGBM with the E text residual model.

Dependencies tested with lightgbm 4.6.0 and scikit-learn 1.6.1.
Run from the shared project layout using python lightgbm_text_check.py.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from residual_experiment import predict_text_adjustment
from rf_experiment import common, load_stage_a, score_segments
from text_features import prepare_text


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
TEAM = HERE.parent / "05_lightgbm" / "lightgbm_results"


def fit_predict(train, valid, features, params):
    # Mirror LightGBM_final.ipynb's prepare_features, including training-order levels.
    xt = train[features].copy()
    xv = valid[features].copy()
    for col in common.CAT_COLS:
        categories = xt[col].dropna().unique()
        xt[col] = pd.Categorical(xt[col], categories=categories)
        xv[col] = pd.Categorical(xv[col], categories=categories)
    model = LGBMRegressor(**params)
    model.fit(xt, train.y, categorical_feature=common.CAT_COLS)
    return model.predict(xv)


def oof_predictions(data, features, params, splits):
    pred = np.full(len(data), np.nan)
    for tr, va in splits:
        if set(data.iloc[tr].host_id) & set(data.iloc[va].host_id):
            raise ValueError("Host in both groups")
        pred[va] = fit_predict(data.iloc[tr], data.iloc[va], features, params)
    if not np.isfinite(pred).all():
        raise ValueError("Every March listing must have one held-out prediction")
    return pred


def scores_for_pair(rows, baseline, corrected, split):
    scores = []
    for label, pred in [("structured", baseline), ("text_residual", corrected)]:
        values = score_segments(rows, pred, label, split)
        for row in values:
            keep = np.ones(len(rows), dtype=bool)
            if row["segment"] != "overall":
                keep = rows.long_term.eq(int(row["segment"] == "long")).to_numpy()
            actual = rows.price_num.to_numpy()[keep]
            row["within_20pct"] = np.mean(np.abs(np.exp(pred[keep]) - actual) <= 0.2 * actual)
        scores.extend(values)
    return scores


def run():
    features = json.loads((TEAM / "lightgbm_features.json").read_text(encoding="utf-8"))
    params = json.loads((TEAM / "lightgbm_best_params.json").read_text(encoding="utf-8"))
    train, valid = load_stage_a()
    folds = list(GroupKFold(5).split(train, groups=train.host_id))
    with threadpool_limits(limits=1, user_api="blas"):
        june_base = fit_predict(train, valid, features, params)
        reproduced = common._metrics(valid.y.to_numpy(), june_base, valid.price_num.to_numpy())
        print("June baseline:", reproduced, flush=True)
        report = pd.read_csv(TEAM / "lightgbm_model_comparison.csv").query(
            "model == 'LightGBM_tuned' and group_type == 'overall' and split == 'A_valid'").iloc[0]
        np.testing.assert_allclose([reproduced["rmse_log"], reproduced["mae_usd"]],
                                   [report.rmse_log, report.mae_usd], rtol=1e-7, atol=1e-8)
        tm, tj = prepare_text(train), prepare_text(valid)
        oof = oof_predictions(train, features, params, folds)
        correction = predict_text_adjustment(tm, tj, train.y.to_numpy() - oof)
        june_corrected = june_base + correction
        scores = scores_for_pair(valid, june_base, june_corrected, "june")
        june = valid[["snapshot", "id", "host_id", "y", "price_num", "long_term"]].copy()
        june["base_log"], june["corrected_log"] = june_base, june_corrected
        june.to_csv(OUT / "lightgbm_text_predictions.csv.gz", index=False)
        print("June corrected:", scores[3], flush=True)
        # Each outer holdout is excluded from both the inner base fits and the residual learner.
        for k, (tr, va) in enumerate(folds, 1):
            outer_train = train.iloc[tr]
            outer_valid = train.iloc[va]
            inner = GroupKFold(3).split(outer_train, groups=outer_train.host_id)
            inner_pred = oof_predictions(outer_train, features, params, inner)
            delta = predict_text_adjustment(tm.iloc[tr], tm.iloc[va], outer_train.y.to_numpy() - inner_pred)
            scores.extend(scores_for_pair(outer_valid, oof[va], oof[va] + delta, f"cv{k}"))
            print(f"March nested fold {k} complete", flush=True)
    pd.DataFrame(scores).to_csv(OUT / "lightgbm_text_scores.csv", index=False)


if __name__ == "__main__":
    run()
