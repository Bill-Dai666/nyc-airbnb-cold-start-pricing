"""March-only tuning of RF text regularization and correction weight; June development check."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from residual_experiment import OUT, predict_text_adjustments
from rf_experiment import fit_predict, load_stage_a, score_segments
from text_features import prepare_text


# Tie order favors the published specification. All choices optimize log MSE.
ALPHAS = (12.0, 4.0, 36.0)
WEIGHTS = (1.0, 0.75, 1.25, 0.5, 1.5, 0.0)


def select_settings(actual, base, corrections, alphas):
    return min(((a, w) for a in alphas for w in WEIGHTS),
               key=lambda aw: np.mean((actual - base - aw[1] * corrections[aw[0]]) ** 2))


def calibration_predictions(rows, text, jobs):
    """Make held-out second-stage predictions inside one outer training fold."""
    inner = list(GroupKFold(3).split(rows, groups=rows.host_id))
    base = np.empty(len(rows))
    solo = np.full((3, len(rows)), np.nan)
    for i, (train, test) in enumerate(inner):
        if set(rows.iloc[train].host_id) & set(rows.iloc[test].host_id):
            raise ValueError("Host overlap in calibration split")
        base[test] = fit_predict(rows.iloc[train], rows.iloc[test], "structured", jobs)
        # Fit on one block and predict the two others. This lets us generate
        # residual targets for an inner text learner without its validation hosts.
        solo[i, train] = fit_predict(rows.iloc[test], rows.iloc[train], "structured", jobs)

    corrections = {a: np.full(len(rows), np.nan) for a in ALPHAS}
    for k, (fit, heldout) in enumerate(inner):
        left, right = [i for i in range(3) if i != k]
        left_rows, right_rows = inner[left][1], inner[right][1]
        independent_base = np.full(len(rows), np.nan)
        independent_base[left_rows] = solo[right, left_rows]
        independent_base[right_rows] = solo[left, right_rows]
        residual = rows.y.to_numpy()[fit] - independent_base[fit]
        if not np.isfinite(residual).all():
            raise ValueError("Incomplete third-level residual targets")
        delta = predict_text_adjustments(text.iloc[fit], text.iloc[heldout], residual, ALPHAS)
        for a in ALPHAS:
            corrections[a][heldout] = delta[a]
    return base, corrections


def metrics(rows, base, delta, choices, fold):
    scores = []
    for name, (alpha, weight) in choices.items():
        pred = base + weight * delta[alpha]
        for row in score_segments(rows, pred, name, fold):
            subset = np.ones(len(rows), dtype=bool)
            if row["segment"] != "overall":
                subset = rows.long_term.eq(int(row["segment"] == "long")).to_numpy()
            price = rows.price_num.to_numpy()[subset]
            row.update(alpha=alpha, weight=weight, within_20pct=float(np.mean(
                np.abs(np.exp(pred[subset]) - price) <= .2 * price)))
            scores.append(row)
    return scores


def choices(y, base, delta):
    return {"current": (12.0, 1.0),
            "weight_only": select_settings(y, base, delta, [12.0]),
            "weight_and_alpha": select_settings(y, base, delta, ALPHAS)}


def run(jobs=5):
    march, june = load_stage_a()
    text = prepare_text(march)
    saved = pd.read_csv(OUT / "rf_march_oof.csv.gz", dtype={"id": str}).set_index("id")
    march_predictions = saved.loc[march.id.astype(str)]
    base = march_predictions.pred_log.to_numpy()
    fold_numbers = march_predictions.fold.to_numpy()
    np.testing.assert_allclose(march_predictions.actual_log, march.y)
    if march_predictions.groupby("host_id").fold.nunique().max() != 1:
        raise ValueError("Host overlap in March outer folds")
    outer_delta = {a: np.full(len(march), np.nan) for a in ALPHAS}
    scores = []
    with threadpool_limits(limits=1, user_api="blas"):
        for k in range(1, 6):
            tr, va = np.flatnonzero(fold_numbers != k), np.flatnonzero(fold_numbers == k)
            train = march.iloc[tr]
            train_text = text.iloc[tr]
            inner_base, inner_delta = calibration_predictions(train, train_text, jobs)
            settings = choices(train.y.to_numpy(), inner_base, inner_delta)
            delta = predict_text_adjustments(train_text, text.iloc[va], train.y.to_numpy() - inner_base, ALPHAS)
            for a in ALPHAS:
                outer_delta[a][va] = delta[a]
            scores.extend(metrics(march.iloc[va], base[va], delta, settings, f"march_{k}"))
            print(f"Completed March outer fold {k}: {settings}", flush=True)

        if any(not np.isfinite(v).all() for v in outer_delta.values()):
            raise ValueError("Incomplete March outer predictions")
        # Pick the settings for the June check using March only. The March
        # scores reported above used settings chosen independently inside each fold.
        settings = choices(march.y.to_numpy(), base, outer_delta)
        june_base = pd.read_csv(OUT / "rf_june_predictions.csv", dtype={"id": str}).set_index("id")
        june_base = june_base.loc[june.id.astype(str)]
        np.testing.assert_allclose(june_base.actual_log, june.y)
        delta = predict_text_adjustments(text, prepare_text(june), march.y.to_numpy() - base, ALPHAS)
        scores.extend(metrics(june, june_base.pred_log.to_numpy(), delta, settings, "june_valid"))
    results = pd.DataFrame(scores)
    original = pd.read_csv(OUT / "residual_nested_cv.csv").query("segment == 'overall'").sort_values("split")
    control = results.query("model == 'current' and segment == 'overall' and split != 'june_valid'").sort_values("split")
    np.testing.assert_allclose(control.rmse_log, original.rmse_log, rtol=1e-7)
    reference = pd.read_csv(OUT / "paired_comparison.csv").query("segment == 'overall' and model == 'rf_residual_text'").iloc[0]
    june_control = results.query("split == 'june_valid' and model == 'current' and segment == 'overall'").iloc[0]
    np.testing.assert_allclose([june_control.rmse_log, june_control.mae_usd], [reference.rmse_log, reference.mae_usd])
    results.to_csv(OUT / "rf_text_tuning.csv", index=False)
    return results


if __name__ == "__main__":
    print(run().query("segment == 'overall' and split == 'june_valid'").to_string(index=False))
