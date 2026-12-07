"""Compare text correction for three structured models on the same new June listings.

Run ridge_text_check.py and lightgbm_text_check.py after the original E experiments.
"""

import numpy as np
import pandas as pd

from compare_predictions import OUT, load_predictions, paired_scores


def run():
    keys = ["snapshot", "id"]
    original = load_predictions().set_index(keys).sort_index()
    models = ["rf_structured", "rf_residual_text", "lightgbm_structured", "lightgbm_residual_text",
              "ridge_structured", "ridge_residual_text"]
    frame = original[["host_id", "long_term", "price_num", "y", *models[:2], "ridge_structured"]].copy()
    for filename, mapping in [
        ("lightgbm_text_predictions.csv.gz", {"base_log": "lightgbm_structured",
                                             "corrected_log": "lightgbm_residual_text"}),
        ("ridge_text_predictions.csv.gz", {"ridge_residual_text": "ridge_residual_text"}),
    ]:
        new = pd.read_csv(OUT / filename, dtype={"id": str, "host_id": str}).set_index(keys).sort_index()
        if not new.index.is_unique or not frame.index.equals(new.index):
            raise ValueError(f"June listings do not align in {filename}")
        if not new.host_id.equals(frame.host_id):
            raise ValueError(f"Different host IDs in {filename}")
        labels = ["y", "price_num", "long_term"]
        np.testing.assert_allclose(new[labels].to_numpy(dtype=float), frame[labels].to_numpy(dtype=float))
        if "ridge_structured" in new:
            np.testing.assert_allclose(new.ridge_structured, frame.ridge_structured, atol=1e-9, rtol=0)
        frame = frame.join(new[list(mapping)].rename(columns=mapping), validate="one_to_one")
    if not np.isfinite(frame[models]).all().all():
        raise ValueError("Incomplete June predictions")

    rows = []
    for segment, cohort in [("overall", frame), ("short", frame[frame.long_term.eq(0)]),
                             ("long", frame[frame.long_term.eq(1)])]:
        scores = paired_scores(cohort, segment, models=models, reference_index=[0, 0, 2, 2, 4, 4]).set_index("model")
        for base, corrected in zip(models[::2], models[1::2]):
            before, after = scores.loc[base], scores.loc[corrected]
            def within_band(model):
                return (np.exp(cohort[model]) - cohort.price_num).abs() <= 0.20 * cohort.price_num
            hit_before, hit_after = within_band(base), within_band(corrected)
            rows.append(dict(model=base.removesuffix("_structured"), segment=segment, n=len(cohort),
                             hosts=cohort.host_id.nunique(),
                             rmse_before=before.rmse_log, rmse_after=after.rmse_log,
                             rmse_gain=after.rmse_gain, rmse_gain_lo=after.rmse_gain_lo, rmse_gain_hi=after.rmse_gain_hi,
                             mae_before=before.mae_usd, mae_after=after.mae_usd, mae_gain=after.mae_gain,
                             mae_gain_lo=after.mae_gain_lo, mae_gain_hi=after.mae_gain_hi,
                             within20_before=before.within_20pct, within20_after=after.within_20pct,
                             entered_20=int((~hit_before & hit_after).sum()), left_20=int((hit_before & ~hit_after).sum())))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "text_correction_by_model.csv", index=False)
    return result


if __name__ == "__main__":
    print(run().query("segment == 'overall'").round(4).to_string(index=False))
