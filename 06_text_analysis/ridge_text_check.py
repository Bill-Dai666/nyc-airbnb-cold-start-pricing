"""Stage A: compare joint text Ridge and a residual correction to the E diagnostic Ridge."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from lexical_experiment import add_structured_matrices, common, lexical_matrices, stage_a_rows
from residual_experiment import predict_text_adjustment
from text_features import prepare_text


OUT = Path(__file__).resolve().parent / "outputs"


def ridge_predict(x_train, x_valid, target):
    model = Ridge(alpha=10.0, solver="lsqr", tol=1e-5, max_iter=1500).fit(x_train, target)
    if model.n_iter_[0] >= model.max_iter:
        raise RuntimeError("Ridge did not converge within its iteration budget")
    return model.predict(x_valid)


def scores(rows, predictions, split):
    results = []
    for segment, mask in [("overall", np.ones(len(rows), dtype=bool)),
                          ("long", rows.long_term.eq(1)), ("short", rows.long_term.eq(0))]:
        target = rows.y.to_numpy()[mask]
        prices = rows.price_num.to_numpy()[mask]
        for name, values in predictions.items():
            pred = values[mask]
            metrics = common._metrics(target, pred, prices)
            hits = (np.abs(np.exp(pred) - prices) <= 0.2 * prices).mean()
            results.append(dict(split=split, model=name, segment=segment,
                                within_20pct=hits, **metrics))
    return results


def run():
    data = stage_a_rows()
    text = prepare_text(data)
    march = np.flatnonzero(data.split_A.eq("train"))
    june = np.flatnonzero(data.split_A.eq("valid"))
    if len(march) != 21165 or len(june) != 2369:
        raise ValueError("Unexpected Stage A coverage")

    # Same log1p inputs and exact training-fold preprocessing as E's lexical control.
    structured = data.copy()
    for name in ["minimum_nights", "maximum_nights"]:
        structured[name] = np.log1p(structured[name])
    outer = GroupKFold(5).split(march, groups=data.iloc[march].host_id)
    splits = [(f"cv{k}", march[fit], march[test])
              for k, (fit, test) in enumerate(outer, start=1)]
    splits.append(("june", march, june))
    march_oof = pd.Series(index=march, dtype=float)
    results = []
    for split, fit, test in splits:
        if split == "june":
            inner_oof = march_oof.loc[fit].to_numpy()
        else:
            if set(data.iloc[fit].host_id) & set(data.iloc[test].host_id):
                raise ValueError("An outer validation host appears in training")
            inner_oof = np.full(len(fit), np.nan)
            for tr, va in GroupKFold(3).split(fit, groups=data.iloc[fit].host_id):
                inner_blocks = {}
                add_structured_matrices(inner_blocks, structured.iloc[fit[tr]], structured.iloc[fit[va]])
                inner_oof[va] = ridge_predict(*inner_blocks["structured"], data.iloc[fit[tr]].y)
        if not np.isfinite(inner_oof).all():
            raise RuntimeError("Incomplete host-held-out residual targets")
        blocks, _, _ = lexical_matrices(data, text, fit, test)
        baseline = ridge_predict(*blocks["structured"], data.iloc[fit].y)
        joint_train, joint_heldout = (sparse.hstack([blocks[k][part] for k in
                                      ("structured", "title", "description")], format="csr")
                                      for part in (0, 1))
        joint = ridge_predict(joint_train, joint_heldout, data.iloc[fit].y)
        correction = predict_text_adjustment(text.iloc[fit], text.iloc[test],
                                              data.iloc[fit].y.to_numpy() - inner_oof)
        heldout = data.iloc[test]
        predictions = {"ridge_structured": baseline, "ridge_words": joint,
                       "ridge_residual_text": baseline + correction}
        results.extend(scores(heldout, predictions, split))
        if split != "june":
            march_oof.loc[test] = baseline
        else:
            columns = ["snapshot", "id", "host_id", "y", "price_num", "long_term", "host_seen"]
            output = heldout[columns].assign(**predictions)
            # Confirm that both published comparators reproduce per listing.
            keys = ["snapshot", "id"]
            reference = pd.read_csv(OUT / "lexical_predictions.csv.gz").set_index(keys)
            indexed = output.set_index(keys)
            if not indexed.index.is_unique or not indexed.index.difference(reference.index).empty:
                raise ValueError("June reference IDs do not match the released diagnostics")
            for name in ["ridge_structured", "ridge_words"]:
                np.testing.assert_allclose(indexed[name], reference.loc[indexed.index, name],
                                           rtol=1e-8, atol=1e-8)
            output.to_csv(OUT / "ridge_text_predictions.csv.gz", index=False)
        print(f"Completed {split}", flush=True)
    pd.DataFrame(results).to_csv(OUT / "ridge_text_scores.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
