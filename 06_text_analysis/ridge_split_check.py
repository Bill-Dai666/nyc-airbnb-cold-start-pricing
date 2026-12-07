"""Fit E's Ridge candidates pooled or by minimum-stay policy on the frozen Stage A rows."""

import argparse

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from lexical_experiment import add_structured_matrices, lexical_matrices, stage_a_rows
from ridge_text_check import OUT, ridge_predict, scores
from text_features import prepare_text


def fit_base(train, valid):
    # Match the E diagnostic Ridge's input transformation and regularization.
    fit, held = train.copy(), valid.copy()
    limits = ["minimum_nights", "maximum_nights"]
    for frame in (fit, held):
        frame[limits] = np.log1p(frame[limits])
    blocks = {}
    add_structured_matrices(blocks, fit, held)
    # Sparse LSQR's stopping iteration in the published run used two BLAS threads.
    with threadpool_limits(limits=2, user_api="blas"):
        return ridge_predict(*blocks["structured"], fit.y)


def fit_joint(data, text, train, valid):
    # Refitting this function per segment relearns its vocabulary and encodings.
    blocks, _, _ = lexical_matrices(data, text, train, valid)
    fields = ["structured", "title", "description"]
    x_train = sparse.hstack([blocks[k][0] for k in fields], format="csr")
    x_valid = sparse.hstack([blocks[k][1] for k in fields], format="csr")
    return ridge_predict(x_train, x_valid, data.iloc[train].y)


def run_joint():
    data = stage_a_rows()
    text = prepare_text(data)
    long = data.long_term.astype(bool).to_numpy()
    np.testing.assert_array_equal(long, data.minimum_nights.ge(30).to_numpy())
    march = np.flatnonzero(data.split_A.eq("train"))
    june = np.flatnonzero(data.split_A.eq("valid"))
    folds = GroupKFold(5).split(march, groups=data.iloc[march].host_id)
    splits = [(f"cv{n}", march[tr], march[va]) for n, (tr, va) in enumerate(folds, 1)]
    splits.append(("june", march, june))
    prediction_frames, records = [], []
    for name, train, valid in splits:
        if name != "june" and set(data.iloc[train].host_id) & set(data.iloc[valid].host_id):
            raise ValueError("A held-out host appears in model training")
        pooled = fit_joint(data, text, train, valid)
        split = np.full(len(valid), np.nan)
        for tier in (False, True):
            va = long[valid] == tier
            split[va] = fit_joint(data, text, train[long[train] == tier], valid[va])
        if not np.isfinite(split).all():
            raise ValueError("A held-out listing lacks its segment's prediction")
        values = {"unified_joint": pooled, "split_joint": split}
        rows = data.iloc[valid]
        records.extend(scores(rows, values, name))
        columns = ["snapshot", "id", "host_id", "y", "price_num", "long_term"]
        prediction_frames.append(rows[columns].assign(split=name, **values))
        print(f"Joint Ridge finished {name}", flush=True)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    keys = ["snapshot", "id"]
    if not predictions.set_index(keys).index.is_unique or len(predictions) != len(data):
        raise ValueError("Expected one prediction per Stage A listing-snapshot")
    released = pd.read_csv(OUT / "ridge_text_predictions.csv.gz").set_index(keys).sort_index()
    result = predictions[predictions.split.eq("june")].set_index(keys).sort_index()
    if not result.index.equals(released.index):
        raise ValueError("June validation listings changed")
    np.testing.assert_allclose(result.unified_joint, released.ridge_words, rtol=1e-8, atol=1e-8)
    predictions.to_csv(OUT / "rental_split_ridge_joint_predictions.csv.gz", index=False)
    report = pd.DataFrame(records)
    report.to_csv(OUT / "rental_split_ridge_joint_scores.csv", index=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("joint", "residual", "both"), default="both")
    mode = parser.parse_args().mode
    with threadpool_limits(limits=2):
        if mode in ("joint", "both"):
            run_joint()
        if mode in ("residual", "both"):
            from rental_split_experiment import run_experiment
            run_experiment("ridge", fit_base)
