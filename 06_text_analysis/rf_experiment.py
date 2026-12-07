"""Fixed-parameter Random Forest text ablations on Stage A.

Use scikit-learn==1.6.1 to reproduce the original team's tuned forest. Our
control run on 1.9.1 gave June log RMSE 0.41340417 with the same parameters.
The 1.6.1 control reproduces the submitted June results to numerical precision.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "02_baseline"))
import common


MODES = ("structured", "keywords", "tfidf")
KEYS = ["snapshot", "id", "host_id", "y", "price_num", "long_term"]


def load_stage_a():
    path = ROOT / "data" / "clean_all.csv"
    parts = []
    for chunk in pd.read_csv(path, chunksize=4000, low_memory=False):
        keep = chunk["split_A"].isin(["train", "valid"])
        parts.append(chunk.loc[keep])
    data = pd.concat(parts, ignore_index=True)
    for col in ["bedrooms_imputed", "beds_missing", "bath_shared", "long_term", "nights_mismatch"]:
        data[col] = data[col].astype(float)
    train = data[data.split_A.eq("train")].reset_index(drop=True)
    valid = data[data.split_A.eq("valid")].reset_index(drop=True)
    assert len(train) == 21165 and len(valid) == 2369
    assert not set(train.id).intersection(valid.id)
    assert train.id.is_unique and valid.id.is_unique
    return train, valid


def structured_transformer(frame):
    numeric = [c for c in common.NUM_COLS + common.amen_cols(frame) if c != "bath_shared"]
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("binary", SimpleImputer(strategy="most_frequent"), ["bath_shared"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), common.CAT_COLS),
    ])


def add_columns(matrix, extra):
    if sparse.issparse(matrix):
        return sparse.hstack((matrix, extra), format="csr")
    return np.column_stack((matrix, extra))


def fit_predict(train, valid, mode, jobs, text_train=None, text_valid=None):
    # Preserve ordering, imputations and unknown-category treatment from RF notebook cells 12–14.
    encoder = structured_transformer(train)
    x_train = encoder.fit_transform(train)
    x_valid = encoder.transform(valid)
    if mode in ("keywords", "themes_only", "writing_only"):
        from text_features import keyword_features
        keywords_train = keyword_features(text_train)
        keywords_valid = keyword_features(text_valid)
        cols = keywords_train.columns
        if mode == "themes_only":
            cols = cols[cols.str.startswith("theme_")]
        elif mode == "writing_only":
            cols = cols[~cols.str.startswith("theme_")]
        x_train = add_columns(x_train, keywords_train[cols].to_numpy())
        x_valid = add_columns(x_valid, keywords_valid[cols].to_numpy())
    elif mode == "tfidf":
        # Vocabulary, IDF and 24 latent axes are refitted inside every training split.
        encoder_text = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.90, max_features=6000,
                            sublinear_tf=True, stop_words="english", dtype=np.float32),
            TruncatedSVD(n_components=24, n_iter=5, random_state=common.SEED),
        )
        docs_train = text_train.title + " " + text_train.description
        docs_valid = text_valid.title + " " + text_valid.description
        x_train = add_columns(x_train, encoder_text.fit_transform(docs_train))
        x_valid = add_columns(x_valid, encoder_text.transform(docs_valid))
    # max_depth=None, bootstrap=True and squared_error are the estimator defaults in the submitted notebook.
    model = RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_leaf=2,
                                  max_features=0.30, random_state=common.SEED, n_jobs=jobs)
    return model.fit(x_train, train.y).predict(x_valid)


def score_segments(rows, predictions, model, split):
    # Same metric implementation as the A submission; the notebook estimates paired changes separately.
    segments = {"overall": np.ones(len(rows), dtype=bool), "short": rows.long_term.eq(0),
                "long": rows.long_term.eq(1)}
    return [
        dict(model=model, split=split, segment=name,
             **common._metrics(rows.y[mask].to_numpy(), predictions[mask], rows.price_num[mask].to_numpy()))
        for name, mask in segments.items()
    ]


def new_output(frame):
    return frame[KEYS].copy().rename(columns={"y": "actual_log"})


def write_csv(frame, dest):
    # Readers always see a consistent file, including when a fold or model fails.
    tmp = dest.with_name(dest.name + ".tmp")
    frame.to_csv(tmp, index=False, compression="gzip" if dest.suffix == ".gz" else None)
    tmp.replace(dest)


def manual_components(jobs=6, output=None):
    """June holdout diagnostics for semantic flags versus writing/missingness features."""
    from text_features import prepare_text
    out = Path(output) if output else HERE / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    train, valid = load_stage_a()
    tr, va = prepare_text(train), prepare_text(valid)
    scores = []
    with threadpool_limits(limits=1, user_api="blas"):
        for mode in ["themes_only", "writing_only"]:
            preds = fit_predict(train, valid, mode, jobs, tr, va)
            scores.extend(score_segments(valid, preds, mode, "june"))
            print(f"{mode}: June RMSE {scores[-3]['rmse_log']:.8f}", flush=True)
    table = pd.DataFrame(scores)
    write_csv(table, out / "rf_manual_components.csv")
    return table


def run(modes=MODES, jobs=6, output=None, append=False):
    out = Path(output) if output else HERE / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "rf_june_predictions.csv", out / "rf_march_oof.csv.gz", out / "rf_scores.csv"]
    train, valid = load_stage_a()
    folds = list(GroupKFold(n_splits=5).split(train, train.y, groups=train.host_id))
    if append:
        june, oof, table = (pd.read_csv(path) for path in files)
        assert np.array_equal(june.id, valid.id) and np.array_equal(oof.id, train.id)
        scores = table[~table.model.isin(modes)].to_dict("records")
    else:
        june, oof, scores = new_output(valid), new_output(train), []
    for fold, (tr, va) in enumerate(folds, 1):
        assert not set(train.host_id.iloc[tr]).intersection(train.host_id.iloc[va])
        oof.loc[va, "fold"] = fold
    oof["fold"] = oof.fold.astype(int)
    text_tr = text_va = None
    if any(mode != "structured" for mode in modes):
        from text_features import prepare_text
        text_tr, text_va = prepare_text(train), prepare_text(valid)
    with threadpool_limits(limits=1, user_api="blas"):
        for mode in modes:
            col = "pred_log" if mode == "structured" else mode
            print(f"{mode}: fitting all March rows for June", flush=True)
            preds = fit_predict(train, valid, mode, jobs, text_tr, text_va)
            june[col] = preds
            scores.extend(score_segments(valid, preds, mode, "june"))
            write_csv(june, files[0])
            write_csv(pd.DataFrame(scores), files[2])
            print(f"{mode}: June RMSE {scores[-3]['rmse_log']:.8f}", flush=True)
            for fold, (tr, va) in enumerate(folds, 1):
                features_tr = None if text_tr is None else text_tr.iloc[tr]
                features_va = None if text_tr is None else text_tr.iloc[va]
                preds = fit_predict(train.iloc[tr], train.iloc[va], mode, jobs, features_tr, features_va)
                oof.loc[va, col] = preds
                scores.extend(score_segments(train.iloc[va], preds, mode, f"cv{fold}"))
                print(f"{mode}: completed March fold {fold}", flush=True)
            assert np.isfinite(oof[col]).all()
            write_csv(oof, files[1])
            write_csv(pd.DataFrame(scores), files[2])
    return pd.DataFrame(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--components-only", action="store_true", help="Run the two additional June manual-feature diagnostics.")
    parser.add_argument("--append", action="store_true", help="Keep finished variants and add/replace --modes.")
    args = parser.parse_args()
    if args.components_only:
        manual_components(args.jobs)
    else:
        run(args.modes, args.jobs, append=args.append)
