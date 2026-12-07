"""Stage A text diagnostics. Compare fields with the same, untuned sparse Ridge model.

Run from the shared project layout with: python lexical_experiment.py
All learned transformations are fitted anew on each training partition.
The saved results used scikit-learn 1.6.1, SciPy 1.16.2 and NumPy 2.2.6.
Use the same scikit-learn version to reproduce the host-grouped folds.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize
from threadpoolctl import threadpool_limits

from text_features import prepare_text


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "02_baseline"))
import common


# Prefixes make the log predictions identifiable across families in a joined table.
VARIANTS = {
    "ridge_structured": ("structured",),
    "ridge_title": ("structured", "title"),
    "ridge_description": ("structured", "description"),
    "ridge_words": ("structured", "title", "description"),
    "ridge_host_filtered_words": ("structured", "title_filtered", "description_filtered"),
    "ridge_words_title_chars": ("structured", "title", "description", "title_chars"),
    "ridge_text_only": ("title", "description"),
}


def stage_a_rows():
    source = ROOT / "data" / "clean_all.csv"
    partitions = (chunk.loc[chunk.split_A.isin(["train", "valid"])]
                  for chunk in pd.read_csv(source, chunksize=6000, low_memory=False))
    data = pd.concat(partitions, ignore_index=True)
    if data.duplicated(["snapshot", "id"]).any():
        raise ValueError("Duplicate listing within a snapshot")
    train = data.loc[data.split_A.eq("train")]
    valid = data.loc[data.split_A.eq("valid")]
    if set(train.id) & set(valid.id):
        raise ValueError("New-listing holdout contains a training listing")
    return data


def add_structured_matrices(blocks, train, valid):
    numeric = common.NUM_COLS
    continuous = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categories = make_pipeline(SimpleImputer(strategy="most_frequent"),
                               OneHotEncoder(handle_unknown="ignore"))
    columns = ColumnTransformer([
        ("numeric", continuous, numeric),
        ("categories", categories, common.CAT_COLS),
        ("amenities", "passthrough", common.amen_cols(train)),
    ], sparse_threshold=1.0)
    blocks["structured"] = (sparse.csr_matrix(columns.fit_transform(train)),
                            sparse.csr_matrix(columns.transform(valid)))


def lexical_matrices(data, prepared, fit_index, eval_index):
    train = data.iloc[fit_index].copy()
    valid = data.iloc[eval_index].copy()
    # Stay limits are highly skewed; the same fixed transformation applies to every variant.
    for frame in (train, valid):
        frame[["minimum_nights", "maximum_nights"]] = np.log1p(
            frame[["minimum_nights", "maximum_nights"]])
    blocks = {}
    add_structured_matrices(blocks, train, valid)
    term_data, filter_report = {}, []
    host_number, hosts = pd.factorize(train.host_id)
    host_document = sparse.csr_matrix((np.ones(len(train), dtype=np.int32),
                                      (host_number, np.arange(len(train)))),
                                     shape=(len(hosts), len(train)))
    for name, source, limit in [("title", "title", 3500), ("description", "description", 7000),
                                ("title_chars", "title", 3000)]:
        if name == "title_chars":
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         min_df=8, max_features=limit, sublinear_tf=True)
        else:
            vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                         min_df=6, max_features=limit, sublinear_tf=True,
                                         stop_words="english", strip_accents="unicode")
        x_train = vectorizer.fit_transform(prepared.iloc[fit_index][source])
        x_valid = vectorizer.transform(prepared.iloc[eval_index][source])
        blocks[name] = (x_train, x_valid)
        if name != "title_chars":
            frequency = x_train.getnnz(axis=0)
            term_data[name] = (vectorizer.get_feature_names_out(), frequency)
            # Constrain lexical features by number and concentration of training hosts.
            # The host-document matrix and whitelist never see the evaluated rows.
            indicators = x_train.copy()
            indicators.data[:] = 1
            host_counts = (host_document @ indicators).tocsc()
            host_support = host_counts.getnnz(axis=0)
            largest_share = host_counts.max(axis=0).toarray().ravel() / frequency
            keep = (host_support >= 5) & (largest_share <= .50)
            blocks[name + "_filtered"] = (normalize(x_train[:, keep]), normalize(x_valid[:, keep]))
            filter_report.append({"field": name, "total_terms": int(keep.size),
                                  "retained": int(keep.sum()), "dropped": int((~keep).sum())})
    return blocks, term_data, filter_report


def leading_terms(model, blocks, term_data):
    """Conditional associations in the word model; document frequency = March listings."""
    term_rows = []
    offset = blocks["structured"][0].shape[1]
    for name in ("title", "description"):
        vocabulary, frequency = term_data[name]
        coefficients = model.coef_[offset:offset + len(vocabulary)]
        offset += len(vocabulary)
        table = pd.DataFrame({"field": name, "term": vocabulary, "march_listings": frequency,
                              "coefficient_log_price": coefficients})
        enough = table[table.march_listings.ge(50)]
        term_rows.extend([enough.nsmallest(12, "coefficient_log_price"),
                          enough.nlargest(12, "coefficient_log_price")])
    return pd.concat(term_rows, ignore_index=True)


def run():
    data = stage_a_rows()
    prepared = prepare_text(data)
    if not prepared.index.equals(data.index):
        raise ValueError("Prepared text lost row alignment")
    train_index = np.flatnonzero(data.split_A.eq("train"))
    valid_index = np.flatnonzero(data.split_A.eq("valid"))
    train = data.iloc[train_index]
    splitter = GroupKFold(n_splits=5)
    partitions = [(f"march_{fold}", train_index[a], train_index[b])
                  for fold, (a, b) in enumerate(splitter.split(train, groups=train.host_id), 1)]
    partitions.append(("june", train_index, valid_index))
    validation_tables, fold_scores, filter_reports = [], [], []
    predictions = data.iloc[valid_index][["snapshot", "id", "host_id", "long_term", "host_seen",
                                         "price_num", "y"]].reset_index(drop=True)
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    for fold, fit_index, eval_index in partitions:
        holdout = data.iloc[eval_index]
        if fold != "june" and set(data.iloc[fit_index].host_id) & set(holdout.host_id):
            raise ValueError("Host overlap in March validation fold")
        blocks, term_data, filter_report = lexical_matrices(data, prepared, fit_index, eval_index)
        filter_reports.extend(dict(fold=fold, **s) for s in filter_report)
        for name, included in VARIANTS.items():
            x_train = sparse.hstack([blocks[key][0] for key in included], format="csr")
            x_valid = sparse.hstack([blocks[key][1] for key in included], format="csr")
            model = Ridge(alpha=10.0, solver="lsqr", tol=1e-5, max_iter=1500)
            model.fit(x_train, data.iloc[fit_index].y)
            if model.n_iter_[0] >= model.max_iter:
                raise RuntimeError(f"Ridge iteration budget reached for {name} {fold}")
            pred = model.predict(x_valid)
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite prediction")
            if fold == "june":
                predictions[name] = pred
                validation_tables.append(common.evaluate(holdout, pred, name, "A_valid"))
                if name == "ridge_words":
                    leading_terms(model, blocks, term_data).to_csv(out / "lexical_terms.csv", index=False)
            else:
                for group, mask in [("all", np.ones(len(holdout), dtype=bool)),
                                    ("short", holdout.long_term.eq(0).to_numpy()),
                                    ("long", holdout.long_term.eq(1).to_numpy())]:
                    metrics = common._metrics(holdout.y.to_numpy()[mask], pred[mask],
                                              holdout.price_num.to_numpy()[mask])
                    fold_scores.append(dict(fold=fold, model=name, group=group, **metrics))
        print(f"{fold} complete", flush=True)
    pd.DataFrame(fold_scores).to_csv(out / "lexical_cv.csv", index=False)
    pd.DataFrame(filter_reports).to_csv(out / "lexical_host_filter.csv", index=False)
    pd.concat(validation_tables, ignore_index=True).to_csv(out / "lexical_validation.csv", index=False)
    predictions.to_csv(out / "lexical_predictions.csv.gz", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
