"""Group Stage B out-of-fold predictions by both listing and host.

Pass the March + June training frame to stage_b_oof_splits(train).
Returned index arrays are positional, for use with train.iloc[fit] and train.iloc[held].
Running this file writes a fold audit using only identifiers and split labels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold


HERE = Path(__file__).resolve().parent


def _linked_groups(train):
    if "split_B" in train and not train.split_B.eq("train").all():
        raise ValueError("Expected only Stage B training rows")
    if train[["id", "host_id"]].isna().any().any():
        raise ValueError("Listing and host IDs must be present")
    if train.duplicated(["snapshot", "id"]).any():
        raise ValueError("Expected one record per snapshot and listing")
    listings, unique_listings = pd.factorize(train.id.astype(str), sort=True)
    hosts, unique_hosts = pd.factorize(train.host_id.astype(str), sort=True)
    # Transitive links matter: a host can share different listings with several other hosts.
    n = len(unique_listings) + len(unique_hosts)
    graph = coo_matrix((np.ones(len(train), dtype=np.uint8),
                        (listings, hosts + len(unique_listings))), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    return component[listings]


def stage_b_oof_splits(train, n_splits=5):
    """Return GroupKFold position pairs, keeping connected listings and hosts together."""
    groups = _linked_groups(train)
    return list(GroupKFold(n_splits=n_splits).split(train, groups=groups))


def run():
    source = HERE.parent / "data" / "clean_all.csv"
    columns = ["snapshot", "id", "host_id", "split_B"]
    rows = pd.read_csv(source, usecols=columns, dtype={"id": str, "host_id": str})
    train = rows[rows.split_B.eq("train")].reset_index(drop=True)
    test_ids = rows.loc[rows.split_B.eq("test"), "id"]
    if set(train.id) & set(test_ids):
        raise ValueError("The external test overlaps training listings")
    schemes = {
        "host_only": list(GroupKFold(5).split(train, groups=train.host_id)),
        "linked_host_and_listing": stage_b_oof_splits(train),
    }
    audit = []
    for scheme, folds in schemes.items():
        held_out = np.zeros(len(train), dtype=int)
        for fold, (fit, held) in enumerate(folds, start=1):
            held_out[held] += 1
            host_overlap = len(set(train.host_id.iloc[fit]) & set(train.host_id.iloc[held]))
            listing_overlap = len(set(train.id.iloc[fit]) & set(train.id.iloc[held]))
            if host_overlap or (scheme == "linked_host_and_listing" and listing_overlap):
                raise ValueError(f"Unexpected cross-fold overlap in {scheme} fold {fold}")
            audit.append(dict(scheme=scheme, fold=fold, fit_rows=len(fit), held_rows=len(held),
                              host_overlap=host_overlap, listing_overlap=listing_overlap))
        if not (held_out == 1).all():
            raise ValueError("Every Stage B training row needs exactly one held-out prediction")
    result = pd.DataFrame(audit)
    result.to_csv(HERE / "outputs" / "stage_b_fold_audit.csv", index=False)
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))
