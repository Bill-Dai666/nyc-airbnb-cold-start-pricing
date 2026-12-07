"""Linked listing+host groups (connected components), copied from the teammates' stage_b_folds.py logic."""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def linked_groups(train):
    listings, ul = pd.factorize(train.id.astype(str), sort=True)
    hosts, uh = pd.factorize(train.host_id.astype(str), sort=True)
    n = len(ul) + len(uh)
    g = coo_matrix((np.ones(len(train), dtype=np.uint8), (listings, hosts + len(ul))), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    return comp[listings]
