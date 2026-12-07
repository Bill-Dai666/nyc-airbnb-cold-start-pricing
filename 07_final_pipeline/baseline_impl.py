import numpy as np, pandas as pd
MIN_N = 10
def hier_predict(train, test, levels, by_tier):
    """levels: list of key-column lists from most to least specific (last may be [])."""
    pred = np.full(len(test), np.nan); level_used = np.zeros(len(test), int)
    for li, keys in enumerate(levels, 1):
        k = (keys + ["long_term"]) if by_tier else list(keys)
        todo = np.isnan(pred)
        if not todo.any(): break
        if k:
            g = train.groupby(k)["y"].agg(["median", "size"]).reset_index()
            g = g[g["size"] >= MIN_N]
            m = test.loc[todo, k].merge(g, on=k, how="left")
            ok = m["median"].notna().to_numpy()
            idx = np.flatnonzero(todo)[ok]
            pred[idx] = m["median"].to_numpy()[ok]; level_used[idx] = li
        else:
            pred[todo] = train["y"].median(); level_used[todo] = li
    assert not np.isnan(pred).any()
    return pred, level_used
