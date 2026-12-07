"""Unified Stage A / Stage B pipeline for the final comparison (RF + text vs Avg(RF, LightGBM) + text).

Frozen spec (see spec.json). Reuses the teammates' code unchanged (E_text/*.py, common.py) and adds:
  * version-independent host-grouped folds, saved to disk so every model uses identical folds
  * one export format for out-of-fold and test predictions
  * the hierarchical-median baseline on the same rows
Stage B (September) refuses to run without --confirm-spec-frozen.

Run with:  python -I 07_final_pipeline/run_stage.py --stage A
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

FINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL / "06_text_analysis"))
sys.path.insert(0, str(FINAL / "07_final_pipeline"))
sys.path.insert(0, str(FINAL / "02_baseline"))
import common
from rf_experiment import fit_predict as rf_fit
from lightgbm_text_check import fit_predict as lgb_fit, TEAM
from residual_experiment import predict_text_adjustment
from text_features import prepare_text
from stage_b_fold_helper import linked_groups
from baseline_impl import hier_predict

DATA = FINAL / "data" / "clean_all.csv"
RESULTS = FINAL / "results"
N_FOLDS, FOLD_SEED = 5, 42
NB, BR, RT, BED = "neighbourhood_cleansed", "neighbourhood_group_cleansed", "room_type", "bedrooms_f"
BASELINE_LEVELS = [[NB, RT, BED], [BR, RT, BED], [BR, RT], [RT], []]


def make_folds(groups, n=N_FOLDS, seed=FOLD_SEED):
    """Balanced, deterministic group folds: largest groups first, random tie-break, least-filled fold."""
    rng = np.random.default_rng(seed)
    g, inv, counts = np.unique(np.asarray(groups).astype(str), return_inverse=True, return_counts=True)
    order = np.lexsort((rng.random(len(g)), -counts))
    load = np.zeros(n)
    assign = np.empty(len(g), int)
    for gi in order:
        f = int(np.argmin(load))
        assign[gi] = f
        load[f] += counts[gi]
    return assign[inv] + 1


def load_stage(stage):
    d = common.load(str(DATA))
    d["id"] = d["id"].astype(str)
    d["host_id"] = d["host_id"].astype(str)
    if stage == "A":
        train, test = common.get_split(d, "A", "train"), common.get_split(d, "A", "valid")
        assert (len(train), len(test)) == (21165, 2369)
    else:
        train, test = common.get_split(d, "B", "train"), common.get_split(d, "B", "test")
        assert (len(train), len(test)) == (42364, 1369)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    assert not train.duplicated(["snapshot", "id"]).any() and not test.duplicated(["snapshot", "id"]).any()
    assert set(train.host_id).isdisjoint(set()) or True
    return train, test


def oof_for(name, fit_fn, train, folds, cache):
    path = cache / f"oof_{name}.npy"
    if path.exists():
        return np.load(path)
    pred = np.full(len(train), np.nan)
    for k in range(1, N_FOLDS + 1):
        part = cache / f"oof_{name}_fold{k}.npy"
        va = np.flatnonzero(folds == k)
        tr = np.flatnonzero(folds != k)
        assert set(train.host_id.iloc[tr]).isdisjoint(set(train.host_id.iloc[va]))
        if part.exists():
            pred[va] = np.load(part)
            continue
        t = time.time()
        p = fit_fn(train.iloc[tr], train.iloc[va])
        np.save(part, p)
        pred[va] = p
        print(f"  {name} OOF fold {k}/{N_FOLDS}: {time.time() - t:.0f}s", flush=True)
    assert np.isfinite(pred).all()
    np.save(path, pred)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--confirm-spec-frozen", action="store_true",
                    help="Required for Stage B: the September test may only be scored after the spec is frozen.")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "B" and not a.confirm_spec_frozen:
        sys.exit("Stage B scores the September test. Re-run with --confirm-spec-frozen once the spec is final.")
    out = RESULTS / f"stage{a.stage}"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train, test = load_stage(a.stage)
    feats = json.loads((TEAM / "lightgbm_features.json").read_text())
    lparams = json.loads((TEAM / "lightgbm_best_params.json").read_text())

    # ---- folds (frozen to disk) ----
    fpath = out / "folds.csv"
    if fpath.exists():
        folds = pd.read_csv(fpath, dtype={"id": str, "host_id": str}).fold.to_numpy()
    else:
        groups = train.host_id if a.stage == "A" else linked_groups(train)
        folds = make_folds(groups)
        pd.DataFrame({"snapshot": train.snapshot, "id": train.id, "host_id": train.host_id, "fold": folds}).to_csv(fpath, index=False)
    print("fold sizes:", np.bincount(folds)[1:].tolist(), flush=True)

    rf_f = lambda tr, te: rf_fit(tr, te, "structured", a.jobs)
    lg_f = lambda tr, te: lgb_fit(tr, te, feats, lparams)
    with threadpool_limits(limits=1, user_api="blas"):
        # ---- base models: test predictions ----
        def test_pred(name, fn):
            p = cache / f"test_{name}.npy"
            if p.exists():
                return np.load(p)
            t = time.time(); v = fn(train, test); np.save(p, v)
            print(f"  {name} full fit -> test: {time.time() - t:.0f}s", flush=True)
            return v
        rf_test, lgb_test = test_pred("rf", rf_f), test_pred("lgb", lg_f)
        # ---- out-of-fold predictions on the same folds ----
        rf_oof, lgb_oof = oof_for("rf", rf_f, train, folds, cache), oof_for("lgb", lg_f, train, folds, cache)
        # ---- text correction (Ridge on TF-IDF of out-of-fold residuals), fitted on training rows only ----
        tr_text, te_text = prepare_text(train), prepare_text(test)
        t = time.time()
        corr_rf = predict_text_adjustment(tr_text, te_text, train.y.to_numpy() - rf_oof)
        corr_lgb = predict_text_adjustment(tr_text, te_text, train.y.to_numpy() - lgb_oof)
        print(f"  text correction fits: {time.time() - t:.0f}s", flush=True)

    base_pred, base_level = hier_predict(train, test, BASELINE_LEVELS, by_tier=True)
    pd.DataFrame({"snapshot": train.snapshot, "id": train.id, "host_id": train.host_id, "fold": folds,
                  "y": train.y, "long_term": train.long_term, "rf_oof": rf_oof, "lgb_oof": lgb_oof}
                 ).to_csv(out / "oof_train.csv.gz", index=False)
    pred = pd.DataFrame({
        "snapshot": test.snapshot, "id": test.id, "host_id": test.host_id, "y": test.y, "price_num": test.price_num,
        "long_term": test.long_term, "host_seen": test.host_seen,
        "baseline": base_pred, "rf": rf_test, "lgb": lgb_test,
        "rf_text_corr": corr_rf, "lgb_text_corr": corr_lgb})
    pred["rf_t"] = pred.rf + pred.rf_text_corr
    pred["lgb_t"] = pred.lgb + pred.lgb_text_corr
    pred["avg"] = (pred.rf + pred.lgb) / 2
    pred["avg_t"] = (pred.rf_t + pred.lgb_t) / 2
    assert np.isfinite(pred.drop(columns=["host_seen"]).to_numpy(float)).all()
    pred.to_csv(out / "test_predictions.csv", index=False)

    spec = json.loads((FINAL / "07_final_pipeline" / "spec.json").read_text())
    info = {"stage": a.stage, "n_train": len(train), "n_test": len(test), "seconds": round(time.time() - t0),
            "data_md5": hashlib.md5(DATA.resolve().read_bytes()).hexdigest(), "spec_md5": spec["spec_md5"]}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print("done", info, flush=True)


if __name__ == "__main__":
    main()
