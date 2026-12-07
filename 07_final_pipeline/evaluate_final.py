"""Evaluation tables for the final comparison. Usage: python -I evaluate_final.py A|B

Writes results/stage{A,B}/metrics_by_group.csv and paired_differences.csv.
All CIs: 95% percentile intervals from a host-cluster bootstrap (2,000 resamples, paired where noted).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = Path(__file__).resolve().parents[1]
stage = sys.argv[1]
out = FINAL / "results" / f"stage{stage}"
d = pd.read_csv(out / "test_predictions.csv", dtype={"id": str, "host_id": str})
y, price = d.y.to_numpy(), d.price_num.to_numpy()
long_ = d.long_term.astype(float).to_numpy() == 1
unseen = d.host_seen.astype(str).str.lower().eq("false").to_numpy()
GROUPS = {"Combined": np.ones(len(d), bool), "Long-term": long_, "Short-term": ~long_, "Unseen host": unseen}
MODELS = {"baseline": "Baseline (hier. median by tier)", "rf": "RF", "lgb": "LightGBM", "avg": "Avg(RF,LGB)",
          "rf_t": "RF + text", "lgb_t": "LightGBM + text", "avg_t": "Avg + text"}
P = {k: d[k].to_numpy() for k in MODELS}

hosts, inv = np.unique(d.host_id.to_numpy(), return_inverse=True)
H = len(hosts)
rng = np.random.default_rng(2026)
W = rng.multinomial(H, np.ones(H) / H, size=2000).astype(float)


def per_obs(p):
    e = y - p
    ae = np.abs(np.exp(p) - price)
    return {"rmse_log": e ** 2, "mae_usd": ae, "mape": ae / price * 100, "within20": (ae <= 0.2 * price) * 100.0}


def host_sums(arr, m):
    return np.bincount(inv, np.where(m, arr, 0.0), H)


def stat(sums, n, name):
    """Bootstrap distribution of a metric from per-host sums (W @ sums / W @ n)."""
    v = (W @ sums) / (W @ n)
    return np.sqrt(v) if name == "rmse_log" else v


rows, diffs = [], []
OBS = {k: per_obs(p) for k, p in P.items()}
for g, m in GROUPS.items():
    n_h = host_sums(np.ones(len(d)), m)
    for k in MODELS:
        r = {"group": g, "n": int(m.sum()), "model": MODELS[k]}
        for met in ["rmse_log", "mae_usd", "mape", "within20"]:
            tot = host_sums(OBS[k][met], m)
            point = tot.sum() / n_h.sum()
            point = np.sqrt(point) if met == "rmse_log" else point
            r[met] = point
            if met in ("rmse_log", "mae_usd"):
                lo, hi = np.percentile(stat(tot, n_h, met), [2.5, 97.5])
                r[met + "_lo"], r[met + "_hi"] = lo, hi
        rows.append(r)

PAIRS = [("avg_t", "rf_t", "Candidate: Avg+text vs RF+text"), ("rf_t", "rf", "Text effect on RF"),
         ("avg_t", "avg", "Text effect on Avg"), ("avg", "rf", "Averaging vs RF alone"),
         ("avg", "lgb", "Averaging vs LightGBM alone"), ("lgb_t", "lgb", "Text effect on LightGBM"),
         ("rf_t", "baseline", "RF+text vs baseline"), ("avg_t", "baseline", "Avg+text vs baseline")]
for g, m in GROUPS.items():
    n_h = host_sums(np.ones(len(d)), m)
    for a, b, label in PAIRS:
        r = {"group": g, "n": int(m.sum()), "comparison": label, "A": MODELS[a], "B (reference)": MODELS[b]}
        for met in ["rmse_log", "mae_usd", "mape", "within20"]:
            ta, tb = host_sums(OBS[a][met], m), host_sums(OBS[b][met], m)
            pa, pb = ta.sum() / n_h.sum(), tb.sum() / n_h.sum()
            if met == "rmse_log":
                pa, pb = np.sqrt(pa), np.sqrt(pb)
            sign = -1.0 if met == "within20" else 1.0  # positive gain = A better than reference
            boot = sign * (stat(tb, n_h, met) - stat(ta, n_h, met))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            r[met + "_gain"], r[met + "_gain_lo"], r[met + "_gain_hi"] = sign * (pb - pa), lo, hi
        r["significant_rmse"] = bool(r["rmse_log_gain_lo"] > 0 or r["rmse_log_gain_hi"] < 0)
        diffs.append(r)

M = pd.DataFrame(rows)
D = pd.DataFrame(diffs)
M.to_csv(out / "metrics_by_group.csv", index=False)
D.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 250)
print(f"=== Stage {stage}: metrics (host-bootstrap 95% CI for log RMSE) ===")
for g in GROUPS:
    s = M[M.group == g]
    print(f"\n[{g}] n={s.n.iloc[0]}")
    print(s.assign(rmse_ci=s.apply(lambda r: f"[{r.rmse_log_lo:.4f}, {r.rmse_log_hi:.4f}]", axis=1))[
        ["model", "rmse_log", "rmse_ci", "mae_usd", "mape", "within20"]].round(4).to_string(index=False))
print("\n=== Paired differences (positive = first model better), 95% CI [lo, hi] ===")
for g in ["Combined", "Long-term", "Short-term"]:
    s = D[D.group == g]
    print(f"\n[{g}]")
    for _, r in s.iterrows():
        print(f"  {r.comparison:34s} rmse {r.rmse_log_gain:+.4f} [{r.rmse_log_gain_lo:+.4f},{r.rmse_log_gain_hi:+.4f}]"
              f" | MAE {r.mae_usd_gain:+.2f} [{r.mae_usd_gain_lo:+.2f},{r.mae_usd_gain_hi:+.2f}]"
              f" {'*' if r.significant_rmse else ''}")
