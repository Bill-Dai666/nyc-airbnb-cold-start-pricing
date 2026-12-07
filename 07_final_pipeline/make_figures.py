"""Final figure and tables. Usage: python -I make_figures.py [results_dir] [out_dir]"""
import sys, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures")
os.makedirs(O, exist_ok=True)
GROUPS = ["Combined", "Long-term", "Short-term"]
MODELS = {"RF + text": "#257de0", "Avg + text": "#f47230"}
STAGES = {"A": "June validation (Stage A)", "B": "September test (Stage B)"}
INK, MUTED = "#191919", "#666666"

m = {s: pd.read_csv(f"{R}/stage{s}/metrics_by_group.csv") for s in "AB"}
p = {s: pd.read_csv(f"{R}/stage{s}/paired_differences.csv") for s in "AB"}

# Figure 1: log RMSE with host-cluster CIs, two candidates x three categories x two stages
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, s in zip(axes, "AB"):
    for j, (mod, col) in enumerate(MODELS.items()):
        for i, g in enumerate(GROUPS):
            r = m[s][(m[s].group == g) & (m[s].model == mod)].iloc[0]
            x = i + (j - 0.5) * 0.22
            ax.errorbar(x, r.rmse_log, yerr=[[r.rmse_log - r.rmse_log_lo], [r.rmse_log_hi - r.rmse_log]],
                        fmt="o", color=col, ms=8, mec="white", mew=1.5, capsize=0, lw=2,
                        label=mod if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{g}\n(n={int(m[s][(m[s].group==g)].n.iloc[0])})" for g in GROUPS], color=INK)
    ax.set_title(STAGES[s], loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#cccccc"); ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel("Log RMSE (lower is better), 95% host-cluster CI", color=MUTED)
axes[0].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(f"{O}/fig1_rmse_by_category.png", dpi=200); plt.close(fig)

# Figure 2: paired difference (Avg+text vs RF+text), positive = Avg+text better
fig, ax = plt.subplots(figsize=(7.5, 4.3))
k = 0
for s in "AB":
    for g in GROUPS:
        r = p[s][(p[s].group == g) & (p[s].comparison == "Candidate: Avg+text vs RF+text")].iloc[0]
        sig = r.rmse_log_gain_lo > 0
        ax.errorbar(r.rmse_log_gain, k, xerr=[[r.rmse_log_gain - r.rmse_log_gain_lo], [r.rmse_log_gain_hi - r.rmse_log_gain]],
                    fmt="o", color="#257de0" if s == "A" else "#f47230", ms=8, mec="white", mew=1.5, lw=2,
                    label=STAGES[s] if g == "Combined" else None)
        ax.text(0.0285, k, ("significant" if sig else "n.s."), va="center", color=INK if sig else MUTED, fontsize=9)
        k += 1
    k += 0.5
ax.axvline(0, color="#999999", lw=1)
labels = [f"{g}" for s in "AB" for g in GROUPS]
ypos = [i + (0.5 if i >= 3 else 0) for i in range(6)]
ax.set_yticks(ypos); ax.set_yticklabels(labels, color=INK); ax.invert_yaxis()
ax.set_xlim(-0.02, 0.036)
ax.set_xlabel("Log RMSE gain of Avg + text over RF + text (right = Avg + text better)", color=MUTED)
ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); fig.savefig(f"{O}/fig2_paired_difference.png", dpi=200); plt.close(fig)

# Tables (CSV)
rows = []
for s in "AB":
    for g in GROUPS:
        for mod in ["Baseline (hier. median by tier)", "RF", "LightGBM", "Avg(RF,LGB)", "RF + text", "LightGBM + text", "Avg + text"]:
            r = m[s][(m[s].group == g) & (m[s].model == mod)].iloc[0]
            rows.append(dict(stage=STAGES[s], group=g, n=int(r.n), model=mod, rmse_log=round(r.rmse_log, 4),
                             ci=f"[{r.rmse_log_lo:.4f}, {r.rmse_log_hi:.4f}]", mae_usd=round(r.mae_usd, 1),
                             mape_pct=round(r.mape, 1), within20_pct=round(r.within20, 1)))
pd.DataFrame(rows).to_csv(f"{O}/table_main_results.csv", index=False)
q = pd.concat([p["A"].assign(stage="A"), p["B"].assign(stage="B")])
q.to_csv(f"{O}/table_paired_differences.csv", index=False)
print("done")
