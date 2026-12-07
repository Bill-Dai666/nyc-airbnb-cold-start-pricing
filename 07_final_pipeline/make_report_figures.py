"""All figures for the written report. Usage: python -I make_report_figures.py [project_root]
Needs: data/clean_all.csv, results/, 02-05 result files, optional raw snapshot for the missing-value plot."""
import sys, os, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "report_figs"; OUT.mkdir(exist_ok=True)
REF = Path(os.environ.get("REF_ROOT", str(ROOT / "team_results")))   # teammate result files
RAW = Path(os.environ.get("RAW_MARCH", str(ROOT / "raw" / "26_3_1.csv")))
BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlecolor": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100})
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig); print("saved", name)

d = pd.read_csv(ROOT / "data" / "clean_all.csv", low_memory=False)
d["tier"] = np.where(d.long_term.astype(float) == 1, "Long-term", "Short-term")
mar = d[d.snapshot.astype(str).str.contains("3")] if d.snapshot.dtype == object else d
snaps = sorted(d.snapshot.unique()); lab = {s: {"26_3": "March", "26_6": "June", "26_9": "September"}.get(str(s), str(s)) for s in snaps}
mar = d[d.snapshot == snaps[0]]

# 2.1 listing density and mean price map
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
h = ax[0].hexbin(mar.longitude, mar.latitude, gridsize=60, bins="log", cmap="Blues", mincnt=1); fig.colorbar(h, ax=ax[0], label="log10(listings)")
h2 = ax[1].hexbin(mar.longitude, mar.latitude, C=mar.y, gridsize=60, reduce_C_function=np.mean, cmap="YlOrRd", mincnt=3); fig.colorbar(h2, ax=ax[1], label="mean ln(price)")
for a, t in zip(ax, ["Listing density (March)", "Mean log price (March)"]):
    a.set_title(t); a.set_xlabel("Longitude"); a.set_ylabel("Latitude"); a.set_aspect(1 / np.cos(np.radians(40.7))); a.grid(False)
save(fig, "extra_listing_map")

# 2.2 price distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for t, c in [("Long-term", BLUE), ("Short-term", ORANGE)]:
    ax[0].hist(d[d.tier == t].y, bins=60, alpha=0.65, color=c, label=t, density=True)
ax[0].set_xlabel("ln(price)"); ax[0].set_ylabel("Density"); ax[0].set_title("Log price by rental length"); ax[0].legend(frameon=False)
bp = ax[1].boxplot([d[d.tier == t].price_num for t in ["Long-term", "Short-term"]], tick_labels=["Long-term", "Short-term"], showfliers=False, patch_artist=True, widths=0.5)
for p_, c in zip(bp["boxes"], [BLUE, ORANGE]): p_.set_facecolor(c); p_.set_alpha(0.6)
ax[1].set_ylabel("Nightly price ($)"); ax[1].set_title("Price in dollars (outliers hidden)")
save(fig, "fig_2_1_price_distribution")

# 2.3 by borough and room type
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, col, t in [(ax[0], "neighbourhood_group_cleansed", "Median price by borough"), (ax[1], "room_type", "Median price by room type")]:
    g = d.groupby(col).price_num.agg(["median", "count"]).sort_values("median")
    a.barh(g.index, g["median"], color=BLUE, height=0.6)
    for i, (m, n) in enumerate(zip(g["median"], g["count"])): a.text(m + 2, i, f"${m:.0f} (n={n:,})", va="center", fontsize=8, color=MUTED)
    a.set_title(t); a.set_xlabel("Median nightly price ($)"); a.set_xlim(0, g["median"].max() * 1.35); a.grid(axis="y", visible=False)
save(fig, "extra_price_by_borough_room")

# 2.4 word clouds by price quartile (descriptions, bigrams)
from wordcloud import WordCloud
txt = mar[mar.non_english.astype(float) == 0].copy(); txt["q"] = pd.qcut(txt.price_num, 4, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4 (most expensive)"])
stop = list(ENGLISH_STOP_WORDS) + ["br", "apartment", "bedroom", "new", "york", "nyc", "stay", "home", "room", "just", "will", "enjoy", "located", "minutes", "walk", "away", "block", "blocks"]
cv = CountVectorizer(ngram_range=(2, 2), stop_words=stop, min_df=15, max_features=6000); Xall = cv.fit_transform(txt.desc_clean.fillna("")); terms = cv.get_feature_names_out()
share = np.vstack([np.asarray(Xall[(txt.q == q).values].sum(0)).ravel() / (txt.q == q).sum() for q in txt.q.cat.categories])   # mentions per listing, by quartile
fig, axs = plt.subplots(2, 2, figsize=(11, 6.5))
for k, (a, q) in enumerate(zip(axs.ravel(), txt.q.cat.categories)):
    others = np.delete(share, k, axis=0).mean(0); lift = (share[k] + 1e-4) / (others + 1e-4)
    score = np.where(lift > 1, share[k] * np.sqrt(lift), 0); f = {t: v for t, v in zip(terms, score) if v > 0}
    w = WordCloud(width=700, height=330, background_color="white", colormap="Blues" if k < 2 else "Oranges", prefer_horizontal=0.95).generate_from_frequencies(f)
    a.imshow(w, interpolation="bilinear"); a.axis("off"); a.set_title(q + ": phrases over-represented in this price group", fontsize=9.5)
save(fig, "fig_2_3_wordclouds_by_price")

# 2.5 long/short mix and prices per snapshot
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
s = d.groupby("snapshot").long_term.apply(lambda x: (x.astype(float) == 1).mean() * 100).reindex(snaps)
ax[0].bar([lab[x] for x in snaps], s, color=BLUE, width=0.55)
for i, v in enumerate(s): ax[0].text(i, v + 0.8, f"{v:.1f}%", ha="center", color=INK)
ax[0].set_ylim(0, 100); ax[0].set_ylabel("Share of listings (%)"); ax[0].set_title("Long-term share by snapshot"); ax[0].grid(axis="x", visible=False)
m = d.groupby(["snapshot", "tier"]).price_num.median().unstack().reindex(snaps); x = np.arange(len(snaps))
ax[1].bar(x - 0.18, m["Long-term"], 0.36, color=BLUE, label="Long-term"); ax[1].bar(x + 0.18, m["Short-term"], 0.36, color=ORANGE, label="Short-term")
ax[1].set_xticks(x); ax[1].set_xticklabels([lab[v] for v in snaps]); ax[1].set_ylabel("Median price ($)"); ax[1].set_title("Median price by rental length"); ax[1].legend(frameon=False); ax[1].grid(axis="x", visible=False)
save(fig, "fig_2_4_rental_length_mix")

# 2.6 new listings, host seen
nj = d[d.split_A == "valid"]; ns = d[d.split_B == "test"]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, df_, t in [(ax[0], nj, "June new listings (Stage A)"), (ax[1], ns, "September new listings (Stage B)")]:
    c = df_.groupby(["tier", "host_seen"]).size().unstack(fill_value=0)
    c = c.rename(columns={True: "Known host", False: "Unseen host", 1: "Known host", 0: "Unseen host"})
    c = c[[x for x in ["Known host", "Unseen host"] if x in c.columns]]
    left = np.zeros(len(c))
    for col, colr in zip(c.columns, [BLUE, ORANGE]):
        a.barh(c.index, c[col], left=left, color=colr, label=col, height=0.55, edgecolor="white", linewidth=2)
        for i, (l, v) in enumerate(zip(left, c[col])): a.text(l + v / 2, i, f"{v:,}", ha="center", va="center", color="white", fontsize=9)
        left += c[col].values
    a.set_title(t); a.set_xlabel("Number of new listings"); a.grid(axis="y", visible=False); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "extra_new_listings")

# 3.1 cleaning funnel
rep = json.load(open(ROOT / "01_data_cleaning" / "cleaning_report.json"))["steps"]
fig, ax = plt.subplots(figsize=(10, 4.2)); stages = ["raw", "priced", "in_range", "final"]; names = ["Raw", "With price", "Price in range", "Final"]
x = np.arange(4)
for i, (k, c) in enumerate(zip(["26_3", "26_6", "26_9"], [BLUE, ORANGE, AQUA])):
    v = [rep[k][s] for s in stages]; ax.bar(x + (i - 1) * 0.27, v, 0.25, color=c, label=["March", "June", "September"][i])
    for xi, vi in zip(x + (i - 1) * 0.27, v): ax.text(xi, vi + 400, f"{vi/1000:.1f}k", ha="center", fontsize=7.5, color=MUTED)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Listings"); ax.set_title("Rows kept at each cleaning step"); ax.legend(frameon=False); ax.grid(axis="x", visible=False)
save(fig, "extra_cleaning_funnel")

# 3.2 missing values in the raw March snapshot
if RAW.exists():
    raw = pd.read_csv(RAW, low_memory=False); mv = (raw.isna().mean() * 100).sort_values(ascending=False).head(25)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(mv.index, mv.values, color=[ORANGE if v > 33 else BLUE for v in mv.values], height=0.65)
    ax.axvline(33.3, color=MUTED, lw=1, ls="--"); ax.text(34, 1, "one third", color=MUTED, fontsize=8)
    ax.set_xlabel("Missing values (%)"); ax.set_title("Raw March snapshot: 25 columns with most missing values"); ax.grid(axis="y", visible=False)
    save(fig, "fig_A_2_missing_values")

# 3.3 amenities
am = [c for c in d.columns if c.startswith("amen_")]; fr = (d[am].astype(float).mean() * 100).sort_values(ascending=False).head(20)[::-1]
fig, ax = plt.subplots(figsize=(8, 5.5)); ax.barh([c.replace("amen_", "").replace("_", " ") for c in fr.index], fr.values, color=BLUE, height=0.65)
ax.set_xlabel("Share of listings with the amenity (%)"); ax.set_title("20 most common amenities"); ax.grid(axis="y", visible=False)
save(fig, "extra_amenities")

# 3.4 amenity count vs price, bedrooms vs price
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
g = mar.assign(b=mar.bedrooms_f.clip(upper=5)).groupby("b").y.mean(); ax[0].plot(g.index, g.values, "o-", color=BLUE, lw=2, ms=7, mec="white"); ax[0].set_xlabel("Bedrooms (5 = 5 or more)"); ax[0].set_ylabel("Mean ln(price)"); ax[0].set_title("Price rises with size")
g = mar.assign(b=pd.cut(mar.n_amenities, [-1, 10, 20, 30, 40, 50, 60, 80, 200])).groupby("b", observed=True).y.mean(); ax[1].plot(range(len(g)), g.values, "o-", color=ORANGE, lw=2, ms=7, mec="white")
ax[1].set_xticks(range(len(g))); ax[1].set_xticklabels([str(i) for i in g.index], rotation=30, fontsize=8); ax[1].set_xlabel("Number of amenities"); ax[1].set_ylabel("Mean ln(price)"); ax[1].set_title("Price rises with amenity count")
save(fig, "extra_size_amenity_price")

# 4.1 evaluation design diagram
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
def box(x, y, w, h, t, c, tc="white"): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="white")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=tc, fontsize=9.5)
ax.text(0, 3.15, "Stage A: validation and model selection", color=INK, fontsize=10, weight="bold")
box(0, 2.1, 3.2, 0.8, "Train: March\n21,165 listings", BLUE); box(3.6, 2.1, 1.2, 0.8, "June\nvalidate", ORANGE); ax.text(5.1, 2.5, "2,369 new listings: 1,854 long-term, 515 short-term", va="center", color=MUTED, fontsize=9)
ax.text(0, 1.75, "Stage B: final test (scored once)", color=INK, fontsize=10, weight="bold")
box(0, 0.7, 3.2, 0.8, "Train: March", BLUE); box(3.25, 0.7, 3.2, 0.8, "Train: June", "#5aa3ef"); box(6.9, 0.7, 1.4, 0.8, "September\ntest", ORANGE); ax.text(8.45, 1.1, "1,369 new listings:\n1,026 long, 343 short", va="center", color=MUTED, fontsize=9)
ax.text(0, 0.25, "Train 42,364 listings. New listings only are scored, so the task is cold start.", color=MUTED, fontsize=9)
fig.savefig(OUT / "fig_4_1_design.png", dpi=200, bbox_inches="tight"); plt.close(fig); print("saved fig_4_1_design")

# result tables
R = {s: pd.read_csv(ROOT / "results" / f"stage{s}" / "metrics_by_group.csv") for s in "AB"}
P = {s: pd.read_csv(ROOT / "results" / f"stage{s}" / "paired_differences.csv") for s in "AB"}
T = {s: pd.read_csv(ROOT / "results" / f"stage{s}" / "test_predictions.csv", dtype={"id": str, "host_id": str}) for s in "AB"}

# 4.2 model comparison, both stages, combined
order = ["Baseline (hier. median by tier)", "RF", "LightGBM", "Avg(RF,LGB)", "RF + text", "LightGBM + text", "Avg + text"]
short = ["Baseline", "RF", "LightGBM", "Avg", "RF\n+ text", "LightGBM\n+ text", "Avg\n+ text"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, s_, t in zip(ax, "AB", ["June validation (Stage A)", "September test (Stage B)"]):
    c = R[s_][R[s_].group == "Combined"].set_index("model").loc[order]
    cols = [GREY] + [BLUE] * 3 + [ORANGE] * 3; y = np.arange(7)[::-1]
    a.hlines(y, 0.38, c.rmse_log, color=GRID, lw=1.5); a.scatter(c.rmse_log, y, s=70, color=cols, edgecolor="white", linewidth=1.5, zorder=3)
    for yi, v in zip(y, c.rmse_log): a.text(v + 0.004, yi, f"{v:.4f}", va="center", fontsize=8.5, color=INK)
    a.set_yticks(y); a.set_yticklabels([x.replace("\n", " ") for x in short]); a.set_title(t); a.set_xlim(0.38, 0.57); a.grid(axis="y", visible=False); a.set_xlabel("Combined log RMSE (lower is better)")
save(fig, "fig_4_4_model_comparison")

# 4.3 forward addition curves (all three models in the same order; RF rerun by rf_forward_order.py)
rf = pd.read_csv(REF / "RF_results" / "rf_forward_addition_common_order.csv"); rd = pd.read_csv(REF / "Ridge" / "ridge_results" / "ridge_forward_overall.csv")
lg = pd.read_csv(REF / "LightGBM" / "lightgbm_results" / "lightgbm_feature_analysis.csv"); lg = lg[lg.experiment == "Forward"]
grp = ["size", "type", "location", "amenities", "rental_length"]
nice = {"size": "size", "type": "type", "location": "location", "amenities": "amenities", "rental_length": "rental length"}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(range(5), rd[rd.added_group.isin(grp)].set_index("added_group").loc[grp].rmse_log, "o-", color=GREY, lw=2, ms=7, mec="white", label="Ridge")
ax.plot(range(5), lg.set_index("feature_group").loc[grp].rmse_log, "o-", color=ORANGE, lw=2, ms=7, mec="white", label="LightGBM")
ax.plot(range(5), rf.set_index("Added Group").loc[grp, "Log RMSE"], "o-", color=BLUE, lw=2, ms=7, mec="white", label="Random forest")
ax.set_xticks(range(5)); ax.set_xticklabels(["+ " + nice[g] for g in grp], fontsize=8.5); ax.set_ylabel("June log RMSE"); ax.legend(frameon=False)
fig.suptitle("Forward addition of feature groups", x=0.01, ha="left", color=INK, fontsize=11)
save(fig, "fig_A_3_forward_addition")

# 4.4 feature importance and group composition
fi = pd.read_csv(REF / "RF_results" / "rf_feature_importance.csv"); fi["name"] = fi.Feature.str.replace(r"^(cat|num|binary)__", "", regex=True)
def grp_of(n):
    if n.startswith("amen_") or n == "n_amenities": return "Amenities"
    if n.startswith(("room_type", "property_type")): return "Type"
    if n.startswith(("neighbourhood", "latitude", "longitude", "dist_center")): return "Location"
    if n.startswith(("minimum_nights", "maximum_nights", "min_nights_tier", "long_term")): return "Rental length"
    return "Size"
fi["group"] = fi.name.map(grp_of)
lgf = json.load(open(REF / "LightGBM" / "lightgbm_results" / "lightgbm_features.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
top = fi.head(15)[::-1]; ax[0].barh([n.replace("_", " ") for n in top.name], top.Importance, color=BLUE, height=0.65); ax[0].set_title("Random forest: top 15 features"); ax[0].set_xlabel("Importance"); ax[0].grid(axis="y", visible=False)
gs = fi.groupby("group").Importance.sum().sort_values(ascending=False); cc = [BLUE, ORANGE, AQUA, YELLOW, MAG]
wedges, _, autot = ax[1].pie(gs.values, labels=gs.index, colors=cc, autopct="%1.0f%%", startangle=90, counterclock=False, wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2), textprops=dict(color=INK, fontsize=9), pctdistance=0.78)
for t in autot: t.set_color("white"); t.set_fontsize(8.5)
ax[1].set_title("Importance by feature group"); ax[1].grid(False)
save(fig, "fig_4_2_feature_importance")

# 4.5 text terms
lt = pd.read_csv(REF / "E_text" / "outputs" / "lexical_terms.csv"); lt["label"] = lt.field.str[:5] + ": " + lt.term
lt = lt[lt.march_listings >= 50]; sel = pd.concat([lt.nsmallest(10, "coefficient_log_price"), lt.nlargest(10, "coefficient_log_price")]).sort_values("coefficient_log_price")
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(sel.label, sel.coefficient_log_price, color=[ORANGE if v < 0 else BLUE for v in sel.coefficient_log_price], height=0.65)
ax.axvline(0, color=MUTED, lw=1); ax.set_xlabel("Association with ln(price), other attributes held fixed"); ax.set_title("Words linked to lower and higher prices (March)"); ax.grid(axis="y", visible=False)
save(fig, "fig_4_3_text_terms")

# 4.6 text gain by theme (June, RF)
th = pd.read_csv(REF / "E_text" / "outputs" / "text_theme_errors.csv"); th = th[th.model == "rf_residual_text"].sort_values("rmse_gain")
fig, ax = plt.subplots(figsize=(8, 5.2)); y = np.arange(len(th)); ax.errorbar(th.rmse_gain, y, xerr=[th.rmse_gain - th.rmse_gain_lo, th.rmse_gain_hi - th.rmse_gain], fmt="o", color=BLUE, ms=7, mec="white", lw=2)
ax.set_yticks(y); ax.set_yticklabels([t.replace("_", " ") + f" (n={n})" for t, n in zip(th.theme, th.n)], fontsize=8.5); ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel("Log RMSE gain from text, RF, June (right = text helps)"); ax.set_title("Where the text correction helps: listings mentioning each theme"); ax.grid(axis="y", visible=False)
save(fig, "extra_text_themes")

# 4.7 main figures (re-draw from results)
GR = ["Combined", "Long-term", "Short-term"]; MOD = {"RF + text": BLUE, "Avg + text": ORANGE}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for a, s, t in zip(axs, "AB", ["June validation (Stage A)", "September test (Stage B)"]):
    for j, (mod, col) in enumerate(MOD.items()):
        for i, g in enumerate(GR):
            r = R[s][(R[s].group == g) & (R[s].model == mod)].iloc[0]
            a.errorbar(i + (j - 0.5) * 0.22, r.rmse_log, yerr=[[r.rmse_log - r.rmse_log_lo], [r.rmse_log_hi - r.rmse_log]], fmt="o", color=col, ms=8, mec="white", mew=1.5, lw=2, label=mod if i == 0 else None)
    a.set_xticks(range(3)); a.set_xticklabels([f"{g}\n(n={int(R[s][R[s].group == g].n.iloc[0])})" for g in GR]); a.set_title(t); a.grid(axis="x", visible=False)
axs[0].set_ylabel("Log RMSE, 95% host-cluster CI"); axs[0].legend(frameon=False, loc="upper left")
save(fig, "fig_4_5_candidates_by_category")
fig, ax = plt.subplots(figsize=(7.5, 4.3)); k = 0; ys = []; ls = []
for s, c in [("A", BLUE), ("B", ORANGE)]:
    for g in GR:
        r = P[s][(P[s].group == g) & (P[s].comparison == "Candidate: Avg+text vs RF+text")].iloc[0]
        ax.errorbar(r.rmse_log_gain, k, xerr=[[r.rmse_log_gain - r.rmse_log_gain_lo], [r.rmse_log_gain_hi - r.rmse_log_gain]], fmt="o", color=c, ms=8, mec="white", mew=1.5, lw=2, label=("June" if s == "A" else "September") if g == "Combined" else None)
        ax.text(0.0285, k, "significant" if r.rmse_log_gain_lo > 0 else "n.s.", va="center", color=INK if r.rmse_log_gain_lo > 0 else MUTED, fontsize=9); ys.append(k); ls.append(g); k += 1
    k += 0.5
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(ys); ax.set_yticklabels(ls); ax.invert_yaxis(); ax.set_xlim(-0.02, 0.036); ax.grid(axis="y", visible=False)
ax.set_xlabel("Log RMSE gain of Avg + text over RF + text (right = Avg + text better)"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
save(fig, "fig_4_6_paired_difference")

# error analysis on September (Avg + text vs baseline)
s_ = T["B"].merge(d[["snapshot", "id", "neighbourhood_group_cleansed", "room_type"]].assign(id=lambda x: x.id.astype(str)), on=["snapshot", "id"], how="left")
s_["tier"] = np.where(s_.long_term.astype(float) == 1, "Long-term", "Short-term")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
for a, t, c in [(ax[0], "Long-term", BLUE), (ax[1], "Short-term", ORANGE)]:
    z = s_[s_.tier == t]; a.scatter(np.exp(z.y), np.exp(z.avg_t), s=10, alpha=0.5, color=c, edgecolor="none"); lim = [20, 1500]; a.plot(lim, lim, color=MUTED, lw=1)
    a.set_xscale("log"); a.set_yscale("log"); a.set_title(f"{t} (n={len(z)})"); a.set_xlabel("Actual price ($)"); a.set_xlim(lim); a.set_ylim(lim)
ax[0].set_ylabel("Predicted price ($), Avg + text")
save(fig, "fig_A_4_pred_vs_actual")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for t, c in [("Long-term", BLUE), ("Short-term", ORANGE)]:
    z = s_[s_.tier == t]; ax[0].hist(z.y - z.avg_t, bins=50, alpha=0.65, color=c, density=True, label=f"{t} (bias {np.mean(z.y - z.avg_t):+.3f})")
ax[0].axvline(0, color=MUTED, lw=1); ax[0].set_xlabel("Residual: actual minus predicted, ln(price)"); ax[0].set_ylabel("Density"); ax[0].set_title("September residuals, Avg + text"); ax[0].legend(frameon=False)
s_["band"] = pd.qcut(s_.price_num, 5, labels=["Lowest 20%", "20-40%", "40-60%", "60-80%", "Top 20%"])
b = s_.groupby("band", observed=True).apply(lambda z: pd.Series({"rmse": np.sqrt(np.mean((z.y - z.avg_t) ** 2)), "bias": np.mean(z.y - z.avg_t)}), include_groups=False)
x = np.arange(5); ax[1].bar(x - 0.18, b.rmse, 0.36, color=BLUE, label="RMSE"); ax[1].bar(x + 0.18, b.bias, 0.36, color=ORANGE, label="Mean residual (bias)")
ax[1].axhline(0, color=MUTED, lw=1); ax[1].set_xticks(x); ax[1].set_xticklabels(b.index, fontsize=8); ax[1].set_title("Error by actual price band"); ax[1].legend(frameon=False); ax[1].grid(axis="x", visible=False)
save(fig, "extra_residuals")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, col, t in [(ax[0], "neighbourhood_group_cleansed", "By borough"), (ax[1], "room_type", "By room type")]:
    g = s_.groupby(col).apply(lambda z: pd.Series({"n": len(z), "base": np.sqrt(np.mean((z.y - z.baseline) ** 2)), "avg": np.sqrt(np.mean((z.y - z.avg_t) ** 2))}), include_groups=False)
    g = g[g.n >= 20].sort_values("avg"); x = np.arange(len(g))
    a.bar(x - 0.18, g.base, 0.36, color=GREY, label="Baseline"); a.bar(x + 0.18, g.avg, 0.36, color=ORANGE, label="Avg + text")
    a.set_xticks(x); a.set_xticklabels([f"{i}\n(n={int(n)})" for i, n in zip(g.index, g.n)], fontsize=8); a.set_title(t + " (groups with 20+ listings)"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("September log RMSE"); ax[0].legend(frameon=False)
save(fig, "extra_error_by_segment")

# level shift: mean residual by tier, June vs September (Avg + text), host-cluster CI
rng = np.random.default_rng(3); fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(3)
for j, (st, c, nm) in enumerate([("A", BLUE, "June"), ("B", ORANGE, "September")]):
    z = T[st].copy(); z["res"] = z.y - z.avg_t; z["tier"] = np.where(z.long_term.astype(float) == 1, "Long-term", "Short-term")
    for i, g in enumerate(["Combined", "Long-term", "Short-term"]):
        zz = z if g == "Combined" else z[z.tier == g]; hs, inv = np.unique(zz.host_id, return_inverse=True)
        sm = np.bincount(inv, zz.res.values, len(hs)); n = np.bincount(inv, minlength=len(hs)); W = rng.multinomial(len(hs), np.ones(len(hs)) / len(hs), size=1000)
        bs = (W @ sm) / (W @ n); m_ = zz.res.mean(); lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.errorbar(i + (j - 0.5) * 0.2, m_, yerr=[[m_ - lo], [hi - m_]], fmt="o", color=c, ms=8, mec="white", mew=1.5, lw=2, label=nm if i == 0 else None)
ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(x); ax.set_xticklabels(["Combined", "Long-term", "Short-term"]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Mean residual: actual minus predicted, ln(price)"); ax.set_title("Predictions run low for new short-term listings in September"); ax.legend(frameon=False)
save(fig, "fig_4_7_bias_by_stage")

# unseen hosts and text effect summary
fig, ax = plt.subplots(figsize=(8.5, 4.2)); labs = []; k = 0
for s, c in [("A", BLUE), ("B", ORANGE)]:
    for g in ["Combined", "Long-term", "Short-term", "Unseen host"]:
        r = P[s][(P[s].group == g) & (P[s].comparison == "Text effect on Avg")].iloc[0]
        ax.errorbar(r.rmse_log_gain, k, xerr=[[r.rmse_log_gain - r.rmse_log_gain_lo], [r.rmse_log_gain_hi - r.rmse_log_gain]], fmt="o", color=c, ms=8, mec="white", mew=1.5, lw=2, label=("June" if s == "A" else "September") if g == "Combined" else None)
        labs.append((k, g)); k += 1
    k += 0.5
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks([a for a, _ in labs]); ax.set_yticklabels([b for _, b in labs]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Log RMSE gain from the text correction on the average (right = text helps)"); ax.set_title("Effect of text, by category"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "extra_text_effect")

# appendix: top 30 RF features, RF vs LightGBM sensitivity bars
top = fi.head(30)[::-1]; fig, ax = plt.subplots(figsize=(8, 8)); ax.barh([n.replace("_", " ") for n in top.name], top.Importance, color=[{"Size": BLUE, "Type": AQUA, "Location": YELLOW, "Amenities": MAG, "Rental length": ORANGE}[g] for g in top.group], height=0.7)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for l, c in {"Size": BLUE, "Type": AQUA, "Location": YELLOW, "Amenities": MAG, "Rental length": ORANGE}.items()], frameon=False, loc="lower right")
ax.set_title("Random forest: top 30 features by importance"); ax.set_xlabel("Importance"); ax.grid(axis="y", visible=False)
save(fig, "extra_rf_top30")
print("done")
