"""Map figures. Usage: python -I make_map_figures.py [project_root]
Boundaries (data/geo): NYC boroughs (github.com/dwillis/nyc-maps) and ZIP code areas (github.com/fedhere/PUI2015_EC)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "report_figs"; OUT.mkdir(exist_ok=True)
BLUE, ORANGE, MUTED, INK = "#257de0", "#f47230", "#666666", "#191919"
DIV = LinearSegmentedColormap.from_list("div", [ORANGE, "#eeeeee", BLUE])      # orange = negative, blue = positive
SEQ = LinearSegmentedColormap.from_list("seq", ["#eaf2fc", BLUE, "#0b2f5c"])
SEQO = LinearSegmentedColormap.from_list("seqo", ["#fdeee6", ORANGE, "#6e2300"])
plt.rcParams.update({"font.size": 10, "axes.titlelocation": "left", "axes.titlecolor": INK})
bor = gpd.read_file(ROOT / "data/geo/nyc_boroughs.geojson").to_crs(4326)
zips = gpd.read_file(ROOT / "data/geo/nyc_zip_codes.geojson").to_crs(4326)[["postalCode", "geometry"]]
XL, YL = (-74.27, -73.69), (40.49, 40.92)
def base(ax, title):
    bor.boundary.plot(ax=ax, color="#999999", linewidth=0.8); ax.set_xlim(XL); ax.set_ylim(YL); ax.set_aspect(1 / np.cos(np.radians(40.7)))
    ax.set_title(title); ax.set_axis_off()
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig); print("saved", name)
def colorbar(fig, ax, cmap, vmin, vmax, label):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax)); sm._A = []
    cb = fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.01); cb.set_label(label, color=MUTED); cb.outline.set_visible(False)

d = pd.read_csv(ROOT / "data/clean_all.csv", low_memory=False)
d["short"] = (d.long_term.astype(float) == 0).astype(int)
pts = gpd.GeoDataFrame(d[["snapshot", "id", "price_num", "y", "short", "dist_center", "split_A", "split_B"]].copy(), geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=4326)
pts = gpd.sjoin(pts, zips, how="left", predicate="within").drop(columns="index_right").drop_duplicates(["snapshot", "id"])
print("listings matched to a ZIP area:", round(pts.postalCode.notna().mean() * 100, 1), "%")
def zmap(df, col, agg, minn):
    g = df.groupby("postalCode")[col].agg([agg, "count"]).reset_index(); g = g[g["count"] >= minn]
    return zips.merge(g, on="postalCode", how="left")

# 2.7 choropleths: median price and listing count by ZIP
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
g = zmap(pts, "price_num", "median", 15); base(ax[0], "Median nightly price by ZIP area")
g.plot(ax=ax[0], column="median", cmap=SEQ, vmin=60, vmax=300, missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[0], color="#999999", linewidth=0.8)
colorbar(fig, ax[0], SEQ, 60, 300, "Median price ($), ZIP areas with 15+ listings")
c = zmap(pts, "price_num", "median", 1); c["n"] = c["count"]; base(ax[1], "Number of listings by ZIP area (all snapshots)")
c.plot(ax=ax[1], column="n", cmap=SEQO, vmin=0, vmax=c.n.quantile(0.95), missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[1], color="#999999", linewidth=0.8)
colorbar(fig, ax[1], SEQO, 0, c.n.quantile(0.95), "Listings (colour cap at 95th percentile)")
save(fig, "fig_2_2_zip_choropleth")

# 2.8 short-term share and short-term price by ZIP
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
g = zmap(pts, "short", "mean", 15); base(ax[0], "Short-term share of listings by ZIP area")
g.plot(ax=ax[0], column="mean", cmap=SEQO, vmin=0, vmax=0.6, missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[0], color="#999999", linewidth=0.8)
colorbar(fig, ax[0], SEQO, 0, 0.6, "Share short-term (15+ listings)")
g = zmap(pts[pts.short == 1], "price_num", "median", 10); base(ax[1], "Median short-term price by ZIP area")
g.plot(ax=ax[1], column="median", cmap=SEQ, vmin=100, vmax=600, missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[1], color="#999999", linewidth=0.8)
colorbar(fig, ax[1], SEQ, 100, 600, "Median price ($), 10+ short-term listings")
save(fig, "extra_short_term_maps")

# 2.9 distance from centre: map with rings, price by distance band
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
base(ax[0], "Listings coloured by log price, rings every 5 km from Times Square")
m = pts.sample(frac=1, random_state=1); lon = m.geometry.x; lat = m.geometry.y
sc = ax[0].scatter(lon, lat, c=m.y, s=2.5, cmap=SEQ, vmin=3.8, vmax=6.8, linewidths=0, alpha=0.7)
cx, cy = -73.9855, 40.7580
for r in (5, 10, 15, 20):
    th = np.linspace(0, 2 * np.pi, 200); ax[0].plot(cx + r / (111.32 * np.cos(np.radians(cy))) * np.cos(th), cy + r / 110.57 * np.sin(th), color=ORANGE, lw=0.9, ls="--")
    ax[0].text(cx + r / (111.32 * np.cos(np.radians(cy))) * np.cos(np.radians(165)), cy + r / 110.57 * np.sin(np.radians(165)), f"{r} km", color=ORANGE, fontsize=8, ha="center", bbox=dict(fc="white", ec="none", pad=0.5))
ax[0].plot(cx, cy, "o", color=ORANGE, ms=5, mec="white"); colorbar(fig, ax[0], SEQ, 3.8, 6.8, "ln(price)")
band = pd.cut(pts.dist_center, [0, 2, 5, 10, 15, 100], labels=["0-2", "2-5", "5-10", "10-15", "15+"]); gb = pts.groupby(band, observed=True).agg(med=("price_num", "median"), n=("price_num", "size"))
ax[1].bar(range(len(gb)), gb.med, color=BLUE, width=0.6)
for i, (m_, n_) in enumerate(zip(gb.med, gb.n)): ax[1].text(i, m_ + 4, f"${m_:.0f}\nn={n_:,}", ha="center", fontsize=8, color=MUTED)
ax[1].set_xticks(range(len(gb))); ax[1].set_xticklabels(gb.index); ax[1].set_xlabel("Distance from Times Square (km)"); ax[1].set_ylabel("Median price ($)"); ax[1].set_title("Price falls with distance from the centre")
ax[1].spines[["top", "right"]].set_visible(False); ax[1].grid(axis="y", color="#e5e5e5"); ax[1].set_axisbelow(True); ax[1].set_ylim(0, gb.med.max() * 1.25)
save(fig, "fig_A_1_distance_rings")

# 2.10 where the new test listings are
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, flt, t, c in [(ax[0], pts.split_A == "valid", "New June listings (Stage A)", BLUE), (ax[1], pts.split_B == "test", "New September listings (Stage B)", ORANGE)]:
    base(a, t); z = pts[flt]; a.scatter(z.geometry.x, z.geometry.y, s=4, color=c, alpha=0.55, linewidths=0); a.text(XL[0] + 0.01, YL[0] + 0.01, f"n = {len(z):,}", color=MUTED, fontsize=9)
save(fig, "extra_new_listing_maps")

# 4.14, 4.15 September error maps (Avg + text)
t = pd.read_csv(ROOT / "results/stageB/test_predictions.csv", dtype={"id": str, "host_id": str}); t["res"] = t.y - t.avg_t
st = pts.assign(id=pts.id.astype(str)).merge(t[["snapshot", "id", "res", "long_term"]], on=["snapshot", "id"], how="inner")
print("September scored listings on maps:", len(st))
fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
g = zmap(st, "res", "mean", 8); base(ax[0], "Mean residual by ZIP area (actual minus predicted ln price)")
g.plot(ax=ax[0], column="mean", cmap=DIV, vmin=-0.5, vmax=0.5, missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[0], color="#999999", linewidth=0.8)
colorbar(fig, ax[0], DIV, -0.5, 0.5, "Blue: predicted too low; orange: too high (8+ listings)")
st["se"] = st.res ** 2; g = zmap(st, "se", "mean", 8); g["rmse"] = np.sqrt(g["mean"]); base(ax[1], "Log RMSE by ZIP area")
g.plot(ax=ax[1], column="rmse", cmap=SEQO, vmin=0.2, vmax=0.8, missing_kwds={"color": "#f2f2f2"}, linewidth=0.2, edgecolor="white"); bor.boundary.plot(ax=ax[1], color="#999999", linewidth=0.8)
colorbar(fig, ax[1], SEQO, 0.2, 0.8, "Log RMSE (8+ listings)")
save(fig, "fig_4_8_error_maps")
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, lt, ttl in [(ax[0], 1, "Long-term listings"), (ax[1], 0, "Short-term listings")]:
    base(a, f"September residuals: {ttl}"); z = st[st.long_term.astype(float) == lt].sort_values("res", key=abs)
    a.scatter(z.geometry.x, z.geometry.y, c=z.res, cmap=DIV, vmin=-1, vmax=1, s=9, linewidths=0, alpha=0.85)
colorbar(fig, ax[1], DIV, -1, 1, "Residual (blue: price above prediction)")
save(fig, "extra_residual_point_maps")
print("done")
