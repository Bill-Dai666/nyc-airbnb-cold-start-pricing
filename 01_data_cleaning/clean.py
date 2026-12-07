"""Airbnb NYC cold-start cleaning. Usage: python clean.py --input-dir DIR --out-dir DIR"""
import argparse, html, json, os, re
import numpy as np, pandas as pd
from langdetect import detect, DetectorFactory, LangDetectException

DetectorFactory.seed = 0
PRICE_MIN, PRICE_MAX = 20, 1500
DROP_MISMATCH = False
AMENITY_MIN_FREQ = 0.05
CENTER = (40.7580, -73.9855)  # Times Square
SNAPS = [("26_3", "26_3_1.csv"), ("26_6", "26_6_1.csv"), ("26_9", "26_9_1.csv")]
IMPUTE_BED = {"Entire home/apt": 0, "Private room": 1, "Hotel room": 0, "Shared room": 0}
PRICE_WORDS = ["cheap", "cheapest", "affordable", "budget", "luxury", "luxurious", "expensive", "pricey",
               "discount", "discounted", "bargain", "premium", "upscale", "deal", "inexpensive", "economical"]
LANDMARKS = ["times square", "central park", "empire state building", "brooklyn bridge", "wall street",
             "madison square garden", "grand central", "rockefeller center", "soho", "tribeca", "chelsea market",
             "high line", "williamsburg", "jfk", "laguardia", "manhattan", "brooklyn", "queens", "bronx", "staten island"]

def haversine(lat, lon, c):
    r = 6371.0088
    p1, p2 = np.radians(lat), np.radians(c[0]); dphi = p2 - p1; dl = np.radians(c[1] - lon)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))

def parse_bath(s):
    if pd.isna(s): return np.nan, np.nan
    t = str(s).lower(); m = re.search(r"\d+(\.\d+)?", t)
    n = float(m.group()) if m else (0.5 if "half" in t else np.nan)
    return n, int("shared" in t)

def slug(a): return re.sub(r"[^a-z0-9]+", "_", a.lower()).strip("_")

def main(a):
    rep = {"steps": {}}
    raw = {k: pd.read_csv(os.path.join(a.input_dir, f), low_memory=False) for k, f in SNAPS}
    allids = {k: set(df["id"]) for k, df in raw.items()}
    allhosts = {k: set(df["host_id"]) for k, df in raw.items()}
    parts = []
    for k, x in raw.items():
        x = x.copy(); r = {"raw": len(x)}
        x["price_num"] = pd.to_numeric(x["price"].astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce")
        x = x[x.price_num.notna()]; r["priced"] = len(x)
        x = x[x.price_num.between(PRICE_MIN, PRICE_MAX)]; r["in_range"] = len(x)
        x = x.drop_duplicates("id"); r["dedup"] = len(x)
        r["min_nights_null_dropped"] = int(x.minimum_nights.isna().sum()); x = x[x.minimum_nights.notna()]
        x["snapshot"] = k
        x["qn"] = (pd.to_datetime(x.price_quote_checkout_date) - pd.to_datetime(x.price_quote_checkin_date)).dt.days
        x["nights_mismatch"] = (x.qn != x.minimum_nights)
        r["nights_mismatch_share"] = round(float(x.nights_mismatch.mean()), 4)
        if DROP_MISMATCH: x = x[~x.nights_mismatch]
        r["final"] = len(x); rep["steps"][k] = r; parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    d["y"] = np.log(d.price_num)
    d["long_term"] = d.minimum_nights >= 30
    d["min_nights_tier"] = pd.cut(d.minimum_nights, [0, 6, 29, 30, np.inf], labels=["1-6", "7-29", "30", "31+"]).astype(str)
    d["bedrooms_imputed"] = d.bedrooms.isna()
    d["bedrooms_f"] = d.bedrooms.fillna(d.room_type.map(IMPUTE_BED))
    for k in rep["steps"]: rep["steps"][k]["bedrooms_imputed"] = int(d[(d.snapshot == k)].bedrooms_imputed.sum()); rep["steps"][k]["beds_missing"] = int(d[(d.snapshot == k)].beds.isna().sum()); rep["steps"][k]["long_term_share"] = round(float(d[d.snapshot == k].long_term.mean()), 3)
    d["beds_missing"] = d.beds.isna()
    bp = d.bathrooms_text.map(parse_bath); d["bath_num"] = [b[0] for b in bp]; d["bath_shared"] = [b[1] for b in bp]
    d["dist_center"] = haversine(d.latitude.values, d.longitude.values, CENTER)
    # amenities
    am = d.amenities.map(lambda s: [i.strip() for i in json.loads(s)] if isinstance(s, str) and s.startswith("[") else [])
    d["n_amenities"] = am.map(len)
    mar = am[d.snapshot == "26_3"]
    cnt = pd.Series([i for l in mar for i in set(l)]).value_counts() / len(mar)
    vocab = cnt[cnt >= AMENITY_MIN_FREQ].index.tolist(); rep["amenity_columns"] = len(vocab)
    seen = {}
    cols = {}
    for v in vocab:
        s = "amen_" + slug(v); seen[s] = seen.get(s, 0) + 1
        if seen[s] > 1: s += f"_{seen[s]}"
        cols[s] = am.map(lambda l, v=v: int(v in l))
    d = pd.concat([d, pd.DataFrame(cols)], axis=1)
    # text
    place = set(d.neighbourhood_cleansed.dropna().str.lower()) | set(LANDMARKS)
    stop = sorted(set(PRICE_WORDS) | place, key=len, reverse=True)
    rx = re.compile(r"\b(" + "|".join(re.escape(w) for w in stop) + r")\b")
    def clean_text(s):
        if pd.isna(s): return ""
        t = html.unescape(re.sub(r"<[^>]+>", " ", str(s))).lower()
        t = re.sub(r"\$\s*\d+[\d,\.]*", " ", t); t = rx.sub(" ", t)
        return re.sub(r"\s+", " ", t).strip()
    rep["description_with_br_share"] = round(float(d.description.astype(str).str.contains("<br", case=False).mean()), 3)
    d["name_clean"] = d.name.map(clean_text); d["desc_clean"] = d.description.map(clean_text)
    d["desc_len"] = d.desc_clean.str.len()
    def nonen(t):
        if len(t) < 20: return 0
        try: return int(detect(t[:300]) != "en")
        except LangDetectException: return 0
    d["non_english"] = d.desc_clean.map(nonen)
    d.loc[d.non_english == 1, "desc_clean"] = np.nan
    rep["non_english_share"] = round(float(d.non_english.mean()), 4)
    # new listing / host_seen
    prev = {"26_3": [], "26_6": ["26_3"], "26_9": ["26_3", "26_6"]}
    d["is_new_listing"] = pd.array([pd.NA] * len(d), dtype="boolean"); d["host_seen"] = pd.array([pd.NA] * len(d), dtype="boolean")
    for k, p in prev.items():
        if not p: continue
        ids = set().union(*[allids[q] for q in p]); hs = set().union(*[allhosts[q] for q in p]); m = d.snapshot == k
        d.loc[m, "is_new_listing"] = ~d.loc[m, "id"].isin(ids); d.loc[m, "host_seen"] = d.loc[m, "host_id"].isin(hs)
    new = d.is_new_listing.fillna(False).astype(bool)
    d["split_A"] = "unused"; d["split_B"] = "unused"
    d.loc[d.snapshot == "26_3", ["split_A", "split_B"]] = "train"
    d.loc[d.snapshot == "26_6", "split_B"] = "train"
    d.loc[(d.snapshot == "26_6") & new, "split_A"] = "valid"
    d.loc[(d.snapshot == "26_9") & new, "split_B"] = "test"
    base = ["snapshot", "id", "host_id", "y", "price_num", "split_A", "split_B", "is_new_listing", "host_seen", "qn", "nights_mismatch",
            "room_type", "property_type", "accommodates", "bedrooms_f", "bedrooms_imputed", "beds", "beds_missing", "bath_num", "bath_shared",
            "minimum_nights", "min_nights_tier", "long_term", "maximum_nights", "neighbourhood_group_cleansed", "neighbourhood_cleansed",
            "latitude", "longitude", "dist_center", "n_amenities"] + list(cols) + ["desc_len", "non_english", "name_clean", "desc_clean"]
    out = d[base].reset_index(drop=True)
    # assertions
    exp = {"26_3": dict(raw=35979, priced=21435, in_range=21171, dedup=21171, min_nights_null_dropped=6, final=21165, bedrooms_imputed=632, beds_missing=2123),
           "26_6": dict(raw=30259, priced=21515, in_range=21200, dedup=21200, min_nights_null_dropped=1, final=21199, bedrooms_imputed=7493, beds_missing=1677),
           "26_9": dict(raw=29918, priced=19406, in_range=19088, dedup=19088, min_nights_null_dropped=7, final=19081, bedrooms_imputed=28, beds_missing=873)}
    fails = []
    def chk(name, got, want):
        ok = got == want; rep.setdefault("checks", []).append({"check": name, "got": got, "want": want, "ok": bool(ok)})
        if not ok: fails.append((name, got, want))
    for k, e in exp.items():
        for kk, v in e.items(): chk(f"{k}.{kk}", rep["steps"][k][kk], v)
    chk("total_rows", len(out), 61445)
    chk("dup_keys", int(out.duplicated(["snapshot", "id"]).sum()), 0)
    chk("bedrooms_f_nan", int(out.bedrooms_f.isna().sum()), 0)
    chk("split_A_train", int((out.split_A == "train").sum()), 21165); chk("split_A_valid", int((out.split_A == "valid").sum()), 2369)
    chk("split_A_valid_long", int(((out.split_A == "valid") & out.long_term).sum()), 1854)
    chk("split_B_train", int((out.split_B == "train").sum()), 42364); chk("split_B_test", int((out.split_B == "test").sum()), 1369)
    chk("split_B_test_long", int(((out.split_B == "test") & out.long_term).sum()), 1026)
    chk("split_A_unused", int((out.split_A == "unused").sum()), 37911); chk("split_B_unused", int((out.split_B == "unused").sum()), 17712)
    chk("A_overlap", len(set(out[out.split_A == "train"].id) & set(out[out.split_A == "valid"].id)), 0)
    chk("B_overlap", len(set(out[out.split_B == "train"].id) & set(out[out.split_B == "test"].id)), 0)
    rep["info"] = {"bath_num_nan": int(out.bath_num.isna().sum()), "bath_shared_share": round(float(out.bath_shared.mean()), 3),
                   "host_seen_valid": round(float(out[out.split_A == "valid"].host_seen.astype(float).mean()), 3),
                   "host_seen_test": round(float(out[out.split_B == "test"].host_seen.astype(float).mean()), 3),
                   "test_room_types": out[out.split_B == "test"].room_type.value_counts().to_dict()}
    os.makedirs(a.out_dir, exist_ok=True)
    out.to_csv(os.path.join(a.out_dir, "clean_all.csv"), index=False)
    try:
        out.to_parquet(os.path.join(a.out_dir, "clean_all.parquet"), index=False)
    except ImportError:
        print("pyarrow not available, skipped parquet. clean_all.csv was written.")
    open(os.path.join(a.out_dir, "text_stoplist.txt"), "w").write("\n".join(stop))
    json.dump(rep, open(os.path.join(a.out_dir, "cleaning_report.json"), "w"), indent=2, default=str)
    print(json.dumps(rep["info"], indent=1, default=str)); print("columns", out.shape, "amenity cols", len(cols), "non_english", rep["non_english_share"], "br", rep["description_with_br_share"])
    if fails:
        print("FAILED"); [print(f) for f in fails]; raise SystemExit(1)
    print("ALL ASSERTIONS PASSED")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--input-dir", default="."); ap.add_argument("--out-dir", default="data/clean"); main(ap.parse_args())
