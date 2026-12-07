"""Deterministic, pre-listing text features for NYC Airbnb Stage A.

The frozen A input already masks some price/location terms, lowercases and
marks non-English descriptions. These rules add another pass. Its vocabulary
is fixed. TF-IDF must still be fitted separately on each model training fold.
"""

import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STOPLIST = HERE.parent / "data" / "text_stoplist.txt"
DATA = STOPLIST.with_name("clean_all.csv")

# Common aliases and landmarks supplement the frozen stoplist. Removing known
# locations cannot remove every possible reference or geographic proxy.
PLACE_ALIASES = (
    "new york city", "new york", "nyc", "n y c", "ny", "ny ny", "nyu",
    "ues", "uws", "lic", "fidi", "hells kitchen", "bed stuy", "bedstuy",
    "bed stuyvesant", "williamsburgh", "wburg", "bklyn", "bushwick",
    "times sq", "central pk", "rockefeller centre", "barclays center",
    "yankee stadium", "madison sq garden", "penn station", "columbus circle",
    "broadway", "wall st", "brooklynites", "empire state", "williamsburg bridge",
    "les", "moma", "lga", "ewr", "newark airport", "bk", "bkn",
)
PRICE_AMOUNT = re.compile(
    r"[$€£¥]\s*\d|\b(?:usd|dollars?|bucks?|euros?|gbp)\s*[:=-]?\s*\d"
    r"|\b\d[\d,.]*\s*(?:usd|dollars?|bucks?|euros?|gbp)\b"
    r"|\b\d[\d,.]*\s*(?:/|per\s+|a\s+)(?:night|week|month)\b", re.I
)
PRICE_CONTEXT = re.compile(
    r"\b(?:prices?|priced|pricing|nightly rates?|monthly rates?|weekly rates?|"
    r"rental rates?|room rates?|rates? (?:per|of|from)|fees?|discount(?:s|ed)?|"
    r"surcharge|dollars?|euros?|usd|gbp|bucks|monthly rental\s*:)\b", re.I
)
REPUTATION = re.compile(
    r"\b(?:super[\s-]*hosts?|reviews?|reviewed|ratings?|rated|"
    r"guest favou?rites?|airbnb plus|(?:five|four|[1-5])\s*[- ]?\s*stars?\b|"
    r"(?:past|previous|returning|repeat) guests?|top[ -]rated|"
    r"host(?:ed|ing)?\s+(?:for|since)\s+\d+)\b", re.I
)
CONTACT = re.compile(
    r"(?:https?://|www\.)\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"\b(?:airbnb\.com|airbnb\.co\.uk)/\S+|(?<!\w)@[a-z0-9_]+", re.I
)
STREET = re.compile(
    r"\b\d{1,5}(?:st|nd|rd|th)?\s+(?:(?:east|west|north|south|e|w|n|s)\.?\s+)?"
    r"(?:[a-z0-9]+\s+){0,2}(?:street|st|avenue|ave|road|rd|boulevard|blvd)\b", re.I
)
RAW_HTML = re.compile(r"<[^>]{1,300}>")
CLAUSE_BREAK = re.compile(r"(?<=[.!?])\s+|[;|\n]+")
TOKEN = re.compile(r"(?u)\b[^\W\d_]+\b")


@lru_cache(maxsize=4)
def _place_stop_pattern(path):
    words = Path(path).read_text(encoding="utf-8-sig").splitlines()
    terms = {w.strip().lower().replace("’", "'") for w in [*words, *PLACE_ALIASES] if w.strip()}
    options = []
    for phrase in sorted(terms, key=lambda w: (-len(w), w)):
        # In text that has already been cleaned, punctuation/spacing varies.
        parts = re.findall(r"[^\W_]+", phrase)
        options.append(r"[\W_]*".join(re.escape(p) for p in parts))
    return re.compile(r"\b(?:" + "|".join(options) + r")\b", re.I)


def _clean(value, places):
    text = html.unescape(unicodedata.normalize("NFKC", value)).lower().replace("’", "'")
    text = CONTACT.sub(" ", text)
    text = RAW_HTML.sub(". ", text)
    safe = []
    for clause in CLAUSE_BREAK.split(text):
        if PRICE_AMOUNT.search(clause) or PRICE_CONTEXT.search(clause) or REPUTATION.search(clause):
            continue
        safe.append(clause)
    text = places.sub(" ", STREET.sub(" ", " ".join(safe)))
    # Removes standalone numbers (including rates left without currency),
    # booking codes, alphanumeric property IDs and account handles.
    return " ".join(TOKEN.findall(text))


def prepare_text(df, stoplist_path=None):
    """Return title, description, non_english in source row order and index."""
    places = _place_stop_pattern(str(stoplist_path or STOPLIST))
    result = pd.DataFrame(index=df.index)
    result["non_english"] = df["non_english"].fillna(0).astype(int)
    result["title"] = df["name_clean"].fillna("").map(lambda s: _clean(s, places))
    source = df["desc_clean"].fillna("").where(result["non_english"].eq(0), "")
    result["description"] = source.map(lambda s: _clean(s, places))
    return result[["title", "description", "non_english"]]


# These are hypotheses about facts a host can describe before first listing.
# A mention may be negated, and its absence does not imply the feature is absent.
THEMES = {
    "outdoor_space": r"balcon(?:y|ies)|terrac(?:e|es)|patios?|gardens?|backyards?|rooftops?|roof decks?",
    "view_light": r"skyline|views?|sunlit|sunlight|sunny|natural light|floor to ceiling",
    "design_finish": r"renovated|remodel(?:ed|led)|designer|hardwood|marble|exposed brick|high ceilings?",
    "floor_access": r"elevators?|walk up|wheelchair|step free|ground floor|stairs?|staircase",
    "layout": r"lofts?|duplex(?:es)?|townhouses?|brownstones?|studios?|penthouse|open plan",
    "private_access": r"private (?:entrance|entry|access|bathroom|bath)|own (?:entrance|bathroom)|en suite|ensuite",
    "shared_space": r"shared|roommates?|common areas?|communal",
    "work_setup": r"workspaces?|work space|desk|office|work from home|remote work|monitor|ergonomic",
    "transit": r"subway|trains?|metros?|stations?|bus stops?|public (?:transport|transit|transportation)",
    "nightlife_food": r"restaurants?|caf[eé]s?|bars?|nightlife|coffee shops?",
    "quiet": r"quiet|peaceful|tranquil|soundproof|residential",
    "kitchen": r"kitchen(?:ette)?s?|cookware|dishwashers?|ovens?|stoves?",
    "laundry": r"laundry|washers?|dryers?|washing machine",
    "building_service": r"doorm(?:an|en)|concierge|gyms?|fitness center|swimming pool",
    "checkin": r"self check in|keyless|lockbox|smart lock|keypad|contactless",
    "family": r"famil(?:y|ies)|kids?|cribs?|children|child friendly",
    "long_stay": r"monthly|sublet|extended stay|long (?:term|stay)|month long",
    "hotel_service": r"hotels?|housekeeping|front desk|room service|boutique",
}


def keyword_features(prepared):
    """Fixed 18 theme indicators and seven lengths/missing/language features."""
    title = prepared["title"]
    desc = prepared["description"]
    combined = title + " " + desc
    out = {}
    for name, pattern in THEMES.items():
        out["theme_" + name] = combined.str.contains(r"\b(?:" + pattern + r")\b").astype("int8")
    for channel, s in [("title", title), ("description", desc)]:
        words = s.str.split()
        out[channel + "_empty"] = s.eq("").astype("int8")
        out[channel + "_log_words"] = np.log1p(words.str.len()).astype("float32")
        out[channel + "_unique_fraction"] = words.map(lambda w: len(set(w)) / max(len(w), 1)).astype("float32")
    out["non_english"] = prepared["non_english"].astype("int8")
    return pd.DataFrame(out, index=prepared.index)


def _matches(pattern, values):
    return values.map(lambda text: bool(pattern.search(text)))


def build_stage_a_audit(data_path=DATA, output_dir=None):
    """Build label-free Stage A features, text QA, and themed mention rates.

    No prices/targets are loaded. September text does not enter the cleaning,
    audits, vocabulary, feature artifacts, or duplicate detection.
    """
    output_dir = Path(output_dir or HERE / "outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    cols = ["split_A", "snapshot", "id", "host_id", "long_term", "name_clean", "desc_clean", "non_english"]
    parts = []
    for chunk in pd.read_csv(data_path, usecols=cols, chunksize=8192):
        parts.append(chunk.loc[chunk.split_A.isin(["train", "valid"])])
    raw = pd.concat(parts, ignore_index=True)
    assert not raw.duplicated(["snapshot", "id"]).any()
    assert set(raw.loc[raw.split_A.eq("train"), "id"]).isdisjoint(raw.loc[raw.split_A.eq("valid"), "id"])
    assert set(raw.snapshot) == {"26_3", "26_6"}
    prepared = prepare_text(raw)
    manual = keyword_features(prepared)
    assert not manual.isna().any().any()
    table = pd.concat([raw[["snapshot", "id", "split_A", "long_term"]], prepared.drop(columns="non_english"), manual], axis=1)
    table.to_csv(output_dir / "text_feature_table.csv.gz", index=False, compression={"method":"gzip", "compresslevel":4, "mtime":0})

    rows = []
    def record(split, name, flags, population=None):
        if population is not None:
            flags = flags[population]
        rows.append(dict(split=split, check=name, rows=int(flags.sum()), eligible=len(flags),
                         fraction=float(flags.mean()) if len(flags) else np.nan))

    places = _place_stop_pattern(str(STOPLIST))
    for split, group in raw.groupby("split_A", sort=False):
        pr = prepared.loc[group.index]
        initial_title = group.name_clean.fillna("")
        initial_desc = group.desc_clean.fillna("")
        initial = initial_title + " " + initial_desc
        clean = pr.title + " " + pr.description
        record(split, "source_title_empty", initial_title.str.strip().eq(""))
        record(split, "source_description_empty", initial_desc.str.strip().eq(""))
        record(split, "clean_title_empty", pr.title.eq(""))
        record(split, "clean_description_empty", pr.description.eq(""))
        record(split, "clean_both_empty", pr.title.eq("") & pr.description.eq(""))
        record(split, "non_english_source_flag", group.non_english.eq(1))
        for label, pat in [("explicit_currency_or_rate", PRICE_AMOUNT), ("price_context", PRICE_CONTEXT),
                           ("reputation", REPUTATION), ("frozen_stoplist_or_alias", places),
                           ("contact", CONTACT), ("html", RAW_HTML)]:
            record(split, "source_" + label, _matches(pat, initial))
            record(split, "clean_" + label, _matches(pat, clean))

    # Very short descriptions can match by chance; use at least ten words.
    use = prepared.description.str.split().str.len().ge(10)
    train = raw.split_A.eq("train") & use
    valid = raw.split_A.eq("valid")
    known = pd.DataFrame({"text":prepared.loc[train,"description"], "host":raw.loc[train,"host_id"]})
    known_hosts = known.groupby("text", sort=False).host.agg(set).to_dict()
    matches = prepared.loc[valid,"description"].isin(known_hosts)
    record("valid", "exact_train_description_at_least_10_words", matches)
    matched_own_host = pd.Series(
        [host in known_hosts.get(t, ()) for t, host in zip(prepared.loc[valid, "description"], raw.loc[valid,"host_id"])],
        index=matches.index,
    )
    record("valid", "exact_train_description_with_same_host", matched_own_host)
    record("valid", "same_host_among_exact_train_matches", matched_own_host, matches)
    audit = pd.DataFrame(rows)
    audit.to_csv(output_dir / "text_audit.csv", index=False)

    profiles = []
    for split, s in table.groupby("split_A", sort=False):
        for segment, seg in [("all",s), ("short",s[s.long_term.eq(0)]), ("long",s[s.long_term.eq(1)])]:
            for name in THEMES:
                flags = seg["theme_" + name]
                profiles.append(dict(split=split, segment=segment, theme=name, rows=len(seg),
                                     mentions=int(flags.sum()), mention_share=float(flags.mean())))
    profile = pd.DataFrame(profiles)
    profile.to_csv(output_dir / "keyword_profile.csv", index=False)
    return audit, profile


if __name__ == "__main__":
    audit, profile = build_stage_a_audit()
    print(audit[~audit.check.str.contains("clean_")].to_string(index=False))
