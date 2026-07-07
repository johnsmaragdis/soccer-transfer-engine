"""
International Strength Feature — Elo-weighted caps
=================================================
Raw international_caps over-credits players from weak nations (100 caps for
Spain >> 100 for Romania). This weights caps by national-team strength.

PRIMARY input (you provide): national_team_elo.csv
    columns: country, rating          (rating = Elo; FIFA points also work)
    ~200 rows, one-off. See get-the-data notes in the project chat.

FALLBACK (no file): an in-data proxy — mean log market value of each nation's
players from players.csv. Lets the feature run today; clearly flagged via
`strength_source`. Drop in the Elo file and rerun to upgrade automatically.

Output: international_strength.csv  (keyed by player_id; joins on TM player_id)
    nt_rating, nt_strength (0–1 within matched nations),
    weighted_caps = caps * nt_strength, weighted_goals, strength_source.

Country names are normalised (accent-stripped + alias map) on both sides because
Transfermarkt mixes variants ("Turkey"/"Türkiye", "Korea, South", "United States").
Unmatched nations are printed so you can extend ALIAS.
"""

import unicodedata
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
ELO_PATH = Path(__file__).resolve().parent / "national_team_elo.csv"
OUT_PATH = Path(__file__).resolve().parent / "international_strength.csv"

PROXY_TOP_N = 50      # only the top-N players by value are realistically in NT contention

# canonical aliases (after accent-strip + lowercase)
ALIAS = {
    "turkiye": "turkey",
    "korea, south": "south korea", "korea south": "south korea",
    "republic of korea": "south korea", "south korea": "south korea",
    "korea, north": "north korea",
    "united states": "usa", "united states of america": "usa",
    "czechia": "czech republic",
    "cote d'ivoire": "ivory coast", "cote divoire": "ivory coast",
    "bosnia-herzegovina": "bosnia and herzegovina",
    "dr congo": "congo dr", "democratic republic of the congo": "congo dr",
    "china pr": "china",
    "ireland": "republic of ireland",
    "the gambia": "gambia", "cape verde islands": "cape verde",
}


def norm_country(s) -> str | None:
    if pd.isna(s):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().strip()
    return ALIAS.get(s, s)


def load_rating_table() -> tuple[pd.DataFrame, str]:
    """Return (country_norm -> rating) and the source label."""
    if ELO_PATH.exists():
        e = pd.read_csv(ELO_PATH)
        rating_col = next((c for c in e.columns if c.lower() in
                           ("rating", "elo", "points", "total_points")), e.columns[1])
        country_col = next((c for c in e.columns if "country" in c.lower()
                            or "team" in c.lower() or "nation" in c.lower()), e.columns[0])
        e["country_norm"] = e[country_col].map(norm_country)
        e = e.dropna(subset=["country_norm"]).drop_duplicates("country_norm")
        return e.set_index("country_norm")[rating_col].rename("nt_rating"), "elo"

    # fallback: mean log highest market value of each nation's TOP-N players.
    # Averaging the whole pool dilutes strong nations with their long tail; only
    # ~50 players are ever in NT contention, so we average the top 50 by value.
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["country_of_citizenship", "highest_market_value_in_eur"])
    p["country_norm"] = p["country_of_citizenship"].map(norm_country)
    p = p.dropna(subset=["country_norm", "highest_market_value_in_eur"])
    topn = (p.sort_values("highest_market_value_in_eur", ascending=False)
              .groupby("country_norm").head(PROXY_TOP_N))
    proxy = (topn.groupby("country_norm")["highest_market_value_in_eur"]
                 .apply(lambda s: np.log1p(s).mean()).rename("nt_rating"))
    return proxy, f"mv_proxy_top{PROXY_TOP_N}"


def main() -> None:
    ratings, source = load_rating_table()

    players = pd.read_csv(DATA_DIR / "players.csv",
                          usecols=["player_id", "country_of_citizenship",
                                   "international_caps", "international_goals"])
    players["country_norm"] = players["country_of_citizenship"].map(norm_country)
    players["nt_rating"] = players["country_norm"].map(ratings)

    # scale rating to 0–1 across matched nations -> multiplicative weight
    lo, hi = ratings.min(), ratings.max()
    players["nt_strength"] = ((players["nt_rating"] - lo) / (hi - lo)).clip(0, 1).round(4)
    players["rating_matched"] = players["nt_rating"].notna().astype(int)

    players["weighted_caps"] = (players["international_caps"] * players["nt_strength"]).round(2)
    players["weighted_goals"] = (players["international_goals"] * players["nt_strength"]).round(2)
    players["strength_source"] = source

    cols = ["player_id", "country_of_citizenship", "country_norm",
            "international_caps", "international_goals",
            "nt_rating", "nt_strength", "weighted_caps", "weighted_goals",
            "rating_matched", "strength_source"]
    players[cols].to_csv(OUT_PATH, index=False)

    capped = players[players["international_caps"].fillna(0) > 0]
    matched = capped["rating_matched"].mean()
    print(f"strength source        : {source}")
    print(f"players with caps>0    : {len(capped):,}")
    print(f"  rating matched       : {matched:.1%}")
    unmatched = (capped[capped.rating_matched == 0]["country_of_citizenship"]
                 .value_counts().head(8))
    if len(unmatched):
        print("  top UNMATCHED nations (extend ALIAS or add to rating file):")
        print(unmatched.to_string())

    print("\nsanity — highest mean nt_strength nations (capped players):")
    top = (capped.groupby("country_of_citizenship")
           .agg(strength=("nt_strength", "mean"), n=("player_id", "size"))
           .query("n >= 20").sort_values("strength", ascending=False).head(10))
    print(top.round(3).to_string())
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
