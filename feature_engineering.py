"""
Phase 3 — Feature Engineering, Wave 1
=====================================
Cheap, deterministic, lookahead-safe transfer features:
  3.1  Homegrown eligibility flag
  3.2  Rival-club flag
  3.3  Contract-length interaction terms

Output: phase3_wave1_features.csv, keyed by `transfer_id` so it joins directly
to transfer_targets.csv (same load/dedup/sort as target_construction.py).

LOOKAHEAD DISCIPLINE (roadmap 1.4)
  Every feature uses only information available at or before the transfer date.
  `n_prior_permanent_transfers` counts moves STRICTLY before the current one.

DATA CAVEATS (documented, not silently ignored)
  * Homegrown (3.1): Transfermarkt has no youth-training location, so eligibility
    is APPROXIMATED as country_of_citizenship == the club's domestic-league country.
    Naturalised or youth-developed-abroad players can be mis-flagged. It's a proxy.
  * Contract (3.3): players.csv stores only the player's CURRENT/latest
    contract_expiration_date, not the contract in force at each historical move.
    So contract_* features are reliable only for a player's most recent transfer;
    older rows are marked contract_expiry_reliable = 0.
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc          # reuse load_transfers / flag_loans / DATA_DIR

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "phase3_wave1_features.csv"

EXPIRING_MONTHS = 12          # "expiring soon" threshold
CONTRACT_MAX_MONTHS = 84      # 7y sanity cap for a plausible contract horizon


# --------------------------------------------------------------------------- #
# Reference lookups
# --------------------------------------------------------------------------- #
def club_country_map() -> dict:
    """club_id -> country of its domestic league."""
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "domestic_competition_id"])
    comps = pd.read_csv(DATA_DIR / "competitions.csv", usecols=["competition_id", "country_name"])
    comp_country = comps.set_index("competition_id")["country_name"].to_dict()
    return {cid: comp_country.get(comp) for cid, comp in
            zip(clubs.club_id, clubs.domestic_competition_id)}


def load_players() -> pd.DataFrame:
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "country_of_citizenship",
                             "date_of_birth", "contract_expiration_date"])
    p["date_of_birth"] = pd.to_datetime(p["date_of_birth"], errors="coerce")
    p["contract_expiration_date"] = pd.to_datetime(p["contract_expiration_date"], errors="coerce")
    return p


# --------------------------------------------------------------------------- #
# 3.2  Rival-club resolution
# --------------------------------------------------------------------------- #
# Distinctive name keywords for well-known rivalries. Each keyword resolves to
# the highest-market-value club whose name contains it (keeps the famous club,
# not a lower-division namesake). Curated for precision — this is a hard
# constraint in the recommender, so false positives are worse than misses.
RIVALRY_KEYWORDS = [
    ("manchester united", "manchester city"),
    ("liverpool",         "manchester united"),
    ("liverpool",         "everton"),
    ("arsenal",           "tottenham"),
    ("chelsea",           "tottenham"),
    ("real madrid",       "barcelona"),
    ("atlético de madrid","real madrid"),
    ("sevilla",           "real betis"),
    ("associazione calcio milan", "internazionale milano"),
    ("sportiva roma",     "lazio"),
    ("juventus",          "torino"),
    ("napoli",            "sportiva roma"),
    ("bayern münchen",    "borussia dortmund"),
    ("schalke",           "borussia dortmund"),
    ("saint-germain",     "marseille"),
    ("olympique lyon",    "saint-étienne"),
]


def resolve_rivalries(verbose: bool = True):
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name", "total_market_value"])
    clubs["lname"] = clubs["name"].str.lower()

    def best_id(keyword: str):
        cand = clubs[clubs["lname"].str.contains(keyword, na=False, regex=False)]
        if cand.empty:
            return None, None
        row = cand.sort_values("total_market_value", ascending=False).iloc[0]
        return int(row.club_id), row["name"]

    pairs, resolved = set(), []
    for a, b in RIVALRY_KEYWORDS:
        ida, na = best_id(a)
        idb, nb = best_id(b)
        if ida and idb and ida != idb:
            pairs.add(frozenset((ida, idb)))
            resolved.append((na, nb))
        else:
            resolved.append((f"[UNRESOLVED:{a}]", f"[UNRESOLVED:{b}]"))
    if verbose:
        print("resolved rivalries:")
        for na, nb in resolved:
            print(f"   {na}  <->  {nb}")
    return pairs


# --------------------------------------------------------------------------- #
# Build features
# --------------------------------------------------------------------------- #
def build_features() -> pd.DataFrame:
    t = tc.load_transfers()
    t = tc.flag_loans(t)
    t["transfer_id"] = t.index.astype(int)

    club_ctry = club_country_map()
    players = load_players().set_index("player_id")
    pc = t["player_id"].map(players["country_of_citizenship"])
    dob = t["player_id"].map(players["date_of_birth"])
    contract_exp = t["player_id"].map(players["contract_expiration_date"])

    f = pd.DataFrame({"transfer_id": t["transfer_id"],
                      "player_id": t["player_id"],
                      "transfer_date": t["transfer_date"]})

    # ---- 3.1 Homegrown eligibility (proxy) ----
    to_ctry = t["to_club_id"].map(club_ctry)
    fr_ctry = t["from_club_id"].map(club_ctry)
    f["to_club_homegrown_eligible"] = (pc.notna() & to_ctry.notna() & (pc == to_ctry)).astype(int)
    f["from_club_homegrown_eligible"] = (pc.notna() & fr_ctry.notna() & (pc == fr_ctry)).astype(int)

    # ---- 3.2 Rival flag ----
    rivalries = resolve_rivalries()
    pair_key = [frozenset((a, b)) for a, b in zip(t["from_club_id"], t["to_club_id"])]
    f["is_rival_transfer"] = [int(k in rivalries) for k in pair_key]

    # ---- 3.3 Contract interactions ----
    age = (t["transfer_date"] - dob).dt.days / 365.25
    cem = (contract_exp - t["transfer_date"]).dt.days / 30.44       # months to expiry
    n_prior = (t.sort_values(["player_id", "transfer_date"])
                 .assign(perm=(~t["is_loan"]).astype(int))
                 .groupby("player_id")["perm"].cumsum()
               ) - (~t["is_loan"]).astype(int)
    n_prior = n_prior.reindex(t.index)

    # contract value is only known as the player's CURRENT contract -> reliable on
    # the latest move only
    is_latest_move = t.groupby("player_id")["transfer_date"].transform("max") == t["transfer_date"]
    reliable = (is_latest_move & contract_exp.notna()
                & cem.between(0, CONTRACT_MAX_MONTHS))

    log_mv = np.log1p(t["market_value_in_eur"].fillna(0))
    is_expiring_12m = (cem.between(0, EXPIRING_MONTHS)).astype(int)

    f["age_at_transfer"] = age.round(2)
    f["contract_expiry_months"] = cem.round(1)
    f["is_expiring_12m"] = is_expiring_12m
    f["n_prior_permanent_transfers"] = n_prior.astype("Int64")
    f["log_mv_at_transfer"] = log_mv.round(4)
    f["contract_x_logmv"] = (cem * log_mv).round(2)
    f["contract_x_age"] = (cem * age).round(2)
    f["expiring_x_priormoves"] = is_expiring_12m * n_prior.fillna(0).astype(int)
    f["contract_expiry_reliable"] = reliable.astype(int)

    return f


def main() -> None:
    f = build_features()
    f.to_csv(OUT_PATH, index=False)

    print(f"\nrows: {len(f):,}")
    print(f"3.1 homegrown @ destination : {f.to_club_homegrown_eligible.mean():.1%} of transfers")
    print(f"3.2 rival transfers         : {int(f.is_rival_transfer.sum()):,} "
          f"({f.is_rival_transfer.mean():.2%})")
    print(f"3.3 contract data reliable  : {f.contract_expiry_reliable.mean():.1%} of rows")
    print(f"    age non-null            : {f.age_at_transfer.notna().mean():.1%}")
    print(f"    expiring-12m (reliable) : "
          f"{f.loc[f.contract_expiry_reliable==1,'is_expiring_12m'].mean():.1%}")
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
