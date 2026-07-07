"""
Phase 3.5 — League Difficulty Normalisation
============================================
Derive per-stat, per-league-pair conversion factors EMPIRICALLY from players who
move between two top-flight leagues ("bridging players"), rather than assuming
any fixed league-strength constant.

METHOD (bias-aware)
-------------------
1. For each player-season, take their PRIMARY domestic league (most minutes).
2. A "bridge" = two consecutive seasons where the primary league changed, with
   >= MIN_MINUTES in each side (so a per-90 rate is meaningful).
3. For a league pair (A->B) and a stat, pool across all bridging players:
       pre_rate  = Σ pre_count  / (Σ pre_minutes  / 90)
       post_rate = Σ post_count / (Σ post_minutes / 90)
       factor_raw = post_rate / pre_rate
   Pooling is minutes-weighted by construction and avoids per-player division blow-ups.
4. Shrink in LOG space toward 0 (factor 1.0 = "no change") by sample size:
       factor = exp( n/(n+K) * log(factor_raw) )
   so a pair backed by few players is pulled toward "no adjustment" instead of
   being trusted at face value (empirical-Bayes flavour; see roadmap 5.4).

WHY NOT A SINGLE LEAGUE-STRENGTH NUMBER
   Stats translate differently (finishing vs assisting vs defending), so factors
   are per-stat. The estimate still carries selection bias (only players good
   enough to be bought move), regression-to-mean and role-change effects — hence
   the shrinkage and the low-confidence flag. Treat factors as estimates with
   uncertainty, not constants.

NOTE: this dataset has NO second-tier leagues (no Championship/GB2). All 32
leagues are top flights, so factors are top-flight <-> top-flight.

Inputs : appearances.csv (goals/assists, all leagues), unified_player_features_clean.csv
         (shots & defensive actions, Big 5 only)
Output : league_conversion_factors.csv   (long format, versioned)
"""

import datetime as dt
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "league_conversion_factors.csv"

MIN_MINUTES = 900        # ~10 full matches each side of the move
MIN_PLAYERS = 5          # below this -> low-confidence flag (still shrunk hard)
SHRINK_K = 10            # log-space shrinkage strength toward factor 1.0
VERSION = dt.date.today().isoformat()

FBREF_TO_TM = {
    "ENG-Premier League": "GB1", "ESP-La Liga": "ES1", "GER-Bundesliga": "L1",
    "ITA-Serie A": "IT1", "FRA-Ligue 1": "FR1",
}


# --------------------------------------------------------------------------- #
# Build long per-(player, season, league, stat) count + minutes tables
# --------------------------------------------------------------------------- #
def _domestic_league_ids() -> set:
    c = pd.read_csv(DATA_DIR / "competitions.csv")
    return set(c.loc[c.type == "domestic_league", "competition_id"])


def stats_from_appearances() -> pd.DataFrame:
    """goals/assists counts + minutes per player-season-(primary league)."""
    a = pd.read_csv(DATA_DIR / "appearances.csv",
                    usecols=["player_id", "competition_id", "date",
                             "minutes_played", "goals", "assists"])
    a = a[a["competition_id"].isin(_domestic_league_ids())].copy()
    d = pd.to_datetime(a["date"], errors="coerce")
    a["season"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)

    g = (a.groupby(["player_id", "season", "competition_id"], as_index=False)
           .agg(minutes=("minutes_played", "sum"),
                goals=("goals", "sum"),
                assists=("assists", "sum")))
    # primary league for the season = most minutes
    g = g.sort_values("minutes", ascending=False).drop_duplicates(["player_id", "season"])
    g["ga"] = g["goals"] + g["assists"]
    long = g.melt(id_vars=["player_id", "season", "competition_id", "minutes"],
                  value_vars=["goals", "assists", "ga"],
                  var_name="stat", value_name="count")
    long = long.rename(columns={"competition_id": "league"})
    return long[["player_id", "season", "league", "stat", "count", "minutes"]]


def stats_from_clean() -> pd.DataFrame:
    """shots & defensive-action counts + minutes per player-season-league (Big 5)."""
    df = pd.read_csv("unified_player_features_clean.csv", low_memory=False)
    df = df[df["tm_player_id"].notna()].copy()
    df["player_id"] = df["tm_player_id"].astype(int)
    df["season"] = 2000 + (df["season"] // 100)          # 1920 -> 2019
    df["league"] = df["tm_league"].map(FBREF_TO_TM).fillna(df["league"].map(FBREF_TO_TM))
    df = df[df["league"].notna()]
    df["minutes"] = df["playing_time_min"]

    nineties = df["playing_time_90s"].replace(0, np.nan)
    df["shots"] = df.get("shooting_standard_sh_per_90", 0) * nineties
    df["def_actions"] = (df.get("misc_performance_int", 0).fillna(0)
                         + df.get("misc_performance_tklw", 0).fillna(0))
    # primary league per season = most minutes
    df = df.sort_values("minutes", ascending=False).drop_duplicates(["player_id", "season"])
    long = df.melt(id_vars=["player_id", "season", "league", "minutes"],
                   value_vars=["shots", "def_actions"],
                   var_name="stat", value_name="count")
    long = long.dropna(subset=["count", "minutes"])
    return long[["player_id", "season", "league", "stat", "count", "minutes"]]


# --------------------------------------------------------------------------- #
# Bridge detection + factor estimation
# --------------------------------------------------------------------------- #
def compute_factors(long: pd.DataFrame) -> pd.DataFrame:
    out = []
    for stat, s in long.groupby("stat"):
        s = s[s["minutes"] >= MIN_MINUTES].sort_values(["player_id", "season"])
        nxt = s.groupby("player_id").shift(-1)
        bridge = pd.DataFrame({
            "from_league": s["league"], "to_league": nxt["league"],
            "season_gap": nxt["season"] - s["season"],
            "pre_count": s["count"], "pre_min": s["minutes"],
            "post_count": nxt["count"], "post_min": nxt["minutes"],
        })
        bridge = bridge[(bridge["from_league"] != bridge["to_league"])
                        & (bridge["season_gap"] == 1)
                        & bridge["post_min"].notna()]
        if bridge.empty:
            continue
        grp = bridge.groupby(["from_league", "to_league"])
        agg = grp.agg(n_players=("pre_count", "size"),
                      pre_count=("pre_count", "sum"), pre_min=("pre_min", "sum"),
                      post_count=("post_count", "sum"), post_min=("post_min", "sum")).reset_index()
        pre_rate = agg["pre_count"] / (agg["pre_min"] / 90)
        post_rate = agg["post_count"] / (agg["post_min"] / 90)
        agg["factor_raw"] = (post_rate / pre_rate).replace([np.inf, -np.inf], np.nan)
        w = agg["n_players"] / (agg["n_players"] + SHRINK_K)
        agg["factor_shrunk"] = np.exp(w * np.log(agg["factor_raw"].clip(lower=1e-6)))
        agg["stat"] = stat
        agg["low_confidence"] = (agg["n_players"] < MIN_PLAYERS).astype(int)
        out.append(agg)
    res = pd.concat(out, ignore_index=True)
    res["version"] = VERSION
    return res[["stat", "from_league", "to_league", "n_players",
                "pre_min", "post_min", "factor_raw", "factor_shrunk",
                "low_confidence", "version"]]


def main() -> None:
    long = pd.concat([stats_from_appearances(), stats_from_clean()], ignore_index=True)
    factors = compute_factors(long)
    factors = factors.sort_values(["stat", "n_players"], ascending=[True, False])
    factors.to_csv(OUT_PATH, index=False)

    print(f"factor rows: {len(factors):,}  (stats: {factors.stat.nunique()}, "
          f"league pairs: {factors[['from_league','to_league']].drop_duplicates().shape[0]})")
    print("per-stat pair counts:")
    print(factors.groupby("stat").agg(pairs=("factor_raw", "size"),
                                      well_sampled=("low_confidence", lambda x: int((x == 0).sum()))
                                      ).to_string())
    print(f"\nsaved -> {OUT_PATH.name} (version {VERSION})")


if __name__ == "__main__":
    main()
