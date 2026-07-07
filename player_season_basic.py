"""
Broad Player-Season Basic Features  (coverage expansion)
========================================================
Per-90 basics (goals/assists/cards/minutes) per player-season for ALL 32 top
flights, straight from appearances.csv — not just the Big 5. This lets the
models include players who never appeared in a Big-5 league, expanding the
trainable transfer history well beyond the FBref window.

Primary league per season = the league the player logged the most minutes in.
Minutes are real (summed minutes_played), so per-90 is honest (no full-90 assumption).

Output: player_season_basic.csv  keyed by (player_id, season_start)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import league_normalization as ln

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "player_season_basic.csv"


def main() -> None:
    a = pd.read_csv(DATA_DIR / "appearances.csv",
                    usecols=["player_id", "competition_id", "date", "minutes_played",
                             "goals", "assists", "yellow_cards", "red_cards"])
    a = a[a["competition_id"].isin(ln._domestic_league_ids())].copy()
    d = pd.to_datetime(a["date"], errors="coerce")
    a["season_start"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)

    g = (a.groupby(["player_id", "season_start", "competition_id"], as_index=False)
           .agg(pre_minutes=("minutes_played", "sum"), pre_games=("minutes_played", "size"),
                goals=("goals", "sum"), assists=("assists", "sum"),
                yellow=("yellow_cards", "sum"), red=("red_cards", "sum")))
    # primary league per season = most minutes
    g = g.sort_values("pre_minutes", ascending=False).drop_duplicates(["player_id", "season_start"])

    nm = (g["pre_minutes"] / 90).replace(0, np.nan)
    g["goals_p90"] = (g["goals"] / nm).round(4)
    g["assists_p90"] = (g["assists"] / nm).round(4)
    g["ga_p90"] = ((g["goals"] + g["assists"]) / nm).round(4)
    g["yellow_p90"] = (g["yellow"] / nm).round(4)
    g["red_p90"] = (g["red"] / nm).round(4)
    g = g.rename(columns={"competition_id": "pre_league"})

    cols = ["player_id", "season_start", "pre_league", "pre_minutes", "pre_games",
            "goals_p90", "assists_p90", "ga_p90", "yellow_p90", "red_p90"]
    g[cols].to_csv(OUT_PATH, index=False)
    print(f"player-seasons: {len(g):,}  | distinct players: {g.player_id.nunique():,}  "
          f"| leagues: {g.pre_league.nunique()}  | seasons {g.season_start.min()}-{g.season_start.max()}")
    print(f"saved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
