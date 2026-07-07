"""
Club-Strength Aggregation (DRAFT)
=================================
Derives per club-season strength metrics from match results — an unused signal
on disk (club_games.csv + games.csv) and one of the strongest fee/MV drivers.
Also the foundation for the Phase 2.4 "club success delta" label and the Phase 9
squad analyser.

Sources
  club_games.csv : one row per club per game (own_goals, opponent_goals, is_win,
                   own_position, hosting) — already from the club's perspective.
  games.csv      : game_id -> competition_id + date (to assign season & league).

Output
  club_strength.csv  keyed by (club_id, season, competition_id).

Metrics per club-season (domestic-league games only):
  games, wins, draws, losses, points (3/1/0), ppg, goals_for, goals_against,
  goal_diff, gd_per_game, win_rate, avg_league_position,
  ppg_z  = standardised PPG WITHIN (competition, season) so strength is relative
           to the league that season (not mixed across leagues/eras).

NOTE: draft — season is derived from match date (Jul–Jun) to match the rest of
the project; thresholds and the z-scoring window are easy to tune.
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import league_normalization as ln

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "club_strength.csv"
MIN_GAMES = 5            # need a few league games for a meaningful rate


def league_strength_index() -> pd.Series:
    """Standardised league strength derived from the validated 3.5 conversion
    factors: a league is 'strong' if players' goal output DROPS when they move
    into it. strength = -(minutes-weighted mean log goal-factor INTO the league).
    Celtic dominating Scotland (high ppg_z) is NOT as strong as a mid-PL side;
    this league term restores cross-league comparability and keeps the PL on top.

    (Median player MV per league was tried and rejected — roster-depth coverage
    biased it, ranking Brazil above the Premier League.)
    """
    f = pd.read_csv(Path(__file__).resolve().parent / "league_conversion_factors.csv")
    g = f[(f["stat"] == "goals") & (f["n_players"] >= 10)].copy()
    g["wlf"] = np.log(g["factor_raw"]) * g["n_players"]
    agg = g.groupby("to_league").agg(wsum=("wlf", "sum"), nsum=("n_players", "sum"))
    strength = -(agg["wsum"] / agg["nsum"])          # higher = harder to score in = stronger
    return ((strength - strength.mean()) / strength.std()).rename("league_strength_z")


def main() -> None:
    cg = pd.read_csv(DATA_DIR / "club_games.csv",
                     usecols=["game_id", "club_id", "own_goals", "opponent_goals",
                              "own_position", "is_win"])
    games = pd.read_csv(DATA_DIR / "games.csv", usecols=["game_id", "competition_id", "date"])

    df = cg.merge(games, on="game_id", how="left")
    df = df[df["competition_id"].isin(ln._domestic_league_ids())].copy()   # league games only
    d = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)

    # result from goals (is_win marks wins only; derive draws/losses too)
    df["win"] = (df["own_goals"] > df["opponent_goals"]).astype(int)
    df["draw"] = (df["own_goals"] == df["opponent_goals"]).astype(int)
    df["loss"] = (df["own_goals"] < df["opponent_goals"]).astype(int)
    df["points"] = 3 * df["win"] + df["draw"]

    # a club's primary domestic league that season = competition with most games
    primary = (df.groupby(["club_id", "season", "competition_id"]).size()
                 .reset_index(name="n")
                 .sort_values("n", ascending=False)
                 .drop_duplicates(["club_id", "season"])[["club_id", "season", "competition_id"]])
    df = df.merge(primary, on=["club_id", "season", "competition_id"], how="inner")

    g = (df.groupby(["club_id", "season", "competition_id"], as_index=False)
           .agg(games=("game_id", "size"),
                wins=("win", "sum"), draws=("draw", "sum"), losses=("loss", "sum"),
                points=("points", "sum"),
                goals_for=("own_goals", "sum"), goals_against=("opponent_goals", "sum"),
                avg_league_position=("own_position", "mean")))
    g = g[g["games"] >= MIN_GAMES].copy()

    g["ppg"] = (g["points"] / g["games"]).round(3)
    g["goal_diff"] = g["goals_for"] - g["goals_against"]
    g["gd_per_game"] = (g["goal_diff"] / g["games"]).round(3)
    g["win_rate"] = (g["wins"] / g["games"]).round(3)
    g["avg_league_position"] = g["avg_league_position"].round(2)

    # strength relative to the league that season
    def _z(x):
        sd = x.std()
        return (x - x.mean()) / sd if sd and not np.isnan(sd) else x * 0.0
    g["ppg_z"] = (g.groupby(["competition_id", "season"])["ppg"].transform(_z)).round(3)

    # cross-league strength = league baseline + within-league form (both std-ised)
    ls = league_strength_index()
    g["league_strength_z"] = g["competition_id"].map(ls).round(3)
    g["cross_league_strength"] = (g["league_strength_z"].fillna(0) + g["ppg_z"]).round(3)

    g = g.sort_values(["season", "competition_id", "ppg"], ascending=[False, True, False])
    g.to_csv(OUT_PATH, index=False)

    clubname = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name"]).set_index("club_id")["name"]
    print(f"club-seasons: {len(g):,}  "
          f"(clubs {g.club_id.nunique():,}, leagues {g.competition_id.nunique()}, "
          f"seasons {g.season.min()}–{g.season.max()})")
    print("\ntop WITHIN-LEAGUE form (ppg_z) — dominant champions, any league:")
    for _, r in g.sort_values("ppg_z", ascending=False).head(5).iterrows():
        print(f"   {clubname.get(r.club_id,'?')[:24]:24} {int(r.season)} {r.competition_id:4} "
              f"ppg_z={r.ppg_z:+.2f}  xleague={r.cross_league_strength:+.2f}")
    print("\ntop CROSS-LEAGUE strength — should now favour strong-league giants over\n"
          "minor-league dominators (the Celtic-vs-Liverpool fix):")
    for _, r in g.sort_values("cross_league_strength", ascending=False).head(8).iterrows():
        print(f"   {clubname.get(r.club_id,'?')[:24]:24} {int(r.season)} {r.competition_id:4} "
              f"ppg_z={r.ppg_z:+.2f} + lg={r.league_strength_z:+.2f} = {r.cross_league_strength:+.2f}")
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
