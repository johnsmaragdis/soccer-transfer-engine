"""
Phase 3.6 — Team-Style Features (pragmatic build)
=================================================
A per club-season tactical/style profile, joinable to each player via the club
they were at (for a transfer: destination style via to_club + post-season,
origin style via from_club + pre-season).

Sources actually on disk:
  club_strength.csv : results-based output (goals for/against, ppg, dominance,
                      cross-league strength) — built in club_strength.py.
  games.csv         : per-game formations (91% populated) -> tactical SHAPE.

Style axes produced (per club-season):
  attack_intensity_z   : goals scored per game, std-ised WITHIN league-season
  defensive_solidity_z : (fewer goals conceded) per game, std-ised within league-season
  dominance            : cross_league_strength (form + league strength)
  formation / n_def / n_mid / n_fwd / back3 / attacking_shape : tactical shape

LIMITATION (documented): true press/possession metrics — PPDA, progressive carry
%, defensive line height — need event data, which we only have for ~30% of Big-5
rows (sparse StatsBomb) and no non-Big-5 leagues (see the Phase-4 data-source
note). So this profile captures OUTPUT and SHAPE, not pressing style. Upgrade
once broader event data is available (ScraperFC / paid feed).

Output: team_style.csv  keyed by (club_id, season, competition_id).
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import league_normalization as ln

DATA_DIR = tc.DATA_DIR
CS_PATH = Path(__file__).resolve().parent / "club_strength.csv"
OUT_PATH = Path(__file__).resolve().parent / "team_style.csv"


def parse_formation(s: str):
    """'4-2-3-1' -> (4 def, 5 mid, 1 fwd); ignores trailing words ('4-4-2 double 6')."""
    if pd.isna(s):
        return (np.nan, np.nan, np.nan)
    core = str(s).split()[0]
    parts = [int(x) for x in core.split("-") if x.isdigit()]
    if len(parts) < 2 or sum(parts) > 11 or sum(parts) < 8:
        return (np.nan, np.nan, np.nan)
    return (parts[0], sum(parts[1:-1]), parts[-1])


def modal_formations() -> pd.DataFrame:
    g = pd.read_csv(DATA_DIR / "games.csv",
                    usecols=["competition_id", "date", "home_club_id", "away_club_id",
                             "home_club_formation", "away_club_formation"])
    g = g[g["competition_id"].isin(ln._domestic_league_ids())].copy()
    d = pd.to_datetime(g["date"], errors="coerce")
    g["season"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)

    home = g[["home_club_id", "season", "home_club_formation"]].rename(
        columns={"home_club_id": "club_id", "home_club_formation": "formation"})
    away = g[["away_club_id", "season", "away_club_formation"]].rename(
        columns={"away_club_id": "club_id", "away_club_formation": "formation"})
    long = pd.concat([home, away], ignore_index=True).dropna(subset=["formation"])
    # most-used formation per club-season
    modal = (long.groupby(["club_id", "season", "formation"]).size()
                 .reset_index(name="n").sort_values("n", ascending=False)
                 .drop_duplicates(["club_id", "season"]))
    modal[["n_def", "n_mid", "n_fwd"]] = modal["formation"].apply(
        lambda s: pd.Series(parse_formation(s)))
    modal["back3"] = (modal["n_def"] == 3).astype("Int64")
    modal["attacking_shape"] = (modal["n_fwd"] >= 3).astype("Int64")
    return modal[["club_id", "season", "formation", "n_def", "n_mid", "n_fwd",
                  "back3", "attacking_shape"]]


def main() -> None:
    cs = pd.read_csv(CS_PATH)
    cs["goals_for_pg"] = cs["goals_for"] / cs["games"]
    cs["goals_against_pg"] = cs["goals_against"] / cs["games"]

    def _z(x):
        sd = x.std()
        return (x - x.mean()) / sd if sd and not np.isnan(sd) else x * 0.0
    grp = cs.groupby(["competition_id", "season"])
    cs["attack_intensity_z"] = grp["goals_for_pg"].transform(_z).round(3)
    cs["defensive_solidity_z"] = grp["goals_against_pg"].transform(lambda x: -_z(x)).round(3)

    style = cs.merge(modal_formations(), on=["club_id", "season"], how="left")
    out_cols = ["club_id", "season", "competition_id",
                "attack_intensity_z", "defensive_solidity_z",
                "cross_league_strength", "league_strength_z", "ppg_z",
                "goals_for_pg", "goals_against_pg",
                "formation", "n_def", "n_mid", "n_fwd", "back3", "attacking_shape"]
    style = style[out_cols].rename(columns={"cross_league_strength": "dominance"})
    style.to_csv(OUT_PATH, index=False)

    cn = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name"]).set_index("club_id")["name"]
    print(f"club-seasons: {len(style):,}  | formation coverage: "
          f"{style.formation.notna().mean():.0%}")
    print(f"back-3 share: {style.back3.mean():.1%} | attacking-shape share: {style.attacking_shape.mean():.1%}")
    print("\nsanity — most attacking sides (attack_intensity_z, Big-5 recent):")
    big5 = style[style.competition_id.isin(["GB1","ES1","L1","IT1","FR1"]) & (style.season>=2018)]
    for _, r in big5.sort_values("attack_intensity_z", ascending=False).head(6).iterrows():
        print(f"   {cn.get(r.club_id,'?')[:24]:24} {int(r.season)} {r.competition_id} "
              f"atk={r.attack_intensity_z:+.2f} def={r.defensive_solidity_z:+.2f} "
              f"form={r.formation} dom={r.dominance:+.2f}")
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
