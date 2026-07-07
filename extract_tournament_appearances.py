"""
StatsBomb Tournament-Appearance Extraction  (feeds Phase 3.4)
=============================================================
Produces the table the tournament-premium feature needs but the main pipeline
doesn't keep: WHICH players actually appeared in WHICH major tournament.

Run this LOCALLY (needs network for StatsBomb open data):
    python extract_tournament_appearances.py

Output: tournament_appearances.csv
    sb_player_id, sb_player_name, tournament, year, matches, minutes

How it works
  1. Auto-discovers the available seasons for the men's World Cup (43), UEFA Euro
     (55) and Copa America (223) from sb.competitions() — no hand-entered season
     IDs to get wrong — filtered to year >= MIN_YEAR.
  2. For every match, reads lineups; a player "appeared" if they took the field
     (non-empty positions). Minutes are summed when StatsBomb provides them.
  3. Aggregates to one row per player-tournament-year.

Notes
  * statsbombpy caches responses, but the first run pulls every match lineup, so
    it takes a few minutes. Be patient / let it cache.
  * Player identity is StatsBomb's. Phase 3.4 will resolve sb_player_name to your
    Transfermarkt tm_player_id (reuse the pipeline's resolve_player_names mapping,
    or fuzzy-match) before joining to transfers.
"""

import sys
import warnings
import pandas as pd

# statsbombpy warns on every call that no credentials were supplied — harmless,
# we're intentionally using the free open data. Silence the spam.
warnings.filterwarnings("ignore", message="credentials were not supplied")

try:
    from statsbombpy import sb
except ImportError:
    sys.exit("statsbombpy not installed. Run: pip install statsbombpy")

TARGET_COMPETITIONS = {43: "World Cup", 55: "Euro", 223: "Copa America"}  # men's
MIN_YEAR = 2018          # only tournaments overlapping the FBref feature window
OUT_PATH = "tournament_appearances.csv"


def _minutes_from_positions(positions) -> float:
    """Best-effort minutes from a StatsBomb lineup 'positions' list."""
    if not isinstance(positions, list):
        return float("nan")
    total, have = 0.0, False
    for p in positions:
        m = p.get("minutes") if isinstance(p, dict) else None
        if m is not None:
            total += float(m); have = True
    return total if have else float("nan")


def discover_tournaments() -> pd.DataFrame:
    comps = sb.competitions()
    comps = comps[comps["competition_id"].isin(TARGET_COMPETITIONS)]
    if "competition_gender" in comps.columns:
        comps = comps[comps["competition_gender"] == "male"]
    comps = comps.copy()
    comps["year"] = comps["season_name"].astype(str).str.extract(r"(\d{4})").astype(float)
    comps = comps[comps["year"] >= MIN_YEAR]
    comps["tournament"] = comps["competition_id"].map(TARGET_COMPETITIONS)
    return comps[["competition_id", "season_id", "tournament", "year"]].dropna()


def main() -> None:
    tourneys = discover_tournaments()
    if tourneys.empty:
        sys.exit("No matching tournaments found in StatsBomb open data.")
    print("Tournaments to extract:")
    for _, t in tourneys.iterrows():
        print(f"  {t.tournament} {int(t.year)} (comp {int(t.competition_id)}, season {int(t.season_id)})")

    rows = []
    for _, t in tourneys.iterrows():
        try:
            matches = sb.matches(competition_id=int(t.competition_id), season_id=int(t.season_id))
        except Exception as e:
            print(f"  ! skipping {t.tournament} {int(t.year)}: {e}")
            continue
        print(f"  {t.tournament} {int(t.year)}: {len(matches)} matches...")
        for mid in matches["match_id"]:
            try:
                lineups = sb.lineups(match_id=int(mid))   # dict: team -> DataFrame
            except Exception:
                continue
            for _, df in lineups.items():
                for _, p in df.iterrows():
                    positions = p.get("positions")
                    appeared = isinstance(positions, list) and len(positions) > 0
                    if not appeared:
                        continue
                    rows.append({
                        "sb_player_id": p.get("player_id"),
                        "sb_player_name": p.get("player_name"),
                        "tournament": t.tournament,
                        "year": int(t.year),
                        "minutes": _minutes_from_positions(positions),
                    })

    if not rows:
        sys.exit("No appearances collected (check network / statsbombpy).")
    raw = pd.DataFrame(rows)
    agg = (raw.groupby(["sb_player_id", "sb_player_name", "tournament", "year"], as_index=False)
              .agg(matches=("minutes", "size"), minutes=("minutes", "sum")))
    agg.to_csv(OUT_PATH, index=False)
    print(f"\nplayers x tournaments: {len(agg):,}  | distinct players: {agg.sb_player_id.nunique():,}")
    print(f"saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
