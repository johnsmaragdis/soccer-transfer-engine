"""
Corrective pass over unified_player_features_clean.csv.

The entity resolver (football_pipeline.resolve_player_names) matched FBref/StatsBomb
player names to Transfermarkt names with rapidfuzz.WRatio and NO birth-year/club
disambiguation, so a full FBref name could be matched to a different TM player with a
similar (often shorter, mononym) name — e.g. "Alexandre Oukidja" -> "Alex", or one of
two players literally named "Aaron Ramsey". Those rows carry the WRONG player's Big-5
skill stats, which then feed `skill_comp` in player_quality.

Every matched row carries BOTH the FBref birth year (`born`) and the TM date_of_birth.
Where they disagree by more than a year the match is a different person. This script
nulls `tm_player_id` on those rows so load_skill_metrics() simply drops them (the player
falls back to "no Big-5 skill data" → a 0 skill bonus, never a penalty), instead of
inheriting someone else's numbers. Rows where the TM DOB is missing can't be checked and
are left untouched. A one-time .raw backup is kept.

Idempotent. Run:  python3 fix_entity_matches.py
"""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
CLEAN = HERE / "unified_player_features_clean.csv"
BACKUP = HERE / "unified_player_features_clean.raw.csv"
YEAR_TOL = 1   # allow ±1yr (FBref 'born' is a year; off-by-one around Jan/Dec is benign)


def _year(s):
    return pd.to_datetime(s, errors="coerce").dt.year


def main():
    df = pd.read_csv(CLEAN, low_memory=False)
    if not BACKUP.exists():                       # preserve the un-repaired artifact once
        df.to_csv(BACKUP, index=False)
        print(f"backup written: {BACKUP.name}")

    fb_yr = pd.to_numeric(df["born"], errors="coerce")
    tm_yr = _year(df["date_of_birth"])
    have_id = df["tm_player_id"].notna()
    checkable = have_id & fb_yr.notna() & tm_yr.notna()
    mismatch = checkable & ((fb_yr - tm_yr).abs() > YEAR_TOL)

    n_rows = int(mismatch.sum())
    n_players = int(df.loc[mismatch, "tm_player_id"].nunique())
    print(f"matched rows with a TM id        : {int(have_id.sum()):,}")
    print(f"  checkable (both birth years)   : {int(checkable.sum()):,}")
    print(f"  birth-year mismatch  >{YEAR_TOL}yr     : {n_rows:,} rows / {n_players} players  "
          f"({100*n_rows/max(int(checkable.sum()),1):.1f}% of checkable)")

    df.loc[mismatch, "tm_player_id"] = np.nan      # sever the bad link
    df.to_csv(CLEAN, index=False)
    print(f"nulled tm_player_id on {n_rows:,} rows → {CLEAN.name} rewritten")


if __name__ == "__main__":
    main()
