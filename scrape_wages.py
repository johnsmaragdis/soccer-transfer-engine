"""
ScraperFC Capology Wage Scraper  (SCAFFOLD — verify the API first, run LOCALLY)
==============================================================================
Gets the real wage data that 9.3 currently PROXIES from market value. Capology
publishes per-player salaries; ScraperFC has a Capology scraper.

Output: wages.csv  (player, club, league, season, weekly_gross_eur, annual_gross_eur)
        -> later mapped to TM player_id and fed into squad_fit.total_cost,
           replacing the league-multiple wage estimate with actual figures.

VERIFY FIRST (same dance as FBref — the API/league names are version-specific):
    python
    >>> import ScraperFC as sfc
    >>> cap = sfc.Capology()
    >>> print([m for m in dir(cap) if not m.startswith("_")])   # the scrape method name
    >>> help(cap.scrape_salaries)        # or whatever the method is — args + valid leagues
    >>> cap.scrape_salaries("2023-2024", "zzz")   # bad league -> error lists valid names
Then fix CAP_METHOD, CAP_LEAGUES, and the year format below to match, and run.

NOTE: Capology renders via JavaScript, so ScraperFC may use Selenium here — if it
errors on a driver, install Chrome (Selenium 4.6+ auto-manages the driver).
"""

import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import ScraperFC as sfc
except ImportError:
    sys.exit("ScraperFC not installed.  pip install ScraperFC")

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "wages.csv"
SLEEP = 6
CAP_METHOD = "scrape_salaries"          # <-- VERIFY against dir(cap)

# Capology league strings -> TM competition_id.  <-- VERIFY against the valid list
CAP_LEAGUES = {
    "Premier League": "GB1", "La Liga": "ES1", "Serie A": "IT1", "Bundesliga": "L1",
    "Ligue 1": "FR1", "Eredivisie": "NL1", "Primeira Liga": "PO1",
    "Saudi Pro League": "SA1", "MLS": "MLS1",
}
SEASONS = ["2023-2024", "2024-2025"]
# rough EUR conversion if Capology returns GBP/USD (set per your output)
TO_EUR = {"GBP": 1.17, "USD": 0.92, "EUR": 1.0}


def find(df, *kws):
    for c in df.columns:
        if all(k in str(c).lower() for k in kws):
            return c
    return None


def main():
    cap = sfc.Capology()
    scrape = getattr(cap, CAP_METHOD, None)
    if scrape is None:
        sys.exit(f"'{CAP_METHOD}' not found — run dir(sfc.Capology()) and set CAP_METHOD.")

    frames = []
    for league, comp in CAP_LEAGUES.items():
        for year in SEASONS:
            try:
                df = scrape(year, league)
            except Exception as e:
                print(f"  ! {league} {year}: {e}"); time.sleep(SLEEP); continue
            if not isinstance(df, pd.DataFrame) or df.empty:
                print(f"  - {league} {year}: empty"); time.sleep(SLEEP); continue
            df = df.copy()
            df.columns = [str(c) for c in df.columns]
            name = find(df, "player") or find(df, "name")
            club = find(df, "club") or find(df, "team")
            weekly = find(df, "weekly", "gross") or find(df, "weekly")
            annual = find(df, "annual", "gross") or find(df, "gross") or find(df, "salary")
            out = pd.DataFrame({
                "player": df[name] if name else np.nan,
                "club": df[club] if club else np.nan,
                "weekly_gross": pd.to_numeric(df[weekly], errors="coerce") if weekly else np.nan,
                "annual_gross": pd.to_numeric(df[annual], errors="coerce") if annual else np.nan,
            })
            out["tm_comp"] = comp; out["season_start"] = int(year.split("-")[0])
            print(f"  + {league} {year}: {len(out)} players")
            frames.append(out); time.sleep(SLEEP)

    if not frames:
        sys.exit("Nothing scraped — verify CAP_METHOD / CAP_LEAGUES against your version.")
    pd.concat(frames, ignore_index=True).to_csv(OUT_PATH, index=False)
    print(f"\nsaved -> {OUT_PATH.name}  (next: map names to TM player_id, feed into squad_fit.total_cost)")


if __name__ == "__main__":
    main()
