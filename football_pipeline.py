"""
Football Recruitment Data Pipeline
====================================
Pulls player stats from FBref (via soccerdata), transfer/market value data
from Transfermarkt CSV files (dcaribou/transfermarkt-datasets), and event
data from StatsBomb Open Data. Merges everything into a unified player
feature table ready for model training.

Install dependencies:
    pip install soccerdata statsbombpy rapidfuzz pandas numpy tqdm

Download Transfermarkt CSVs from:
    https://github.com/dcaribou/transfermarkt-datasets/tree/master/data
    (or Kaggle: https://www.kaggle.com/datasets/davidcariboo/player-scores)

Required CSV files (place in the folder set by TM_DATA_DIR):
    players.csv
    transfers.csv
    player_valuations.csv
    appearances.csv
    games.csv
    clubs.csv
    competitions.csv
"""

import os
import pandas as pd
import numpy as np
from rapidfuzz import process, fuzz
from tqdm import tqdm
import warnings
import logging
import time

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────

# Folder containing the downloaded Transfermarkt CSV files
TM_DATA_DIR = "transfermarkt_data"   # change this to wherever you saved the CSVs

LEAGUES = [
    # ── Top 5 ──────────────────────────────────────
    "ENG-Premier League",
    "ESP-La Liga",
    "GER-Bundesliga",
    "ITA-Serie A",
    "FRA-Ligue 1",

    # ── Major feeder leagues ───────────────────────
    "NED-Eredivisie",
    "POR-Primeira Liga",
    "ENG-Championship",

    # ── Secondary destination leagues ─────────────
    "BEL-First Division A",
    "SCO-Premiership",
    "TUR-Süper Lig",
    "BRA-Série A",
    "USA-MLS",
]

# 9 seasons including 2024-25 (complete) and 2025-26 (in progress)
SEASONS = [
    "2017-2018",
    "2018-2019",
    "2019-2020",
    "2020-2021",
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",   # fully available on FBref and Transfermarkt
    "2025-2026",   # partially available — FBref updates during season
]

# Transfermarkt competition IDs used in the dcaribou CSV dataset.
# NOTE: this is the canonical league universe for the FEATURE pipeline. Only
# clubs/players in these leagues are loaded. (ENG-Championship/GB2 was removed:
# the dcaribou dataset contains no second-tier leagues, so it loaded zero rows.)
TM_COMPETITION_IDS = {
    "ENG-Premier League":   "GB1",
    "ESP-La Liga":          "ES1",
    "GER-Bundesliga":       "L1",
    "ITA-Serie A":          "IT1",
    "FRA-Ligue 1":          "FR1",
    "NED-Eredivisie":       "NL1",
    "POR-Primeira Liga":    "PO1",
    "BEL-First Division A": "BE1",
    "SCO-Premiership":      "SC1",
    "TUR-Süper Lig":        "TR1",
    "BRA-Série A":          "BRA1",
    "USA-MLS":              "MLS1",
}

# StatsBomb open data — all currently available competitions
# Full list: https://github.com/statsbomb/open-data
SB_COMPETITIONS = [
    # Premier League
    {"competition_id": 2,  "season_id": 27,  "name": "Premier League 2015/16"},
    {"competition_id": 2,  "season_id": 44,  "name": "Premier League 2003/04"},
    # La Liga
    {"competition_id": 11, "season_id": 1,   "name": "La Liga 2005/06"},
    {"competition_id": 11, "season_id": 2,   "name": "La Liga 2006/07"},
    {"competition_id": 11, "season_id": 26,  "name": "La Liga 2018/19"},
    {"competition_id": 11, "season_id": 27,  "name": "La Liga 2019/20"},
    {"competition_id": 11, "season_id": 37,  "name": "La Liga 2020/21"},
    {"competition_id": 11, "season_id": 42,  "name": "La Liga 2021/22"},
    # Champions League
    {"competition_id": 16, "season_id": 1,   "name": "Champions League 2018/19"},
    {"competition_id": 16, "season_id": 37,  "name": "Champions League 2020/21"},
    # FIFA World Cup
    {"competition_id": 43, "season_id": 3,   "name": "World Cup 2018"},
    {"competition_id": 43, "season_id": 106, "name": "World Cup 2022"},

    # ── DRAFT ADDITIONS (verify IDs locally before enabling) ──────────────
    # Rationale: StatsBomb joins onto the FBref spine (2017/18–2025/26), so only
    # SB seasons INSIDE that window add coverage. The high-value additions are
    # recent international tournaments — they overlap the window AND feed the
    # Phase 3.4 tournament-premium feature. Pre-2017 SB seasons (PL 03/04,
    # La Liga 05/06–06/07) join to almost no spine players and can be dropped.
    #
    # competition_id values below are stable in StatsBomb open data; season_id
    # values MUST be confirmed against `statsbombpy.sb.competitions()` locally,
    # because StatsBomb reassigns them. Fill the None values, then uncomment.
    #   {"competition_id": 55,  "season_id": None, "name": "UEFA Euro 2020"},
    #   {"competition_id": 55,  "season_id": None, "name": "UEFA Euro 2024"},
    #   {"competition_id": 223, "season_id": None, "name": "Copa America 2024"},
    # Optional, if released free and inside the window:
    #   {"competition_id": 11,  "season_id": None, "name": "La Liga 2022/23+"},

]

FUZZY_MATCH_THRESHOLD = 85
OUTPUT_PATH = "unified_player_features.csv"

# Cache directory for FBref wage data scraped directly.
FBREF_DIRECT_CACHE_DIR = os.path.expanduser("~/soccerdata/data/FBref_direct")

# ── FBref coverage ────────────────────────────────────────────────────────────
# soccerdata's FBref reader uses a Big 5 combined endpoint — reliable, cached.
# Non-Big5 individual league pages are protected by Cloudflare/CAPTCHA and
# cannot be scraped directly.  Those leagues are covered by Transfermarkt CSVs
# (appearances, valuations, transfers) which provide goals/assists/minutes/cards.
#
# Coverage summary:
#   FBref + TM  →  ENG-Premier League, ESP-La Liga, GER-Bundesliga,
#                  ITA-Serie A, FRA-Ligue 1
#   TM only     →  NED-Eredivisie, POR-Primeira Liga, BEL-First Division A,
#                  SCO-Premiership, TUR-Süper Lig, BRA-Série A, USA-MLS
FBREF_LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "GER-Bundesliga",
    "ITA-Serie A",
    "FRA-Ligue 1",
]

# FBref wage pages — Big 5 only (same Cloudflare restriction applies to
# non-Big5 individual league wage pages).
# English leagues report in GBP; all others in EUR.
FBREF_WAGE_LEAGUES = {
    "ENG-Premier League": {"id":  9, "slug": "Premier-League", "season_fmt": "two_year"},
    "ESP-La Liga":        {"id": 12, "slug": "La-Liga",        "season_fmt": "two_year"},
    "GER-Bundesliga":     {"id": 20, "slug": "Bundesliga",     "season_fmt": "two_year"},
    "ITA-Serie A":        {"id": 11, "slug": "Serie-A",        "season_fmt": "two_year"},
    "FRA-Ligue 1":        {"id": 13, "slug": "Ligue-1",        "season_fmt": "two_year"},
}

# ── Capology ──────────────────────────────────────────────────────────────────
# Capology renders salary rows via JavaScript — pd.read_html returns 0 data rows
# regardless of the URL. Wage fetching is disabled until a JS-capable method
# is available.
#
# TO RE-ENABLE: open Chrome DevTools → Network tab → navigate to
#   https://www.capology.com/uk/premier-league/salaries/
# Filter for XHR/Fetch calls and find the internal JSON API endpoint the page
# uses to load salary data. Replace fetch_capology_wages with a direct call
# to that endpoint using requests.get().
CAPOLOGY_LEAGUES = {
    "ENG-Premier League":   "https://www.capology.com/uk/premier-league/salaries/",
    "ESP-La Liga":          "https://www.capology.com/es/la-liga/salaries/",
    "GER-Bundesliga":       "https://www.capology.com/de/bundesliga/salaries/",
    "ITA-Serie A":          "https://www.capology.com/it/serie-a/salaries/",
    "FRA-Ligue 1":          "https://www.capology.com/fr/ligue-1/salaries/",
    "POR-Primeira Liga":    "https://www.capology.com/pt/primeira-liga/salaries/",
    "ENG-Championship":     "https://www.capology.com/uk/championship/salaries/",
    "USA-MLS":              "https://www.capology.com/us/mls/salaries/",
}
# ──────────────────────────────────────────────
# 1. FBREF — PLAYER PERFORMANCE STATS
# ──────────────────────────────────────────────

FBREF_STAT_TYPES = [
    "standard",      # goals, assists, xG, xA, progressive carries/passes/receptions
    "keeper",        # save%, PSxG, clean sheets, GA90 — goalkeepers only
    "shooting",      # shots, SoT, xG, distance
    "playing_time",  # minutes, starts, +/-90, on-off differential
    "misc",          # cards, fouls, aerial duels, recoveries, PKs won/conceded
]

def fetch_fbref_stats(leagues: list, seasons: list) -> pd.DataFrame:
    """Pull per-90 player stats from FBref via soccerdata."""
    try:
        import soccerdata as sd
    except ImportError:
        raise ImportError("Run: pip install soccerdata")

    all_frames = []

    for league in tqdm(leagues, desc="FBref leagues"):
        league_frames = []
        failed_types  = []
        for stat_type in tqdm(FBREF_STAT_TYPES, desc=f"  {league} stat types", leave=False):
            try:
                fbref = sd.FBref(leagues=league, seasons=seasons)
                df = fbref.read_player_season_stats(stat_type=stat_type)
                # soccerdata returns player/season/team in the row index.
                # reset_index() promotes them to regular columns before concat.
                df = df.reset_index()
                df["league"] = league
                df["stat_type"] = stat_type
                league_frames.append(df)
                time.sleep(2)   # polite rate limiting
            except Exception as e:
                failed_types.append(stat_type)

        if league_frames:
            all_frames.extend(league_frames)
        elif failed_types:
            # All stat types failed — emit ONE summary warning per league instead
            # of five individual ones to keep the log readable.
            log.warning(
                f"FBref {league}: no data returned for any stat type "
                f"({', '.join(failed_types)}). "
                f"This league may not be fully supported by soccerdata yet — "
                f"check that the FBref_id in league_dict.json is correct."
            )

    if not all_frames:
        log.warning("No FBref data retrieved.")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined = _clean_fbref(combined)
    log.info(f"FBref: {len(combined)} player-season rows")
    return combined


def _clean_fbref(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise FBref column names and types."""
    # soccerdata returns MultiIndex (tuple) columns — flatten them first
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join(str(level) for level in col if str(level) != "").strip("_")
            for col in df.columns
        ]
    df.columns = [str(c).lower().replace(" ", "_").replace("/", "_per_") for c in df.columns]

    for col_alias in [("player", "player_name"), ("team", "squad"), ("nation", "nationality")]:
        for alias in col_alias:
            if alias in df.columns and col_alias[0] not in df.columns:
                df.rename(columns={alias: col_alias[0]}, inplace=True)

    numeric_cols = df.select_dtypes(include="object").columns.difference(
        ["player", "team", "league", "stat_type", "nationality", "pos", "season"]
    )
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def fetch_fbref_wages(
    league_configs: dict = None,
    seasons: list = None,
    cache_dir: str = FBREF_DIRECT_CACHE_DIR,
) -> pd.DataFrame:
    """
    Fetch per-player wage data from FBref's wages pages (static HTML, no JS).

    URL pattern:
        https://fbref.com/en/comps/{id}/{season}/wages/{season}-{slug}-Wages

    Cached per league/season — live fetches only happen on first run.
    Wages are stored in local currency (GBP for English leagues, EUR elsewhere)
    and also normalised to EUR.  Because player names match FBref stats exactly,
    wages join on (player, season, league) with no fuzzy matching.
    """
    import requests
    import io

    if league_configs is None:
        league_configs = FBREF_WAGE_LEAGUES
    if seasons is None:
        seasons = SEASONS

    # Reuse the same session/header approach as fetch_fbref_stats_direct
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;"
            "q=0.9,image/avif,image/webp,*/*;q=0.8"
        ),
        "Accept-Language":  "en-US,en;q=0.9",
        "Accept-Encoding":  "gzip, deflate, br",
        "Connection":       "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest":   "document",
        "Sec-Fetch-Mode":   "navigate",
        "Sec-Fetch-Site":   "none",
        "Cache-Control":    "max-age=0",
    })

    try:
        session.get("https://fbref.com/", timeout=15)
        log.info("FBref wages session warmed up")
        time.sleep(3)
    except Exception as e:
        log.warning(f"FBref wages session warm-up failed: {e}")

    os.makedirs(cache_dir, exist_ok=True)
    all_frames = []

    for league, cfg in tqdm(league_configs.items(), desc="FBref wages"):
        league_id = cfg["id"]
        slug      = cfg["slug"]
        one_year  = cfg.get("season_fmt", "two_year") == "one_year"
        currency  = "GBP" if league.startswith("ENG-") else "EUR"

        for season in seasons:
            season_str = season.split("-")[0] if one_year else season

            safe_league = league.replace(" ", "_").replace("/", "-")
            cache_file  = os.path.join(
                cache_dir, f"{safe_league}__wages__{season_str}.parquet"
            )

            if os.path.exists(cache_file):
                try:
                    all_frames.append(pd.read_parquet(cache_file))
                    log.debug(f"FBref wages cache hit: {os.path.basename(cache_file)}")
                    continue
                except Exception:
                    os.remove(cache_file)

            url = (
                f"https://fbref.com/en/comps/{league_id}/"
                f"{season_str}/wages/"
                f"{season_str}-{slug}-Wages"
            )

            try:
                resp = session.get(url, timeout=20)

                if resp.status_code == 404:
                    continue
                if resp.status_code == 429:
                    log.warning("FBref wages rate-limited (429) — backing off 90s")
                    time.sleep(90)
                    resp = session.get(url, timeout=20)
                if resp.status_code != 200:
                    log.warning(
                        f"FBref wages {league}/{season_str}: "
                        f"HTTP {resp.status_code} — {url}"
                    )
                    continue

                tables = pd.read_html(io.StringIO(resp.text))
                if not tables:
                    continue

                table = max(tables, key=len)

                if isinstance(table.columns, pd.MultiIndex):
                    table.columns = [
                        "_".join(
                            str(lvl) for lvl in col
                            if str(lvl) != "" and "Unnamed" not in str(lvl)
                        ).strip("_") or f"col_{i}"
                        for i, col in enumerate(table.columns)
                    ]

                table.columns = [str(c).lower().replace(" ", "_") for c in table.columns]

                if "player" in table.columns:
                    table = table[
                        table["player"].notna() & (table["player"] != "Player")
                    ].copy()

                if table.empty:
                    continue

                table["league"]        = league
                table["season"]        = season
                table["wage_currency"] = currency

                try:
                    table.to_parquet(cache_file, index=False)
                except Exception as e:
                    log.debug(f"FBref wages cache write failed: {e}")

                all_frames.append(table)
                time.sleep(5)

            except Exception as e:
                log.warning(
                    f"FBref wages {league}/{season_str} "
                    f"— {type(e).__name__}: {e}"
                )

    if not all_frames:
        log.warning("No FBref wage data retrieved.")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)
    combined = _clean_fbref_wages(combined)
    log.info(
        f"FBref wages: {len(combined):,} rows across "
        f"{combined['league'].nunique()} leagues"
    )
    return combined


def _clean_fbref_wages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse FBref wages table into clean numeric columns.

    FBref wage columns are typically 'weekly_wages' / 'annual_wages' formatted
    as '£200,000' or '€150,000'.  GBP values are converted to EUR using a
    fixed rate (update GBP_TO_EUR as needed).

    Returns one row per (player, season, league).
    """
    GBP_TO_EUR = 1.17

    def _find(keywords):
        for col in df.columns:
            if all(kw in col.lower() for kw in keywords):
                return col
        return None

    def _parse(series: pd.Series) -> pd.Series:
        return (
            series.astype(str)
            .str.replace(r"[£€\$,\s]", "", regex=True)
            .pipe(pd.to_numeric, errors="coerce")
        )

    weekly_col = _find(["weekly"]) or _find(["wage"])
    annual_col = _find(["annual"])

    if weekly_col:
        df["fbref_weekly_wage"] = _parse(df[weekly_col])
        df["fbref_annual_wage"] = df["fbref_weekly_wage"] * 52
    if annual_col and annual_col != weekly_col:
        parsed = _parse(df[annual_col])
        if "fbref_annual_wage" not in df.columns:
            df["fbref_annual_wage"] = parsed
            df["fbref_weekly_wage"] = df["fbref_annual_wage"] / 52

    if "fbref_weekly_wage" not in df.columns:
        log.warning(
            "FBref wages: could not identify wage column. "
            f"Available: {df.columns.tolist()[:15]}"
        )
        return pd.DataFrame()

    is_gbp = (df.get("wage_currency", pd.Series("EUR", index=df.index)) == "GBP")
    df["fbref_weekly_wage_eur"] = np.where(
        is_gbp, df["fbref_weekly_wage"] * GBP_TO_EUR, df["fbref_weekly_wage"]
    )
    df["fbref_annual_wage_eur"] = df["fbref_weekly_wage_eur"] * 52

    if "squad" in df.columns and "team" not in df.columns:
        df = df.rename(columns={"squad": "team"})

    keep = [c for c in [
        "player", "team", "league", "season", "wage_currency",
        "fbref_weekly_wage", "fbref_annual_wage",
        "fbref_weekly_wage_eur", "fbref_annual_wage_eur",
    ] if c in df.columns]

    df = df[keep].dropna(subset=["player", "fbref_weekly_wage_eur"])

    key_cols = [c for c in ["player", "season", "league"] if c in df.columns]
    num_cols = [c for c in [
        "fbref_weekly_wage", "fbref_annual_wage",
        "fbref_weekly_wage_eur", "fbref_annual_wage_eur",
    ] if c in df.columns]

    return df.groupby(key_cols, as_index=False)[num_cols].mean()


# ──────────────────────────────────────────────
# 2. TRANSFERMARKT — LOAD FROM CSV FILES
# ──────────────────────────────────────────────

def load_transfermarkt_csvs(data_dir: str, competition_ids: dict, seasons: list) -> dict:
    """
    Load Transfermarkt data from locally downloaded CSV files
    (dcaribou/transfermarkt-datasets).

    Returns dict with keys: players, transfers, player_valuations,
                             appearances, games, clubs
    """
    def read(filename):
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            log.warning(f"CSV not found: {path} — skipping.")
            return pd.DataFrame()
        df = pd.read_csv(path, low_memory=False)
        log.info(f"Loaded {filename}: {len(df):,} rows")
        return df

    # ── Load raw tables ──────────────────────────────────────────
    players_raw      = read("players.csv")
    transfers_raw    = read("transfers.csv")
    valuations_raw   = read("player_valuations.csv")
    appearances_raw  = read("appearances.csv")
    games_raw        = read("games.csv")
    clubs_raw        = read("clubs.csv")
    competitions_raw = read("competitions.csv")

    # ── Filter to competitions of interest ──────────────────────
    target_comp_ids = set(competition_ids.values())

    if not clubs_raw.empty and "domestic_competition_id" in clubs_raw.columns:
        clubs_filtered = clubs_raw[
            clubs_raw["domestic_competition_id"].isin(target_comp_ids)
        ].copy()
    else:
        clubs_filtered = clubs_raw.copy()

    # Season mapping: FBref uses "2024-2025", TM uses start year (2024) or "24/25"
    season_start_years = [int(s.split("-")[0]) for s in seasons]
    tm_season_codes    = [f"{str(y)[2:]}/{str(y+1)[2:]}" for y in season_start_years]

    # ── Filter players to clubs in our competitions ──────────────
    if not players_raw.empty and not clubs_filtered.empty:
        target_club_ids = set(clubs_filtered["club_id"].dropna())
        players_filtered = players_raw[
            players_raw["current_club_id"].isin(target_club_ids)
        ].copy()

        # Add a readable league name
        club_to_comp = clubs_filtered.set_index("club_id")["domestic_competition_id"].to_dict()
        comp_to_league = {v: k for k, v in competition_ids.items()}
        players_filtered["league"] = (
            players_filtered["current_club_id"]
            .map(club_to_comp)
            .map(comp_to_league)
        )
        # Add club name
        club_to_name = clubs_filtered.set_index("club_id")["name"].to_dict()
        players_filtered["club_name"] = players_filtered["current_club_id"].map(club_to_name)
    else:
        players_filtered = players_raw.copy()

    # ── Filter transfers to our seasons ─────────────────────────
    transfers_filtered = pd.DataFrame()
    if not transfers_raw.empty:
        col = "transfer_season" if "transfer_season" in transfers_raw.columns else None
        if col:
            transfers_filtered = transfers_raw[
                transfers_raw[col].isin(tm_season_codes)
            ].copy()
        else:
            transfers_filtered = transfers_raw.copy()

    # ── Filter valuations to our seasons ────────────────────────
    valuations_filtered = pd.DataFrame()
    if not valuations_raw.empty and "date" in valuations_raw.columns:
        valuations_raw["date"] = pd.to_datetime(valuations_raw["date"], errors="coerce")
        valuations_raw["season_year"] = valuations_raw["date"].dt.year
        valuations_filtered = valuations_raw[
            valuations_raw["season_year"].isin(season_start_years)
        ].copy()

    # ── Filter appearances to our competitions & seasons ─────────
    appearances_filtered = pd.DataFrame()
    if not appearances_raw.empty and not games_raw.empty:
        games_in_scope = pd.DataFrame()
        if "competition_id" in games_raw.columns and "season" in games_raw.columns:
            games_in_scope = games_raw[
                games_raw["competition_id"].isin(target_comp_ids) &
                games_raw["season"].isin(season_start_years)
            ]
        elif "competition_id" in games_raw.columns:
            games_in_scope = games_raw[games_raw["competition_id"].isin(target_comp_ids)]

        if not games_in_scope.empty and "game_id" in appearances_raw.columns:
            appearances_filtered = appearances_raw[
                appearances_raw["game_id"].isin(games_in_scope["game_id"])
            ].copy()
        else:
            appearances_filtered = appearances_raw.copy()

    log.info(
        f"TM filtered — players: {len(players_filtered):,}, "
        f"transfers: {len(transfers_filtered):,}, "
        f"valuations: {len(valuations_filtered):,}, "
        f"appearances: {len(appearances_filtered):,}"
    )

    return {
        "players":      players_filtered,
        "transfers":    transfers_filtered,
        "valuations":   valuations_filtered,
        "appearances":  appearances_filtered,
        "games":        games_raw,
        "clubs":        clubs_filtered,
    }


# ──────────────────────────────────────────────
# 3. STATSBOMB OPEN DATA — EVENT-LEVEL FEATURES
# ──────────────────────────────────────────────

def fetch_statsbomb_features(competitions: list) -> pd.DataFrame:
    """
    Pull event-level data from StatsBomb Open Data and aggregate
    into per-player features.
    """
    try:
        from statsbombpy import sb
    except ImportError:
        raise ImportError("Run: pip install statsbombpy")

    player_events = []

    for comp in tqdm(competitions, desc="StatsBomb competitions"):
        try:
            matches = sb.matches(
                competition_id=comp["competition_id"],
                season_id=comp["season_id"]
            )
            for match_id in tqdm(
                matches["match_id"].tolist(),
                desc=f"  {comp['name']} matches",
                leave=False
            ):
                try:
                    events = sb.events(match_id=match_id)
                    player_events.append(events)
                    time.sleep(0.2)
                except Exception as e:
                    log.warning(f"SB match {match_id}: {e}")
        except Exception as e:
            log.warning(f"SB competition {comp['name']}: {e}")

    if not player_events:
        log.warning("No StatsBomb data retrieved.")
        return pd.DataFrame()

    all_events = pd.concat(player_events, ignore_index=True)
    aggregated = _aggregate_statsbomb(all_events)
    log.info(f"StatsBomb: {len(aggregated)} player rows aggregated")
    return aggregated


def _aggregate_statsbomb(events: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate raw StatsBomb events into per-player features.

    Handles two statsbombpy formats:
      - Pre-flattened (newer versions): 'player_name' and 'type_name' already exist
      - Nested dict (older versions):   'player' col holds {"id":..,"name":..} dicts
    """
    # ── Resolve player name column ────────────────────────────────
    if "player_name" in events.columns:
        pass  # already flat
    elif "player" in events.columns:
        events = events.copy()
        events["player_name"] = events["player"].apply(
            lambda x: x.get("name") if isinstance(x, dict) else (x if isinstance(x, str) else None)
        )
    else:
        log.warning("StatsBomb events: no 'player' or 'player_name' column found.")
        return pd.DataFrame()

    # ── Resolve event type column ─────────────────────────────────
    if "type_name" in events.columns:
        type_col = "type_name"
    elif "type" in events.columns:
        # May be dicts {"id":..,"name":..} or plain strings
        sample = events["type"].dropna().iloc[0] if not events["type"].dropna().empty else None
        if isinstance(sample, dict):
            events = events.copy()
            events["type_name"] = events["type"].apply(
                lambda x: x.get("name") if isinstance(x, dict) else x
            )
            type_col = "type_name"
        else:
            type_col = "type"
    else:
        log.warning("StatsBomb events: no 'type' or 'type_name' column found.")
        return pd.DataFrame()

    agg = (
        events.dropna(subset=["player_name"])
        .groupby("player_name")
        .agg(
            sb_total_actions=(type_col,  "count"),
            sb_pressures    =(type_col,  lambda x: (x == "Pressure").sum()),
            sb_carries      =(type_col,  lambda x: (x == "Carry").sum()),
            sb_shots        =(type_col,  lambda x: (x == "Shot").sum()),
            sb_passes       =(type_col,  lambda x: (x == "Pass").sum()),
            sb_dribbles     =(type_col,  lambda x: (x == "Dribble").sum()),
            sb_tackles      =(type_col,  lambda x: (x == "Tackle").sum()),
            sb_interceptions=(type_col,  lambda x: (x == "Interception").sum()),
        )
        .reset_index()
    )
    return agg

# ──────────────────────────────────────────────
# 3.5 CAPOLOGY — WAGE DATA
# ──────────────────────────────────────────────

def fetch_capology_wages(leagues: list) -> pd.DataFrame:
    """
    Scrape current player wage data from capology.com using pd.read_html,
    which correctly handles the multi-row table headers that break
    simple BeautifulSoup th-element scraping.

    Install: pip install requests
    """
    try:
        import requests
        import io
    except ImportError:
        raise ImportError("Run: pip install requests")

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }

    all_frames = []

    for league in tqdm(leagues, desc="Capology leagues"):
        url = CAPOLOGY_LEAGUES.get(league)
        if not url:
            log.warning(f"No Capology URL for {league} — skipping.")
            continue

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()

            # pd.read_html handles multi-row headers far better than manual parsing
            tables = pd.read_html(io.StringIO(resp.text))
            if not tables:
                log.warning(f"Capology {league}: no HTML tables found on page — skipping.")
                continue

            # Pick the table with the most rows (the salary table)
            table_df = max(tables, key=len)

            # Capology renders salary rows via JavaScript; static HTML gives us
            # the column headers but zero data rows. Detect and skip gracefully.
            if len(table_df) == 0:
                log.warning(
                    f"Capology {league}: table found but 0 data rows — salary data is "
                    f"JavaScript-rendered and cannot be fetched via static HTML. Skipping."
                )
                continue

            table_df["league"] = league
            all_frames.append(table_df)
            log.info(f"Capology {league}: {len(table_df)} rows, columns: {table_df.columns.tolist()[:8]}...")
            time.sleep(3)

        except Exception as e:
            log.warning(f"Capology {league} failed: {e}")

    if not all_frames:
        log.warning("No Capology wage data retrieved.")
        return pd.DataFrame()

    df = pd.concat(all_frames, ignore_index=True)
    df = _clean_capology(df)
    log.info(f"Capology: {len(df)} player wage rows")
    return df


def _clean_capology(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise Capology column names and parse wage figures.

    pd.read_html on a multi-row header table returns a MultiIndex column
    structure. We flatten to strings, then use keyword matching against
    the known Capology column naming conventions:

        Player              → capology_player
        Club                → capology_club
        Gross Fixed P/W(EUR)→ weekly_wage_eur
        Gross Fixed P/Y(EUR)→ annual_wage_eur
        Expiration          → contract_expiry_months
    """
    # Flatten MultiIndex columns produced by pd.read_html on multi-header tables
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " | ".join(str(lvl) for lvl in col if "Unnamed" not in str(lvl)).strip(" |")
            for col in df.columns
        ]

    # Normalise to lowercase
    df.columns = [str(c).strip() for c in df.columns]

    def _find(keywords: list) -> str | None:
        """Return the first column name containing all keywords (case-insensitive)."""
        for col in df.columns:
            col_lower = col.lower()
            if all(kw.lower() in col_lower for kw in keywords):
                return col
        return None

    # Locate the columns we care about using Capology's known naming
    player_col     = _find(["Player"]) or _find(["player"])
    club_col       = _find(["Club"])   or _find(["club"])
    weekly_eur_col = _find(["P/W", "EUR", "Gross", "Fixed"])
    annual_eur_col = _find(["P/Y", "EUR", "Gross", "Fixed"])
    expiry_col     = _find(["Expir"])  or _find(["expir"])

    # Distinguish weekly (P/W) from annual (P/Y) — both contain "Gross Fixed EUR"
    # so we check both together and ensure they're different columns
    if weekly_eur_col and annual_eur_col and weekly_eur_col == annual_eur_col:
        annual_eur_col = None  # can't distinguish — fall back to derivation

    rename_map = {}
    if player_col:     rename_map[player_col]     = "capology_player"
    if club_col:       rename_map[club_col]        = "capology_club"
    if weekly_eur_col: rename_map[weekly_eur_col]  = "weekly_wage_raw"
    if annual_eur_col: rename_map[annual_eur_col]  = "annual_wage_raw"
    if expiry_col:     rename_map[expiry_col]      = "contract_expiry_raw"

    df.rename(columns=rename_map, inplace=True)

    if not any(c in df.columns for c in ["capology_player", "weekly_wage_raw", "annual_wage_raw"]):
        log.warning(
            f"Capology: could not identify key columns. "
            f"Available: {df.columns.tolist()[:15]}"
        )
        return pd.DataFrame()

    def _parse_wage(series: pd.Series) -> pd.Series:
        """Parse wage strings like '€85,000', '£50k', '1.2m' → float (EUR)."""
        cleaned = (
            series.astype(str)
            .str.replace(r"[€£\$,\s]", "", regex=True)
            .str.strip()
        )
        extracted = cleaned.str.extract(r"([0-9.]+)\s*([kKmM]?)")
        amounts = pd.to_numeric(extracted[0], errors="coerce")
        suffix  = extracted[1].str.upper()
        amounts = amounts * suffix.map({"K": 1_000, "M": 1_000_000}).fillna(1)
        return amounts

    if "weekly_wage_raw" in df.columns:
        df["weekly_wage_eur"] = _parse_wage(df["weekly_wage_raw"])
        df["annual_wage_eur"] = df["weekly_wage_eur"] * 52
        df.drop(columns=["weekly_wage_raw"], inplace=True)

    if "annual_wage_raw" in df.columns:
        df["annual_wage_eur"] = _parse_wage(df["annual_wage_raw"])
        if "weekly_wage_eur" not in df.columns:
            df["weekly_wage_eur"] = df["annual_wage_eur"] / 52
        df.drop(columns=["annual_wage_raw"], inplace=True)

    if "contract_expiry_raw" in df.columns:
        df["contract_expiry"] = pd.to_datetime(df["contract_expiry_raw"], errors="coerce")
        df["contract_expiry_months"] = (
            (df["contract_expiry"] - pd.Timestamp.today()).dt.days / 30.44
        ).clip(lower=0).round(1)
        df["is_expiring_soon"] = (df["contract_expiry_months"] < 12).astype(int)
        df.drop(columns=["contract_expiry_raw"], inplace=True)

    # Drop rows with no player name
    if "capology_player" in df.columns:
        df = df[df["capology_player"].notna() & (df["capology_player"] != "")]

    return df


def engineer_wage_features(wages_df: pd.DataFrame, mv_feats: pd.DataFrame) -> pd.DataFrame:
    """
    Derive wage-relative features. Most useful one is wage_to_mv_ratio —
    a player earning a lot relative to their market value is harder to sell.
    """
    if wages_df.empty:
        return pd.DataFrame()

    df = wages_df.copy()

    # Merge latest market value so we can compute the ratio
    if not mv_feats.empty and "latest_market_value" in mv_feats.columns:
        # mv_feats is keyed by tm_player_id; wages are keyed by name — join later in build_unified_table
        # Here we just make sure the wage columns are clean
        pass

    # Wage-to-MV ratio will be computed post-merge in build_unified_table
    # where both tm_player_id and wage data are available together

    return df
# ──────────────────────────────────────────────
# 4. FEATURE ENGINEERING — TRANSFERMARKT CSV DATA
# ──────────────────────────────────────────────

def engineer_transfer_features(transfers_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive attitude and market proxies from Transfermarkt transfer history CSV.

    Key CSV columns used:
        player_id, transfer_date, transfer_season, transfer_type,
        from_club_name, to_club_name, transfer_fee, market_value_in_eur

    Loans and permanent transfers are tracked separately — mixing them inflates
    n_transfers and distorts fee stats (loans carry no fee).
    """
    if transfers_df.empty:
        return pd.DataFrame()

    df = transfers_df.copy()

    # Parse date
    if "transfer_date" in df.columns:
        df["transfer_date"] = pd.to_datetime(df["transfer_date"], errors="coerce")

    fee_col = "transfer_fee" if "transfer_fee" in df.columns else None
    mv_col  = "market_value_in_eur" if "market_value_in_eur" in df.columns else None

    # ── Detect loans ──────────────────────────────────────────────
    # TM may have an explicit transfer_type column ("Loan", "permanent", etc.)
    # or we infer loans as moves with zero/null fee
    if "transfer_type" in df.columns:
        df["is_loan"] = df["transfer_type"].str.lower().str.contains(
            "loan", na=False
        ).astype(int)
    elif fee_col:
        df[fee_col] = pd.to_numeric(df[fee_col], errors="coerce")
        # Treat moves with no recorded fee as loans (conservative heuristic)
        df["is_loan"] = (df[fee_col].isna() | (df[fee_col] == 0)).astype(int)
    else:
        df["is_loan"] = 0

    permanent = df[df["is_loan"] == 0].copy()

    df = df.sort_values(["player_id", "transfer_date"])

    # ── Tenure between transfers (all moves) ──────────────────────
    df["next_transfer_date"] = df.groupby("player_id")["transfer_date"].shift(-1)
    df["tenure_months"] = (
        (df["next_transfer_date"] - df["transfer_date"]).dt.days / 30.44
    ).clip(lower=0)

    tenure_stats = (
        df.groupby("player_id")
        .agg(
            avg_tenure_months=("tenure_months", "mean"),
            min_tenure_months=("tenure_months", "min"),
            n_transfers=("player_id", "count"),
            n_loans=("is_loan", "sum"),
            early_exit_count=("tenure_months", lambda x: (x < 18).sum()),
        )
        .reset_index()
    )
    tenure_stats["n_permanent_transfers"] = (
        tenure_stats["n_transfers"] - tenure_stats["n_loans"]
    )
    tenure_stats["loan_rate"] = (
        tenure_stats["n_loans"] / tenure_stats["n_transfers"].clip(lower=1)
    ).round(3)
    tenure_stats["early_exit_rate"] = (
        tenure_stats["early_exit_count"] / tenure_stats["n_transfers"].clip(lower=1)
    )

    # ── Fee stats — permanent transfers only ──────────────────────
    if fee_col and not permanent.empty:
        permanent[fee_col] = pd.to_numeric(permanent[fee_col], errors="coerce")
        fee_stats = (
            permanent.groupby("player_id")
            .agg(
                max_transfer_fee=(fee_col, "max"),
                avg_transfer_fee=(fee_col, "mean"),
                total_transfer_fees=(fee_col, "sum"),
            )
            .reset_index()
        )
        tenure_stats = tenure_stats.merge(fee_stats, on="player_id", how="left")

    # ── MV at time of transfer (all moves) ────────────────────────
    if mv_col:
        df[mv_col] = pd.to_numeric(df[mv_col], errors="coerce")
        mv_stats = (
            df.groupby("player_id")
            .agg(
                peak_mv_at_transfer=(mv_col, "max"),
                avg_mv_at_transfer=(mv_col, "mean"),
            )
            .reset_index()
        )
        tenure_stats = tenure_stats.merge(mv_stats, on="player_id", how="left")

    tenure_stats.rename(columns={"player_id": "tm_player_id"}, inplace=True)
    return tenure_stats


def engineer_market_value_features(valuations_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive market value trajectory features from player_valuations.csv.

    Key columns: player_id, date, market_value_in_eur, player_age
    """
    if valuations_df.empty:
        return pd.DataFrame()

    df = valuations_df.copy()
    df["market_value_in_eur"] = pd.to_numeric(df["market_value_in_eur"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["player_id", "date"])

    # Peak value, current value, value trajectory slope
    agg = (
        df.groupby("player_id")
        .agg(
            peak_market_value=("market_value_in_eur", "max"),
            avg_market_value=("market_value_in_eur", "mean"),
            latest_market_value=("market_value_in_eur", "last"),
            n_valuations=("market_value_in_eur", "count"),
        )
        .reset_index()
    )

    # Approximate value growth rate: (latest - earliest) / n_years
    first_vals = df.groupby("player_id").first()[["market_value_in_eur", "date"]].rename(
        columns={"market_value_in_eur": "first_mv", "date": "first_date"}
    )
    last_vals = df.groupby("player_id").last()[["market_value_in_eur", "date"]].rename(
        columns={"market_value_in_eur": "last_mv", "date": "last_date"}
    )
    growth = first_vals.join(last_vals)
    growth["years_tracked"] = (
        (growth["last_date"] - growth["first_date"]).dt.days / 365.25
    ).clip(lower=0.1)
    growth["mv_growth_per_year"] = (
        (growth["last_mv"] - growth["first_mv"]) / growth["years_tracked"]
    )
    growth = growth[["mv_growth_per_year"]].reset_index()

    agg = agg.merge(growth, on="player_id", how="left")
    agg.rename(columns={"player_id": "tm_player_id"}, inplace=True)
    return agg


def engineer_discipline_features_from_appearances(appearances_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive discipline features from TM appearances.csv.
    This supplements or replaces the FBref misc approach.

    Key columns: player_id, player_name, yellow_cards, red_cards, minutes_played
    """
    if appearances_df.empty:
        return pd.DataFrame()

    df = appearances_df.copy()

    for col in ["yellow_cards", "red_cards", "minutes_played", "goals", "assists"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    agg = (
        df.groupby("player_id")
        .agg(
            tm_appearances=("player_id", "count"),
            tm_yellow_cards=("yellow_cards", "sum") if "yellow_cards" in df.columns else ("player_id", lambda x: np.nan),
            tm_red_cards=("red_cards", "sum") if "red_cards" in df.columns else ("player_id", lambda x: np.nan),
            tm_minutes_played=("minutes_played", "sum") if "minutes_played" in df.columns else ("player_id", lambda x: np.nan),
            tm_goals=("goals", "sum") if "goals" in df.columns else ("player_id", lambda x: np.nan),
            tm_assists=("assists", "sum") if "assists" in df.columns else ("player_id", lambda x: np.nan),
        )
        .reset_index()
    )

    if "tm_yellow_cards" in agg.columns and "tm_red_cards" in agg.columns:
        agg["tm_discipline_index"] = (
            (agg["tm_red_cards"] * 3 + agg["tm_yellow_cards"]) /
            agg["tm_appearances"].replace(0, np.nan)
        )

    # Merge player_name for matching
    if "player_id" in df.columns and "player_name" in df.columns:
        names = df.groupby("player_id")["player_name"].first().reset_index()
        agg = agg.merge(names, on="player_id", how="left")

    agg.rename(columns={"player_id": "tm_player_id"}, inplace=True)
    return agg


def engineer_discipline_features_from_fbref(misc_stats_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive discipline index from FBref misc stats.
    discipline_index = (red_cards * 3 + yellow_cards) / appearances
    """
    if misc_stats_df.empty:
        return pd.DataFrame()

    df = misc_stats_df.copy()

    red_col    = next((c for c in df.columns if "crd_r" in c or "red" in c), None)
    yellow_col = next((c for c in df.columns if "crd_y" in c or "yellow" in c), None)
    apps_col   = next((c for c in df.columns if c in ["mp", "games", "matches_played"]), None)

    if red_col and yellow_col and apps_col:
        df["discipline_index"] = (
            (df[red_col].fillna(0) * 3 + df[yellow_col].fillna(0)) /
            df[apps_col].replace(0, np.nan)
        )
    else:
        df["discipline_index"] = np.nan

    # Aggregate to ONE row per [player, season, league].
    # FBref includes separate rows for each club stint when a player transfers
    # mid-season — if we keep all rows, the LEFT JOIN in build_unified_table
    # creates a many-to-many explosion (5 stat_type rows × N discipline rows).
    # Taking the mean cards/appearances across stints is the safest collapse.
    key_cols = [c for c in ["player", "season", "league"] if c in df.columns]
    if key_cols and "discipline_index" in df.columns:
        return df[key_cols + ["discipline_index"]].groupby(key_cols, as_index=False)["discipline_index"].mean()
    keep = [c for c in ["player", "season", "league", "discipline_index"] if c in df.columns]
    return df[keep].drop_duplicates(subset=key_cols)


def engineer_contract_features(players_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive contract urgency features from players.csv.

    Key columns: player_id, contract_expiration_date

    Outputs:
        contract_expiration_date  — raw date
        contract_expiry_months    — months remaining (0 if already expired)
        is_contract_expired       — 1 if expiry date is in the past
        is_expiring_12m           — 1 if ≤ 12 months remaining
        is_expiring_18m           — 1 if ≤ 18 months remaining
    """
    if players_df.empty or "contract_expiration_date" not in players_df.columns:
        log.warning("Contract features: 'contract_expiration_date' not found in players.csv — skipping.")
        return pd.DataFrame()

    df = players_df[["player_id", "contract_expiration_date"]].copy()
    df["contract_expiration_date"] = pd.to_datetime(
        df["contract_expiration_date"], errors="coerce"
    )

    today = pd.Timestamp.today().normalize()

    df["contract_expiry_months"] = (
        (df["contract_expiration_date"] - today).dt.days / 30.44
    ).round(1)

    df["is_contract_expired"] = (df["contract_expiration_date"] < today).astype(int)
    df["contract_expiry_months"] = df["contract_expiry_months"].clip(lower=0)
    df["is_expiring_12m"] = (df["contract_expiry_months"] < 12).astype(int)
    df["is_expiring_18m"] = (df["contract_expiry_months"] < 18).astype(int)

    # Players with no contract date recorded — don't flag as expiring
    no_date_mask = df["contract_expiration_date"].isna()
    for col in ["is_contract_expired", "is_expiring_12m", "is_expiring_18m", "contract_expiry_months"]:
        df.loc[no_date_mask, col] = np.nan

    df.rename(columns={"player_id": "tm_player_id"}, inplace=True)
    log.info(f"Contract features: {df['contract_expiration_date'].notna().sum():,} players with expiry date")
    return df


def engineer_club_features(clubs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract club-level context attributes from clubs.csv.

    Key columns: club_id, squad_size, average_age, foreigners_percentage,
                 national_team_players, stadium_seats, net_transfer_record, coach_name

    These join on current_club_id in the unified table to give each player
    context about their current club's size, prestige, and financial position.
    """
    if clubs_df.empty:
        log.warning("Club features: clubs_df is empty — skipping.")
        return pd.DataFrame()

    df = clubs_df.copy()

    numeric_cols = [
        "squad_size", "average_age", "foreigners_number",
        "foreigners_percentage", "national_team_players", "stadium_seats",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # net_transfer_record is formatted like "+€50.00m" or "-€20.00m"
    if "net_transfer_record" in df.columns:
        def _parse_net_transfer(val) -> float:
            if pd.isna(val):
                return np.nan
            s = str(val).replace("€", "").replace(",", "").strip()
            sign = -1 if s.startswith("-") else 1
            s = s.lstrip("+-").strip()
            try:
                if s.endswith("m"):
                    return sign * float(s[:-1]) * 1_000_000
                elif s.endswith("k"):
                    return sign * float(s[:-1]) * 1_000
                return sign * float(s)
            except ValueError:
                return np.nan

        df["net_transfer_record_eur"] = df["net_transfer_record"].apply(_parse_net_transfer)

    keep = ["club_id"] + [c for c in [
        "squad_size", "average_age", "foreigners_number", "foreigners_percentage",
        "national_team_players", "stadium_seats", "net_transfer_record_eur", "coach_name",
    ] if c in df.columns]

    result = df[keep].copy()
    result.rename(columns={"club_id": "current_club_id"}, inplace=True)
    log.info(f"Club features: {len(result):,} clubs")
    return result


def engineer_agent_features(players_df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """
    Encode player agent data from players.csv.

    Top-N agents (by number of players represented) are kept as named categories;
    all others are collapsed to "Other". Adds a binary `agent_is_top` flag.

    Research shows that super-agents (Mendes, Raiola successors, etc.) systematically
    route players to specific club clusters, making agent identity a useful transfer
    destination feature.
    """
    if players_df.empty or "agent_name" not in players_df.columns:
        log.warning("Agent features: 'agent_name' not found in players.csv — skipping.")
        return pd.DataFrame()

    df = players_df[["player_id", "agent_name"]].copy()
    df["agent_name"] = df["agent_name"].fillna("Unknown").str.strip()

    # Rank agents by player count
    top_agents = (
        df["agent_name"]
        .value_counts()
        .head(top_n)
        .index.tolist()
    )

    df["agent_name_clean"] = df["agent_name"].where(
        df["agent_name"].isin(top_agents), other="Other"
    )
    df["agent_is_top"] = df["agent_name"].isin(top_agents).astype(int)

    df.rename(columns={"player_id": "tm_player_id"}, inplace=True)
    log.info(
        f"Agent features: {len(top_agents)} top agents covering "
        f"{df['agent_is_top'].sum():,} / {len(df):,} players"
    )
    return df[["tm_player_id", "agent_name", "agent_name_clean", "agent_is_top"]]


# ──────────────────────────────────────────────
# 5. ENTITY RESOLUTION — FUZZY NAME MATCHING
# ──────────────────────────────────────────────

def _birth_year_map(df: pd.DataFrame, name_col: str) -> dict:
    """name → birth year, for disambiguating a fuzzy name match. Uses FBref's `born`
    (already a year) or any date-like birth column. Missing → name absent from the map."""
    yr_col = next((c for c in ("born", "birth_year", "date_of_birth", "dob") if c in df.columns), None)
    if name_col not in df.columns or yr_col is None:
        return {}
    s = df[[name_col, yr_col]].dropna(subset=[name_col])
    yr = (pd.to_numeric(s[yr_col], errors="coerce") if yr_col in ("born", "birth_year")
          else pd.to_datetime(s[yr_col], errors="coerce").dt.year)
    s = s.assign(_yr=yr).dropna(subset=["_yr"])
    return dict(zip(s[name_col], s["_yr"].astype(int)))


def resolve_player_names(
    fbref_df: pd.DataFrame,
    tm_players_df: pd.DataFrame,
    sb_df: pd.DataFrame,
    year_tol: int = 1,
) -> pd.DataFrame:
    """
    Match players across FBref, Transfermarkt, and StatsBomb using fuzzy name matching,
    DISAMBIGUATED BY BIRTH YEAR. WRatio alone matches a full name to the closest TM name
    with no regard for who that is, so "Alexandre Oukidja" lands on "Alex" and the two
    distinct "Aaron Ramsey"s collapse. Here we (a) take the top-k name candidates rather
    than only the best, (b) resolve each TM *name* to the specific player_id whose birth
    year agrees with the source row (fixing namesakes), and (c) REJECT a name match when
    no candidate's birth year is within `year_tol` — a strong signal it's a different
    person. When the source has no birth year we fall back to the old best-name behaviour.
    """
    name_col = "name" if "name" in tm_players_df.columns else "player_name"
    if name_col not in tm_players_df.columns:
        log.warning("No Transfermarkt names to match against.")
        return pd.DataFrame()
    tm_names = tm_players_df[name_col].dropna().unique().tolist()
    if not tm_names:
        log.warning("No Transfermarkt names to match against.")
        return pd.DataFrame()

    # TM name → list of (player_id, birth_year): a name can map to several players (namesakes).
    tm = tm_players_df[[name_col, "player_id"]].copy() if "player_id" in tm_players_df.columns \
        else pd.DataFrame(columns=[name_col, "player_id"])
    tm["_yr"] = (pd.to_datetime(tm_players_df["date_of_birth"], errors="coerce").dt.year
                 if "date_of_birth" in tm_players_df.columns else np.nan)
    tm_name_to_cands: dict = {}
    for nm, pid, yr in zip(tm[name_col], tm["player_id"], tm["_yr"]):
        tm_name_to_cands.setdefault(nm, []).append((pid, yr))

    fb_born = _birth_year_map(fbref_df, "player")
    sb_born = _birth_year_map(sb_df, "player_name")

    def _resolve(name, src_year):
        cands = process.extract(name, tm_names, scorer=fuzz.WRatio,
                                score_cutoff=FUZZY_MATCH_THRESHOLD, limit=5)
        if not cands:
            return None, None, None
        if src_year is None or (isinstance(src_year, float) and np.isnan(src_year)):
            best = cands[0]                                  # no birth year → legacy best-name
            ids = tm_name_to_cands.get(best[0], [(None, None)])
            return best[0], ids[0][0], best[1]
        for tm_name, score, _ in cands:                     # highest-scored YEAR-AGREEING match
            for pid, yr in tm_name_to_cands.get(tm_name, []):
                if pd.notna(yr) and abs(int(yr) - int(src_year)) <= year_tol:
                    return tm_name, pid, score
        return None, None, None                             # name matched but nobody's DOB fits

    rows = []
    fbref_names = fbref_df["player"].dropna().unique().tolist() if "player" in fbref_df.columns else []
    for name in tqdm(fbref_names, desc="Resolving FBref → TM names"):
        tm_name, pid, score = _resolve(name, fb_born.get(name))
        if tm_name is not None:
            rows.append({"fbref_name": name, "tm_name": tm_name,
                         "tm_player_id": pid, "match_score": score, "source": "fbref"})

    sb_names = sb_df["player_name"].dropna().unique().tolist() if "player_name" in sb_df.columns else []
    for name in tqdm(sb_names, desc="Resolving StatsBomb → TM names"):
        tm_name, pid, score = _resolve(name, sb_born.get(name))
        if tm_name is not None:
            rows.append({"sb_name": name, "tm_name": tm_name,
                         "tm_player_id": pid, "match_score": score, "source": "statsbomb"})

    mapping = pd.DataFrame(rows)
    log.info(f"Entity resolution: {len(mapping)} matches found (birth-year disambiguated)")
    return mapping


# ──────────────────────────────────────────────
# 6. MERGE — BUILD UNIFIED FEATURE TABLE
# ──────────────────────────────────────────────

def build_unified_table(
    fbref_df:         pd.DataFrame,
    tm_data:          dict,
    sb_df:            pd.DataFrame,
    transfer_feats:   pd.DataFrame,
    mv_feats:         pd.DataFrame,
    discipline_fbref: pd.DataFrame,
    discipline_tm:    pd.DataFrame,
    name_mapping:     pd.DataFrame,
    wages_df:         pd.DataFrame = None,
    contract_feats:   pd.DataFrame = None,
    club_feats:       pd.DataFrame = None,
    agent_feats:      pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge all feature sources into one unified player-season table.
    FBref is the spine; Transfermarkt and StatsBomb features join on player name.
    """
    if fbref_df.empty:
        log.warning("FBref data is empty — returning empty table.")
        return pd.DataFrame()

    unified = fbref_df.copy()

    # ── Attach TM player ID via name mapping ────────────────────
    fbref_map = name_mapping[name_mapping["source"] == "fbref"][
        ["fbref_name", "tm_name", "tm_player_id"]
    ].drop_duplicates("fbref_name")

    if not fbref_map.empty:
        unified = unified.merge(fbref_map, left_on="player", right_on="fbref_name", how="left")

    # ── Attach TM player profile (position, nationality, height, foot) ──
    tm_players = tm_data.get("players", pd.DataFrame())
    if not tm_players.empty and "tm_player_id" in unified.columns:
        profile_cols = [
            c for c in [
                "player_id", "name", "position", "sub_position", "foot",
                "height_in_cm", "country_of_citizenship", "date_of_birth",
                "market_value_in_eur", "highest_market_value_in_eur",
                "international_caps", "international_goals",
                "agent_name", "club_name", "league", "current_club_id"
            ] if c in tm_players.columns
        ]
        profile = tm_players[profile_cols].rename(columns={
            "player_id": "tm_player_id",
            "name":      "tm_name_profile",
            "league":    "tm_league",
        })
        unified = unified.merge(profile, on="tm_player_id", how="left", suffixes=("", "_tm"))

    # ── Attach transfer features ─────────────────────────────────
    if not transfer_feats.empty and "tm_player_id" in unified.columns:
        unified = unified.merge(transfer_feats, on="tm_player_id", how="left")

    # ── Attach market value features ─────────────────────────────
    if not mv_feats.empty and "tm_player_id" in unified.columns:
        unified = unified.merge(mv_feats, on="tm_player_id", how="left")

    # ── Attach FBref discipline features ─────────────────────────
    if not discipline_fbref.empty:
        unified = unified.merge(
            discipline_fbref, on=["player", "season", "league"], how="left"
        )

    # ── Attach TM discipline / appearance features ────────────────
    if not discipline_tm.empty and "tm_player_id" in unified.columns:
        unified = unified.merge(discipline_tm, on="tm_player_id", how="left", suffixes=("", "_tm_app"))

    # ── Attach contract expiry features ──────────────────────────
    if contract_feats is not None and not contract_feats.empty and "tm_player_id" in unified.columns:
        unified = unified.merge(contract_feats, on="tm_player_id", how="left")
        log.info("Contract features joined.")

    # ── Attach club-level features ────────────────────────────────
    if club_feats is not None and not club_feats.empty and "current_club_id" in unified.columns:
        unified = unified.merge(club_feats, on="current_club_id", how="left", suffixes=("", "_club"))
        log.info("Club features joined.")

    # ── Attach agent features ─────────────────────────────────────
    if agent_feats is not None and not agent_feats.empty and "tm_player_id" in unified.columns:
        unified = unified.merge(agent_feats, on="tm_player_id", how="left")
        log.info("Agent features joined.")

    # ── Attach StatsBomb features ─────────────────────────────────
    if not sb_df.empty:
        sb_map = name_mapping[name_mapping["source"] == "statsbomb"][
            ["sb_name", "tm_player_id"]
        ].drop_duplicates("sb_name")
        if not sb_map.empty:
            sb_merged = sb_df.merge(sb_map, left_on="player_name", right_on="sb_name", how="left")
            sb_merged = sb_merged.drop(columns=["player_name", "sb_name"], errors="ignore")

            # CRITICAL: drop rows where tm_player_id is NaN before merging.
            # NaN join keys create a cartesian product between all NaN-keyed rows
            # in unified and all NaN-keyed rows in sb_merged, exploding row count
            # from ~100k to millions. Only keep rows we can actually join.
            sb_merged = sb_merged.dropna(subset=["tm_player_id"])

            # If multiple StatsBomb names resolved to the same TM player, collapse
            # them into one row by summing the event counts.
            if not sb_merged.empty:
                sb_merged = (
                    sb_merged
                    .groupby("tm_player_id", as_index=False)
                    .sum(numeric_only=True)
                )

            if "tm_player_id" in unified.columns and not sb_merged.empty:
                unified = unified.merge(sb_merged, on="tm_player_id", how="left", suffixes=("", "_sb"))
    # ── Attach FBref wage data ────────────────────────────────────
    # FBref wages share the same player names as FBref stats, so join exactly
    # on (player, season, league) — no fuzzy matching needed.
    if wages_df is not None and not wages_df.empty:
        wage_cols = [c for c in wages_df.columns if c in [
            "player", "season", "league",
            "fbref_weekly_wage_eur", "fbref_annual_wage_eur",
            "fbref_weekly_wage", "fbref_annual_wage", "wage_currency",
        ]]
        wages_slim = wages_df[wage_cols].copy()
        join_keys = [k for k in ["player", "season", "league"]
                     if k in wages_slim.columns and k in unified.columns]
        if join_keys:
            pre = len(unified)
            unified = unified.merge(wages_slim, on=join_keys, how="left", suffixes=("", "_wage"))
            if "latest_market_value" in unified.columns and "fbref_annual_wage_eur" in unified.columns:
                unified["wage_to_mv_ratio"] = (
                    unified["fbref_annual_wage_eur"] /
                    unified["latest_market_value"].replace(0, np.nan)
                ).round(4)
            matched = unified["fbref_weekly_wage_eur"].notna().sum()
            log.info(f"FBref wages joined: {matched:,} / {pre:,} rows matched")
    # ── Clean up ──────────────────────────────────────────────────
    unified = unified.loc[:, ~unified.columns.duplicated()]
    log.info(f"Unified table: {len(unified)} rows × {len(unified.columns)} columns")
    return unified


# ──────────────────────────────────────────────
# 7. MAIN PIPELINE
# ──────────────────────────────────────────────

def run_pipeline(
    leagues:      list = LEAGUES,
    seasons:      list = SEASONS,
    tm_data_dir:  str  = TM_DATA_DIR,
    output:       str  = OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Full end-to-end pipeline. Returns unified feature DataFrame and saves to CSV.

    Before running:
        1. Download CSVs from https://github.com/dcaribou/transfermarkt-datasets/tree/master/data
           and place them in the folder specified by tm_data_dir (default: 'transfermarkt_data/')
        2. Install packages: pip install soccerdata statsbombpy rapidfuzz pandas numpy tqdm
    """
    log.info("=" * 60)
    log.info("Football Recruitment Data Pipeline")
    log.info("=" * 60)

    # ── Step 1: FBref stats (Big 5 via soccerdata) ───────────────
    # Non-Big5 leagues are covered by Transfermarkt CSV data (Step 2).
    log.info("Step 1/6: Fetching FBref stats (Big 5)...")
    fbref_leagues = [l for l in leagues if l in FBREF_LEAGUES]
    fbref_df = fetch_fbref_stats(fbref_leagues, seasons)

    # ── Step 2: Load Transfermarkt CSVs ──────────────────────────
    log.info("Step 2/6: Loading Transfermarkt CSV data...")
    competition_ids = {k: v for k, v in TM_COMPETITION_IDS.items() if k in leagues}
    tm_data = load_transfermarkt_csvs(tm_data_dir, competition_ids, seasons)

    # ── Step 3: Fetch StatsBomb event data ───────────────────────
    log.info("Step 3/6: Fetching StatsBomb open data...")
    sb_df = fetch_statsbomb_features(SB_COMPETITIONS)

    # ── Step 3.5: FBref wage data ─────────────────────────────────
    log.info("Step 3.5: Fetching FBref wage data...")
    wage_league_configs = {k: v for k, v in FBREF_WAGE_LEAGUES.items() if k in leagues}
    wages_df = fetch_fbref_wages(league_configs=wage_league_configs, seasons=seasons)

    # ── Step 4: Engineer features ─────────────────────────────────
    log.info("Step 4/6: Engineering features...")

    players_df = tm_data.get("players", pd.DataFrame())

    transfer_feats   = engineer_transfer_features(tm_data.get("transfers", pd.DataFrame()))
    mv_feats         = engineer_market_value_features(tm_data.get("valuations", pd.DataFrame()))
    discipline_tm    = engineer_discipline_features_from_appearances(tm_data.get("appearances", pd.DataFrame()))
    contract_feats   = engineer_contract_features(players_df)
    club_feats       = engineer_club_features(tm_data.get("clubs", pd.DataFrame()))
    agent_feats      = engineer_agent_features(players_df)

    misc_df = (
        fbref_df[fbref_df["stat_type"] == "misc"]
        if "stat_type" in fbref_df.columns else pd.DataFrame()
    )
    discipline_fbref = engineer_discipline_features_from_fbref(misc_df)

    # ── Step 5: Entity resolution ─────────────────────────────────
    log.info("Step 5/6: Resolving player names across sources...")
    name_mapping = resolve_player_names(
        fbref_df,
        tm_data.get("players", pd.DataFrame()),
        sb_df,
    )

    # ── Step 6: Merge ─────────────────────────────────────────────
    log.info("Step 6/6: Building unified feature table...")
    unified = build_unified_table(
        fbref_df, tm_data, sb_df,
        transfer_feats, mv_feats,
        discipline_fbref, discipline_tm,
        name_mapping,
        wages_df=wages_df,
        contract_feats=contract_feats,
        club_feats=club_feats,
        agent_feats=agent_feats,
    )

    # ── Save ──────────────────────────────────────────────────────
    if not unified.empty:
        unified.to_csv(output, index=False)
        log.info(f"Saved to {output}")
        _print_summary(unified)
    else:
        log.warning("No data to save.")

    return unified


def _print_summary(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"  Total player-season rows : {len(df):,}")
    print(f"  Unique players           : {df['player'].nunique():,}" if "player" in df.columns else "")
    print(f"  Columns                  : {len(df.columns)}")
    print(f"  Missing values           : {df.isnull().sum().sum():,}")
    print("\n  Feature groups present:")
    groups = {
        # FBref MultiIndex columns flatten to e.g. "performance_gls", "performance_mp"
        # Include both the flattened names and legacy short names for robustness.
        "FBref outfield stats":  ["performance_mp", "performance_gls", "performance_ast",
                                  "mp", "gls", "ast", "goals", "assists"],
        "FBref keeper stats":    ["performance_saves", "performance_ga90", "performance_cs",
                                  "saves", "ga90", "save_pct", "cs"],
        "TM player profile":     ["height_in_cm", "foot", "date_of_birth"],
        "TM market value":       ["market_value_in_eur", "peak_market_value"],
        "Transfer features":     ["avg_tenure_months", "early_exit_rate"],
        "Loan breakdown":        ["n_loans", "n_permanent_transfers", "loan_rate"],
        "MV trajectory":         ["mv_growth_per_year", "latest_market_value"],
        "Contract features":     ["contract_expiry_months", "is_expiring_12m"],
        "Club attributes":       ["squad_size", "average_age", "stadium_seats"],
        "Agent features":        ["agent_name_clean", "agent_is_top"],
        "Discipline (FBref)":    ["discipline_index"],
        "Discipline (TM apps)":  ["tm_discipline_index", "tm_appearances"],
        "StatsBomb events":      ["sb_pressures", "sb_carries"],
        "Wage data":             ["fbref_weekly_wage_eur", "fbref_annual_wage_eur", "wage_to_mv_ratio"],
    }
    for group, cols in groups.items():
        present = any(c in df.columns for c in cols)
        print(f"    {'✓' if present else '✗'}  {group}")
    print("=" * 60 + "\n")


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    unified_df = run_pipeline()
    print(unified_df.head())
