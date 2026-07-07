"""
data_cleaning.py
================
Phase 1: Data cleaning for Football Recruitment AI.

Input:  unified_player_features.csv  (output from football_pipeline.py)
Output: unified_player_features_clean.csv
        missing_value_report.csv

Steps:
    1. Pivot FBref stat_type rows wide → one row per player-season
    2. Filter minimum minutes threshold (450 min outfield, 10 apps GK)
    3. Standardise missing value coding
    4. Log-transform skewed monetary/size columns
    5. Cap per-90 stat outliers at 99th percentile
    6. Lookahead bias guard — parse date columns, flag age discrepancies
    7. Deduplicate player-season rows
    8. Write missing value report

Run after football_pipeline.py has finished:
    python data_cleaning.py
"""

import os
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────

INPUT_PATH          = "unified_player_features.csv"
OUTPUT_PATH         = "unified_player_features_clean.csv"
MISSING_REPORT_PATH = "missing_value_report.csv"

MIN_MINUTES  = 450   # minimum minutes played for outfield players
MIN_GK_APPS  = 10    # minimum appearances for goalkeepers

# Columns to log1p-transform — all heavily right-skewed monetary / size values
LOG_TRANSFORM_COLS = [
    "market_value_in_eur",
    "highest_market_value_in_eur",
    "peak_market_value",
    "avg_market_value",
    "latest_market_value",
    "max_transfer_fee",
    "avg_transfer_fee",
    "total_transfer_fees",
    "fbref_weekly_wage_eur",
    "fbref_annual_wage_eur",
    "peak_mv_at_transfer",
    "avg_mv_at_transfer",
    "stadium_seats",
]

# Columns that form the unique player-season key
KEY_COLS = ["player", "season", "league"]

# Meta / identity columns — same across all stat_type rows for a player-season.
# Taken from the 'standard' base rows and NOT prefixed during the pivot.
META_COLS = [
    # FBref identity
    "team", "pos", "nationality", "age",
    # TM linking
    "tm_player_id", "fbref_name", "tm_name", "tm_name_profile", "tm_league",
    # TM player profile
    "height_in_cm", "foot", "date_of_birth", "country_of_citizenship",
    "current_club_id", "club_name",
    "market_value_in_eur", "highest_market_value_in_eur",
    # Contract
    "contract_expiration_date", "contract_expiry_months",
    "is_contract_expired", "is_expiring_12m", "is_expiring_18m",
    # Agent
    "agent_name", "agent_name_clean", "agent_is_top",
    # Transfer history
    "avg_tenure_months", "min_tenure_months", "n_transfers",
    "n_loans", "n_permanent_transfers", "loan_rate",
    "early_exit_rate", "early_exit_count",
    "max_transfer_fee", "avg_transfer_fee", "total_transfer_fees",
    "peak_mv_at_transfer", "avg_mv_at_transfer",
    # Market value trajectory
    "peak_market_value", "avg_market_value", "latest_market_value",
    "n_valuations", "mv_growth_per_year",
    # Club attributes
    "squad_size", "average_age", "foreigners_number", "foreigners_percentage",
    "national_team_players", "stadium_seats", "net_transfer_record_eur", "coach_name",
    # StatsBomb
    "sb_total_actions", "sb_pressures", "sb_carries", "sb_shots",
    "sb_passes", "sb_dribbles", "sb_tackles", "sb_interceptions",
    # Wages (FBref)
    "fbref_weekly_wage", "fbref_annual_wage",
    "fbref_weekly_wage_eur", "fbref_annual_wage_eur",
    "wage_currency", "wage_to_mv_ratio",
    # TM appearances / discipline
    "tm_appearances", "tm_yellow_cards", "tm_red_cards", "tm_minutes_played",
    "tm_goals", "tm_assists", "tm_discipline_index",
    # FBref discipline
    "discipline_index",
]


# ──────────────────────────────────────────────
# STEP 1: PIVOT STAT_TYPE ROWS WIDE
# ──────────────────────────────────────────────

def pivot_fbref_stat_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    The pipeline concatenates FBref data for up to 5 stat_types
    (standard, keeper, shooting, playing_time, misc), producing
    multiple rows per player-season.

    This function pivots them wide: one row per (player, season, league),
    with stat columns prefixed by their stat_type name where needed.

    Strategy:
        - Use 'standard' rows as the base (contains minutes, goals, xG,
          progressive actions, AND all TM / StatsBomb / Capology columns
          that were joined to the spine in build_unified_table).
        - For each other stat_type, identify columns that:
            (a) are not already in the base, AND
            (b) have >10% non-null values in that stat_type slice
          then prefix them and left-join onto the base.
    """
    if "stat_type" not in df.columns:
        log.info("No stat_type column — skipping pivot (already one row per player-season).")
        return df

    stat_types_found = df["stat_type"].dropna().unique().tolist()
    log.info(f"  stat_types in data: {stat_types_found}")

    base_type = "standard" if "standard" in stat_types_found else stat_types_found[0]

    base = (
        df[df["stat_type"] == base_type]
        .copy()
        .drop(columns=["stat_type"], errors="ignore")
        .drop_duplicates(subset=KEY_COLS)
    )
    log.info(f"  Base ('{base_type}'): {len(base):,} player-season rows, {len(base.columns)} columns")

    meta_set = set(META_COLS + KEY_COLS)

    for stype in [s for s in stat_types_found if s != base_type]:
        stype_df = df[df["stat_type"] == stype].copy()

        # Columns that belong to this stat type.
        # Because fetch_fbref_stats concatenates all stat types before saving,
        # every column ends up in every row (NaN where not applicable). So we
        # can't use "not in base.columns" — keeper columns already exist in the
        # standard base, they're just entirely NaN there.
        #
        # A column belongs to this stat type when:
        #   (a) it has meaningful data here (>10% filled), AND
        #   (b) it is either absent from the base, OR present but nearly empty
        #       there (≤10% filled in standard rows → belongs to this stat type)
        new_cols = [
            c for c in stype_df.columns
            if c not in meta_set
            and c != "stat_type"
            and stype_df[c].notna().mean() > 0.1
            and (
                c not in base.columns
                or base[c].notna().mean() <= 0.1
            )
        ]

        if not new_cols:
            log.info(f"  {stype}: no new columns to add")
            continue

        stype_slim = (
            stype_df[KEY_COLS + new_cols]
            .drop_duplicates(subset=KEY_COLS)
            .rename(columns={c: f"{stype}_{c}" for c in new_cols})
        )

        base = base.merge(stype_slim, on=KEY_COLS, how="left")
        log.info(
            f"  {stype}: merged {len(new_cols)} new columns "
            f"(e.g. {[f'{stype}_{c}' for c in new_cols[:3]]})"
        )

    # Drop columns that are entirely NaN after the pivot — these are shells
    # left over from the pd.concat of all stat types (e.g. performance_saves
    # from the standard base where save data was never populated), now
    # superseded by their prefixed equivalents (keeper_performance_saves).
    before = len(base.columns)
    base = base.dropna(axis=1, how="all")
    dropped = before - len(base.columns)
    if dropped:
        log.info(f"  Dropped {dropped} all-NaN columns left over from stat_type concat.")

    log.info(f"  After pivot: {len(base):,} rows × {len(base.columns)} columns")
    return base


# ──────────────────────────────────────────────
# STEP 2: MINIMUM MINUTES FILTER
# ──────────────────────────────────────────────

def filter_minimum_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop player-season rows below the statistical minimum threshold.

    Outfield players: >= MIN_MINUTES (450) minutes played.
    Goalkeepers:      >= MIN_GK_APPS (10) appearances
                      (or 315 minutes as a fallback if appearances unavailable).

    450 minutes = 5 full 90-minute games. Standard threshold used across
    FBref, StatsBomb, and most football analytics work to ensure per-90
    stats are meaningful.
    """
    before = len(df)

    # Identify the minutes column (name varies after cleaning/pivot)
    min_col = next(
        (c for c in ["min", "playing_time_min", "minutes", "90s"] if c in df.columns),
        None
    )
    pos_col = next((c for c in ["pos", "position"] if c in df.columns), None)

    if min_col is None:
        log.warning("Minutes column not found — skipping minute filter.")
        return df

    df[min_col] = pd.to_numeric(df[min_col], errors="coerce")

    # Goalkeeper flag
    is_gk = pd.Series(False, index=df.index)
    if pos_col:
        is_gk = df[pos_col].fillna("").str.upper().str.contains("GK")

    # Outfield filter
    outfield_ok = (~is_gk) & (df[min_col] >= MIN_MINUTES)

    # GK filter — prefer appearance count, fall back to minutes
    apps_col = next(
        (c for c in ["tm_appearances", "mp", "matches_played"] if c in df.columns),
        None
    )
    if apps_col and is_gk.any():
        df[apps_col] = pd.to_numeric(df[apps_col], errors="coerce")
        gk_ok = is_gk & (df[apps_col] >= MIN_GK_APPS)
    else:
        gk_ok = is_gk & (df[min_col] >= MIN_MINUTES * 0.7)  # 315 min fallback

    df = df[outfield_ok | gk_ok].copy()
    after = len(df)
    log.info(f"  Dropped {before - after:,} rows below minute threshold ({after:,} remaining)")
    return df


# ──────────────────────────────────────────────
# STEP 3: STANDARDISE MISSING VALUES
# ──────────────────────────────────────────────

def standardise_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace all non-standard missing value representations with np.nan.
    Strips leading/trailing whitespace from string columns.
    """
    SENTINELS = {"", "n/a", "na", "none", "null", "-", "—", "unknown", "nan"}

    for col in df.select_dtypes(include=["object"]).columns:  # 'object' covers strings; 'str' errors on newer pandas
        df[col] = df[col].str.strip()
        df[col] = df[col].replace(SENTINELS, np.nan)

    log.info("  Missing value representations standardised.")
    return df


# ──────────────────────────────────────────────
# STEP 4: LOG-TRANSFORM SKEWED COLUMNS
# ──────────────────────────────────────────────

def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p to right-skewed monetary / size columns.
    Preserves originals in _raw columns for reference.

    net_transfer_record_eur can be negative, so uses signed log:
        sign(x) * log1p(|x|)
    """
    transformed = 0

    for col in LOG_TRANSFORM_COLS:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if (df[col].dropna() > 0).any():
            df[f"{col}_raw"] = df[col]
            df[col] = np.log1p(df[col].clip(lower=0))
            transformed += 1

    # Signed log for net transfer record (can be negative)
    if "net_transfer_record_eur" in df.columns:
        df["net_transfer_record_eur"] = pd.to_numeric(
            df["net_transfer_record_eur"], errors="coerce"
        )
        df["net_transfer_record_eur_raw"] = df["net_transfer_record_eur"]
        df["net_transfer_record_eur"] = (
            np.sign(df["net_transfer_record_eur"]) *
            np.log1p(df["net_transfer_record_eur"].abs())
        )
        transformed += 1

    log.info(f"  Log-transformed {transformed} columns (originals kept in _raw columns).")
    return df


# ──────────────────────────────────────────────
# STEP 5: CAP PER-90 OUTLIERS
# ──────────────────────────────────────────────

def cap_per90_outliers(df: pd.DataFrame, pct: float = 0.99) -> pd.DataFrame:
    """
    Cap FBref per-90 rate/count columns at the given percentile to suppress
    noise from players who squeaked past the minute threshold with very few games.

    Never caps: monetary columns, binary flags, ID columns, _raw columns.
    """
    # Build exclusion set
    never_cap = set(
        KEY_COLS
        + META_COLS
        + LOG_TRANSFORM_COLS
        + [c + "_raw" for c in LOG_TRANSFORM_COLS]
    )
    # Also exclude binary flags and ID-style columns
    never_cap.update(
        c for c in df.columns
        if c.startswith("is_") or c.endswith("_id") or c.endswith("_raw")
    )

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cap_cols = [c for c in numeric_cols if c not in never_cap]

    capped = 0
    for col in cap_cols:
        upper = df[col].quantile(pct)
        if pd.notna(upper) and upper > 0 and df[col].max() > upper:
            df[col] = df[col].clip(upper=upper)
            capped += 1

    log.info(f"  Capped outliers at {pct*100:.0f}th percentile across {capped} columns.")
    return df


# ──────────────────────────────────────────────
# STEP 6: LOOKAHEAD BIAS GUARD
# ──────────────────────────────────────────────

def apply_lookahead_guard(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse date columns and flag potential data quality issues.

    Full lookahead protection (ensuring all features predate the transfer date)
    is applied in Phase 2 when building training labels — at that point we have
    the actual transfer_date per row to filter against. Here we do preparatory
    steps:

        1. Parse contract_expiration_date and date_of_birth to datetime.
        2. Derive implied age from date_of_birth + season year.
        3. Flag rows where the recorded age differs from implied age by > 2 years
           (indicates data entry error or retroactive update).
        4. Add 'season_start_date' column for use in Phase 2 date filtering.
    """
    # Parse date columns
    for date_col in ["date_of_birth", "contract_expiration_date"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Derive season start year from season column.
    # soccerdata stores seasons as integers like 1718 (meaning 2017-18),
    # so we handle both formats:
    #   "2022-2023" → extract "2022"
    #   1718        → decode as 2000 + 17 = 2017
    if "season" in df.columns:
        season_col = df["season"]
        if pd.api.types.is_integer_dtype(season_col) or pd.api.types.is_float_dtype(season_col):
            # e.g. 1718 → century prefix 20, year part 17 → 2017
            season_int = season_col.astype(str).str.zfill(4)
            season_year = ("20" + season_int.str[:2]).astype(int)
        else:
            season_str = season_col.astype(str)
            # "2022-2023" → "2022";  fallback: take first 4 chars
            season_year = season_str.str.extract(r"(\d{4})", expand=False)
        df["season_start_date"] = pd.to_datetime(
            season_year.astype(str) + "-08-01", errors="coerce"
        )

    # Age sanity check
    age_flagged = 0
    if "date_of_birth" in df.columns and "season_start_date" in df.columns:
        derived_age = (
            (df["season_start_date"] - df["date_of_birth"]).dt.days / 365.25
        ).round(1)

        if "age" in df.columns:
            age_numeric = pd.to_numeric(df["age"], errors="coerce")
            discrepancy = (derived_age - age_numeric).abs()
            df["age_data_flag"] = (discrepancy > 2).astype("Int64")
            age_flagged = int(df["age_data_flag"].sum())
            if age_flagged > 0:
                log.warning(
                    f"  Age discrepancy >2 years in {age_flagged:,} rows — "
                    f"likely data entry errors or retroactive TM updates."
                )

        # Use derived age where recorded age is missing
        if "age" in df.columns:
            df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(derived_age)

    log.info(
        f"  Lookahead guard applied. {age_flagged} age flags set. "
        f"'season_start_date' added for Phase 2 date filtering."
    )
    return df


# ──────────────────────────────────────────────
# STEP 7: DEDUPLICATION
# ──────────────────────────────────────────────

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    After the pivot, there should be one row per (player, season, league).
    If duplicates remain (e.g. same player listed under slightly different
    team names), keep the row with the fewest null values.
    """
    before = len(df)
    df["_null_count_tmp"] = df.isnull().sum(axis=1)
    df = (
        df.sort_values("_null_count_tmp")
        .drop_duplicates(subset=KEY_COLS, keep="first")
        .drop(columns=["_null_count_tmp"])
        .reset_index(drop=True)
    )
    after = len(df)
    if before > after:
        log.info(f"  Deduplication: removed {before - after:,} duplicate rows")
    else:
        log.info("  Deduplication: no duplicates found")
    return df


# ──────────────────────────────────────────────
# STEP 8: MISSING VALUE REPORT
# ──────────────────────────────────────────────

def generate_missing_report(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    """
    Write a per-column missing value report sorted by miss rate descending.
    Prints a warning for any column with >50% missing values.
    """
    report = pd.DataFrame({
        "column":        df.columns.tolist(),
        "dtype":         [str(df[c].dtype) for c in df.columns],
        "non_null_count":[int(df[c].notna().sum()) for c in df.columns],
        "null_count":    [int(df[c].isna().sum()) for c in df.columns],
        "null_pct":      [round(df[c].isna().mean() * 100, 1) for c in df.columns],
    }).sort_values("null_pct", ascending=False).reset_index(drop=True)

    report.to_csv(output_path, index=False)
    log.info(f"  Missing value report → {output_path}")

    high_miss = report[report["null_pct"] > 50]
    if not high_miss.empty:
        log.warning(f"  {len(high_miss)} columns with >50% missing values:")
        for _, row in high_miss.head(20).iterrows():
            log.warning(f"    {row['column']:<45} {row['null_pct']:.1f}% missing")

    return report


# ──────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────

def clean_pipeline(
    input_path:  str = INPUT_PATH,
    output_path: str = OUTPUT_PATH,
    report_path: str = MISSING_REPORT_PATH,
) -> pd.DataFrame:
    """
    Full Phase 1 cleaning pipeline.

    Run football_pipeline.py first to produce the input CSV, then:
        python data_cleaning.py
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file not found: '{input_path}'\n"
            "Run football_pipeline.py first to generate unified_player_features.csv."
        )

    log.info("=" * 60)
    log.info("Phase 1 — Data Cleaning")
    log.info("=" * 60)

    df = pd.read_csv(input_path, low_memory=False)
    log.info(f"Loaded: {len(df):,} rows × {len(df.columns)} columns from '{input_path}'")

    log.info("Step 1/8: Pivoting FBref stat_type rows wide...")
    df = pivot_fbref_stat_types(df)

    log.info("Step 2/8: Filtering minimum minutes...")
    df = filter_minimum_minutes(df)

    log.info("Step 3/8: Standardising missing values...")
    df = standardise_missing(df)

    log.info("Step 4/8: Log-transforming skewed columns...")
    df = log_transform(df)

    log.info("Step 5/8: Capping per-90 outliers...")
    df = cap_per90_outliers(df)

    log.info("Step 6/8: Applying lookahead guard...")
    df = apply_lookahead_guard(df)

    log.info("Step 7/8: Deduplicating...")
    df = deduplicate(df)

    log.info("Step 7b/8: Dropping dead / non-feature columns...")
    # Explicit junk: sb_tackles is fully constant; coach_name is a >90%-null name
    # string, not a feature. Also drop any other fully-constant column (no signal,
    # only wastes tree splits).
    explicit = [c for c in ["sb_tackles", "coach_name"] if c in df.columns]
    constant = [c for c in df.columns
                if c not in explicit and df[c].nunique(dropna=True) <= 1]
    to_drop = explicit + constant
    if to_drop:
        df = df.drop(columns=to_drop)
        log.info(f"  Dropped {len(to_drop)} dead columns: {to_drop}")

    log.info("Step 7c/8: StatsBomb availability flag (Phase 4-light)...")
    # LightGBM handles NaN natively, so the baseline only needs a flag telling the
    # model which rows have trustworthy StatsBomb inputs. Full FBref-proxy
    # imputation (Phase 4.1) is deferred to before the neural models.
    sb_cols = [c for c in df.columns if c.lower().startswith("sb_")]
    if sb_cols:
        df["has_statsbomb_data"] = df[sb_cols].notna().any(axis=1).astype(int)
        log.info(f"  has_statsbomb_data set: {df['has_statsbomb_data'].mean():.1%} of rows")

    log.info("Step 8/8: Generating missing value report...")
    generate_missing_report(df, report_path)

    # ── Final: sanitise column names ──────────────────────────────
    # Characters like %, +, -, spaces break sklearn, LightGBM, XGBoost etc.
    # Replace them with safe equivalents before saving.
    rename_map = {}
    for col in df.columns:
        clean_col = (
            col.replace("%",  "_pct")
               .replace("+",  "_plus")
               .replace("-",  "_minus")
               .replace(" ",  "_")
               .strip("_")
        )
        # Collapse consecutive underscores
        import re
        clean_col = re.sub(r"_+", "_", clean_col)
        if clean_col != col:
            rename_map[col] = clean_col
    if rename_map:
        df = df.rename(columns=rename_map)
        log.info(f"  Sanitised {len(rename_map)} column names "
                 f"(%, +, - → _pct, _plus, _minus).")

    # Save clean output
    df.to_csv(output_path, index=False)
    log.info(f"Clean data saved → '{output_path}'")

    # Summary
    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"  Rows              : {len(df):,}")
    print(f"  Columns           : {len(df.columns)}")
    if "player" in df.columns:
        print(f"  Unique players    : {df['player'].nunique():,}")
    if "season" in df.columns:
        seasons = sorted(df["season"].dropna().unique().tolist())
        print(f"  Seasons           : {seasons[0]} → {seasons[-1]} ({len(seasons)} seasons)")
    if "league" in df.columns:
        print(f"  Leagues           : {df['league'].nunique()}")
    if "pos" in df.columns:
        pos_dist = df["pos"].value_counts().head(6).to_dict()
        print(f"  Position sample   : {pos_dist}")
    print(f"  Overall null rate  : {df.isnull().mean().mean()*100:.1f}%")
    print("=" * 60)
    print(f"\n  Next step → build_labels.py (Phase 2: target variable construction)")
    print()

    return df


if __name__ == "__main__":
    clean_df = clean_pipeline()
