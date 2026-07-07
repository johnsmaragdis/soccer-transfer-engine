"""
Shared multi-metric position-quality composite
===============================================
A player's worth in a position should NOT hinge on a single skill. A ball-winning
centre-back who also chips in goals is more valuable than one who only tackles; an
attacking full-back who crosses well adds something a pure defender doesn't. So we
blend several per-90 skills into ONE position-appropriate composite, giving partial
credit across all of them.

Metrics (per 90):
  attack  = goals + assists        (ga_p90)        — BROAD, 14 top flights
  threat  = shots on target        (sot_p90)       — Big-5 only
  ballwin = tackles-won + intercept (ballwin_p90)  — Big-5 only
  cross   = crosses                (crs_p90)        — Big-5 only

Each metric is z-scored WITHIN its (league, position) peer group, so we compare a
player to direct positional peers in his own league, not across positions/leagues.
The composite for a position is the weighted mean of that position's metrics over
the ones that are AVAILABLE for the player — weights renormalise to the present
subset. A missing metric is therefore neither credit nor penalty: a non-Big-5
player keeps his broad attack signal and simply isn't judged on the Big-5-only
skills. Bonus-not-penalty: missing data never drags a player below baseline.

GK has no reliable advanced stats (save%/CS% ~8% coverage) so it gets no composite.

Public API:
  POS_WEIGHTS                      — per-position metric weights
  load_skill_metrics(clean_file)   — player_id + sot_p90/ballwin_p90/crs_p90 (Big-5)
  metric_zscores(df, league_col, pos_col)   — per-axis (attack/threat/ballwin/cross)
                                     within-(league,position) z DataFrame, df-aligned
  compute_quality(df, league_col, pos_col)  — composite z-blend Series, df-aligned
"""

import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEAN_FILE = HERE / "unified_player_features_clean.csv"
BIG5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}
MIN_90S = 10                      # ~10 full games for a stable per-90 rate

# Multi-season recency blend. A single latest season is noisy and ignores a track
# record, so per-90 rates are blended over a player's most recent few seasons with
# the newest weighted most. The blend is AVAILABLE-SEASONS-ONLY: a player with just
# one season (e.g. a current-season breakout) is judged on that season alone and is
# never penalised for missing history — important for young players and trader mode.
# Each season's weight = RECENCY_DECAY**(seasons_back) × that season's 90s, so both
# recency AND minutes (reliability) shape the blend and 2025-26 dominates. The
# effective sample size handed to the shrinkage step is the recency-discounted
# sum of those 90s, so a longer track record earns more trust without ever
# requiring it.
RECENCY_SEASONS = 3               # how many recent seasons to consider
RECENCY_DECAY = 0.55              # weight of each season relative to the next-newer one

# Minutes-reliability shrinkage. A per-90 rate from a small sample is noisy and
# over-rates cameo hot streaks, so each axis's z-score is pulled toward neutral (0)
# by a reliability weight r = n90 / (n90 + RELIABILITY_K), where n90 is the playing
# time (in 90-minute matches) behind that rate. A full season (~30+ 90s) keeps most
# of its signal; a 5-game cameo keeps little. This shrinks toward AVERAGE, never
# below it, so it stays bonus-not-penalty and also makes the skill bonus implicitly
# reward proven minutes.
RELIABILITY_K = 8.0

# metric name -> the DataFrame column compute_quality() expects to find
METRIC_COLS = {
    "attack":  "ga_p90",         # broad (player_season_basic) — merged by callers
    "threat":  "sot_p90",        # Big-5 (load_skill_metrics)
    "ballwin": "ballwin_p90",    # Big-5 (load_skill_metrics)
    "cross":   "crs_p90",        # Big-5 (load_skill_metrics)
}

# metric name -> the column holding that axis's sample size (in 90s). When present
# in the frame the axis z is shrunk by its reliability; when absent the axis is
# left unshrunk (back-compatible for callers that don't supply minutes).
METRIC_N90 = {
    "attack":  "n90_attack",     # latest-season league minutes / 90 (player_season_basic)
    "threat":  "n90_big5",       # Big-5 FBref 90s (load_skill_metrics)
    "ballwin": "n90_big5",
    "cross":   "n90_big5",
}

# Per-position weights — GRADUATED: every outfield role carries a weight on ALL
# four axes (attack / threat / ballwin / cross), so each stat counts SOMEWHAT for
# everyone; the SIZE of each weight reflects how central that skill is to the role.
# A striker is judged mostly on goal output but still gets a small lift for above-
# average defensive work; a centre-back leans on ball-winning but is rewarded for
# chipping in goals. The midfield is split: DM leans defensive, CM is the most
# balanced (true box-to-box — attack and defend weighted near-evenly), which
# separates destroyers from all-rounders.
# Weights sum to ~1 but need not — they're renormalised over whatever metrics a
# player actually has, so a missing axis is neutral (bonus-not-penalty).
POS_WEIGHTS = {
    "GK": {},                                                          # no reliable advanced stats
    "CB": {"ballwin": 0.55, "attack": 0.25, "threat": 0.10, "cross": 0.10},
    "LB": {"ballwin": 0.40, "cross": 0.30, "attack": 0.20, "threat": 0.10},
    "RB": {"ballwin": 0.40, "cross": 0.30, "attack": 0.20, "threat": 0.10},
    "DM": {"ballwin": 0.55, "attack": 0.25, "threat": 0.10, "cross": 0.10},  # destroyer / holder
    "CM": {"attack": 0.30, "ballwin": 0.30, "threat": 0.25, "cross": 0.15},  # box-to-box (most balanced)
    "AM": {"attack": 0.50, "threat": 0.30, "cross": 0.12, "ballwin": 0.08},
    "LW": {"attack": 0.45, "threat": 0.28, "cross": 0.22, "ballwin": 0.05},
    "RW": {"attack": 0.45, "threat": 0.28, "cross": 0.22, "ballwin": 0.05},
    "ST": {"attack": 0.50, "threat": 0.40, "ballwin": 0.08, "cross": 0.02},
}


def recency_blend(df: pd.DataFrame, id_col: str, season_col: str,
                  rate_cols: list, n90_col: str,
                  n_seasons: int = RECENCY_SEASONS, decay: float = RECENCY_DECAY,
                  out_n_col: str = "n90_blend") -> pd.DataFrame:
    """Recency- & minutes-weighted blend of per-90 `rate_cols` over each id's most
    recent `n_seasons` available seasons (newest dominant). One row per id.

    A season's weight = decay**(seasons_back) × that season's 90s (`n90_col`), so a
    high-minutes recent season counts most and an old/low-minutes one barely moves
    the blend. Available-seasons-only: an id with a single season just returns that
    season's rate (never penalised for missing history). `out_n_col` is the
    recency-discounted sum of 90s — the effective sample size for shrinkage.
    Per-column denominators ignore seasons where that rate is NaN."""
    d = df[[id_col, season_col, n90_col] + rate_cols].copy()
    d = d.sort_values([id_col, season_col])
    back = d.groupby(id_col)[season_col].rank(method="first", ascending=False) - 1
    d = d[back < n_seasons].copy()
    d["_back"] = back[back < n_seasons].values
    d["_w"] = (decay ** d["_back"]) * pd.to_numeric(d[n90_col], errors="coerce").clip(lower=0)

    out = {}
    for col in rate_cols:
        sub = d[[id_col, col, "_w"]].dropna(subset=[col])
        num = sub.assign(_x=sub[col] * sub["_w"]).groupby(id_col)["_x"].sum()
        den = sub.groupby(id_col)["_w"].sum()
        out[col] = (num / den.where(den > 0))
    res = pd.DataFrame(out)
    res[out_n_col] = d.groupby(id_col)["_w"].sum()      # recency-discounted 90s total
    return res.reset_index().rename(columns={"index": id_col})


def load_skill_metrics(clean_file: Path = CLEAN_FILE) -> pd.DataFrame:
    """Big-5-only per-90 skill rates from the clean FBref file, keyed to the
    Transfermarkt player_id. The rates are a recency-weighted blend over each
    player's most recent seasons (see RECENCY_*), not a single latest season, so a
    stable performer is judged on a track record while a one-season breakout is
    judged on that season alone. Returns columns: player_id, sot_p90, ballwin_p90,
    crs_p90, n90_big5 (the recency-discounted 90s behind the blend). Empty-safe if
    the file is absent."""
    cols = ["player_id", "sot_p90", "ballwin_p90", "crs_p90", "n90_big5"]
    if not Path(clean_file).exists():
        return pd.DataFrame(columns=cols)
    c = pd.read_csv(clean_file, usecols=["tm_player_id", "season", "playing_time_90s",
                                         "shooting_standard_sot_per_90", "misc_performance_tklw",
                                         "misc_performance_int", "misc_performance_crs"])
    c = c.dropna(subset=["tm_player_id"])
    c = c[c["playing_time_90s"] >= MIN_90S].copy()
    c["player_id"] = c["tm_player_id"].astype(int)
    c["season_start"] = 2000 + c["season"] // 100      # season order for the blend
    c["sot_p90"] = c["shooting_standard_sot_per_90"]
    c["ballwin_p90"] = (c["misc_performance_tklw"].fillna(0) + c["misc_performance_int"].fillna(0)) / c["playing_time_90s"]
    c["crs_p90"] = c["misc_performance_crs"].fillna(0) / c["playing_time_90s"]
    blended = recency_blend(c, "player_id", "season_start",
                            ["sot_p90", "ballwin_p90", "crs_p90"], "playing_time_90s",
                            out_n_col="n90_big5")
    return blended[cols]


def _z_within(values: pd.Series, league: pd.Series, pos: pd.Series) -> pd.Series:
    """z-score `values` within each (league, position) peer group. Groups with no
    spread (size 1 or zero variance) yield NaN — i.e. not enough peers to judge."""
    s = pd.to_numeric(values, errors="coerce")
    g = s.groupby([league.values, pos.values])
    mean = g.transform("mean")
    std = g.transform("std")                       # ddof=1: singletons -> NaN
    return ((s - mean) / std).where(std > 0)


def _reliability(n90: pd.Series, k: float = RELIABILITY_K) -> pd.Series:
    """Sample-size reliability r = n90 / (n90 + k) in [0, 1): low minutes -> ~0
    (rate untrusted, pulled to neutral), a full season -> near 1 (rate trusted)."""
    n = pd.to_numeric(n90, errors="coerce").fillna(0.0).clip(lower=0.0)
    return n / (n + k)


def metric_zscores(df: pd.DataFrame, league_col: str = "league",
                   pos_col: str = "pos_group") -> pd.DataFrame:
    """Per-axis player profile: each METRIC (attack/threat/ballwin/cross) z-scored
    within its (league, position) peer group, aligned to df.index. NaN where the
    underlying column is absent or the player has no peers / no data. This is the
    raw profile both the quality composite and the recommender's multi-axis STYLE
    fit consume (the latter matches a player's profile to a club's emphasis)."""
    zdf = pd.DataFrame(index=df.index)
    for metric, col in METRIC_COLS.items():
        if col in df.columns:
            z = _z_within(df[col], df[league_col], df[pos_col])
            ncol = METRIC_N90.get(metric)            # shrink by minutes when supplied
            if ncol and ncol in df.columns:
                z = z * _reliability(df[ncol])
            zdf[metric] = z
        else:
            zdf[metric] = np.nan
    return zdf


def compute_quality(df: pd.DataFrame, league_col: str = "league",
                    pos_col: str = "pos_group") -> pd.Series:
    """Multi-metric position-quality composite, aligned to df.index.

    Expects df to carry the METRIC_COLS columns (ga_p90 + sot_p90/ballwin_p90/
    crs_p90); any missing column is treated as entirely unavailable. Each metric is
    z-scored within (league, position), then per row the composite is the
    availability-weighted mean of its position's metrics (weights renormalised to
    the present subset). Rows whose position has no weights (GK) or no available
    metric stay NaN — callers decide how to treat that (typically: no skill bonus,
    no under-performance flag)."""
    zdf = metric_zscores(df, league_col, pos_col)

    comp = pd.Series(np.nan, index=df.index, dtype=float)
    pos_vals = df[pos_col].values
    for pos, weights in POS_WEIGHTS.items():
        if not weights:
            continue
        mask = pos_vals == pos
        if not mask.any():
            continue
        metrics = list(weights)
        w = np.array([weights[m] for m in metrics], dtype=float)
        sub = zdf.loc[mask, metrics].values                    # (n_rows, n_metrics)
        avail = ~np.isnan(sub)
        wmat = avail * w                                       # zero-weight the missing
        wsum = wmat.sum(axis=1)
        num = np.nansum(np.where(avail, sub, 0.0) * w, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            blended = np.where(wsum > 0, num / wsum, np.nan)
        comp.loc[mask] = blended
    return comp
