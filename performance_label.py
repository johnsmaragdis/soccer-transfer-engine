"""
Phase 2 (built after 3.5) — Position-Normalised Performance Label
=================================================================
A SEPARATE success label that captures on-pitch production after a transfer,
judged against position-appropriate metrics and adjusted for league difficulty.
Complements (does not replace) the minutes + MV label — it's the dimension that
flags trophy/contribution success the resale-style label misses.

CONSTRUCTION
  * 7 position groups (GK/CB/FB/CM/AM/W/ST) from players.sub_position.
  * Primary per-90 metric per group — each role scored ONLY on a metric
    appropriate to it (no defenders/holding mids judged on goals):
        ST/W/AM  -> goals+assists per 90   (attacking output; broad, all leagues)
        CM/CB/FB -> defensive actions/90   (int + tackles won; Big 5 only)
        GK       -> save %                 (Big 5 only; no league factor)
    Consequence: outside the Big 5 only attacking roles (ST/W/AM) earn a label;
    defensive roles need Big-5 defensive data, so they're flagged incomplete
    rather than scored on an inappropriate (attacking) metric. This removes the
    earlier attacker bias where central mids were graded on goals+assists.
  * For a transfer on date D: pre-season = season before the move, post-season =
    season the player joins into. Both need >= MIN_MINUTES (lookahead-safe: pre
    is strictly before the move).
  * League-adjust the pre metric to the destination league via the 3.5 factor:
        pre_adj = pre_p90 * factor[metric, from_league, to_league]   (shrunk factor)
    then  perf_delta = post_p90 - pre_adj.
  * Standardise perf_delta WITHIN position group -> perf_delta_z, so a centre-back
    and a striker are comparable on the same scale.

COVERAGE: g+a metrics are broad; defensive/GK metrics are Big-5 only, so
defenders/keepers outside the Big 5 get label_complete = 0 (flagged, not faked).

Output: performance_targets.csv  (keyed by transfer_id; joins transfer_targets.csv)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import league_normalization as ln

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "performance_targets.csv"
FACTORS_PATH = Path(__file__).resolve().parent / "league_conversion_factors.csv"

MIN_MINUTES = 450        # >= 5 matches each side

SUBPOS_TO_GROUP = {
    "Goalkeeper": "GK",
    "Centre-Back": "CB",
    "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "CM", "Central Midfield": "CM",
    "Attacking Midfield": "AM",
    "Left Winger": "W", "Right Winger": "W", "Left Midfield": "W", "Right Midfield": "W",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
# primary metric column + the factor-table stat name it normalises with
GROUP_METRIC = {
    "ST": ("ga_p90", "ga"), "W": ("ga_p90", "ga"), "AM": ("ga_p90", "ga"),
    "CM": ("def_actions_p90", "def_actions"),     # holding/central mids judged on defence, not goals
    "CB": ("def_actions_p90", "def_actions"), "FB": ("def_actions_p90", "def_actions"),
    "GK": ("save_pct", None),          # no league factor for save %
}

# Feature-pipeline league universe (TM codes). Used to flag whether a transfer's
# leagues will have matching rows in unified_player_features.csv when joined.
CANONICAL_TM_LEAGUES = {"GB1", "ES1", "L1", "IT1", "FR1", "NL1", "PO1",
                        "BE1", "SC1", "TR1", "BRA1", "MLS1"}


# --------------------------------------------------------------------------- #
# Per (player, season) stat table (primary league)
# --------------------------------------------------------------------------- #
def build_player_season_stats() -> pd.DataFrame:
    # goals/assists from appearances (all leagues)
    a = pd.read_csv(DATA_DIR / "appearances.csv",
                    usecols=["player_id", "competition_id", "date",
                             "minutes_played", "goals", "assists"])
    a = a[a["competition_id"].isin(ln._domestic_league_ids())].copy()
    d = pd.to_datetime(a["date"], errors="coerce")
    a["season"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)
    g = (a.groupby(["player_id", "season", "competition_id"], as_index=False)
           .agg(minutes=("minutes_played", "sum"), goals=("goals", "sum"),
                assists=("assists", "sum")))
    g = g.sort_values("minutes", ascending=False).drop_duplicates(["player_id", "season"])
    g["league"] = g["competition_id"]
    nm = (g["minutes"] / 90).replace(0, np.nan)
    g["goals_p90"] = g["goals"] / nm
    g["assists_p90"] = g["assists"] / nm
    g["ga_p90"] = (g["goals"] + g["assists"]) / nm
    base = g[["player_id", "season", "league", "minutes",
              "goals_p90", "assists_p90", "ga_p90"]]

    # rich stats from clean (Big 5)
    c = pd.read_csv("unified_player_features_clean.csv", low_memory=False)
    c = c[c["tm_player_id"].notna()].copy()
    c["player_id"] = c["tm_player_id"].astype(int)
    c["season"] = 2000 + (c["season"] // 100)
    nin = c["playing_time_90s"].replace(0, np.nan)
    c["shots_p90"] = c.get("shooting_standard_sh_per_90", np.nan)
    c["def_actions_p90"] = (c.get("misc_performance_int", 0).fillna(0)
                            + c.get("misc_performance_tklw", 0).fillna(0)) / nin
    c["save_pct"] = c.get("keeper_performance_save_pct", np.nan)
    c = c.sort_values("playing_time_min", ascending=False).drop_duplicates(["player_id", "season"])
    rich = c[["player_id", "season", "shots_p90", "def_actions_p90", "save_pct"]]

    return base.merge(rich, on=["player_id", "season"], how="left")


def club_league_map() -> dict:
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "domestic_competition_id"])
    return dict(zip(clubs.club_id, clubs.domestic_competition_id))


# --------------------------------------------------------------------------- #
# Build the label
# --------------------------------------------------------------------------- #
def main() -> None:
    factors = pd.read_csv(FACTORS_PATH)
    fmap = {(r.stat, r.from_league, r.to_league): r.factor_shrunk for r in factors.itertuples()}

    stats = build_player_season_stats()
    pos = pd.read_csv(DATA_DIR / "players.csv", usecols=["player_id", "sub_position"])
    pos["pos_group"] = pos["sub_position"].map(SUBPOS_TO_GROUP)

    # permanent transfers only
    t = pd.read_csv("transfer_targets.csv", parse_dates=["transfer_date"])
    cl = club_league_map()
    t["from_league"] = t["from_club_id"].map(cl)
    t["to_league"] = t["to_club_id"].map(cl)
    cur = np.where(t["transfer_date"].dt.month >= 7,
                   t["transfer_date"].dt.year, t["transfer_date"].dt.year - 1)
    t["pre_season"] = cur - 1
    t["post_season"] = cur
    t = t.merge(pos[["player_id", "pos_group"]], on="player_id", how="left")

    # join pre/post season stats
    pre = stats.add_suffix("_pre").rename(columns={"player_id_pre": "player_id", "season_pre": "pre_season"})
    post = stats.add_suffix("_post").rename(columns={"player_id_post": "player_id", "season_post": "post_season"})
    t = t.merge(pre, on=["player_id", "pre_season"], how="left")
    t = t.merge(post, on=["player_id", "post_season"], how="left")

    # select position metric
    metric_col = t["pos_group"].map(lambda g: GROUP_METRIC.get(g, (None, None))[0])
    metric_stat = t["pos_group"].map(lambda g: GROUP_METRIC.get(g, (None, None))[1])
    idx = t.index
    pre_metric = pd.Series([t.at[i, f"{metric_col[i]}_pre"] if isinstance(metric_col[i], str) else np.nan for i in idx], index=idx)
    post_metric = pd.Series([t.at[i, f"{metric_col[i]}_post"] if isinstance(metric_col[i], str) else np.nan for i in idx], index=idx)

    # league factor (1.0 if same league or no factor / GK)
    def get_factor(i):
        st = metric_stat[i]
        if st is None or pd.isna(t.at[i, "from_league"]) or pd.isna(t.at[i, "to_league"]):
            return 1.0
        if t.at[i, "from_league"] == t.at[i, "to_league"]:
            return 1.0
        return fmap.get((st, t.at[i, "from_league"], t.at[i, "to_league"]), 1.0)
    factor = pd.Series([get_factor(i) for i in idx], index=idx)

    pre_adj = pre_metric * factor
    perf_delta = post_metric - pre_adj
    perf_ratio = (post_metric / pre_adj.replace(0, np.nan)).clip(0, 3)

    enough_min = (t["minutes_pre"] >= MIN_MINUTES) & (t["minutes_post"] >= MIN_MINUTES)
    complete = enough_min & pre_metric.notna() & post_metric.notna() & t["pos_group"].notna()

    out = pd.DataFrame({
        "transfer_id": t["transfer_id"], "player_id": t["player_id"],
        "player_name": t["player_name"], "transfer_date": t["transfer_date"],
        "pos_group": t["pos_group"], "metric": metric_col,
        "from_league": t["from_league"], "to_league": t["to_league"],
        "pre_p90": pre_metric.round(4), "league_factor": factor.round(3),
        "pre_adj": pre_adj.round(4), "post_p90": post_metric.round(4),
        "perf_delta": perf_delta.round(4), "perf_ratio": perf_ratio.round(3),
        "label_complete": complete.astype(int),
        "in_feature_universe": (t["from_league"].isin(CANONICAL_TM_LEAGUES)
                                & t["to_league"].isin(CANONICAL_TM_LEAGUES)).astype(int),
        "split": tc.assign_split(t["transfer_date"]),
    })
    # standardise within position group (complete rows only)
    out["perf_delta_z"] = np.nan
    for grp, sub in out[out.label_complete == 1].groupby("pos_group"):
        mu, sd = sub.perf_delta.mean(), sub.perf_delta.std()
        if sd and not np.isnan(sd):
            out.loc[sub.index, "perf_delta_z"] = ((sub.perf_delta - mu) / sd).round(3)

    out.to_csv(OUT_PATH, index=False)

    comp = out[out.label_complete == 1]
    print(f"permanent transfers       : {len(out):,}")
    print(f"performance label complete: {len(comp):,} ({len(comp)/len(out):.1%})")
    print("\ncomplete labels by position group:")
    print(comp.pos_group.value_counts().to_string())
    print(f"\nperf_delta (complete) mean={comp.perf_delta.mean():.3f}  "
          f"median={comp.perf_delta.median():.3f}")
    print(f"saved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
