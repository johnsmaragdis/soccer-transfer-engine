"""
Position-Specific Advanced-Stat Trajectory  (Big-5 only)
========================================================
The basic g/a trajectory (6.3) rewards attackers and ignores defenders/holding
mids improving at THEIR job. This tracks each Big-5 player's trend in the
position-appropriate ADVANCED metric, then standardises it within position group
so "a centre-back improving his defensive actions" and "a striker improving his
g+a" land on the same scale — an attacker-bias-free "is this player getting
better at their role?" signal.

Position -> metric (from the clean Big-5 file):
  ST/W/AM   -> g+a per 90            (per_90_minutes_g_plusa)
  CM/CB/FB  -> defensive actions/90  (misc int + tackles won, per 90s)
  GK        -> save %                (keeper_performance_save_pct)

Output: advanced_trajectory.csv  keyed by (player_id, season_start)
  adv_slope3_z : trailing 3-season slope of the metric, z-scored within position
  adv_d1_z     : last-season change, z-scored within position
  has_adv_traj : 1 if the player has >=2 prior advanced seasons

Big-5 only by design; NaN elsewhere (the model handles it). Lookahead-safe: joins
to a transfer on the pre-transfer season.
"""

import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "advanced_trajectory.csv"

SUBPOS_TO_GROUP = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "CM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Winger": "W", "Right Winger": "W", "Left Midfield": "W", "Right Midfield": "W",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
ATTACK = {"ST", "W", "AM"}
DEFEND = {"CM", "CB", "FB"}


def main() -> None:
    c = pd.read_csv(HERE / "unified_player_features_clean.csv", low_memory=False)
    c = c[c["tm_player_id"].notna()].copy()
    c["player_id"] = c["tm_player_id"].astype(int)
    c["season_start"] = 2000 + c["season"] // 100
    c["pos_group"] = c["sub_position"].map(SUBPOS_TO_GROUP)
    nin = c["playing_time_90s"].replace(0, np.nan)

    # position-appropriate advanced metric
    metric = pd.Series(np.nan, index=c.index)
    metric[c["pos_group"].isin(ATTACK)] = c["per_90_minutes_g_plusa"]
    def_actions = (c.get("misc_performance_int", 0).fillna(0)
                   + c.get("misc_performance_tklw", 0).fillna(0)) / nin
    metric[c["pos_group"].isin(DEFEND)] = def_actions[c["pos_group"].isin(DEFEND)]
    metric[c["pos_group"] == "GK"] = c.get("keeper_performance_save_pct", np.nan)
    c["adv_metric"] = metric

    # primary row per (player, season), then trailing slopes within player
    c = (c.dropna(subset=["pos_group", "adv_metric"])
           .sort_values("playing_time_min", ascending=False)
           .drop_duplicates(["player_id", "season_start"])
           .sort_values(["player_id", "season_start"]))
    g = c.groupby("player_id")["adv_metric"]
    c["adv_d1"] = c["adv_metric"] - g.shift(1)
    c["adv_slope3"] = (c["adv_metric"] - g.shift(2)) / 2.0
    c["n_adv_prior"] = c.groupby("player_id").cumcount()
    c["has_adv_traj"] = (c["n_adv_prior"] >= 2).astype(int)

    # standardise the trend WITHIN position group (comparable across roles)
    def zwithin(col):
        return c.groupby("pos_group")[col].transform(
            lambda s: (s - s.mean()) / s.std() if s.std(skipna=True) else s * 0.0)
    c["adv_slope3_z"] = zwithin("adv_slope3").round(3)
    c["adv_d1_z"] = zwithin("adv_d1").round(3)

    out = c[["player_id", "season_start", "pos_group",
             "adv_slope3_z", "adv_d1_z", "has_adv_traj"]]
    out.to_csv(OUT_PATH, index=False)

    print(f"player-seasons (Big-5): {len(out):,} | with >=2 prior adv seasons: {out.has_adv_traj.mean():.0%}")
    print("coverage by position group:")
    print(out.groupby("pos_group").agg(n=("player_id", "size"),
                                       slope_filled=("adv_slope3_z", lambda s: s.notna().mean())).round(2).to_string())
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
