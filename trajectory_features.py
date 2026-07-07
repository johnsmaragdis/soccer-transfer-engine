"""
Phase 6.1 + 6.3 — Sequential Histories & Trajectory Features
============================================================
6.1 builds each player's time-ordered season sequence; 6.3 derives hand-crafted
trajectory features from it (the data-efficient alternative to an LSTM, right for
this dataset size). These capture the *direction* a player is moving — exactly
what the premium model currently proxies with static `age`.

FORM trajectory (from player_season_basic.csv, seasons up to the pre-transfer season):
  ga_p90_slope3 / goals_p90_slope3 : avg change per season over the last 3 seasons
  ga_p90_d1 / pre_minutes_d1       : most-recent season-on-season change (momentum)
  pre_minutes_slope3               : playing-time trend (rising/falling role)
  n_prior_seasons                  : depth of history (data availability)

MARKET-VALUE trajectory (from player_valuations.csv, dated strictly before transfer):
  mv_growth_1y / mv_growth_2y : MV change over the year / two years before the move
  mv_log_slope_2y             : log-MV slope (smooth momentum)
  mv_peak_ratio               : current MV ÷ career-high to date (<1 = past peak)
  mv_rising                   : 1 if MV grew over the prior year

LOOKAHEAD-SAFE: form uses only seasons ≤ pre_season; MV uses only valuations dated
before transfer_date (roadmap 1.4).

Output: trajectory_features.csv  (keyed by transfer_id)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "trajectory_features.csv"
CLIP = (-1.0, 3.0)


# --------------------------------------------------------------------------- #
# 6.1/6.3 form trajectory: trailing slopes per (player, season)
# --------------------------------------------------------------------------- #
def form_trajectory() -> pd.DataFrame:
    b = pd.read_csv(HERE / "player_season_basic.csv").sort_values(["player_id", "season_start"])
    g = b.groupby("player_id")
    for stat in ["ga_p90", "goals_p90", "pre_minutes"]:
        b[f"{stat}_d1"] = b[stat] - g[stat].shift(1)
        b[f"{stat}_slope3"] = (b[stat] - g[stat].shift(2)) / 2.0
    b["n_prior_seasons"] = g.cumcount()
    keep = ["player_id", "season_start", "ga_p90_d1", "ga_p90_slope3",
            "goals_p90_slope3", "pre_minutes_d1", "pre_minutes_slope3", "n_prior_seasons"]
    return b[keep].round(4)


# --------------------------------------------------------------------------- #
# MV trajectory: per-transfer windowed lookups on the valuation time series
# --------------------------------------------------------------------------- #
def mv_trajectory(tt: pd.DataFrame) -> pd.DataFrame:
    val = pd.read_csv(DATA_DIR / "player_valuations.csv",
                      usecols=["player_id", "date", "market_value_in_eur"])
    val["d"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["d", "market_value_in_eur"])
    val = val[val["player_id"].isin(tt["player_id"].unique())].sort_values(["player_id", "d"])

    days, mv, cummax = {}, {}, {}
    for pid, grp in val.groupby("player_id"):
        dd = grp["d"].values.astype("datetime64[D]").astype("int64")
        vv = grp["market_value_in_eur"].values.astype(float)
        days[pid] = dd; mv[pid] = vv; cummax[pid] = np.maximum.accumulate(vv)

    def as_of(pid, q, back):
        """last MV on/before (q - back days); None if no history."""
        dd = days.get(pid)
        if dd is None:
            return None
        i = np.searchsorted(dd, q - back, side="right") - 1
        return mv[pid][i] if i >= 0 else None

    rows = []
    for tid, pid, qd, mv_now in zip(tt["transfer_id"], tt["player_id"],
                                    tt["transfer_date"], tt["market_value_in_eur"]):
        q = np.datetime64(pd.Timestamp(qd), "D").astype("int64")
        dd = days.get(pid)
        now = mv_now
        if (now is None or np.isnan(now)) and dd is not None:
            now = as_of(pid, q + 1, 0)            # fall back to latest valuation before move
        r = {"transfer_id": tid}
        if dd is None or now is None or np.isnan(now):
            rows.append(r); continue
        i_now = np.searchsorted(dd, q, side="left")
        mv12 = as_of(pid, q, 365); mv24 = as_of(pid, q, 730)
        peak = cummax[pid][i_now - 1] if i_now > 0 else now
        if mv12 and mv12 > 0:
            r["mv_growth_1y"] = np.clip((now - mv12) / mv12, *CLIP)
            r["mv_rising"] = int(now > mv12)
        if mv24 and mv24 > 0:
            r["mv_growth_2y"] = np.clip((now - mv24) / mv24, *CLIP)
            r["mv_log_slope_2y"] = (np.log1p(now) - np.log1p(mv24)) / 2.0
        if peak and peak > 0:
            r["mv_peak_ratio"] = round(now / peak, 4)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    tt = pd.read_csv(HERE / "transfer_targets.csv", parse_dates=["transfer_date"])
    tt = tt[tt["transfer_type"] == "permanent"].copy()
    cur = np.where(tt["transfer_date"].dt.month >= 7,
                   tt["transfer_date"].dt.year, tt["transfer_date"].dt.year - 1)
    tt["pre_season"] = cur - 1

    form = form_trajectory()
    out = tt[["transfer_id", "player_id", "pre_season"]].merge(
        form, left_on=["player_id", "pre_season"], right_on=["player_id", "season_start"], how="left")
    out = out.merge(mv_trajectory(tt), on="transfer_id", how="left")
    out = out.drop(columns=["player_id", "pre_season", "season_start"], errors="ignore")
    out.to_csv(OUT_PATH, index=False)

    traj = [c for c in out.columns if c != "transfer_id"]
    print(f"transfers: {len(out):,}")
    print("trajectory feature fill rates:")
    print(out[traj].notna().mean().round(2).to_string())
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
