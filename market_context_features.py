"""
Market-Context Features (3 & 4)
===============================
3. Buying-club spending mode : destination club's incoming transfer spend in the
   365 days BEFORE the move — clubs mid-spree pay premiums (the "newly-rich tax").
4. Continental experience     : the player's Champions/Europa League minutes in the
   pre-transfer season — elite-stage pedigree commands a premium.

Both are lookahead-safe (strictly pre-transfer).

Outputs:
  club_spending.csv         keyed by transfer_id
  continental_experience.csv keyed by (player_id, season_start)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
CONT_COMPS = {"CL", "EL", "CLQ", "ELQ"}     # UEFA Champions/Europa (+ qualifiers)
SPEND_WINDOW = 365


def continental_experience() -> pd.DataFrame:
    a = pd.read_csv(DATA_DIR / "appearances.csv",
                    usecols=["player_id", "competition_id", "date", "minutes_played"])
    a = a[a["competition_id"].isin(CONT_COMPS)].copy()
    d = pd.to_datetime(a["date"], errors="coerce")
    a["season_start"] = np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1)
    a["is_ucl"] = a["competition_id"].isin(["CL", "CLQ"]).astype(int)
    g = a.groupby(["player_id", "season_start"], as_index=False).agg(
        cont_minutes=("minutes_played", "sum"),
        cont_apps=("minutes_played", "size"),
        ucl_apps=("is_ucl", "sum"))
    g["played_ucl"] = (g["ucl_apps"] > 0).astype(int)
    g[["player_id", "season_start", "cont_minutes", "cont_apps", "played_ucl"]].to_csv(
        HERE / "continental_experience.csv", index=False)
    return g


def club_spending() -> pd.DataFrame:
    t = pd.read_csv(DATA_DIR / "transfers.csv")
    t["d"] = pd.to_datetime(t["transfer_date"], errors="coerce")
    buys = t[(t["transfer_fee"] > 0) & t["d"].notna()][["to_club_id", "d", "transfer_fee"]]
    buys = buys.sort_values(["to_club_id", "d"])

    # per-club sorted day arrays + cumulative fee for fast windowed sums
    club_days, club_cum = {}, {}
    for cid, grp in buys.groupby("to_club_id"):
        days = grp["d"].values.astype("datetime64[D]").astype("int64")
        club_days[cid] = days
        club_cum[cid] = np.concatenate([[0.0], np.cumsum(grp["transfer_fee"].values)])

    tt = pd.read_csv(HERE / "transfer_targets.csv", parse_dates=["transfer_date"])
    tt = tt[tt["transfer_type"] == "permanent"]

    def spend(cid, qdate):
        days = club_days.get(cid)
        if days is None:
            return 0.0, 0
        q = np.datetime64(pd.Timestamp(qdate), "D").astype("int64")
        hi = np.searchsorted(days, q, side="left")            # buys strictly before the move
        lo = np.searchsorted(days, q - SPEND_WINDOW, side="left")
        return club_cum[cid][hi] - club_cum[cid][lo], hi - lo

    res = [spend(c, d) for c, d in zip(tt["to_club_id"], tt["transfer_date"])]
    out = tt[["transfer_id"]].copy()
    out["to_club_spend_prior365_log"] = np.log1p([r[0] for r in res]).round(3)
    out["to_club_buys_prior365"] = [r[1] for r in res]
    out.to_csv(HERE / "club_spending.csv", index=False)
    return out


def main() -> None:
    cont = continental_experience()
    spend = club_spending()
    print(f"continental: {len(cont):,} player-seasons | played-UCL share: {cont.played_ucl.mean():.1%}")
    print(f"club spending: {len(spend):,} transfers | "
          f"median prior-365d buys: {int(spend.to_club_buys_prior365.median())} | "
          f"share with any prior spend: {(spend.to_club_buys_prior365 > 0).mean():.1%}")
    print("saved -> continental_experience.csv, club_spending.csv")


if __name__ == "__main__":
    main()
