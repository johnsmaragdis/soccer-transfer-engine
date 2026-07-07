"""
Phase 10 — Resale Predictor
===========================
Predicts whether a signing will appreciate, and turns that into a resale score
for the recommendation engine.

Core model : 3-year forward MARKET-VALUE GROWTH after the transfer
             label = log(MV 3y later) − log(MV at transfer), from the valuation
             time series. Dense and well-defined (unlike sparse realized sell
             fees), and exactly the "predicted_mv_in_3_years" the roadmap 10.2
             scoring needs.
Structured priors (roadmap 10.1 / 10.2):
  age_curve_factor  : position-specific peak ages -> value erodes past peak
                      (W declines fastest, GK slowest).
  injury_factor     : minutes consistency over the last 3 seasons (availability).
Resale score = predicted_MV_3y × age_curve_factor × injury_factor.

Time split is resale-specific: a 3-year label only exists for older transfers,
so train ≤2019, val 2020–21, test 2022–23.

Run:  python resale_predictor.py   (LightGBM or sklearn HGBR, same as baseline)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
from baseline_fee_model import assemble
from validate_baseline import fit_model

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
HORIZON = 3 * 365
GROWTH_CLIP = (-2.0, 2.0)

SUBPOS_TO_GROUP = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "CM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Winger": "W", "Right Winger": "W", "Left Midfield": "W", "Right Midfield": "W",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
# (peak_lo, peak_hi) and per-year decline rate past peak — sports-science priors (10.1)
POSITION_PEAK = {"GK": (27, 32), "CB": (26, 30), "FB": (24, 28), "CM": (25, 29),
                 "AM": (24, 27), "W": (23, 26), "ST": (24, 27)}
DECLINE = {"W": 0.11, "FB": 0.08, "AM": 0.08, "ST": 0.07, "CM": 0.05, "CB": 0.05, "GK": 0.03}


def age_curve_factor(age, grp):
    if pd.isna(age) or grp not in POSITION_PEAK:
        return np.nan
    hi = POSITION_PEAK[grp][1]
    return 1.0 if age <= hi else max(0.2, 1 - DECLINE[grp] * (age - hi))


# --------------------------------------------------------------------------- #
def forward_growth(tt: pd.DataFrame) -> pd.DataFrame:
    val = pd.read_csv(DATA_DIR / "player_valuations.csv",
                      usecols=["player_id", "date", "market_value_in_eur"])
    val["d"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["d", "market_value_in_eur"])
    val = val[val["player_id"].isin(tt["player_id"].unique())].sort_values(["player_id", "d"])
    days, mv = {}, {}
    for pid, g in val.groupby("player_id"):
        days[pid] = g["d"].values.astype("datetime64[D]").astype("int64")
        mv[pid] = g["market_value_in_eur"].values.astype(float)

    def as_of(pid, q):
        """(value, date) of the last valuation on/before q; (None, None) if none."""
        dd = days.get(pid)
        if dd is None:
            return None, None
        i = np.searchsorted(dd, q, side="right") - 1
        return (mv[pid][i], dd[i]) if i >= 0 else (None, None)

    rows = []
    for tid, pid, qd, now in zip(tt["transfer_id"], tt["player_id"],
                                 tt["transfer_date"], tt["market_value_in_eur"]):
        q = np.datetime64(pd.Timestamp(qd), "D").astype("int64")
        if now is None or np.isnan(now):
            now = as_of(pid, q)[0]
        fut, fut_d = as_of(pid, q + HORIZON)
        r = {"transfer_id": tid, "mv_now": now, "mv_3y": fut}
        # only a REAL 3y outcome: the valuation must be dated within 1y of the 3y
        # target (i.e. the data actually extends ~2-3y past the transfer).
        if now and fut and now > 0 and fut > 0 and fut_d is not None and fut_d >= q + HORIZON - 365:
            r["fwd_growth"] = float(np.clip(np.log1p(fut) - np.log1p(now), *GROWTH_CLIP))
        rows.append(r)
    return pd.DataFrame(rows)


def injury_factor_table() -> pd.DataFrame:
    """Per (player, season): availability from trailing-3-season mean minutes."""
    b = pd.read_csv(HERE / "player_season_basic.csv").sort_values(["player_id", "season_start"])
    b["avg3_min"] = (b.groupby("player_id")["pre_minutes"]
                       .transform(lambda s: s.rolling(3, min_periods=1).mean()))
    b["availability"] = (b["avg3_min"] / 2700).clip(0, 1)        # ~full season = 2700 min
    b["injury_factor"] = (0.7 + 0.3 * b["availability"]).round(3)
    return b[["player_id", "season_start", "injury_factor"]]


def main():
    from sklearn.metrics import r2_score, mean_absolute_error

    df, num, cat = assemble()
    df["pos_group"] = df["sub_position"].map(SUBPOS_TO_GROUP)
    cur = np.where(df["transfer_date"].dt.month >= 7,
                   df["transfer_date"].dt.year, df["transfer_date"].dt.year - 1)
    df["pre_season"] = cur - 1

    df = df.merge(forward_growth(df), on="transfer_id", how="left")
    df = df.merge(injury_factor_table(), left_on=["player_id", "pre_season"],
                  right_on=["player_id", "season_start"], how="left")
    df["age_curve_factor"] = [age_curve_factor(a, g) for a, g in zip(df["age_at_transfer"], df["pos_group"])]

    lab = df[df["fwd_growth"].notna()].copy()
    yr = lab["transfer_date"].dt.year
    lab["rsplit"] = np.select([yr <= 2019, yr <= 2021, yr <= 2023],
                              ["train", "val", "test"], default="none")
    print(f"labeled transfers (have 3y MV outcome): {len(lab):,}")
    print("resale split:", lab["rsplit"].value_counts().to_dict())
    print(f"forward 3y growth: mean {lab.fwd_growth.mean():+.2f}  (share appreciating: {(lab.fwd_growth>0).mean():.0%})")

    rnum = num + ["age_curve_factor", "injury_factor"]
    X = lab[rnum + cat].copy()
    for c in cat:
        X[c] = X[c].astype("category")
    y = lab["fwd_growth"].values
    rs = lab["rsplit"].values
    tr, va, te = rs == "train", rs == "val", rs == "test"

    model, Xe = fit_model(X, y, tr, va, cat, seed=42)
    pred = model.predict(Xe[te])
    print(f"\nforward-growth model: train {tr.sum()} / val {va.sum()} / test {te.sum()}")
    print(f"  test R² (3y log-growth): {r2_score(y[te], pred):.3f}")
    print(f"  baseline (predict mean) R²: 0.000  | growth std: {y[te].std():.2f}")

    # resale score = predicted MV in 3y * age curve * injury factor
    t = lab[te].copy()
    t["pred_mv_3y"] = t["mv_now"] * np.exp(pred)
    t["resale_score"] = t["pred_mv_3y"] * t["age_curve_factor"].fillna(1) * t["injury_factor"].fillna(0.85)
    t["resale_multiple"] = t["resale_score"] / t["mv_now"]

    # validation vs realized resale (do high-score signings actually resell well?)
    res = pd.read_csv(HERE / "resale_targets.csv", parse_dates=["buy_date"])
    res = res.merge(lab[["player_id", "transfer_date", "transfer_id"]],
                    left_on=["player_id", "buy_date"], right_on=["player_id", "transfer_date"], how="inner")
    chk = t.merge(res[["transfer_id", "resale_roi_adj"]], on="transfer_id", how="inner").dropna(subset=["resale_roi_adj"])
    print("\nsanity — realized resale ROI by predicted resale_multiple quartile:")
    if len(chk) > 20:
        chk["q"] = pd.qcut(chk["resale_multiple"], 4, labels=["low", "2", "3", "high"], duplicates="drop")
        print(chk.groupby("q", observed=True)["resale_roi_adj"].agg(["mean", "size"]).round(2).to_string())
    else:
        print(f"  too few matched realized-resale rows ({len(chk)})")

    print("\ntop resale-multiple signings in test (highest projected appreciation):")
    show = t.sort_values("resale_multiple", ascending=False).head(8)
    for _, r in show.iterrows():
        print(f"   {r.player_name:22} {str(r.transfer_date.date())} {r.pos_group:3} "
              f"age {r.age_at_transfer:.0f}  MV €{r.mv_now/1e6:.0f}M -> proj €{r.pred_mv_3y/1e6:.0f}M  x{r.resale_multiple:.2f}")
    print("\nPhase 10 resale predictor complete.")


if __name__ == "__main__":
    main()
