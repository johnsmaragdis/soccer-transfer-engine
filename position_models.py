"""
Phase 7 — Position-Specific Models
==================================
Splits transfers into the 7 position groups and asks two questions:

  1. Does a position-SPECIFIC fee model beat the GLOBAL model on each position's
     own test set? (Specialization captures position dynamics, but each group has
     far less data — the roadmap 5.4 bias/variance trade-off. This measures which
     side wins, per position.)
  2. What drives fees DIFFERENTLY by position? (per-position premium drivers)

This is the value-model form of Phase 7; it also establishes the position split
and per-group structure that the Phase 8 two-tower encoders will reuse.

Run:  python position_models.py   (uses the same backend as the baseline)
"""

import numpy as np
import pandas as pd

from baseline_fee_model import assemble
from validate_baseline import build_xy, fit_model

SUBPOS_TO_GROUP = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "CM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Winger": "W", "Right Winger": "W", "Left Midfield": "W", "Right Midfield": "W",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
GROUPS = ["GK", "CB", "FB", "CM", "AM", "W", "ST"]
MIN_TRAIN = 60       # don't fit a position model with too few training rows


def main():
    from sklearn.metrics import r2_score, mean_absolute_error
    from sklearn.inspection import permutation_importance

    df, num, cat = assemble()
    df["pos_group"] = df["sub_position"].map(SUBPOS_TO_GROUP)
    sp = df["split"].values
    tr_all, va_all, te_all = sp == "train", sp == "val", sp == "test"
    print(f"rows {len(df):,} | grouped {df.pos_group.notna().mean():.0%}")
    print("per-group counts (train/test):")
    for g in GROUPS:
        m = df.pos_group == g
        print(f"  {g:3} train {int((m & tr_all).sum()):>4}  test {int((m & te_all).sum()):>4}")

    # ---- 1. global vs position-specific (fee model) ----
    X, y, log_mv, log_fee = build_xy(df, num, cat, "fee")
    gmodel, gX = fit_model(X, y, tr_all, va_all, cat, seed=42)

    print("\n=== global vs position-specific fee model (R² / MAE €M on each group's test) ===")
    print(f"{'grp':3} {'n_te':>4}  {'global R²':>9} {'pos R²':>7}  {'global MAE':>10} {'pos MAE':>8}  winner")
    for g in GROUPS:
        te_g = te_all & (df.pos_group == g)
        tr_g, va_g = tr_all & (df.pos_group == g), va_all & (df.pos_group == g)
        if te_g.sum() < 15 or tr_g.sum() < MIN_TRAIN:
            print(f"{g:3} {int(te_g.sum()):>4}  (too few rows)"); continue
        gp = gX[te_g]
        g_r2 = r2_score(log_fee[te_g], gmodel.predict(gp))
        g_mae = mean_absolute_error(np.expm1(log_fee[te_g]), np.expm1(gmodel.predict(gp))) / 1e6

        pmodel, pX = fit_model(X, y, tr_g, va_g, cat, seed=42)
        p_pred = pmodel.predict(pX[te_g])
        p_r2 = r2_score(log_fee[te_g], p_pred)
        p_mae = mean_absolute_error(np.expm1(log_fee[te_g]), np.expm1(p_pred)) / 1e6
        win = "position" if p_r2 > g_r2 else "global"
        print(f"{g:3} {int(te_g.sum()):>4}  {g_r2:>9.3f} {p_r2:>7.3f}  {g_mae:>10.2f} {p_mae:>8.2f}  {win}")

    # ---- 2. per-position PREMIUM drivers ----
    print("\n=== per-position premium drivers (top 5, permutation on group test) ===")
    Xp, yp, log_mv_p, log_fee_p = build_xy(df, num, cat, "premium")
    feat_names = list(Xp.columns)
    for g in GROUPS:
        tr_g, va_g, te_g = (tr_all & (df.pos_group == g),
                            va_all & (df.pos_group == g),
                            te_all & (df.pos_group == g))
        if te_g.sum() < 30 or tr_g.sum() < MIN_TRAIN:
            continue
        pmodel, pX = fit_model(Xp, yp, tr_g, va_g, cat, seed=42)
        r = permutation_importance(pmodel, pX[te_g], yp[te_g], n_repeats=5, random_state=42, n_jobs=-1)
        top = pd.Series(r.importances_mean, index=feat_names).sort_values(ascending=False).head(5)
        print(f"  {g}: " + ", ".join(f"{k} ({v:.3f})" for k, v in top.items()))

    print("\nPhase 7 comparison complete.")


if __name__ == "__main__":
    main()
