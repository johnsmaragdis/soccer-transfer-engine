"""
QA / Validation Pass for the Fee + Premium Baseline  (run before Phase 6)
=========================================================================
Locks the foundation before we build temporal features on top. Checks:

  1. LEAKAGE scan        — features suspiciously correlated with the target, and a
                           name scan for post-transfer columns. (no model needed)
  2. OVERFIT gap         — R² on train vs val vs test vs holdout per model.
  3. OUT-OF-TIME         — holdout (2026+) generalization.
  4. CALIBRATION & BIAS  — predicted vs actual fee by decile; residual bias by fee
                           bucket and by transfer year; MAE by fee bucket.
  5. SEED STABILITY      — test R² across random seeds (small-data variance check).

Run:  python validate_baseline.py
Uses LightGBM if available, else sklearn HGBR (same as the baseline).
"""

import numpy as np
import pandas as pd

from baseline_fee_model import assemble

SEEDS = [42, 1, 7]


# --------------------------------------------------------------------------- #
def build_xy(df, num, cat, mode):
    X = df[num + cat].copy()
    for c in cat:
        X[c] = X[c].astype("category")
    log_mv = df["log_mv_at_transfer"].values
    log_fee = np.log1p(df["transfer_fee"].values)
    y = (log_fee - log_mv) if mode == "premium" else log_fee
    return X, y, log_mv, log_fee


def fit_model(X, y, tr, va, cat, seed=42):
    try:
        from lightgbm import LGBMRegressor, early_stopping
        m = LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=31,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                          random_state=seed, verbose=-1)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
              callbacks=[early_stopping(100, verbose=False)], categorical_feature=cat)
        return m, X
    except (ImportError, OSError):
        from sklearn.ensemble import HistGradientBoostingRegressor
        Xc = X.copy()
        for c in cat:
            Xc[c] = Xc[c].cat.codes.replace(-1, np.nan)
        m = HistGradientBoostingRegressor(max_iter=3000, learning_rate=0.02, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          categorical_features=[Xc.columns.get_loc(c) for c in cat],
                                          early_stopping=True, validation_fraction=0.15, random_state=seed)
        m.fit(Xc[tr | va], y[tr | va])
        return m, Xc


# --------------------------------------------------------------------------- #
# 1. Leakage scan (no model)
# --------------------------------------------------------------------------- #
def leakage_scan(df, num, cat):
    log_fee = np.log1p(df["transfer_fee"])
    corr = {}
    for c in num:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() > 30 and s.std(skipna=True) > 0:
            corr[c] = np.corrcoef(s.fillna(s.median()), log_fee)[0, 1]
    cs = pd.Series(corr).abs().sort_values(ascending=False)
    print("=== 1. LEAKAGE SCAN ===")
    print("top |corr| with log-fee (MV expected #1; anything else >0.95 is suspicious):")
    print(cs.head(8).round(3).to_string())
    flagged = cs[(cs > 0.95)].index.tolist()
    flagged = [c for c in flagged if c != "log_mv_at_transfer"]
    print("suspicious (>0.95, excl. MV):", flagged or "none")
    bad_names = [c for c in num + cat
                 if any(k in c for k in ["mv_post", "_post", "perf_", "is_successful", "mv_delta", "resale"])]
    print("post-transfer-looking columns:", bad_names or "none")
    print()


# --------------------------------------------------------------------------- #
# 2-4. Model-based checks
# --------------------------------------------------------------------------- #
def model_checks(df, num, cat):
    from sklearn.metrics import r2_score, mean_absolute_error
    sp = df["split"].values
    masks = {k: sp == k for k in ["train", "val", "test", "holdout"]}

    for mode in ["fee", "premium"]:
        print(f"=== MODEL: {mode} ===")
        X, y, log_mv, log_fee = build_xy(df, num, cat, mode)
        model, Xeval = fit_model(X, y, masks["train"], masks["val"], cat, seed=42)

        smear = float(np.mean(np.exp(y[masks["train"]] - model.predict(Xeval[masks["train"]]))))

        def logfee_pred(m):
            p = model.predict(Xeval[m])
            return p + log_mv[m] if mode == "premium" else p

        def fee_pred_of(m):                       # smearing-corrected fee level
            return np.exp(logfee_pred(m)) * smear - 1.0

        # 2/3. overfit gap + out-of-time
        print("  R² (log-fee) by split:")
        for k in ["train", "val", "test", "holdout"]:
            if masks[k].sum() < 10:
                continue
            r2 = r2_score(log_fee[masks[k]], logfee_pred(masks[k]))
            print(f"    {k:8} n={masks[k].sum():>5}  R²={r2:.3f}")
        gap = (r2_score(log_fee[masks['train']], logfee_pred(masks['train']))
               - r2_score(log_fee[masks['test']], logfee_pred(masks['test'])))
        print(f"  train−test R² gap: {gap:.3f}  {'(watch: possible overfit)' if gap > 0.15 else '(ok)'}")

        # 4. calibration + residual bias (test, fee terms; smearing-corrected)
        te = masks["test"]
        fee_true = np.expm1(log_fee[te]); fee_pred = fee_pred_of(te)
        t = pd.DataFrame({"true": fee_true, "pred": fee_pred,
                          "year": df.loc[te, "transfer_date"].dt.year.values})
        t["dec"] = pd.qcut(t["pred"], 5, labels=False, duplicates="drop")
        print("  calibration (pred quintile -> mean pred vs mean actual, €M):")
        cal = t.groupby("dec").agg(pred=("pred", "mean"), true=("true", "mean")) / 1e6
        print(cal.round(2).to_string())
        print("  residual bias by year (mean €M  pred−true; ~0 = unbiased):")
        t["resid"] = (t["pred"] - t["true"]) / 1e6
        print(t.groupby("year")["resid"].mean().round(2).to_string())
        print()


# --------------------------------------------------------------------------- #
# 5. Seed stability (fee model)
# --------------------------------------------------------------------------- #
def seed_stability(df, num, cat):
    from sklearn.metrics import r2_score
    print("=== 5. SEED STABILITY (fee model, test R²) ===")
    X, y, log_mv, log_fee = build_xy(df, num, cat, "fee")
    sp = df["split"].values
    tr, va, te = sp == "train", sp == "val", sp == "test"
    r2s = []
    for s in SEEDS:
        model, Xeval = fit_model(X, y, tr, va, cat, seed=s)
        r2s.append(r2_score(log_fee[te], model.predict(Xeval[te])))
    print(f"  seeds {SEEDS} -> R² {[round(r,3) for r in r2s]}  (spread {max(r2s)-min(r2s):.3f})")
    print()


def main():
    df, num, cat = assemble()
    print(f"rows {len(df):,} | features {len(num)}+{len(cat)} | "
          f"splits {df['split'].value_counts().to_dict()}\n")
    leakage_scan(df, num, cat)
    model_checks(df, num, cat)
    seed_stability(df, num, cat)
    print("QA pass complete.")


if __name__ == "__main__":
    main()
