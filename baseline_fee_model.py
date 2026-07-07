"""
Phase 5 — Baseline Transfer-Fee Predictor
=========================================
Strong, regularised gradient-boosting baseline that validates the data + labels
before any neural work (roadmap Phase 5).

Target   : log1p(transfer_fee) for PERMANENT transfers with fee > 0.
Features : pre-transfer-season player stats (clean file) + transfer features
           (Phase 3 Wave 1) + international strength + origin/destination club
           strength & style — all known at/ before the transfer date (lookahead-safe).
Split    : time-based (train < 2022, val 2022-23, test 2024-25) from 2.4.
Model    : LightGBM if installed (your env), else sklearn HistGradientBoosting
           (both handle NaN + categoricals natively). Regularisation + early
           stopping per roadmap 5.4.
Validation: feature importance (SHAP if available, else gain/permutation) + the
           5.3 sanity checks (stronger league -> higher fee; expiring contract
           -> discount).

NOTE: the feature matrix is FBref-spine, so this trains on transfers where the
player had a Big-5 season the year before. Coverage is reported at run time.
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Assembly  (pure pandas — safe to run/validate without sklearn)
# --------------------------------------------------------------------------- #
# broad basics (appearances, all 14 top flights) — present for every spine row
BASIC_FEATS = ["pre_minutes", "pre_games", "goals_p90", "assists_p90", "ga_p90",
               "yellow_p90", "red_p90"]
# Big-5 rich stats (clean file) — NaN for non-Big-5 rows; has_rich_features flags presence
RICH_FEATS = ["shooting_standard_sh_per_90", "shooting_standard_sot_per_90",
              "misc_performance_int", "misc_performance_tklw", "has_statsbomb_data",
              "has_rich_features"]
BIO_FEATS = ["height_in_cm"]      # from players.csv (broad)
# agent clout (leakage-safe: from roster market value, not fees)
AGENT_FEATS = ["agent_roster_value_log", "agent_n_clients", "agent_is_super", "agent_known"]
CONT_FEATS = ["cont_minutes", "cont_apps", "played_ucl"]                 # continental experience (pre-season)
SPEND_FEATS = ["to_club_spend_prior365_log", "to_club_buys_prior365"]   # buying-club spending mode
# Phase 6.3 trajectory (NaN where no history — gradient booster handles natively)
TRAJ_FEATS = ["ga_p90_slope3", "ga_p90_d1", "goals_p90_slope3", "pre_minutes_slope3",
              "pre_minutes_d1", "n_prior_seasons", "mv_growth_1y", "mv_growth_2y",
              "mv_log_slope_2y", "mv_peak_ratio", "mv_rising"]
# Big-5 position-specific advanced-stat trajectory (attacker-bias-free)
ADV_TRAJ_FEATS = ["adv_slope3_z", "adv_d1_z", "has_adv_traj"]
W1_FEATS = [
    "age_at_transfer", "contract_expiry_months", "is_expiring_12m",
    "n_prior_permanent_transfers", "log_mv_at_transfer",
    "contract_x_logmv", "contract_x_age", "expiring_x_priormoves",
    "to_club_homegrown_eligible", "is_rival_transfer", "contract_expiry_reliable",
]
CLUB_FEATS = ["cross_league_strength", "ppg_z", "league_strength_z",
              "attack_intensity_z", "defensive_solidity_z", "back3", "attacking_shape"]
CAT_FEATS = ["from_league", "to_league", "sub_position", "foot"]


def _club_league_map() -> dict:
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "domestic_competition_id"])
    return dict(zip(clubs.club_id, clubs.domestic_competition_id))


def assemble() -> tuple[pd.DataFrame, list, list]:
    tt = pd.read_csv(HERE / "transfer_targets.csv", parse_dates=["transfer_date"])
    tt = tt[(tt["transfer_type"] == "permanent") & (tt["transfer_fee"] > 0)].copy()
    cur = np.where(tt["transfer_date"].dt.month >= 7,
                   tt["transfer_date"].dt.year, tt["transfer_date"].dt.year - 1)
    tt["pre_season"] = cur - 1
    cl = _club_league_map()
    tt["from_league"] = tt["from_club_id"].map(cl)
    tt["to_league"] = tt["to_club_id"].map(cl)

    # BROAD spine: basic per-90 features for the pre-season (all top flights)
    basic = pd.read_csv(HERE / "player_season_basic.csv")
    df = tt.merge(basic, left_on=["player_id", "pre_season"],
                  right_on=["player_id", "season_start"], how="inner")
    df = df[df["pre_minutes"] >= 270].copy()        # require a real prior season

    # bio (broad) from players.csv
    bio = pd.read_csv(DATA_DIR / "players.csv",
                      usecols=["player_id", "height_in_cm", "sub_position", "foot"])
    df = df.merge(bio, on="player_id", how="left")

    # Big-5 RICH features (left join; NaN for non-Big-5 rows)
    clean = pd.read_csv(HERE / "unified_player_features_clean.csv", low_memory=False)
    clean = clean[clean["tm_player_id"].notna()].copy()
    clean["player_id"] = clean["tm_player_id"].astype(int)
    clean["season_start"] = 2000 + clean["season"] // 100
    clean["has_rich_features"] = 1
    rich = [c for c in RICH_FEATS if c in clean.columns or c == "has_rich_features"]
    clean = (clean[["player_id", "season_start"] + rich]
             .drop_duplicates(["player_id", "season_start"]))
    df = df.merge(clean, on=["player_id", "season_start"], how="left")
    df["has_rich_features"] = df["has_rich_features"].fillna(0).astype(int)

    # transfer features (Phase 3 Wave 1)
    w1 = pd.read_csv(HERE / "phase3_wave1_features.csv")
    df = df.merge(w1[["transfer_id"] + [c for c in W1_FEATS if c in w1.columns]],
                  on="transfer_id", how="left")

    # international strength
    iss = pd.read_csv(HERE / "international_strength.csv")[["player_id", "nt_strength", "weighted_caps"]]
    df = df.merge(iss, on="player_id", how="left")

    # agent strength (leakage-safe clout from roster value)
    agent_path = HERE / "agent_strength.csv"
    if agent_path.exists():
        df = df.merge(pd.read_csv(agent_path), on="player_id", how="left")
        df[AGENT_FEATS] = df[AGENT_FEATS].fillna(0)

    # continental experience (pre-season) + buying-club spending mode
    cont_path = HERE / "continental_experience.csv"
    if cont_path.exists():
        cont = pd.read_csv(cont_path).rename(columns={"season_start": "pre_season"})
        df = df.merge(cont[["player_id", "pre_season"] + CONT_FEATS],
                      on=["player_id", "pre_season"], how="left")
        df[CONT_FEATS] = df[CONT_FEATS].fillna(0)
    spend_path = HERE / "club_spending.csv"
    if spend_path.exists():
        df = df.merge(pd.read_csv(spend_path), on="transfer_id", how="left")
        df[SPEND_FEATS] = df[SPEND_FEATS].fillna(0)

    # trajectory features (Phase 6.3) — leave NaN where no history; model handles it
    traj_path = HERE / "trajectory_features.csv"
    if traj_path.exists():
        df = df.merge(pd.read_csv(traj_path), on="transfer_id", how="left")

    # position-specific advanced-stat trajectory (Big-5 only; NaN elsewhere)
    adv_path = HERE / "advanced_trajectory.csv"
    if adv_path.exists():
        adv = pd.read_csv(adv_path).rename(columns={"season_start": "pre_season"})
        df = df.merge(adv[["player_id", "pre_season"] + ADV_TRAJ_FEATS],
                      on=["player_id", "pre_season"], how="left")
        df["has_adv_traj"] = df["has_adv_traj"].fillna(0)

    # tournament premium (Phase 3.4) — optional; skipped if not yet generated
    tp_path = HERE / "tournament_premium.csv"
    if tp_path.exists():
        tp = pd.read_csv(tp_path)[["transfer_id", "tournament_summer", "tournament_matches"]]
        df = df.merge(tp, on="transfer_id", how="left")
        df[["tournament_summer", "tournament_matches"]] = \
            df[["tournament_summer", "tournament_matches"]].fillna(0)

    # origin + destination club strength/style (at pre-season -> known, lookahead-safe)
    cs = pd.read_csv(HERE / "club_strength.csv")[["club_id", "season", "cross_league_strength",
                                                  "ppg_z", "league_strength_z"]]
    ts = pd.read_csv(HERE / "team_style.csv")[["club_id", "season", "attack_intensity_z",
                                               "defensive_solidity_z", "back3", "attacking_shape"]]
    club = cs.merge(ts, on=["club_id", "season"], how="outer")
    for side, cid in [("from", "from_club_id"), ("to", "to_club_id")]:
        c = club.add_suffix(f"_{side}")
        df = df.merge(c, left_on=[cid, "pre_season"],
                      right_on=[f"club_id_{side}", f"season_{side}"], how="left")

    df["y"] = np.log1p(df["transfer_fee"])
    num_feats = (BASIC_FEATS + BIO_FEATS + RICH_FEATS +
                 [c for c in W1_FEATS if c in df.columns] +
                 ["nt_strength", "weighted_caps"] +
                 [c for c in AGENT_FEATS + CONT_FEATS + SPEND_FEATS + TRAJ_FEATS + ADV_TRAJ_FEATS
                  if c in df.columns] +
                 [f"{c}_{s}" for s in ("from", "to") for c in CLUB_FEATS])
    num_feats += [c for c in ["tournament_summer", "tournament_matches"] if c in df.columns]
    num_feats = [c for c in num_feats if c in df.columns]
    cat_feats = [c for c in CAT_FEATS if c in df.columns]
    return df, num_feats, cat_feats


# --------------------------------------------------------------------------- #
# Train / evaluate  (needs LightGBM or sklearn)
# --------------------------------------------------------------------------- #
def train_and_eval(df, num_feats, cat_feats, target_mode="fee"):
    """target_mode='fee'      -> predict log(fee)            (MV dominates by design)
       target_mode='premium'  -> predict log(fee) - log(MV)  (the fee premium/discount
                                  over market value: where the real recruitment signal is)."""
    from sklearn.metrics import mean_absolute_error, r2_score
    X = df[num_feats + cat_feats].copy()
    for c in cat_feats:
        X[c] = X[c].astype("category")
    log_mv = df["log_mv_at_transfer"].values
    log_fee = np.log1p(df["transfer_fee"].values)
    y = (log_fee - log_mv) if target_mode == "premium" else log_fee
    sp = df["split"].values
    tr, va, te = sp == "train", sp == "val", sp == "test"

    # OSError = LightGBM installed but its libomp dependency can't load
    # (macOS: `brew install libomp`). Fall back to sklearn so the run still works.
    try:
        from lightgbm import LGBMRegressor, early_stopping
        _have_lgbm = True
    except (ImportError, OSError):
        _have_lgbm = False

    if _have_lgbm:
        model = LGBMRegressor(
            n_estimators=3000, learning_rate=0.02, num_leaves=31, max_depth=-1,
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0, random_state=42,
            verbose=-1)            # silence LightGBM's warning spam (not errors)
        model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                  callbacks=[early_stopping(100, verbose=False)],
                  categorical_feature=cat_feats)
        backend = "lightgbm"
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        for c in cat_feats:                       # HGBR wants integer-coded categoricals
            X[c] = X[c].cat.codes.replace(-1, np.nan)
        model = HistGradientBoostingRegressor(
            max_iter=3000, learning_rate=0.02, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0,
            categorical_features=[X.columns.get_loc(c) for c in cat_feats],
            early_stopping=True, validation_fraction=0.15, random_state=42)
        model.fit(X[tr | va], y[tr | va])
        backend = "sklearn-HGBR"

    pred = model.predict(X[te])
    # Duan smearing: predicting log(fee) then exponentiating underestimates the
    # mean (Jensen). Rescale by mean(exp(training residuals)) to de-bias the level.
    smear = float(np.mean(np.exp(y[tr] - model.predict(X[tr]))))
    logfee_pred = pred + log_mv[te] if target_mode == "premium" else pred
    fee_true = np.expm1(log_fee[te])
    fee_pred = np.exp(logfee_pred) * smear - 1.0
    print(f"\nbackend: {backend}  | target: {target_mode}  | "
          f"train {tr.sum():,} / val {va.sum():,} / test {te.sum():,}")
    print(f"test R² (log-fee) : {r2_score(log_fee[te], logfee_pred):.3f}   (comparable across modes)")
    print(f"test MAE (€)      : {mean_absolute_error(fee_true, fee_pred)/1e6:.2f}M   (smearing x{smear:.3f})")
    if target_mode == "premium":
        print(f"test R² (premium) : {r2_score(y[te], pred):.3f}   (variance of the over/under-MV premium captured)")
        naive = np.expm1(log_mv[te])      # 'fee = market value' (premium = 0)
        print(f"  vs naive fee=MV MAE (€): {mean_absolute_error(fee_true, naive)/1e6:.2f}M")
    else:
        print(f"  vs predict-mean MAE (€): {mean_absolute_error(fee_true, np.full_like(fee_true, np.expm1(log_fee[tr].mean())))/1e6:.2f}M")
        print(f"  market-value corr (log): {np.corrcoef(log_mv[te], log_fee[te])[0,1]:.3f}")

    # importance — SHAP's TreeExplainer is only reliable on standard GBDTs
    # (LightGBM). For the sklearn HGBR fallback it MISATTRIBUTES importance, so use
    # permutation importance (model-agnostic, measured on the held-out test set).
    if backend == "lightgbm":
        try:
            import shap
            sv = np.abs(shap.TreeExplainer(model).shap_values(X[te])).mean(0)
            imp = pd.Series(sv, index=X.columns).sort_values(ascending=False)
            src = "SHAP |value| (test)"
        except Exception:
            imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
            src = "LightGBM gain"
    else:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(model, X[te], y[te], n_repeats=10, random_state=42, n_jobs=-1)
        imp = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
        src = "permutation (test)"
    print(f"\ntop 15 features ({src}):")
    print(imp.head(15).round(3).to_string())

    # 5.3 sanity checks on test
    t = df[te].copy(); t["pred_fee"] = fee_pred
    print("\nsanity — mean predicted fee by destination-league strength:")
    print((t.groupby("to_league")["pred_fee"].mean().sort_values(ascending=False).head(6) / 1e6)
          .round(2).to_string())
    if "is_expiring_12m" in t:
        exp = t.groupby("is_expiring_12m")["pred_fee"].mean() / 1e6
        print(f"\nexpiring-12m discount: non-expiring €{exp.get(0,np.nan):.1f}M vs expiring €{exp.get(1,np.nan):.1f}M")
    return model


def main():
    df, num_feats, cat_feats = assemble()
    print(f"training rows (permanent, fee>0): {len(df):,}")
    print(f"features: {len(num_feats)} numeric + {len(cat_feats)} categorical")
    print("fee (€M) describe:", (df['transfer_fee']/1e6).describe()[['mean','50%','max']].round(2).to_dict())
    print("split counts:", df['split'].value_counts().to_dict())

    print("\n" + "=" * 64)
    print("MODEL 1 — FEE  (target = log fee; market value dominates by design)")
    print("=" * 64)
    train_and_eval(df, num_feats, cat_feats, target_mode="fee")

    print("\n" + "=" * 64)
    print("MODEL 2 — PREMIUM  (target = log fee − log MV; the over/under-value signal)")
    print("=" * 64)
    train_and_eval(df, num_feats, cat_feats, target_mode="premium")


if __name__ == "__main__":
    main()
