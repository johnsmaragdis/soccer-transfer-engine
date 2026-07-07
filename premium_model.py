"""
Premium fee model for the recommender  (Phase 5 premium → Phase 12)
===================================================================
Estimates a transfer fee that DEVIATES from raw market value, so the recommender
prices a rising youngster above his MV and an ageing / expiring player below it,
instead of assuming fee == MV.

TWO predictors, same predict_fee() interface:
  • RuleBasedPredictor (DEFAULT) — fee = MV × age_factor × contract_factor. A
    transparent heuristic; no ML, no training. We don't yet have enough clean
    deal-level data for the learned model to reliably beat it, so this is the
    default (get_predictor() with no args).
  • Predictor (opt-in, mode="model") — the learned LightGBM/sklearn premium model
    below, which additionally uses MV trajectory, buying vs selling league and
    club strength/style.

Everything below the rule block documents the learned (opt-in) model.

Why a FOCUSED variant of baseline_fee_model's premium model
-----------------------------------------------------------
The full Phase-5 premium model also leans on transfer-EVENT features (the exact
deal's spending mode, n_prior_moves, rival flag, tournament-window) that can't
be cleanly reconstructed for a HYPOTHETICAL move. Feeding the model NaNs for
columns it relied on at train time would bias predictions. So we train on
EXACTLY the subset of features we can rebuild for any (player → club) pair, and
we rebuild them with the IDENTICAL definitions used in training:
  • training rows come from baseline_fee_model.assemble() (subset to RECON_*),
  • candidate rows come from the same source CSVs + the same trajectory code
    (trajectory_features.mv_trajectory), with transfer_date = today.
So train-time and predict-time features mean the same thing.

Graceful fallback
-----------------
If scikit-learn / LightGBM aren't installed, or training fails, get_predictor()
returns None and the recommender keeps fee == MV (its previous behaviour).

The trained model is cached to premium_model.joblib and reused until
transfer_targets.csv changes (mtime check).
"""

import datetime as dt
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import baseline_fee_model as bfm
import trajectory_features as traj

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / "premium_model.joblib"

# fee/MV ratio is clipped to this band so the model can't extrapolate a current
# player to an absurd multiple of his market value (the training fees live well
# inside this range; the band just guards the tails).
FEE_MV_LO, FEE_MV_HI = 0.40, 2.50

# --------------------------------------------------------------------------- #
# Rule-based fee factors  (the DEFAULT predictor)
# --------------------------------------------------------------------------- #
# The learned premium model needs more (and cleaner) deal-level data than we have
# to reliably beat a simple, transparent heuristic, so by default the recommender
# prices a fee as MV × age_factor × contract_factor. The factors encode the two
# robust regularities clubs actually pay for:
#   • YOUTH PREMIUM — buyers pay above MV for upside; the premium is largest for
#     teenage/early-20s prospects, fades to ~MV in the prime, and turns into a
#     DISCOUNT for ageing players (resale risk).
#   • CONTRACT LEVERAGE — a player in his final year sells below MV (the buyer has
#     all the leverage; the seller risks losing him for free).
AGE_PEAK_FACTOR = 1.50     # max premium, applied at/under AGE_PEAK_MAX_AGE
AGE_PEAK_MAX_AGE = 20      # full youth premium at/under this age
AGE_NEUTRAL_AGE = 27       # factor == 1.0 here (prime; fee ≈ MV)
AGE_DECLINE_PER_YR = 0.06  # decline per year beyond neutral
AGE_FLOOR = 0.70           # oldest players bottom out here
RULE_FACTOR_LO, RULE_FACTOR_HI = 0.50, 1.60   # final fee/MV guard band


def age_factor(age: float) -> float:
    """Graduated age premium/discount on MV. 1.50 for the youngest prospects,
    a straight line down to 1.0 at the prime age, then a gentle decline to a
    0.70 floor for ageing players. Missing age → neutral 1.0."""
    if age is None or np.isnan(age):
        return 1.0
    if age <= AGE_PEAK_MAX_AGE:
        return AGE_PEAK_FACTOR
    if age <= AGE_NEUTRAL_AGE:
        frac = (age - AGE_PEAK_MAX_AGE) / (AGE_NEUTRAL_AGE - AGE_PEAK_MAX_AGE)
        return AGE_PEAK_FACTOR - frac * (AGE_PEAK_FACTOR - 1.0)
    return max(AGE_FLOOR, 1.0 - (age - AGE_NEUTRAL_AGE) * AGE_DECLINE_PER_YR)


def contract_factor(months_left: float) -> float:
    """Discount for a running-down contract. ≤6 months → 0.60, ≤12 → 0.75 (an
    'expiring' player averages ~0.70), ≤18 → 0.90, otherwise neutral. Missing →
    neutral (most players have ample term left)."""
    if months_left is None or np.isnan(months_left):
        return 1.0
    if months_left <= 6:
        return 0.60
    if months_left <= 12:
        return 0.75
    if months_left <= 18:
        return 0.90
    return 1.0

# ---- the reconstructable feature subset (must exist in assemble()'s frame AND
#      be rebuildable per current player → destination club) --------------------
RECON_BASIC = ["pre_minutes", "pre_games", "goals_p90", "assists_p90", "ga_p90",
               "yellow_p90", "red_p90"]
RECON_BIO = ["height_in_cm"]
RECON_RICH = ["shooting_standard_sh_per_90", "shooting_standard_sot_per_90",
              "misc_performance_int", "misc_performance_tklw",
              "has_statsbomb_data", "has_rich_features"]
RECON_W1 = ["age_at_transfer", "contract_expiry_months", "is_expiring_12m",
            "log_mv_at_transfer", "contract_x_logmv", "contract_x_age",
            "to_club_homegrown_eligible"]
RECON_INTL = ["nt_strength", "weighted_caps"]
RECON_AGENT = ["agent_roster_value_log", "agent_n_clients", "agent_is_super", "agent_known"]
RECON_CONT = ["cont_minutes", "cont_apps", "played_ucl"]
RECON_TRAJ = ["mv_growth_1y", "mv_growth_2y", "mv_rising", "mv_peak_ratio", "mv_log_slope_2y"]
RECON_ADV = ["adv_slope3_z", "adv_d1_z", "has_adv_traj"]
CLUB_COLS = ["cross_league_strength", "ppg_z", "league_strength_z",
             "attack_intensity_z", "defensive_solidity_z", "back3", "attacking_shape"]
RECON_CLUB = [f"{c}_{s}" for s in ("from", "to") for c in CLUB_COLS]
RECON_NUM = (RECON_BASIC + RECON_BIO + RECON_RICH + RECON_W1 + RECON_INTL +
             RECON_AGENT + RECON_CONT + RECON_TRAJ + RECON_ADV + RECON_CLUB)
RECON_CAT = ["from_league", "to_league", "sub_position", "foot"]


# --------------------------------------------------------------------------- #
# Training  (needs LightGBM or sklearn; mirrors baseline_fee_model config)
# --------------------------------------------------------------------------- #
def _encode_cats(X, cat_feats, mapping=None):
    """Integer-code categoricals with a stored {col: {value: code}} mapping so
    candidates encode identically to training (unknown value → NaN). Kept simple
    and backend-agnostic rather than relying on each backend's native handling."""
    build = mapping is None
    mapping = {} if build else mapping
    for c in cat_feats:
        if build:
            cats = pd.Index(X[c].dropna().unique())
            mapping[c] = {v: i for i, v in enumerate(cats)}
        X[c] = X[c].map(mapping[c]).astype("float64")
    return X, mapping


def _train():
    """Train the focused premium model. Returns a predictor dict, or None if the
    ML backend is unavailable / training fails."""
    try:
        df, _, _ = bfm.assemble()
        num_feats = [c for c in RECON_NUM if c in df.columns]
        cat_feats = [c for c in RECON_CAT if c in df.columns]
        X = df[num_feats + cat_feats].copy()
        X, cat_map = _encode_cats(X, cat_feats)
        log_mv = df["log_mv_at_transfer"].values
        log_fee = np.log1p(df["transfer_fee"].values)
        y = log_fee - log_mv                         # the premium target
        sp = df["split"].values
        tr, va = sp == "train", sp == "val"

        try:
            from lightgbm import LGBMRegressor, early_stopping
            model = LGBMRegressor(
                n_estimators=3000, learning_rate=0.02, num_leaves=31, max_depth=-1,
                min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=1.0,
                random_state=42, verbose=-1)
            model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                      callbacks=[early_stopping(100, verbose=False)])
            backend = "lightgbm"
        except (ImportError, OSError):
            from sklearn.ensemble import HistGradientBoostingRegressor
            model = HistGradientBoostingRegressor(
                max_iter=3000, learning_rate=0.02, max_leaf_nodes=31,
                min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15, random_state=42)
            model.fit(X[tr | va], y[tr | va])
            backend = "sklearn-HGBR"

        # Duan smearing on the premium residuals (same de-biasing as the baseline)
        smear = float(np.mean(np.exp(y[tr] - model.predict(X[tr]))))
        return {"model": model, "num_feats": num_feats, "cat_feats": cat_feats,
                "cat_map": cat_map, "smear": smear, "backend": backend,
                "mtime": (HERE / "transfer_targets.csv").stat().st_mtime}
    except Exception as e:        # missing libs, missing inputs, etc.
        print(f"[premium_model] training unavailable, falling back to fee=MV ({e})")
        return None


def _load_or_train():
    src_mtime = (HERE / "transfer_targets.csv").stat().st_mtime
    try:
        import joblib
        if CACHE_PATH.exists():
            cached = joblib.load(CACHE_PATH)
            if cached.get("mtime") == src_mtime:
                return cached
    except Exception:
        joblib = None
    pred = _train()
    if pred is not None:
        try:
            import joblib
            joblib.dump(pred, CACHE_PATH)
        except Exception:
            pass
    return pred


# --------------------------------------------------------------------------- #
# Candidate feature reconstruction  (pure pandas — same defs as training)
# --------------------------------------------------------------------------- #
def _latest(df, key, season_col):
    return df.sort_values(season_col).drop_duplicates(key, keep="last")


def _club_strength_style():
    """Latest-season club strength + style per club, suffixable to from/to."""
    cs = pd.read_csv(HERE / "club_strength.csv")[
        ["club_id", "season", "cross_league_strength", "ppg_z", "league_strength_z"]]
    ts = pd.read_csv(HERE / "team_style.csv")[
        ["club_id", "season", "attack_intensity_z", "defensive_solidity_z",
         "back3", "attacking_shape"]]
    club = cs.merge(ts, on=["club_id", "season"], how="outer")
    return _latest(club, "club_id", "season").drop(columns=["season"]).set_index("club_id")


def build_player_base():
    """All player-only RECON features for current players, keyed by player_id.
    Destination-specific columns (to_*) are filled later by apply_destination()."""
    today = pd.Timestamp(dt.date.today())
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "current_club_id", "sub_position", "foot",
                             "height_in_cm", "date_of_birth", "country_of_citizenship",
                             "market_value_in_eur", "contract_expiration_date", "last_season"])
    p = p[p["market_value_in_eur"].notna() & p["current_club_id"].notna()].copy()
    p["player_id"] = p["player_id"].astype(int)

    dob = pd.to_datetime(p["date_of_birth"], errors="coerce")
    cexp = pd.to_datetime(p["contract_expiration_date"], errors="coerce")
    p["age_at_transfer"] = ((today - dob).dt.days / 365.25).round(2)
    cem = (cexp - today).dt.days / 30.44
    p["contract_expiry_months"] = cem.round(1)
    p["is_expiring_12m"] = cem.between(0, 12).astype(int)
    log_mv = np.log1p(p["market_value_in_eur"])
    p["log_mv_at_transfer"] = log_mv.round(4)
    p["contract_x_logmv"] = (cem * log_mv).round(2)
    p["contract_x_age"] = (cem * p["age_at_transfer"]).round(2)

    # from-club league
    clubs = pd.read_csv(DATA_DIR / "clubs.csv",
                        usecols=["club_id", "domestic_competition_id"]).set_index("club_id")
    p["from_league"] = p["current_club_id"].map(clubs["domestic_competition_id"])

    # broad basic per-90 (latest season)
    basic = _latest(pd.read_csv(HERE / "player_season_basic.csv"), "player_id", "season_start")
    p = p.merge(basic[["player_id"] + RECON_BASIC], on="player_id", how="left")

    # Big-5 rich (latest season from clean file)
    clean = pd.read_csv(HERE / "unified_player_features_clean.csv", low_memory=False)
    clean = clean[clean["tm_player_id"].notna()].copy()
    clean["player_id"] = clean["tm_player_id"].astype(int)
    clean["season_start"] = 2000 + clean["season"] // 100
    clean["has_rich_features"] = 1
    rich_have = [c for c in RECON_RICH if c in clean.columns]
    clean = _latest(clean[["player_id", "season_start"] + rich_have], "player_id", "season_start")
    p = p.merge(clean.drop(columns=["season_start"]), on="player_id", how="left")
    p["has_rich_features"] = p["has_rich_features"].fillna(0).astype(int)
    if "has_statsbomb_data" in p.columns:
        p["has_statsbomb_data"] = p["has_statsbomb_data"].fillna(0)

    # international strength
    iss = pd.read_csv(HERE / "international_strength.csv")[["player_id", "nt_strength", "weighted_caps"]]
    p = p.merge(iss, on="player_id", how="left")

    # agent clout
    ap = HERE / "agent_strength.csv"
    if ap.exists():
        p = p.merge(pd.read_csv(ap), on="player_id", how="left")
        for c in RECON_AGENT:
            if c in p.columns:
                p[c] = p[c].fillna(0)

    # continental experience (latest season)
    cp = HERE / "continental_experience.csv"
    if cp.exists():
        cont = _latest(pd.read_csv(cp), "player_id", "season_start")
        p = p.merge(cont[["player_id"] + RECON_CONT], on="player_id", how="left")
        for c in RECON_CONT:
            p[c] = p[c].fillna(0)

    # advanced-stat trajectory (latest season)
    advp = HERE / "advanced_trajectory.csv"
    if advp.exists():
        adv = _latest(pd.read_csv(advp), "player_id", "season_start")
        p = p.merge(adv[["player_id"] + RECON_ADV], on="player_id", how="left")
        p["has_adv_traj"] = p["has_adv_traj"].fillna(0)

    # MV trajectory — reuse the SAME code as training, transfer_date = today
    tt = pd.DataFrame({"transfer_id": p["player_id"], "player_id": p["player_id"],
                       "transfer_date": today, "market_value_in_eur": p["market_value_in_eur"]})
    mvt = traj.mv_trajectory(tt).rename(columns={"transfer_id": "player_id"})
    p = p.merge(mvt[["player_id"] + [c for c in RECON_TRAJ if c in mvt.columns]],
                on="player_id", how="left")

    # from-club strength/style
    css = _club_strength_style()
    fromc = css.add_suffix("_from")
    p = p.merge(fromc, left_on="current_club_id", right_index=True, how="left")

    return p.set_index("player_id")


class Predictor:
    """Holds the trained premium model + the cached player feature base."""

    def __init__(self, trained):
        self.t = trained
        self.base = build_player_base()
        self._css = _club_strength_style()
        clubs = pd.read_csv(DATA_DIR / "clubs.csv",
                            usecols=["club_id", "domestic_competition_id", "name"])
        comps = pd.read_csv(DATA_DIR / "competitions.csv",
                            usecols=["competition_id", "country_name"])
        clubs = clubs.merge(comps, left_on="domestic_competition_id",
                            right_on="competition_id", how="left").set_index("club_id")
        self._clubs = clubs

    def predict_fee(self, player_ids, club_id, market_value):
        """Predicted transfer fee (€) for each (player → club_id), clipped to the
        FEE_MV band. Players missing from the base fall back to fee = MV."""
        pid = np.asarray(player_ids)
        mv = np.asarray(market_value, dtype=float)
        cand = self.base.reindex(pid).copy()

        # destination-specific columns
        to_league = self._clubs["domestic_competition_id"].get(club_id, np.nan)
        to_ctry = self._clubs["country_name"].get(club_id, np.nan)
        cand["to_league"] = to_league
        toc = self._css.reindex([club_id]).add_suffix("_to")
        for c in [f"{x}_to" for x in CLUB_COLS]:
            cand[c] = toc[c].iloc[0] if c in toc.columns else np.nan
        cand["to_club_homegrown_eligible"] = (
            cand["country_of_citizenship"].notna() & pd.notna(to_ctry)
            & (cand["country_of_citizenship"] == to_ctry)).astype(int)

        num_feats, cat_feats = self.t["num_feats"], self.t["cat_feats"]
        X = cand.reindex(columns=num_feats + cat_feats).copy()
        X, _ = _encode_cats(X, cat_feats, self.t["cat_map"])
        X = X.astype("float64")

        prem = self.t["model"].predict(X)
        log_mv = np.log1p(mv)
        fee = np.exp(prem + log_mv) * self.t["smear"] - 1.0
        fee = np.clip(fee, FEE_MV_LO * mv, FEE_MV_HI * mv)
        # players the base doesn't cover at all → no signal, fall back to fee = MV
        not_covered = ~np.isin(pid, self.base.index.values)
        fee = np.where(not_covered | np.isnan(fee), mv, fee)
        return fee


class RuleBasedPredictor:
    """Transparent default: fee = MV × age_factor × contract_factor. No ML, no
    training — just the two robust regularities above. Same predict_fee() signature
    as the learned Predictor, so the recommender treats them interchangeably.
    `club_id` is ignored (no buying-league premium in the rule set)."""

    backend = "rules"

    def __init__(self):
        self.t = {"backend": "rules"}
        today = pd.Timestamp(dt.date.today())
        p = pd.read_csv(DATA_DIR / "players.csv",
                        usecols=["player_id", "date_of_birth", "contract_expiration_date"])
        p = p.dropna(subset=["player_id"]).copy()
        p["player_id"] = p["player_id"].astype(int)
        dob = pd.to_datetime(p["date_of_birth"], errors="coerce")
        cexp = pd.to_datetime(p["contract_expiration_date"], errors="coerce")
        p["age"] = (today - dob).dt.days / 365.25
        p["cem"] = (cexp - today).dt.days / 30.44
        self.base = p.set_index("player_id")[["age", "cem"]]

    def predict_fee(self, player_ids, club_id, market_value):
        pid = np.asarray(player_ids)
        mv = np.asarray(market_value, dtype=float)
        b = self.base.reindex(pid)
        af = np.array([age_factor(a) for a in b["age"].values])
        cf = np.array([contract_factor(m) for m in b["cem"].values])
        factor = np.clip(af * cf, RULE_FACTOR_LO, RULE_FACTOR_HI)
        fee = mv * factor
        return np.where(np.isnan(fee), mv, fee)


def get_predictor(mode: str = "rules"):
    """Public entry point. Returns a predictor whose predict_fee(player_ids,
    club_id, market_value) gives a fee in €, or None (→ recommender uses fee = MV).

    mode="rules"  (default) — the transparent age×contract heuristic. No ML deps.
    mode="model"            — the learned LightGBM/sklearn premium model. We have
                              too little clean deal-level data for it to reliably
                              beat the rules today, so it's opt-in, not the default.
    """
    if mode == "rules":
        try:
            return RuleBasedPredictor()
        except Exception as e:
            print(f"[premium_model] rule predictor unavailable, falling back to fee=MV ({e})")
            return None

    trained = _load_or_train()
    if trained is None:
        return None
    try:
        return Predictor(trained)
    except Exception as e:
        print(f"[premium_model] predictor build failed, falling back to fee=MV ({e})")
        return None


# --------------------------------------------------------------------------- #
# self-check / sanity
# --------------------------------------------------------------------------- #
def main():
    import sys
    mode = "model" if "--model" in sys.argv else "rules"
    pred = get_predictor(mode)
    if pred is None:
        print("No predictor (inputs unavailable). Recommender uses fee = MV.")
        return
    print(f"backend: {pred.t['backend']}")

    if pred.t["backend"] == "rules":
        print("\nage_factor curve (× MV):")
        for a in (18, 20, 22, 24, 26, 27, 28, 30, 32, 34):
            print(f"  age {a}: {age_factor(a):.2f}")
        print("\ncontract_factor curve (× MV):")
        for m in (3, 9, 15, 24):
            print(f"  {m} months left: {contract_factor(m):.2f}")
        return

    print(f"  | features: {len(pred.t['num_feats'])} num + "
          f"{len(pred.t['cat_feats'])} cat  | smear x{pred.t['smear']:.3f}")
    base = pred.base
    sample = base.sample(min(400, len(base)), random_state=1)
    # price the same sample into a strong league (e.g. a Premier League club id)
    pl = pred._clubs[pred._clubs["domestic_competition_id"] == "GB1"].index
    club_id = int(pl[0]) if len(pl) else int(base["current_club_id"].iloc[0])
    fee = pred.predict_fee(sample.index.values, club_id,
                           sample["market_value_in_eur"].values)
    ratio = fee / sample["market_value_in_eur"].values
    out = sample.assign(fee=fee, ratio=ratio)
    print("\nfee/MV ratio by age band (premium >1 = priced above MV):")
    out["ageband"] = pd.cut(out["age_at_transfer"], [0, 21, 24, 28, 50],
                            labels=["≤21", "22-24", "25-28", "29+"])
    print(out.groupby("ageband", observed=True)["ratio"].mean().round(2).to_string())
    print("\nfee/MV by MV-rising:")
    print(out.groupby("mv_rising", observed=True)["ratio"].mean().round(2).to_string())
    print("\nfee/MV by expiring-12m:")
    print(out.groupby("is_expiring_12m", observed=True)["ratio"].mean().round(2).to_string())


if __name__ == "__main__":
    main()
