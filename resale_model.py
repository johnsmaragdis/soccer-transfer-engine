"""
Resale model for the recommender  (Phase 10 resale → Phase 12 wiring)
=====================================================================
Turns the validated 3-year forward MARKET-VALUE-GROWTH model (resale_predictor.py)
into a live `resale` score the recommendation engine can apply to ANY current
player, replacing the crude age-curve proxy it used before.

What the score means
--------------------
For a candidate we predict his MV in 3 years as a MULTIPLE of his MV today, then
temper it with the two structured priors from resale_predictor.py:

    resale_multiple = exp(predicted 3y log-growth) × age_curve_factor × injury_factor
    resale_score    = resale_multiple mapped onto [0, 1]   (0.60× → 0, 1.80× → 1)

So a young player the model expects to appreciate, who is durable and not past his
positional peak, scores high; an ageing, injury-prone, or stagnating player scores
low. This is exactly the "buy who will sell well" signal the trader preset wants,
and it differentiates on PROJECTED appreciation rather than age alone.

A FOCUSED variant (same reasoning as premium_model.py)
------------------------------------------------------
resale_predictor.py trains the forward-growth model on baseline_fee_model.assemble()'s
FULL feature set, which includes transfer-EVENT columns that can't be cleanly rebuilt
for a hypothetical move. Feeding the model NaNs for those at predict time would bias
it. So we train on EXACTLY the reconstructable subset premium_model already rebuilds
per current player (premium_model.build_player_base / RECON_*), minus destination-club
columns (resale value is player-intrinsic, not destination-specific), PLUS the two
resale priors age_curve_factor and injury_factor. Train-time and predict-time features
therefore mean the same thing.

Graceful fallback
-----------------
If scikit-learn / LightGBM aren't installed, or training/inputs fail, get_resale_predictor()
returns None and the recommender keeps its previous age-curve resale score. The trained
model is cached to resale_model.joblib and reused until transfer_targets.csv changes.

Run:  python resale_model.py        (self-check: trains/loads, prints resale by age band)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import premium_model as pm          # reuse RECON_* feature set + build_player_base + _encode_cats
import resale_predictor as rp       # reuse age_curve_factor / forward_growth / injury priors

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / "resale_model.joblib"

# resale MULTIPLE (projected MV-in-3y / MV-today, after age & injury priors) mapped
# to a [0,1] score: a player projected to lose ~40% of value → 0, to gain ~80% → 1,
# to hold flat (1.0×) → ~0.33. Bounds, not the model — they just keep the score in
# range so it blends with the other 0..1 scoring components.
RESALE_MULT_LO, RESALE_MULT_HI = 0.60, 1.80

# Age-capped appreciation safeguard (mirrors the success-predictor guardrail)
# ---------------------------------------------------------------------------
# The forward-growth model can occasionally project a large appreciation for an
# already-old player (e.g. a 31 y/o it likes), which is unrealistic: empirically
# almost no players appreciate past their late 20s. We cap the projected MULTIPLE
# at an age-declining ceiling so the model can never claim an old player will
# shoot up in value. The ceilings are the REALIZED 3-year-forward MV-multiple
# p90 per age band (player_valuations.csv, ~648k rows): the top-decile outcome
# actually observed at each age, so the cap only removes projections that beat
# what virtually anyone at that age has ever achieved.
#
#   realized p90 of MV(t+3)/MV(t):  28-30→1.40  30-32→1.00  32-34→0.75  34+→0.91*
#   (*34+ rises on survivorship — only durable stars stay valued; we keep the
#    cap conservative there since it's irrelevant to "will appreciate" anyway.)
#
# Below 28 there is no cap (ceiling = +inf): that's where the model is useful and
# young players genuinely do multiply. The cap is a ceiling, never a floor, so it
# only ever lowers a too-rosy projection. Because the score mapping tops out at
# RESALE_MULT_HI = 1.80, a ceiling only changes the score once it drops under
# 1.80 — i.e. only from age ~28 up — leaving every younger candidate untouched.
APPRECIATION_CAP_AGE = np.array([28.0, 30.0, 31.0, 33.0, 35.0])
APPRECIATION_CAP_MULT = np.array([1.55, 1.20, 1.00, 0.80, 0.75])
APPRECIATION_CAP_FROM_AGE = 28.0      # younger than this → no cap


def _appreciation_ceiling(ages):
    """Per-player ceiling on the projected resale MULTIPLE, as a function of age.
    +inf below APPRECIATION_CAP_FROM_AGE; otherwise the realized-p90 anchors above,
    piecewise-linear, flat past the last anchor. NaN ages → +inf (no cap)."""
    a = np.asarray(ages, dtype="float64")
    capped = np.interp(a, APPRECIATION_CAP_AGE, APPRECIATION_CAP_MULT)
    return np.where(np.isnan(a) | (a < APPRECIATION_CAP_FROM_AGE), np.inf, capped)


# Youth appreciation LIFT — the mirror of the cap, on the young end.
# ---------------------------------------------------------------------------
# The trained forward-growth model's age prior (resale_predictor.age_curve_factor)
# is FLAT at 1.0 below the position peak, so it does not encode that younger players
# appreciate far more — empirically the single strongest resale signal. The REALIZED
# median 3-year MV-multiple by age (player_valuations.csv) is steeply youth-skewed:
#   15-20→4.0×  20-22→2.0×  22-24→1.4×  24-26→1.1×  26-28→0.8×  (and 79% of 17-21yos
#   turn a resale profit vs 39% of 25-28yos). We restore that ordering with a gentle,
# age-graduated multiplicative LIFT (≥1.0), anchored at 1.0 from the mid-20s and rising
# toward ~1.9 for teenagers. It is deliberately COMPRESSED relative to the raw realized
# ratio (~5×) because the model output and the [0,1] score saturation already capture
# much of the youth multiple; the lift just re-injects the age ordering the flat prior
# erased. Applies in every preset (it's a property of resale, not of intent).
YOUTH_LIFT_AGE  = np.array([16.0, 18.0, 20.0, 22.0, 24.0, 26.0])
YOUTH_LIFT_MULT = np.array([1.90, 1.70, 1.45, 1.25, 1.10, 1.00])


def _youth_resale_lift(ages):
    """Age-graduated multiplicative lift (≥1.0) on the resale multiple: 1.0 at/above
    age 26, rising to ~1.9 for teenagers; flat past the youngest anchor. NaN → 1.0."""
    a = np.asarray(ages, dtype="float64")
    lift = np.interp(a, YOUTH_LIFT_AGE, YOUTH_LIFT_MULT)   # clamps: >26→1.0, <16→1.9
    return np.where(np.isnan(a), 1.0, lift)

# resale value is intrinsic to the player, not the destination, so the model drops
# the destination-club ("_to") columns the premium model uses.
RESALE_DROP = set([f"{c}_to" for c in pm.CLUB_COLS] + ["to_league"])
EXTRA_NUM = ["age_curve_factor", "injury_factor"]


def _resale_feats():
    """The reconstructable numeric/categorical feature names for the resale model:
    premium_model's RECON subset minus destination-club columns, plus the two
    structured resale priors. (Filtered against availability at fit/predict time.)"""
    num = [c for c in pm.RECON_NUM if c not in RESALE_DROP] + EXTRA_NUM
    cat = [c for c in pm.RECON_CAT if c not in RESALE_DROP]
    return num, cat


def _add_priors_train(df: pd.DataFrame) -> pd.DataFrame:
    """Attach age_curve_factor + injury_factor to the TRAINING frame (assemble()),
    using resale_predictor's own definitions, plus the 3y forward-growth label."""
    df = df.copy()
    df["pos_group_rp"] = df["sub_position"].map(rp.SUBPOS_TO_GROUP)
    cur = np.where(df["transfer_date"].dt.month >= 7,
                   df["transfer_date"].dt.year, df["transfer_date"].dt.year - 1)
    df["pre_season"] = cur - 1
    df = df.merge(rp.forward_growth(df), on="transfer_id", how="left")
    df = df.merge(rp.injury_factor_table(), left_on=["player_id", "pre_season"],
                  right_on=["player_id", "season_start"], how="left")
    df["age_curve_factor"] = [rp.age_curve_factor(a, g)
                              for a, g in zip(df["age_at_transfer"], df["pos_group_rp"])]
    return df


def _candidate_injury() -> pd.Series:
    """injury_factor for CURRENT players: 0.7 + 0.3 × availability from the latest
    season's trailing-3-season mean minutes. Indexed by player_id."""
    b = pd.read_csv(HERE / "player_season_basic.csv").sort_values(["player_id", "season_start"])
    b["avg3_min"] = b.groupby("player_id")["pre_minutes"].transform(
        lambda s: s.rolling(3, min_periods=1).mean())
    b = b.drop_duplicates("player_id", keep="last")
    inj = (0.7 + 0.3 * (b["avg3_min"] / 2700).clip(0, 1)).round(3)
    return pd.Series(inj.values, index=b["player_id"].astype(int).values)


# --------------------------------------------------------------------------- #
# Training  (needs LightGBM or sklearn; resale-specific time split)
# --------------------------------------------------------------------------- #
def _train():
    """Train the focused forward-growth model. Returns a predictor dict, or None if
    the ML backend / inputs are unavailable. Mirrors premium_model._train()."""
    try:
        import baseline_fee_model as bfm
        df, _, _ = bfm.assemble()
        df = _add_priors_train(df)

        lab = df[df["fwd_growth"].notna()].copy()
        if len(lab) < 50:
            print(f"[resale_model] too few labeled rows ({len(lab)}); falling back to age curve")
            return None
        yr = lab["transfer_date"].dt.year
        # resale-specific split: a 3y label only exists for older transfers.
        rsplit = np.select([yr <= 2019, yr <= 2021, yr <= 2023],
                           ["train", "val", "test"], default="none")
        lab["rsplit"] = rsplit

        num, cat = _resale_feats()
        num = [c for c in num if c in lab.columns]
        cat = [c for c in cat if c in lab.columns]
        X = lab[num + cat].copy()
        X, cat_map = pm._encode_cats(X, cat)
        y = lab["fwd_growth"].values
        rs = lab["rsplit"].values
        tr, va = rs == "train", rs == "val"
        if tr.sum() < 20 or va.sum() < 5:
            print(f"[resale_model] split too small (train {tr.sum()}, val {va.sum()}); "
                  "falling back to age curve")
            return None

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

        # Duan smearing on the log-growth residuals, so exp(pred)*smear is an
        # unbiased MV multiple (same de-biasing the fee models use).
        smear = float(np.mean(np.exp(y[tr] - model.predict(X[tr]))))
        return {"model": model, "num_feats": num, "cat_feats": cat,
                "cat_map": cat_map, "smear": smear, "backend": backend,
                "mtime": (HERE / "transfer_targets.csv").stat().st_mtime}
    except Exception as e:
        print(f"[resale_model] training unavailable, falling back to age curve ({e})")
        return None


def _load_or_train():
    try:
        src_mtime = (HERE / "transfer_targets.csv").stat().st_mtime
    except OSError:
        src_mtime = None
    try:
        import joblib
        if CACHE_PATH.exists():
            cached = joblib.load(CACHE_PATH)
            if src_mtime is None or cached.get("mtime") == src_mtime:
                return cached
    except Exception:
        pass
    pred = _train()
    if pred is not None:
        try:
            import joblib
            joblib.dump(pred, CACHE_PATH)
        except Exception:
            pass
    return pred


class ResalePredictor:
    """Holds the trained forward-growth model + the cached current-player feature
    base, and turns them into a [0,1] resale score per player."""

    def __init__(self, trained):
        self.t = trained
        base = pm.build_player_base()                     # RECON features for current players
        base["pos_group_rp"] = base["sub_position"].map(rp.SUBPOS_TO_GROUP)
        base["age_curve_factor"] = [rp.age_curve_factor(a, g)
                                    for a, g in zip(base["age_at_transfer"], base["pos_group_rp"])]
        inj = _candidate_injury()
        base["injury_factor"] = base.index.to_series().map(inj).fillna(0.85)
        self.base = base

    def resale_multiple(self, player_ids, youth_lift_scale=1.0):
        """Projected MV-in-3y as a multiple of today's MV, after age & injury priors.
        np.nan where the player isn't covered by the feature base. `youth_lift_scale`
        dampens the youth appreciation lift (1.0 = full, 0 = none) so callers can apply
        a gentler youth tilt per intent (e.g. title_challenger)."""
        pid = np.asarray(player_ids)
        cand = self.base.reindex(pid)
        num, cat = self.t["num_feats"], self.t["cat_feats"]
        X = cand.reindex(columns=num + cat).copy()
        X, _ = pm._encode_cats(X, cat, self.t["cat_map"])
        X = X.astype("float64")

        growth = self.t["model"].predict(X)
        mult = np.exp(growth) * self.t["smear"]
        mult = mult * cand["age_curve_factor"].fillna(1.0).values \
                    * cand["injury_factor"].fillna(0.85).values
        ages = cand["age_at_transfer"].values
        # youth appreciation lift: restore the age ordering the flat model prior
        # erases — younger players are expected to appreciate far more (≥1.0×).
        # youth_lift_scale lets a caller soften it (lift = 1 + scale·(raw_lift − 1)).
        raw_lift = _youth_resale_lift(ages)
        mult = mult * (1.0 + youth_lift_scale * (raw_lift - 1.0))
        # age-capped appreciation safeguard: the projected multiple can never exceed
        # the realized-p90 ceiling for the player's age (only bites 28+; +inf below).
        mult = np.minimum(mult, _appreciation_ceiling(ages))
        not_covered = ~np.isin(pid, self.base.index.values)
        return np.where(not_covered, np.nan, mult)

    def predict_resale(self, player_ids, market_value=None):
        """[0,1] resale score per player (high = strong projected appreciation).
        `market_value` is accepted for signature symmetry with the fee predictor and
        is unused (the multiple is already relative to MV). Uncovered players → np.nan
        so the caller can fall back to its age-curve proxy for just those rows."""
        mult = self.resale_multiple(player_ids)
        score = (mult - RESALE_MULT_LO) / (RESALE_MULT_HI - RESALE_MULT_LO)
        return np.clip(score, 0.0, 1.0)      # np.nan stays nan through clip


def get_resale_predictor():
    """Public entry point. Returns a ResalePredictor whose predict_resale(player_ids)
    gives a [0,1] resale score, or None (→ recommender keeps its age-curve resale)."""
    trained = _load_or_train()
    if trained is None:
        return None
    try:
        return ResalePredictor(trained)
    except Exception as e:
        print(f"[resale_model] predictor build failed, falling back to age curve ({e})")
        return None


# --------------------------------------------------------------------------- #
# self-check / sanity
# --------------------------------------------------------------------------- #
def main():
    pred = get_resale_predictor()
    if pred is None:
        print("No resale predictor (ML deps / inputs unavailable). "
              "Recommender uses the age-curve resale score.")
        return
    print(f"backend: {pred.t['backend']}  | features: {len(pred.t['num_feats'])} num + "
          f"{len(pred.t['cat_feats'])} cat  | smear x{pred.t['smear']:.3f}")
    base = pred.base
    sample = base.sample(min(500, len(base)), random_state=1)
    mult = pred.resale_multiple(sample.index.values)
    score = pred.predict_resale(sample.index.values)
    out = sample.assign(mult=mult, score=score)
    out["ageband"] = pd.cut(out["age_at_transfer"], [0, 21, 24, 28, 50],
                            labels=["≤21", "22-24", "25-28", "29+"])
    print("\nresale multiple & score by age band (younger should project higher):")
    print(out.groupby("ageband", observed=True)[["mult", "score"]].mean().round(2).to_string())
    print("\ntop projected appreciators in sample:")
    show = out.sort_values("mult", ascending=False).head(8)
    for pid, r in show.iterrows():
        print(f"   id {pid:>8}  {r['pos_group_rp']:3}  age {r.age_at_transfer:.0f}  "
              f"MV €{r.market_value_in_eur/1e6:.0f}M  x{r.mult:.2f}  score {r.score:.2f}")


if __name__ == "__main__":
    main()
