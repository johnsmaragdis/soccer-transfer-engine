"""
Guardrailed learned ranking weights
====================================
Learns the *relative* weighting of the three player-intrinsic scoring axes the
recommender uses — quality (MV rank), proven (minutes×prime) and resale (age /
growth upside) — directly from the `is_successful_transfer` outcome label,
instead of leaving them at hand-tuned values.

It is deliberately conservative, because an earlier attempt to adopt a learned
fee model overfit and underperformed the hand weights:

  * Only the three reconstructable, player-intrinsic axes are learned. The
    club-context axes (style / need / homegrown) can't be rebuilt from a
    historical transfer row, so they stay fixed at their balanced-preset values
    and the learned trio is renormalised to occupy the same combined budget.
    The full six-weight vector therefore still sums to 1.
  * The fit is a pure-NumPy non-negative logistic regression (no sklearn), so the
    whole thing — including the guardrail — runs in-sandbox and is reproducible.
  * Weights are L2-regularised *toward the current hand weights* (a prior), so
    with little signal the solution stays near the hand-tuned blend.
  * TIME-BASED split: fit on train+val (older transfers), evaluate on the test
    split (newer). The learned blend is ADOPTED ONLY IF its out-of-time ranking
    AUC beats the hand weights by a margin; otherwise we fall back to the hand
    weights. Like the premium model, it's opt-in (preset="learned").

Result is cached to disk keyed on the transfer_targets.csv mtime.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import target_construction as tc
import resale_predictor as rp

HERE = Path(__file__).resolve().parent
TARGETS_CSV = HERE / "transfer_targets.csv"
SEASON_BASIC_CSV = HERE / "player_season_basic.csv"
CACHE = HERE / "learned_weights.json"

# axes we learn (player-intrinsic, reconstructable as-of the transfer)
TRIO = ["quality", "proven", "resale"]

# balanced-preset hand weights — the prior we regularise toward and the
# benchmark the guardrail must beat. The trio's combined budget is preserved.
HAND = {"quality": 0.26, "proven": 0.24, "resale": 0.18,
        "style": 0.10, "need": 0.16, "hg": 0.06}
TRIO_BUDGET = HAND["quality"] + HAND["proven"] + HAND["resale"]   # 0.68
FIXED = {"style": HAND["style"], "need": HAND["need"], "hg": HAND["hg"]}

# 7-group position peaks, consistent with recommendation_engine.PEAK_HI
PEAK_HI7 = {"GK": 32, "CB": 30, "FB": 28, "CM": 29, "AM": 27, "W": 26, "ST": 27}

# guardrail: learned blend must beat hand AUC by at least this on the test split
ADOPT_MARGIN = 0.005
L2_TO_PRIOR = 2.0      # regularisation strength toward the hand-weight direction
LR = 0.5               # gradient step
EPOCHS = 4000


# --------------------------------------------------------------------------- #
# feature reconstruction
# --------------------------------------------------------------------------- #
def _build_frame():
    """One row per labelled transfer with the three reconstructable axes,
    the outcome label and the time split."""
    tt = pd.read_csv(TARGETS_CSV)
    tt = tt[tt["label_complete"] == True].copy()                     # noqa: E712
    tt = tt.dropna(subset=["market_value_in_eur", "is_successful_transfer"])
    tt["transfer_year"] = pd.to_datetime(tt["transfer_date"], errors="coerce").dt.year

    pl = pd.read_csv(tc.DATA_DIR / "players.csv",
                     usecols=["player_id", "date_of_birth", "sub_position"])
    pl["dob"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
    pl["pos_group"] = pl["sub_position"].map(rp.SUBPOS_TO_GROUP)
    tt = tt.merge(pl[["player_id", "dob", "pos_group"]], on="player_id", how="left")
    tt = tt.dropna(subset=["pos_group", "transfer_year"])

    # age at transfer
    tt["age"] = tt["transfer_year"] - tt["dob"].dt.year
    tt = tt[(tt["age"] >= 15) & (tt["age"] <= 40)].copy()

    # quality: MV percentile within transfer_season × position (the engine ranks
    # candidates within a position; we rank within season×position here so the
    # signal is comparable across eras).
    tt["quality"] = (tt.groupby(["transfer_season", "pos_group"])["market_value_in_eur"]
                       .rank(pct=True))

    # resale: youth/age curve, same shape the engine uses as its fallback
    peak_hi = tt["pos_group"].map(PEAK_HI7)
    tt["resale"] = ((peak_hi + 2 - tt["age"]) / 10).clip(0, 1)

    # proven: availability (latest pre-transfer season minutes / 2700) × prime
    avail = _pre_transfer_availability(tt)
    tt = tt.merge(avail, on=["player_id", "transfer_year"], how="left")
    tt["availability"] = tt["availability"].fillna(0.6)
    peak_mid = tt["pos_group"].map(PEAK_HI7) - 3
    prime = (1 - (tt["age"] - peak_mid).abs() / 8).clip(0, 1)
    tt["proven"] = (tt["availability"] * prime).clip(0, 1)

    keep = ["player_id", "split", "is_successful_transfer"] + TRIO
    return tt[keep].dropna(subset=TRIO).reset_index(drop=True)


def _pre_transfer_availability(tt):
    """For each (player, transfer_year), availability from the most recent season
    that started strictly before the transfer year."""
    psb = pd.read_csv(SEASON_BASIC_CSV, usecols=["player_id", "season_start", "pre_minutes"])
    pairs = tt[["player_id", "transfer_year"]].drop_duplicates()
    m = pairs.merge(psb, on="player_id", how="left")
    m = m[m["season_start"] < m["transfer_year"]]
    m = m.sort_values("season_start").drop_duplicates(["player_id", "transfer_year"], keep="last")
    m["availability"] = (m["pre_minutes"] / 2700).clip(0, 1)
    return m[["player_id", "transfer_year", "availability"]]


# --------------------------------------------------------------------------- #
# pure-NumPy non-negative logistic fit
# --------------------------------------------------------------------------- #
def _standardize(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    return (X - mu) / sd, mu, sd


def _fit_nonneg_logistic(X, y, prior_dir):
    """Logistic regression with non-negative feature weights, L2-regularised so
    the *normalised* weight vector is pulled toward `prior_dir` (a simplex point).
    Returns the normalised non-negative weight vector (sums to 1)."""
    n, k = X.shape
    w = prior_dir.copy().astype(float)        # warm-start at the prior
    b = 0.0
    pos = y.mean()
    b = np.log(pos / (1 - pos))               # base rate intercept
    for _ in range(EPOCHS):
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        g = p - y
        gw = X.T @ g / n
        gb = g.mean()
        # pull the normalised direction toward the prior
        s = w.sum()
        if s > 1e-9:
            reg = L2_TO_PRIOR * (w / s - prior_dir)
        else:
            reg = -L2_TO_PRIOR * prior_dir
        w = w - LR * (gw + reg)
        b = b - LR * gb
        w = np.maximum(w, 0.0)                 # non-negativity projection
    s = w.sum()
    return prior_dir.copy() if s < 1e-9 else w / s


def _auc(scores, y):
    """Rank AUC (Mann-Whitney). scores/y are 1-D arrays."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# --------------------------------------------------------------------------- #
# train + guardrail
# --------------------------------------------------------------------------- #
def _train():
    df = _build_frame()
    tr = df[df["split"].isin(["train", "val"])]
    te = df[df["split"] == "test"]
    if len(tr) < 500 or te["is_successful_transfer"].sum() < 30:
        return {"adopted": False, "reason": "insufficient labelled data",
                "weights": HAND}

    Xtr = tr[TRIO].to_numpy(float)
    ytr = tr["is_successful_transfer"].to_numpy(float)
    Xte = te[TRIO].to_numpy(float)
    yte = te["is_successful_transfer"].to_numpy(float)

    Xtr_s, mu, sd = _standardize(Xtr)
    Xte_s, _, _ = _standardize(Xte, mu, sd)

    prior = np.array([HAND[a] for a in TRIO], float)
    prior_dir = prior / prior.sum()

    w_learned = _fit_nonneg_logistic(Xtr_s, ytr, prior_dir)

    # evaluate both blends out-of-time on the raw (un-standardised) axes — that's
    # how the recommender combines them. Renormalise within the trio budget.
    hand_auc = _auc(Xte @ prior_dir, yte)
    learned_auc = _auc(Xte @ w_learned, yte)

    adopted = bool(learned_auc >= hand_auc + ADOPT_MARGIN)
    weights = dict(FIXED)
    src = w_learned if adopted else prior_dir
    for a, frac in zip(TRIO, src):
        weights[a] = round(float(frac) * TRIO_BUDGET, 4)

    return {"adopted": adopted,
            "hand_auc": round(float(hand_auc), 4),
            "learned_auc": round(float(learned_auc), 4),
            "margin": ADOPT_MARGIN,
            "learned_dir": {a: round(float(v), 4) for a, v in zip(TRIO, w_learned)},
            "prior_dir": {a: round(float(v), 4) for a, v in zip(TRIO, prior_dir)},
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "weights": weights}


def _load_or_train():
    try:
        mtime = TARGETS_CSV.stat().st_mtime
    except OSError:
        return None
    if CACHE.exists():
        try:
            cached = json.loads(CACHE.read_text())
            if cached.get("_mtime") == mtime:
                return cached
        except Exception:
            pass
    try:
        res = _train()
    except Exception as e:
        return {"adopted": False, "reason": f"train failed: {e}", "weights": HAND}
    res["_mtime"] = mtime
    try:
        CACHE.write_text(json.dumps(res, indent=2))
    except OSError:
        pass
    return res


def get_learned_weights():
    """Return the full six-axis weight dict to use for preset='learned'.

    Always returns a usable dict: the learned blend if it beat the hand weights
    out-of-time, otherwise the hand weights (guardrail fallback). Returns None
    only if the data can't be loaded at all."""
    res = _load_or_train()
    if res is None:
        return None
    return res["weights"]


def learned_report():
    """Diagnostics dict (AUCs, adoption decision, learned direction)."""
    return _load_or_train()


if __name__ == "__main__":
    r = learned_report()
    if r is None:
        print("could not load data")
    else:
        print(json.dumps({k: v for k, v in r.items() if k != "_mtime"}, indent=2))
