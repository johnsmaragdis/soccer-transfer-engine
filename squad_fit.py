"""
Phase 9.2 (style match) + 9.3 (budget proxy)
============================================
Reusable scoring helpers the recommendation engine (Phase 12) applies to rank
candidates against a club. Finishing Phase 9; identical wherever they're called.

9.3 BUDGET — no wage data exists, so estimate annual wage as a league-scaled
   fraction of market value (PL/Saudi pay a higher multiple), then
   total_cost = fee + est_annual_wage × contract_years. Upgrade later via
   ScraperFC's Capology module.

9.2 STYLE MATCH — score how a player's output PROFILE fits the club's system.
   MULTI-AXIS (upgraded): a club's emphasis is a weight vector over four profile
   axes — attack (goals+assists), threat (shots on target), ball-winning, crossing
   — derived from the full-coverage team_style fields (attack/defence emphasis,
   dominance, openness/tempo, and formation: back-3 & attacking shape & forward
   count). A player's profile is the same four axes, z-scored within his
   (league, position). Fit = the club-weighted alignment of the two, renormalised
   per player over the axes he actually has data for (so a non-Big-5 player judged
   only on his broad attack axis is neither credited nor penalised on the rest).
   This makes two similar-budget clubs with different systems prefer different
   players. LIMITATION: still no true press/possession/progression metrics (those
   need FBref possession/passing or dense StatsBomb), so dominance/tempo are
   goal-flow proxies, not measured pressing.
"""

import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent

# annual gross wage as a fraction of market value, by destination league (rough)
LEAGUE_WAGE_MULT = {
    "GB1": 0.30, "SA1": 0.50, "ES1": 0.22, "IT1": 0.22, "L1": 0.20, "FR1": 0.20,
    "TR1": 0.18, "MLS1": 0.18, "PO1": 0.15, "NL1": 0.15, "BE1": 0.13, "SC1": 0.12,
    "BRA1": 0.16,
}
DEFAULT_WAGE_MULT = 0.15


# --------------------------------------------------------------------------- #
# 9.3 budget
# --------------------------------------------------------------------------- #
def estimate_annual_wage(market_value: float, to_league: str) -> float:
    if market_value is None or np.isnan(market_value):
        return np.nan
    return market_value * LEAGUE_WAGE_MULT.get(to_league, DEFAULT_WAGE_MULT)


def total_cost(predicted_fee: float, market_value: float, to_league: str,
               contract_years: int = 4) -> float:
    """Fee plus the full wage commitment over the contract — the real budget hit."""
    wage = estimate_annual_wage(market_value, to_league)
    return predicted_fee + (0 if np.isnan(wage) else wage * contract_years)


# --------------------------------------------------------------------------- #
# 9.2 style match
# --------------------------------------------------------------------------- #
def club_style_weights(team_style_row: pd.Series) -> tuple[float, float]:
    """From a team_style row -> (attack_weight, defence_weight) summing to 1.
    Attacking, dominant sides weight attacking output; solid/defensive sides
    weight defensive output."""
    atk = float(team_style_row.get("attack_intensity_z", 0) or 0)
    dfn = float(team_style_row.get("defensive_solidity_z", 0) or 0)
    # logistic-ish split around the team's attack-vs-defence tilt
    tilt = np.clip(0.5 + 0.15 * (atk - dfn), 0.2, 0.8)
    return tilt, 1 - tilt


def style_match(player_attack_z: float, player_defence_z: float,
                team_style_row: pd.Series) -> float:
    """0–1 fit score: alignment of the player's output profile with what the
    club's system emphasises. player_*_z are within-position standardised.
    LEGACY 2-axis version, kept for the demo / callers that only have attack &
    defence z; the recommender uses the 4-axis style_fit() below."""
    aw, dw = club_style_weights(team_style_row)
    pa = 0.0 if pd.isna(player_attack_z) else player_attack_z
    pd_ = 0.0 if pd.isna(player_defence_z) else player_defence_z
    raw = aw * pa + dw * pd_                 # weighted, in z-units
    return float(1 / (1 + np.exp(-raw)))     # squash to 0–1


# --------------------------------------------------------------------------- #
# 9.2 (multi-axis) — club emphasis profile + player-profile fit
# --------------------------------------------------------------------------- #
STYLE_DIMS = ["attack", "threat", "ballwin", "cross"]
PROFILE_COLS = [f"prof_{d}" for d in STYLE_DIMS]   # expected player columns


def _z(row, key, lo=-2.0, hi=2.0):
    v = row.get(key, 0.0)
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = 0.0
    return float(np.clip(0.0 if np.isnan(v) else v, lo, hi))


def team_style_profile(team_style_row: pd.Series) -> np.ndarray:
    """A club's desired-profile EMPHASIS over [attack, threat, ballwin, cross],
    normalised to sum 1, from its full-coverage team_style fields:
      • attack emphasis (attack_intensity_z) and OPENNESS/tempo (openness_z, the
        standardised goals-for+against rate) lift goal output;
      • DOMINANCE lifts shot threat (dominant sides break down deep blocks) and
        damps ball-winning (they defend less);
      • DEFENSIVE solidity lifts ball-winning; a low-openness (controlled) side
        leans there too;
      • FORMATION — a back-3 (wing-backs supply width), an attacking shape and a
        forward-heavy front line lift crossing.
    A small floor keeps every axis slightly alive so per-player renormalisation in
    style_fit() is well-defined."""
    atk = _z(team_style_row, "attack_intensity_z")
    dfn = _z(team_style_row, "defensive_solidity_z")
    dom = _z(team_style_row, "dominance")
    openz = _z(team_style_row, "openness_z")
    nfwdz = _z(team_style_row, "nfwd_z")
    back3 = 1.0 if float(team_style_row.get("back3", 0) or 0) >= 0.5 else 0.0
    shape = 1.0 if float(team_style_row.get("attacking_shape", 0) or 0) >= 0.5 else 0.0

    w = np.array([
        1.0 + 0.60 * atk + 0.35 * openz,                 # attack
        0.6 + 0.50 * dom + 0.35 * atk,                   # threat
        1.0 + 0.70 * dfn - 0.30 * dom - 0.20 * openz,    # ballwin
        0.5 + 0.60 * back3 + 0.35 * shape + 0.25 * nfwdz,  # cross
    ], dtype=float)
    w = np.maximum(w, 0.05)
    return w / w.sum()


def style_fit(cand: pd.DataFrame, team_style_row: pd.Series) -> pd.Series:
    """0–1 multi-axis fit for every candidate row. `cand` must carry the
    PROFILE_COLS (prof_attack/threat/ballwin/cross — within-position z-scores; NaN
    where unavailable). The club weight is renormalised PER PLAYER over the axes he
    has data for, so a missing axis is neutral (no credit, no penalty). An empty /
    unknown style row yields a neutral 0.5 for all."""
    n = len(cand)
    if team_style_row is None or len(team_style_row) == 0:
        return pd.Series(0.5, index=cand.index)
    w = team_style_profile(team_style_row)                       # (4,)
    P = cand.reindex(columns=PROFILE_COLS).to_numpy(dtype=float)  # (n,4)
    avail = ~np.isnan(P)
    wsum = (avail * w).sum(axis=1)
    num = np.nansum(np.where(avail, P, 0.0) * w, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(wsum > 0, num / wsum, 0.0)
    return pd.Series(1.0 / (1.0 + np.exp(-raw)), index=cand.index)


# --------------------------------------------------------------------------- #
# demo / validation
# --------------------------------------------------------------------------- #
def _demo() -> None:
    ts = pd.read_csv(HERE / "team_style.csv")
    cn = pd.read_csv(HERE.parent / "Soccer Data Project" / "transfermarkt_data" / "clubs.csv",
                     usecols=["club_id", "name"]).set_index("club_id")["name"] \
        if (HERE / "transfermarkt_data" / "clubs.csv").exists() else None

    print("=== 9.3 budget proxy (predicted fee €30M, MV €25M, 4-yr deal) ===")
    for lg in ["GB1", "SA1", "ES1", "PO1"]:
        print(f"  to {lg}: wage/yr €{estimate_annual_wage(25e6, lg)/1e6:.1f}M -> "
              f"total cost €{total_cost(30e6, 25e6, lg)/1e6:.0f}M")

    print("\n=== 9.2 style match (same player at an attacking vs a defensive club) ===")
    recent = ts[ts.season == ts.season.max()]
    atk_club = recent.loc[recent.attack_intensity_z.idxmax()]
    def_club = recent.loc[recent.defensive_solidity_z.idxmax()]
    for label, club in [("attacking club", atk_club), ("defensive club", def_club)]:
        aw, dw = club_style_weights(club)
        attacker = style_match(1.5, -0.3, club)     # high-output forward
        defender = style_match(-0.3, 1.5, club)     # high-output defender
        print(f"  {label} (atk_w={aw:.2f}): forward fit {attacker:.2f} | defender fit {defender:.2f}")
    print("\nsquad_fit helpers ready (imported by the recommendation engine).")


if __name__ == "__main__":
    _demo()
