"""
Phase 12 — Pragmatic Recommendation Engine
==========================================
Assembles the validated components into transfer recommendations WITHOUT the
neural two-tower (deferred until data justifies it). The transfer FEE is
estimated by premium_model.py — by DEFAULT a transparent rule set,
fee = MV x age_factor x contract_factor (a youth premium up to 1.40x that fades
to a discount with age, and a discount for an expiring contract). A learned
LightGBM premium model is available opt-in (pm.get_predictor("model")) but the
rules are the default until we have enough clean deal data to beat them. If even
the rule predictor is unavailable it falls back to fee = MV. Market value is
still the QUALITY signal in scoring.

Pipeline per club:
  1. Needs        -> squad_needs.csv: positions with need_score >= 1
  2. Candidate pool = current players elsewhere in needed positions
  3. FILTERS      -> drop same club, rival clubs, sanctioned (Russian) league,
                     and anything whose PREDICTED FEE is over the single-deal ceiling
  4. SCORE        -> quality (MV) + resale (3y forward MV-growth model, with an
                     age-curve fallback) + proven (minutes×prime) + style match
                     (team_style) + need urgency + homegrown bonus, blended by an
                     intent preset (balanced / title_challenger / trader)
  5. Rank, return top N per needed position.

Budget is estimated as a fraction of the club's current squad value (no club
budget data), which naturally scales recommendations: giants get stars, small
clubs get affordable targets.
"""

import datetime as dt
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import squad_fit as sf
import feature_engineering as fe
import player_quality as pq
import premium_model as pm
import resale_model as rm
import learned_weights as lw

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
CURRENT_SEASON = 2025
BUDGET_FRACTION = 0.40        # transfer budget ~ this share of squad value
HOMEGROWN_QUOTA = 8
SANCTIONED_LEAGUES = {"RU1"}  # Russian Premier League — post-2022 sanctions (roadmap 12.2)

SUBPOS_TO_GROUP = fe.__dict__.get("SUBPOS_TO_GROUP") or {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB",
    "Defensive Midfield": "DM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Winger": "LW", "Left Midfield": "LW", "Right Winger": "RW", "Right Midfield": "RW",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
PEAK_HI = {"GK": 32, "CB": 30, "LB": 28, "RB": 28, "DM": 29, "CM": 29, "AM": 27, "LW": 26, "RW": 26, "ST": 27}
# advanced-skill bonus from the multi-metric position-quality composite
# (player_quality.py): per position it blends goals/assists, shot threat,
# ball-winning and crossing, with partial credit across whatever is available.
# Applied as a BONUS where data exists, never a penalty where it's missing — so a
# player with no advanced coverage stays at baseline.
ATTACK_GROUPS = {"AM", "LW", "RW", "ST"}
DEF_GROUPS = {"CB", "LB", "RB", "DM", "CM"}   # used for the ball-winner/finisher tag label
SKILL_BONUS_W = 0.12          # max points a top-composite skill adds to a candidate's score
# league-quality inflator: the same statistical standout is worth more in a stronger
# league (good stats in a good league), and continental (UCL/UEL) minutes are a
# proven-against-elite signal. Both are recommender-only — squad NEED stays
# league-relative (is this club weak FOR ITS league), which is the right question.
EURO_BONUS_W = 0.05           # max points continental experience adds
EURO_MIN_FOR_TAG = 0.50       # euro_exp above this earns a "continental" tag
SAME_LEAGUE_W = 0.03          # small familiarity credit: a player already in the buyer's
                              # league is proven in it and needs less adjustment. Kept small
                              # (< skill 0.12, < euro 0.05) so it only breaks near-ties and
                              # never drowns out a better player from another league.
CONT_MINUTES_FULL = 1500      # continental minutes that max the experience signal
# relegation signal: a just-relegated club is a soft seller — release clauses trigger,
# wages must be shed, and players want to stay in the top flight — so its players are
# both CHEAPER and EASIER to land. `releg_pressure` is a 0..1 gradient (0 for a
# mid/upper-table club, ramping to ~1 for the league's bottom finisher), so there is no
# cliff at the 3rd-from-bottom spot. Two effects, both ∝ pressure:
#   • fee discount: shave up to RELEG_FEE_DISCOUNT off the estimated fee (and all-in),
#     which also helps the candidate clear the single-deal budget ceiling;
#   • ranking bonus: a small additive RELEG_BONUS_W lift so attainable players surface.
# Both are stronger in TRADER (bargain hunting) via the *_TRADER variants. Players whose
# club has no league-table row (outside the 32 covered leagues) get 0 — neutral.
RELEG_FEE_DISCOUNT = 0.12         # max fee haircut for a fully-relegated club (non-trader)
RELEG_FEE_DISCOUNT_TRADER = 0.25  # max fee haircut in trader mode
RELEG_BONUS_W = 0.04              # max ranking bonus (non-trader)
RELEG_BONUS_W_TRADER = 0.07       # max ranking bonus in trader mode
RELEG_TAG_MIN = 0.50              # lower_table pressure above this earns a "lower-table" tag
TOP5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}  # leagues with a verified bottom-3 relegation
RELEG_N = 3                       # bottom-3 by points go down (auto pair + playoff side)
RELEG_MANUAL_EXCLUDE = {417}      # Nice: bottom-3 on points but SURVIVED the relegation playoff
# fire-sale intensity scales with the SELLING club's size: a relegated giant (big wage
# bill to shed, expensive players with top-flight suitors) discounts harder than a
# relegated minnow (already-cheap players, less wage pressure). Scale the discount by the
# seller's squad-value percentile, floored so a small club still gets a partial haircut.
RELEG_SIZE_FLOOR = 0.50           # smallest club keeps this share of the size-scaled discount
# tier proportionality: keep recommendations proportional to club spending power so a
# top club isn't pointed at obscure cut-price players (e.g. Real Madrid + an 800k
# keeper) just because the resale model loves their growth upside. A candidate earns
# FULL credit once their market value reaches TIER_REF of the club's single-deal fee
# budget, ramping down below that; TIER_FLOOR is the share of score the worst mismatch
# keeps, so this only DOWN-RANKS (soft) — a truly exceptional cheap gem can still
# surface if it's clearly better. Each club is scaled to its OWN budget, so small
# clubs still see the cheap high-growth players the resale model surfaces.
TIER_REF = 0.08               # MV ≥ this fraction of the club's fee budget = full credit
TIER_FLOOR = 0.50             # worst tier-mismatch retains this share of its score
# trader-only youth-upside ("develop & flip") tilt: trader mode is meant to surface
# young, highly-regarded players a club can buy, develop and sell on at a profit. The
# resale model now carries an age-graduated youth lift (resale_model._youth_resale_lift),
# but trader leans in further with a CONVEX term: young bets have an asymmetric payoff —
# downside capped at the fee, upside unbounded (realized 17-21yo: median +1.75× return,
# mean +8×; 79% turn a profit vs 39% of prime players). So we reward YOUNG × how far the
# model's multiple reaches into APPRECIATION territory (resale_upside, not the flatter
# 0..1 resale score), which rewards multiplicative headroom rather than just "holds value".
YOUTH_FLIP_W = 0.15           # max convex develop-&-flip bonus in trader mode
YOUTH_FULL_AGE = 19           # full youth credit at/under this age
YOUTH_ZERO_AGE = 26           # youth credit fades to 0 here
# club-size-aware trader routing (squad-value percentile, club_size ∈ [0,1]):
#  - PROVEN_SIZE_W: at a stacked squad, weight proven (minutes×prime) MORE so the
#    already-broken-out young talent (Diomandé→Liverpool, Kroupi→Arsenal) outranks the
#    raw project — big clubs sign established youth, not gambles.
#  - TIER_SIZE_BITE: a stacked squad deepens the tier penalty (lowers the floor), so a
#    cheap/unproven prospect who'd never get minutes there is pushed down harder.
#  Youth tier-forgiveness is granted in proportion to (1 − club_size): only smaller clubs
#  forgive a cheap young prospect's low value, because that's where he'll actually play.
PROVEN_SIZE_W = 0.18          # extra proven weight at the biggest clubs (trader)
TIER_SIZE_BITE = 0.30         # how much a stacked squad deepens the tier penalty (trader)
# per-preset scale on the (all-preset) youth resale lift: title_challenger leans on proven
# prime quality over resale, so it gets a gentler youth lift; others get the full lift.
YOUTH_LIFT_SCALE = {"title_challenger": 0.5}

# scoring-weight presets by club intent (roadmap 12.2: weights are adjustable). Trader
# down-weights `proven` (accumulated minutes × prime) because it penalises thin-minutes
# teenagers — exactly the develop-&-flip targets — and reinvests that weight into resale
# (the trade signal) and quality (genuine talent), so a high-ceiling prospect with few
# senior minutes is no longer out-scored by a well-worn prime-age riser.
WEIGHT_PRESETS = {
    "balanced":         dict(quality=0.26, proven=0.24, resale=0.18, style=0.10, need=0.16, hg=0.06),
    "title_challenger": dict(quality=0.26, proven=0.28, resale=0.06, style=0.10, need=0.24, hg=0.06),
    "trader":           dict(quality=0.18, proven=0.07, resale=0.45, style=0.10, need=0.14, hg=0.06),
}

# "learned" preset: the player-intrinsic trio (quality/proven/resale) re-weighted
# by a guardrailed fit on the is_successful_transfer label (learned_weights.py).
# It is ADOPTED only if it beats the hand weights out-of-time; otherwise it falls
# back to the balanced hand weights. Memoised so the fit/guardrail runs once.
_LEARNED_CACHE = "__unset__"


def _learned_weights():
    global _LEARNED_CACHE
    if _LEARNED_CACHE == "__unset__":
        try:
            _LEARNED_CACHE = lw.get_learned_weights()
        except Exception:
            _LEARNED_CACHE = None
    return _LEARNED_CACHE


def resolve_weights(preset):
    """Map a preset name to a weight dict. 'learned' resolves to the guardrailed
    fit (or the balanced hand weights if it didn't adopt / couldn't load)."""
    if preset == "learned":
        w = _learned_weights()
        return w if w else WEIGHT_PRESETS["balanced"]
    return WEIGHT_PRESETS.get(preset, WEIGHT_PRESETS["balanced"])


def available_presets():
    """Preset names for CLI/GUI, including 'learned' only when it loads."""
    names = list(WEIGHT_PRESETS)
    if _learned_weights():
        names.append("learned")
    return names


def on_loan_players() -> set:
    """Best-effort 'currently on loan' set (the dataset has no loan flag): a player
    whose most-recent move is a detected round-trip loan, OR a fee-free move in the
    last ~2 years AFTER a prior PAID transfer (the classic loan-out pattern). It
    can't perfectly separate an ongoing loan from a genuine free transfer, but it
    removes the worst artifacts (e.g. recommending a club its own loaned-out player)."""
    t = tc.flag_loans(tc.load_transfers()).sort_values(["player_id", "transfer_date"])
    # IGNORE FUTURE-DATED rows: the data carries scheduled moves that haven't happened
    # yet — notably a loan's pre-booked return-to-owner (e.g. Endrick's 2026-06-30
    # Lyon→Real Madrid return is on file while he's still ON the Jan loan). Taking the
    # literal last row would treat him as already back, cancelling the loan flag. Cut
    # to moves up to today so the player's CURRENT status drives the decision.
    t = t[t["transfer_date"] <= pd.Timestamp(dt.date.today())]
    last = t.drop_duplicates("player_id", keep="last")
    paid_before = set(t.loc[t["transfer_fee"] > 0, "player_id"])
    recent = last["transfer_date"].dt.year >= 2024
    free_after_paid = (last["transfer_fee"].fillna(0) == 0) & recent & last["player_id"].isin(paid_before)
    flagged = last["is_loan"] | free_after_paid
    # ...but a €0 move that RETURNS the player to a club that previously PAID a fee
    # for him is a loan-return-to-owner (he's now permanently there), not a loan-out.
    # Without this, a bought-then-loaned-back-then-recalled player (e.g. Kroupi at
    # Bournemouth) is wrongly excluded from every recommendation.
    paid_to = t.loc[t["transfer_fee"] > 0].groupby("player_id")["to_club_id"].agg(set)
    returns_to_owner = last.apply(
        lambda r: r["to_club_id"] in paid_to.get(r["player_id"], set()), axis=1)
    return set(last.loc[flagged & ~returns_to_owner.values, "player_id"])


def club_fee_budgets() -> dict:
    """Realistic single-deal fee ceiling per club from REVEALED spending — record
    and recent (last 3y) max fees, allowing modest record-breaking. Squad value
    over-rates frugal/selling clubs (e.g. Celtic), so we use what clubs actually pay."""
    t = pd.read_csv(DATA_DIR / "transfers.csv")
    t["yr"] = pd.to_datetime(t["transfer_date"], errors="coerce").dt.year
    paid = t[t["transfer_fee"] > 0]
    record = paid.groupby("to_club_id")["transfer_fee"].max()
    recent = paid[paid["yr"] >= 2023].groupby("to_club_id")["transfer_fee"].max()
    d = pd.DataFrame({"record": record, "recent": recent}).fillna(0)
    # ×1.1 headroom: a club can stretch ~10% past its biggest fee for a marquee
    # target, but isn't assumed to smash its record every window. Floor €5M so
    # small clubs can still sign someone.
    return (d.max(axis=1) * 1.1).clip(lower=5e6).to_dict()


def load():
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "name", "current_club_id", "sub_position",
                             "date_of_birth", "market_value_in_eur", "country_of_citizenship",
                             "last_season", "url"])
    p = p[(p["last_season"] >= CURRENT_SEASON) & p["current_club_id"].notna()
          & p["market_value_in_eur"].notna()].copy()
    p["pos_group"] = p["sub_position"].map(SUBPOS_TO_GROUP)
    p = p.dropna(subset=["pos_group"])
    p["age"] = (pd.Timestamp(dt.date.today()) - pd.to_datetime(p["date_of_birth"], errors="coerce")).dt.days / 365.25

    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name", "domestic_competition_id"])
    comps = pd.read_csv(DATA_DIR / "competitions.csv", usecols=["competition_id", "country_name"])
    clubs = clubs.merge(comps, left_on="domestic_competition_id", right_on="competition_id", how="left")
    cmap = clubs.set_index("club_id")
    p["league"] = p["current_club_id"].map(cmap["domestic_competition_id"])
    p["club_name"] = p["current_club_id"].map(cmap["name"])
    p["club_country"] = p["current_club_id"].map(cmap["country_name"])

    # attack profile + availability (trailing-3-season minutes). ga_p90 is a
    # recency-weighted blend over the player's recent seasons (newest dominant,
    # available-seasons-only), matching the Big-5 skill blend; n90_attack is the
    # recency-discounted 90s behind it (feeds the minutes-reliability shrinkage).
    b = pd.read_csv(HERE / "player_season_basic.csv").sort_values(["player_id", "season_start"])
    b["avg3"] = b.groupby("player_id")["pre_minutes"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    b["n90_season"] = b["pre_minutes"] / 90
    gablend = pq.recency_blend(b, "player_id", "season_start", ["ga_p90"], "n90_season",
                               out_n_col="n90_attack")
    blast = b.drop_duplicates("player_id", keep="last")
    p = p.merge(gablend[["player_id", "ga_p90", "n90_attack"]], on="player_id", how="left")
    p = p.merge(blast[["player_id", "avg3", "pre_minutes"]]
                .rename(columns={"pre_minutes": "last_min"}), on="player_id", how="left")
    # availability = workload vs a full season, taking the BETTER of the trailing-3-season
    # mean and the latest season. The max() stops a just-broken-out young player from being
    # penalised because his earlier (bench) seasons drag the 3-year average down — last
    # season's minutes are what say he now plays.
    p["availability"] = (p[["avg3", "last_min"]].max(axis=1) / 2700).clip(0, 1)

    # Big-5 per-90 skill rates (shots-on-target, ball-winning, crosses) for the
    # multi-metric position-quality composite. ga_p90 (broad) is already merged.
    p = p.merge(pq.load_skill_metrics(), on="player_id", how="left")

    def _z(s):
        return (s - s.mean()) / s.std() if s.std(skipna=True) else s * 0.0
    # attack_z is kept for STYLE matching only (an attacking-output axis the
    # team-style fit reads); the SCORING skill bonus uses the composite below.
    p["ga_z"] = p.groupby("pos_group")["ga_p90"].transform(_z).fillna(0)
    p["sot_z"] = p.groupby("pos_group")["sot_p90"].transform(_z)
    p["attack_z"] = p[["ga_z", "sot_z"]].mean(axis=1).fillna(p["ga_z"])   # blend where SoT exists, else g+a
    # PRODUCTION-LEAGUE GRADING: a player who switched leagues mid-season (e.g. a
    # January move) earned THIS season's per-90s in his PREVIOUS league, but his
    # current club now sits in a new one. If we grade him in the new league he gets
    # that league's peer-comparison AND league-strength factor for free, laundering
    # (say) Belgian output into Premier-League credit before he's kicked a ball there.
    # So grade a mover's stats against the league he actually PRODUCED them in. Scoped
    # to current-season cross-league cases only — settled players have production
    # league == current league and are left completely untouched.
    _last = blast.set_index("player_id")
    p["perf_season"] = p["player_id"].map(_last["season_start"])
    p["perf_league"] = p["player_id"].map(_last["pre_league"])
    _moved = ((p["perf_season"] == CURRENT_SEASON) & p["perf_league"].notna()
              & (p["perf_league"] != p["league"]))
    p["midseason_move"] = _moved.astype(float)
    p["grade_league"] = p["league"].where(~_moved, p["perf_league"])
    # multi-metric composite: a position's worth blends goals/assists, shot threat,
    # ball-winning and crossing (partial credit, renormalised over available
    # metrics; missing data is never a penalty). z-scored within (GRADE league, position).
    p["skill_comp"] = pq.compute_quality(p, league_col="grade_league", pos_col="pos_group")
    # per-axis player PROFILE (attack/threat/ballwin/cross z within league×pos) for
    # the multi-axis style fit — matched against each club's emphasis in recommend().
    prof = pq.metric_zscores(p, league_col="grade_league", pos_col="pos_group")
    for d in sf.STYLE_DIMS:
        p[f"prof_{d}"] = prof[d].values

    # league-quality scalar (0=weakest .. 1=strongest) from league_strength_z, the
    # purpose-built league-strength metric (well-calibrated for the covered top
    # flights; cross_league_strength defaults near 0 for poorly-linked leagues and
    # mis-ranks them). Used to make the skill bonus league-aware: a standout in a
    # strong league outranks the same standout in a weak one. Leagues without a
    # strength value fall back to NEUTRAL (median) — neither boosted nor penalised.
    cs = (pd.read_csv(HERE / "club_strength.csv").sort_values("season")
            .drop_duplicates("club_id", keep="last"))
    lz = cs.groupby("competition_id")["league_strength_z"].mean().dropna()
    lq = ((lz - lz.min()) / (lz.max() - lz.min()))
    # use the GRADE league so a mid-season mover's skill bonus is scaled by the
    # strength of the league he actually produced in, not his new club's league.
    p["league_q"] = p["grade_league"].map(lq).fillna(float(lq.median()))

    # relegation pressure: within each (competition, season) table, how deep into the
    # bottom a club finished. avg_league_position ranks the table (higher = worse), so a
    # within-league percentile makes leagues of different sizes comparable; ramp only over
    # the bottom quartile so mid-table clubs read 0 and the league's worst side reads ~1.
    # Use each club's LATEST season — for a just-relegated club that row is the drop season.
    csf = pd.read_csv(HERE / "club_strength.csv")
    # (A) ACCURATE relegation for the top-5 leagues: order THIS season's table by points
    # (tie-broken by goal difference, then goals for) and take the bottom three — the sides
    # that actually went down, INCLUDING the relegation-playoff club (Bundesliga/Ligue 1
    # 16th). Points are clean and uniform here (20/20/20/18/18 clubs, full fixture lists),
    # unlike avg_league_position, which is a season-AVERAGE and compresses near the foot of
    # the table (it wrongly showed e.g. a playoff-relegated side as mid-table).
    cur = csf[csf.season == CURRENT_SEASON]
    relegated_ids = set()
    for comp in TOP5_LEAGUES:
        tbl = cur[cur.competition_id == comp]
        if tbl.empty:
            continue
        bottom = tbl.sort_values(["points", "goal_diff", "goals_for"]).head(RELEG_N)
        relegated_ids.update(bottom["club_id"].tolist())
    relegated_ids -= RELEG_MANUAL_EXCLUDE  # drop sides that finished bottom-3 but survived the playoff
    # (B) SOFT 'lower-table' gradient for every OTHER league: relegation rules vary (and some
    # leagues have none), so we don't claim relegation there — just a mild soft-seller proxy
    # from finishing low. Uses the avg-position percentile, ramped over the bottom quartile,
    # honoured only for a recent (last-2-season) finish.
    pos_pct = csf.groupby(["competition_id", "season"])["avg_league_position"].rank(pct=True)
    csf["lower_table"] = ((pos_pct - 0.75) / 0.25).clip(0, 1)
    latest_cs = csf.sort_values("season").drop_duplicates("club_id", keep="last")
    latest_cs = latest_cs[latest_cs["season"] >= CURRENT_SEASON - 1]
    lower = latest_cs.set_index("club_id")["lower_table"]

    in_top5 = p["league"].isin(TOP5_LEAGUES)
    p["relegated"] = p["current_club_id"].isin(relegated_ids).astype(float)
    soft = p["current_club_id"].map(lower).fillna(0.0)
    # pressure = 1.0 for an actually-relegated top-5 club; 0 for a top-5 side that stayed up
    # (finished safe → no discount); the soft lower-table gradient for non-top-5 clubs.
    p["releg_pressure"] = 0.0
    p.loc[~in_top5, "releg_pressure"] = soft[~in_top5]
    p.loc[p["relegated"] > 0, "releg_pressure"] = 1.0
    # selling-club size percentile (by total squad value) — scales fire-sale intensity.
    _sv = p.groupby("current_club_id")["market_value_in_eur"].sum()
    p["seller_size"] = p["current_club_id"].map(_sv.rank(pct=True)).fillna(0.5)

    # continental (UCL/UEL) experience -> proven-against-elite bonus. Trailing
    # exposure: last-3-season continental minutes, capped so a deep run maxes it.
    ce = pd.read_csv(HERE / "continental_experience.csv").sort_values("season_start")
    ce3 = ce.groupby("player_id").tail(3).groupby("player_id")["cont_minutes"].sum()
    p["euro_exp"] = (p["player_id"].map(ce3) / CONT_MINUTES_FULL).clip(0, 1).fillna(0)

    needs = pd.read_csv(HERE / "squad_needs.csv")
    ts = pd.read_csv(HERE / "team_style.csv").sort_values("season").drop_duplicates("club_id", keep="last")
    # cross-club standardised tempo/openness (goals for+against) and forward-count,
    # the two raw team_style fields the multi-axis style fit needs as z-scores.
    def _zc(s):
        s = pd.to_numeric(s, errors="coerce")
        return (s - s.mean()) / s.std() if s.std(skipna=True) else s * 0.0
    gf = pd.to_numeric(ts.get("goals_for_pg", 0), errors="coerce").fillna(0)
    ga = pd.to_numeric(ts.get("goals_against_pg", 0), errors="coerce").fillna(0)
    ts["openness_z"] = _zc(gf + ga)
    ts["nfwd_z"] = _zc(ts.get("n_fwd", 0))
    rivalries = fe.resolve_rivalries(verbose=False)
    # premium fee predictor (fee deviates from MV); None => fee = MV fallback
    premium = pm.get_predictor()
    # resale predictor (validated 3y forward MV-growth model); None => age-curve resale
    resale = rm.get_resale_predictor()
    return (p, clubs.set_index("club_id"), needs, ts.set_index("club_id"), cmap, rivalries,
            club_fee_budgets(), on_loan_players(), premium, resale)


def recommend(club_id, p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan,
              premium=None, resale=None, preset="balanced", top_n=3, positions=None):
    if club_id not in clubs.index:
        return None
    w = resolve_weights(preset)
    squad = p[p["current_club_id"] == club_id]
    club_league = cmap.loc[club_id, "domestic_competition_id"]
    club_country = cmap.loc[club_id, "country_name"]
    squad_value = squad["market_value_in_eur"].sum()
    fee_budget = fee_budgets.get(club_id, 5e6)        # realistic single-deal fee ceiling
    # club size as a squad-value percentile across all clubs (0..1, 1 = most stacked
    # squad). Used in trader mode to route each tier of young player to the right tier
    # of club: a stacked squad gets the already-broken-out talent (it won't blood a raw
    # project), a small club gets the cheap high-upside prospect who'll actually get the
    # minutes he needs to grow into his value.
    _squad_vals = p.groupby("current_club_id")["market_value_in_eur"].sum()
    club_size = float(_squad_vals.rank(pct=True).get(club_id, 0.5))
    n_hg = int((squad["country_of_citizenship"] == club_country).sum())
    hg_need = n_hg < HOMEGROWN_QUOTA
    rival_ids = {next(iter(pair - {club_id})) for pair in rivalries if club_id in pair}
    style_row = ts.loc[club_id] if club_id in ts.index else pd.Series(dtype=float)
    # play-style data only exists for top-5-league clubs. For a buyer outside the Big 5
    # style_fit is a flat 0.5 for every candidate — a dead constant that just burns weight
    # without discriminating. Redistribute that weight onto the axes that DO vary, so a
    # non-Big-5 buyer scores on real signals; a Big-5 buyer keeps a live style signal and
    # customises by play-style.
    if len(style_row) == 0 and w.get("style", 0) > 0:
        w = dict(w)
        sw, others = w["style"], sum(v for k, v in w.items() if k != "style")
        if others > 0:
            for k in list(w):
                if k != "style":
                    w[k] += sw * w[k] / others
        w["style"] = 0.0

    auto = needs[(needs.club_id == club_id) & (needs.need_score >= 1)]
    if positions:                              # user asked for specific position(s)
        alln = needs[needs.club_id == club_id]
        rows = []
        for grp in positions:
            r = alln[alln.pos_group == grp]
            rows.append(r.iloc[0] if len(r) else pd.Series(
                {"pos_group": grp, "need_score": 1, "depth_gap": 0, "ageing": 0,
                 "quality_gap": 0, "injury_gap": 0, "relative_gap": 0, "perf_gap": 0}))
        cn = pd.DataFrame(rows)
        requested = set(positions) - set(auto["pos_group"])
    else:
        cn, requested = auto, set()

    out = {"club": clubs.loc[club_id, "name"], "league": club_league, "country": club_country,
           "squad_value": squad_value, "budget": fee_budget, "hg_need": hg_need, "preset": preset,
           "needs": dict(zip(cn.pos_group, cn.need_score)), "recs": {}, "reasons": {}}

    for _, nr in cn.sort_values("need_score", ascending=False).iterrows():
        grp = nr.pos_group
        flags = [f for f, k in [("under-perf", "perf_gap"), ("depth", "depth_gap"),
                 ("ageing", "ageing"), ("quality", "quality_gap"), ("injury", "injury_gap"),
                 ("rel-weak", "relative_gap")] if nr.get(k, 0) == 1]
        out["reasons"][grp] = flags or (["requested"] if grp in requested else ["need"])
        injury_need = nr.get("injury_gap", 0) == 1
        # loose MV pre-filter: a player can be priced as low as FEE_MV_LO×MV, so
        # keep anyone whose MV could still land under the ceiling, then gate on the
        # PREDICTED FEE below.
        mv_ceiling = fee_budget / pm.FEE_MV_LO
        c = p[(p.pos_group == grp) & (p.current_club_id != club_id)
              & ~p.league.isin(SANCTIONED_LEAGUES) & ~p.current_club_id.isin(rival_ids)
              & ~p.player_id.isin(on_loan)                          # loan filter
              & (p.market_value_in_eur <= mv_ceiling)].copy()
        if c.empty:
            continue
        # fee estimate: premium model (fee deviates from MV with player/club
        # context) or MV fallback. Gate candidates on the predicted FEE, not MV.
        if premium is not None:
            c["fee_est"] = premium.predict_fee(c["player_id"].values, club_id,
                                               c["market_value_in_eur"].values)
        else:
            c["fee_est"] = c["market_value_in_eur"].values
        # relegation fee discount: a just-relegated club is a soft seller, so shave its
        # players' estimated fee BEFORE the gate (so the haircut can pull a borderline
        # target under the ceiling). Flows into est_cost, which is derived from fee_est.
        releg_disc = RELEG_FEE_DISCOUNT_TRADER if preset == "trader" else RELEG_FEE_DISCOUNT
        size_scale = RELEG_SIZE_FLOOR + (1 - RELEG_SIZE_FLOOR) * c["seller_size"].fillna(0.5)
        c["fee_est"] = c["fee_est"] * (1 - releg_disc * c["releg_pressure"].fillna(0) * size_scale)
        c = c[c["fee_est"] <= fee_budget].copy()                    # single-deal fee ceiling
        if c.empty:
            continue
        c["est_cost"] = [sf.total_cost(fee, mv, club_league, 4)
                         for fee, mv in zip(c["fee_est"], c["market_value_in_eur"])]
        peak_mid = PEAK_HI[grp] - 3
        c["quality"] = c["market_value_in_eur"].rank(pct=True)
        # resale upside: the validated 3y forward MV-growth model (resale_model.py),
        # tempered by age-curve & injury priors and mapped to [0,1]. Falls back to a
        # simple youth/age curve where the model is unavailable or a player isn't
        # covered, so every candidate always has a resale score.
        age_curve = ((PEAK_HI[grp] + 2 - c["age"]) / 10).clip(0, 1)
        if resale is not None:
            mult = pd.Series(
                resale.resale_multiple(c["player_id"].values,
                                       youth_lift_scale=YOUTH_LIFT_SCALE.get(preset, 1.0)),
                index=c.index)
            # [0,1] resale score (same mapping predict_resale uses): 0.6×→0, 1.8×→1.
            model_resale = ((mult - rm.RESALE_MULT_LO)
                            / (rm.RESALE_MULT_HI - rm.RESALE_MULT_LO)).clip(0, 1)
            c["resale"] = model_resale.fillna(age_curve)
            # convex-upside magnitude: how far PAST 1.0× (real appreciation) the multiple
            # reaches, normalised to the score's top. The trader tilt rewards this rather
            # than the flatter resale score, so multiplicative headroom beats "holds value".
            c["resale_upside"] = (((mult - 1.0) / (rm.RESALE_MULT_HI - 1.0))
                                  .clip(0, 1)).fillna(age_curve)
        else:
            c["resale"] = age_curve
            c["resale_upside"] = age_curve
        c["prime"] = (1 - (c["age"] - peak_mid).abs() / 8).clip(0, 1)
        c["proven"] = (c["availability"].fillna(0.6) * c["prime"]).clip(0, 1)   # plays a lot AND in prime
        c["style"] = sf.style_fit(c, style_row)   # multi-axis profile↔club emphasis fit
        c["hg"] = ((c["country_of_citizenship"] == club_country) & hg_need).astype(float)
        c["score"] = (w["quality"] * c["quality"] + w["proven"] * c["proven"] + w["resale"] * c["resale"]
                      + w["style"] * c["style"] + w["need"] * min(nr.need_score / 6, 1.0) + w["hg"] * c["hg"])
        # multi-metric position-quality bonus: blends goals/assists, shot threat,
        # ball-winning and crossing per position (so a ball-winning CB who also
        # scores, or a crossing full-back, gets credit). Only above-average
        # (z>0) players get a boost; missing data => 0, never a penalty.
        skill = c["skill_comp"]
        c["skill"] = (skill.clip(lower=0) / 2.5).clip(0, 1).fillna(0)
        # league-aware skill: scale the bonus by league quality (0.6..1.0) so the
        # same standout counts for more in a stronger league. Plus a continental-
        # experience bonus (proven against elite opposition). Both are additive and
        # bounded, so non-standout / weak-league / no-Europe players just stay lower.
        league_factor = 0.60 + 0.40 * c["league_q"]
        c["score"] = c["score"] + SKILL_BONUS_W * c["skill"] * league_factor
        c["score"] = c["score"] + EURO_BONUS_W * c["euro_exp"]
        # same-league familiarity: already proven in the buyer's league → less adjustment risk.
        # Small, additive, preset-agnostic — a tiebreaker, not a leg-up over a clearly better
        # foreign player. (Own-club and direct-rival players are already filtered out above.)
        c["same_league"] = (c["league"] == club_league).astype(float)
        c["score"] = c["score"] + SAME_LEAGUE_W * c["same_league"]
        # relegation signability bonus: a soft-seller club's player is more attainable, so
        # lift him a touch in the ranking (additive, ∝ relegation pressure). Stronger in
        # trader, where attainability/value is the whole point.
        releg_bonus = RELEG_BONUS_W_TRADER if preset == "trader" else RELEG_BONUS_W
        c["score"] = c["score"] + releg_bonus * c["releg_pressure"].fillna(0)
        if injury_need:                       # an injury-prone slot wants durable players
            c["score"] = c["score"] + 0.10 * c["availability"].fillna(0.6)
        # youth credit (1 at/under YOUTH_FULL_AGE → 0 at YOUTH_ZERO_AGE), used by the
        # trader develop-&-flip tilt and the club-size-aware tier routing below.
        c["youth"] = ((YOUTH_ZERO_AGE - c["age"]) / (YOUTH_ZERO_AGE - YOUTH_FULL_AGE)).clip(0, 1)
        if preset == "trader":
            # at a stacked squad, reward the already-BROKEN-OUT young talent so he outranks a
            # raw project — big clubs buy established youth, not gambles. The signal is
            # youth × availability(now plays) × output(good numbers), NOT `proven`: proven =
            # availability × prime, whose prime factor is low for teenagers, so it would reward
            # prime-AGE veterans instead of the broken-out kid this boost is meant to surface.
            c["breakout"] = (c["youth"] * c["availability"].fillna(0.6) * c["skill"]).clip(0, 1)
            c["score"] = c["score"] + PROVEN_SIZE_W * club_size * c["breakout"]
            # convex youth-upside tilt: reward YOUNG × appreciation MAGNITUDE (asymmetric
            # payoff — capped downside, fat upside). Gentle (YOUTH_FLIP_W) so it nudges, not dominates.
            c["youth_flip"] = c["youth"] * c["resale_upside"]
            c["score"] = c["score"] + YOUTH_FLIP_W * c["youth_flip"]
        # tier proportionality: down-rank candidates whose value is far below what the club
        # actually spends, scaled to THIS club's fee budget. Soft (floored). In TRADER it is
        # CLUB-SIZE-AWARE — encoding that young players need minutes to grow into their value:
        #   • youth forgiveness is granted ∝ (1 − club_size): only smaller clubs excuse a cheap
        #     prospect's low value, because that's where he'll actually play and develop. A
        #     stacked squad gets no such excuse — the raw kid would rot in the U23s.
        #   • the penalty floor deepens with club_size (TIER_SIZE_BITE), so a cheap/unproven
        #     mismatch is pushed down harder at a big club than at a small one.
        # Result: raw high-upside prospects → small clubs, broken-out talents → big clubs.
        c["tier_fit"] = (c["market_value_in_eur"] / fee_budget / TIER_REF).clip(0, 1)
        tier_eff = c["tier_fit"]
        floor = TIER_FLOOR
        if preset == "trader":
            forgive = c["youth"] * (1 - club_size)
            tier_eff = (c["tier_fit"] + forgive * (1 - c["tier_fit"])).clip(0, 1)
            floor = max(TIER_FLOOR - TIER_SIZE_BITE * club_size, 0.10)
        c["score"] = c["score"] * (floor + (1 - floor) * tier_eff)
        out["recs"][grp] = c.sort_values("score", ascending=False).head(top_n)
    return out


def print_recs(out):
    if out is None:
        print("club not found"); return
    print(f"\n{'='*74}")
    print(f"{out['club']}  [{out['league']}]   squad €{out['squad_value']/1e6:,.0f}M  ·  "
          f"max fee ≈€{out['budget']/1e6:,.0f}M  ·  mode: {out['preset']}"
          + ("  ·  homegrown-short" if out['hg_need'] else ""))
    needs_str = ", ".join(f"{k}×{int(v)}" for k, v in out["needs"].items()) or "none flagged"
    print(f"Needs: {needs_str}")
    print("  (fee = MV adjusted for age & contract, gated to the max single fee above; "
          "all-in = fee + ~4yr wages)")
    for grp, recs in out["recs"].items():
        why = ", ".join(out["reasons"].get(grp, [])) or "need"
        print(f"  {grp}  ({why})")
        for _, r in recs.iterrows():
            tags = []
            if r.hg > 0: tags.append("homegrown")
            if r.age <= 22: tags.append("young")
            if r.get("availability", 0) >= 0.85 and r.age >= 24: tags.append("durable")
            if r.get("skill", 0) >= 0.5:
                # descriptive skill tag: label the player by the axis he actually dominates,
                # not just his position bucket. prof_* are per-axis z-scores (within league×pos);
                # pick the strongest AVAILABLE axis. Non-Big-5 players only carry prof_attack, so
                # they fall back to the position-bucket default. Display-only — no scoring effect.
                axis_label = {"attack": "finisher", "threat": "shot threat",
                              "ballwin": "ball-winner", "cross": "crosser"}
                prof = {a: r.get(f"prof_{a}") for a in axis_label
                        if pd.notna(r.get(f"prof_{a}"))}
                non_attack = {a: v for a, v in prof.items() if a != "attack"}
                if non_attack:
                    dom = max(prof, key=prof.get)
                    tags.append(axis_label[dom])
                else:
                    tags.append("ball-winner" if r.pos_group in DEF_GROUPS else "finisher")
            if r.get("euro_exp", 0) >= EURO_MIN_FOR_TAG: tags.append("continental")
            if r.get("same_league", 0) > 0: tags.append("same-league")
            if r.get("relegated", 0) > 0: tags.append("relegated")
            elif r.get("releg_pressure", 0) >= RELEG_TAG_MIN: tags.append("lower-table")
            tagstr = ("  [" + ", ".join(tags) + "]") if tags else ""
            fee = r.get("fee_est", r.market_value_in_eur)
            print(f"     {r['name'][:23]:23} {r.age:>4.0f}y  {str(r.club_name)[:20]:20} "
                  f"€{fee/1e6:>5.1f}M fee (€{r.market_value_in_eur/1e6:.0f}M MV) / "
                  f"€{r.est_cost/1e6:>5.1f}M all-in   score {r.score:.2f}{tagstr}")


def find_club(clubs, p, query):
    """Resolve a club-name substring to a club_id; on multiple matches pick the one
    with the most-valuable current squad (the 'main' club). Returns (id, other_names)."""
    hits = clubs[clubs.name.str.contains(query, na=False, case=False)]
    if hits.empty:
        return None, []
    if len(hits) == 1:
        return hits.index[0], []
    sv = p.groupby("current_club_id")["market_value_in_eur"].sum()
    ranked = hits.assign(_sv=[sv.get(i, 0) for i in hits.index]).sort_values("_sv", ascending=False)
    return ranked.index[0], ranked["name"].tolist()[1:5]


def run_demo(args):
    p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan, premium, resale = load()
    for nm in ["Manchester United", "Real Madrid", "The Celtic", "Galatasaray",
               "Sporting Clube de Braga", "Bologna"]:
        hit = clubs[clubs.name.str.contains(nm, na=False, case=False)]
        if len(hit):
            print_recs(recommend(hit.index[0], p, clubs, needs, ts, cmap, rivalries,
                                 fee_budgets, on_loan, premium, resale))
    hit = clubs[clubs.name.str.contains("Manchester United", na=False)]
    if len(hit):
        print("\n\n### SAME CLUB, DIFFERENT INTENT (preset contrast) ###")
        for preset in ("title_challenger", "trader"):
            print_recs(recommend(hit.index[0], p, clubs, needs, ts, cmap, rivalries,
                                 fee_budgets, on_loan, premium, resale, preset=preset))


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Transfer recommendations for a club.",
        epilog='examples:\n  python recommendation_engine.py --club "Tottenham"\n'
               '  python recommendation_engine.py --club "Arsenal" --position LW --preset title_challenger\n'
               '  python recommendation_engine.py --list manchester',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--club", help="club name (substring, case-insensitive)")
    ap.add_argument("--position", help="restrict to one group: GK CB LB RB DM CM AM LW RW ST")
    ap.add_argument("--preset", default="balanced", choices=available_presets(),
                    help="club intent (default: balanced; 'learned' = guardrailed fit on outcomes)")
    ap.add_argument("--top", type=int, default=3, help="recommendations per position (default: 3)")
    ap.add_argument("--list", dest="list_q", help="just list club names matching a substring")
    ap.add_argument("--demo", action="store_true", help="run the built-in sample clubs")
    args = ap.parse_args()

    if args.demo or (not args.club and not args.list_q):
        if not args.demo:
            print('Tip: python recommendation_engine.py --club "Tottenham" [--position W] '
                  '[--preset balanced|title_challenger|trader] [--top 5]\n'
                  'Running the demo set instead...\n')
        run_demo(args)
        return

    p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan, premium, resale = load()

    if args.list_q:
        m = sorted(clubs[clubs.name.str.contains(args.list_q, na=False, case=False)]["name"].tolist())
        print("\n".join(m) if m else f"no clubs match '{args.list_q}'")
        return

    cid, others = find_club(clubs, p, args.club)
    if cid is None:
        print(f"No club matching '{args.club}'. Try: python recommendation_engine.py --list {args.club}")
        return
    if others:
        print(f"(multiple matched — using '{clubs.loc[cid, 'name']}'; others: {', '.join(others)})")
    pos = [args.position.upper()] if args.position else None
    if pos and pos[0] not in PEAK_HI:
        print(f"position must be one of: {' '.join(PEAK_HI)}")
        return
    print_recs(recommend(cid, p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan,
                         premium, resale, preset=args.preset, top_n=args.top, positions=pos))


if __name__ == "__main__":
    main()
