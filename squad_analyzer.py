"""
Phase 9 — Squad Need Analyser (9.1 gap detection + homegrown-quota need)
=======================================================================
Answers "what does this squad need?" — objective gaps only. (Player-specific
attractiveness like European experience or agent relationship is NOT a squad
need; it belongs in the Phase 12 recommendation scoring.)

Per (club, position group) it scores need 0–3 from three gaps:
  depth_gap   : fewer than DEPTH_MIN players in the group
  ageing      : average age above AGE_OLD with no young backup
  quality_gap : group's median market value well below the league's median for
                that position (a sub-par starter level)
Plus a club-level HOMEGROWN-QUOTA need: too few homegrown-eligible players
(citizenship == club's country) to satisfy registration rules.

Quality uses market value as the proxy (no wage data exists; see resale/baseline).
"current squad" = players whose last_season is recent and who have a club + MV.

Output: squad_needs.csv (club × position group) + console summary for a sample club.
"""

import datetime as dt
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc
import player_quality as pq

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "squad_needs.csv"

# Wingers and fullbacks are split by side (L/R): a left-footed right winger or a
# natural right-back is not real cover for the opposite flank, so a club can be
# deep on one side and thin on the other (e.g. Arsenal: strong at RW, light at LW).
SUBPOS_TO_GROUP = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "LB", "Right-Back": "RB",
    "Defensive Midfield": "DM", "Central Midfield": "CM", "Attacking Midfield": "AM",
    "Left Winger": "LW", "Left Midfield": "LW", "Right Winger": "RW", "Right Midfield": "RW",
    "Centre-Forward": "ST", "Second Striker": "ST",
}
GROUPS = ["GK", "CB", "LB", "RB", "DM", "CM", "AM", "LW", "RW", "ST"]
# positions where goals/assists per 90 is a fair performance yardstick (broad data)
ATTACK_GROUPS = {"AM", "LW", "RW", "ST"}
# positions where ball-winning (tackles-won + interceptions) is the yardstick.
# Only the Big-5 clean file carries these, so the gap only fires for top-5 clubs
# (missing data => no flag, never a penalty).
DEF_GROUPS = {"CB", "LB", "RB", "DM", "CM"}
BIG5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}   # ball-winning coverage = these only
CLEAN_FILE = HERE / "unified_player_features_clean.csv"
CURRENT_SEASON = 2025
DEPTH_MIN = {"GK": 2, "CB": 3, "LB": 2, "RB": 2, "DM": 2, "CM": 2, "AM": 1, "LW": 2, "RW": 2, "ST": 2}
AGE_OLD = 29
QUALITY_RATIO_GAP = 0.75      # group median MV < 75% of league position median => quality gap
AVAIL_GAP = 0.60              # MV-weighted availability below this => injury/availability gap
REL_GAP = 0.70                # a club's weakest positions, < this share of the league benchmark for that position
PERF_GAP_PCT = 0.45           # best attacker at a position below this league percentile => performance gap
PERF_MIN_MINUTES = 900        # a player must have played ~10 full games to count as a starter
PERF_WEIGHT = 2               # under-performance counts double in need_score (performance is the priority signal)
HOMEGROWN_QUOTA = 8           # min homegrown-eligible in a registered squad


def load_current_squads() -> pd.DataFrame:
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "current_club_id", "sub_position", "date_of_birth",
                             "market_value_in_eur", "country_of_citizenship", "last_season"])
    p = p[(p["last_season"] >= CURRENT_SEASON) & p["current_club_id"].notna()
          & p["market_value_in_eur"].notna()].copy()
    p["pos_group"] = p["sub_position"].map(SUBPOS_TO_GROUP)
    p = p.dropna(subset=["pos_group"])
    dob = pd.to_datetime(p["date_of_birth"], errors="coerce")
    p["age"] = (pd.Timestamp(dt.date.today()) - dob).dt.days / 365.25

    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name", "domestic_competition_id"])
    comps = pd.read_csv(DATA_DIR / "competitions.csv", usecols=["competition_id", "country_name"])
    clubs = clubs.merge(comps, left_on="domestic_competition_id", right_on="competition_id", how="left")
    p = p.merge(clubs[["club_id", "name", "domestic_competition_id", "country_name"]],
                left_on="current_club_id", right_on="club_id", how="left")
    # availability (injury proxy): trailing-3-season mean minutes / a full season.
    # ga_p90 (goals+assists per 90, the performance yardstick) is a recency-weighted
    # blend over the player's recent seasons (newest dominant, available-seasons-only),
    # matching the Big-5 skill blend; n90_attack is the recency-discounted 90s behind it.
    b = pd.read_csv(HERE / "player_season_basic.csv").sort_values(["player_id", "season_start"])
    b["avg3"] = b.groupby("player_id")["pre_minutes"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    b["n90_season"] = b["pre_minutes"] / 90
    gablend = pq.recency_blend(b, "player_id", "season_start", ["ga_p90"], "n90_season",
                               out_n_col="n90_attack")
    blast = b.drop_duplicates("player_id", keep="last")
    p = p.merge(gablend[["player_id", "ga_p90", "n90_attack"]], on="player_id", how="left")
    p = p.merge(blast[["player_id", "avg3"]], on="player_id", how="left")
    p["availability"] = (p["avg3"] / 2700).clip(0, 1)

    # Big-5 per-90 skill rates (shots-on-target, ball-winning, crosses) feeding the
    # multi-metric position-quality composite. Recency-weighted blend over seasons.
    p = p.merge(pq.load_skill_metrics(), on="player_id", how="left")
    p["homegrown_eligible"] = (p["country_of_citizenship"] == p["country_name"]).astype(int)
    return p.dropna(subset=["domestic_competition_id"])


def main() -> None:
    p = load_current_squads()

    # league median MV per (competition, position group) = quality benchmark
    league_med = (p.groupby(["domestic_competition_id", "pos_group"])["market_value_in_eur"]
                    .median().rename("league_median_mv").reset_index())

    # PERFORMANCE benchmark: percentile within (league, position) of a MULTI-METRIC
    # position-quality composite among starter-level players. The composite blends
    # goals/assists, shot threat, ball-winning and crossing per position (partial
    # credit — a defender who also scores isn't judged on tackles alone). The
    # squad's BEST such player tells us whether the club already has someone
    # delivering there. Defensive roles are only evaluated when the player CURRENTLY
    # plays in a Big-5 league (where ball-winning is measured and the peer pool is
    # full); attacking roles use the broad goals/assists axis everywhere. Missing
    # data => no metric => no flag, never a penalty.
    p["quality_comp"] = pq.compute_quality(p, league_col="domestic_competition_id",
                                           pos_col="pos_group")
    eval_ok = (p["pos_group"].isin(ATTACK_GROUPS)
               | (p["pos_group"].isin(DEF_GROUPS) & p["domestic_competition_id"].isin(BIG5_LEAGUES)))
    p["perf_metric"] = p["quality_comp"].where(eval_ok)
    starters = p[(p["avg3"].fillna(0) >= PERF_MIN_MINUTES) & p["perf_metric"].notna()].copy()
    starters["perf_pct"] = (starters.groupby(["domestic_competition_id", "pos_group"])["perf_metric"]
                            .rank(pct=True))
    best_perf = (starters.groupby(["club_id", "pos_group"])["perf_pct"].max()
                 .rename("best_perf_pct").reset_index())

    p["mv_avail"] = p["market_value_in_eur"] * p["availability"].fillna(0.7)
    grp = (p.groupby(["club_id", "name", "domestic_competition_id", "pos_group"])
             .agg(n_players=("player_id", "size"), avg_age=("age", "mean"),
                  median_mv=("market_value_in_eur", "median"), min_age=("age", "min"),
                  sum_mv=("market_value_in_eur", "sum"), sum_mv_avail=("mv_avail", "sum")).reset_index())
    grp = grp.merge(league_med, on=["domestic_competition_id", "pos_group"], how="left")
    grp = grp.merge(best_perf, on=["club_id", "pos_group"], how="left")
    grp["avail_w"] = (grp["sum_mv_avail"] / grp["sum_mv"]).round(2)          # MV-weighted availability

    # relative weakness is now POSITION-NORMALISED: each slot is compared to the
    # league benchmark for THAT position, then ranked within the club. This stops
    # goalkeepers (always cheaper than outfield stars) from looking weak by default.
    grp["pos_norm"] = grp["median_mv"] / grp["league_median_mv"]
    grp["rel_rank"] = grp.groupby("club_id")["pos_norm"].rank(method="first")    # 1 = club's weakest vs peers

    # n==0 groups never appear (formation-aware: a system without a #10 isn't a gap)
    grp["depth_gap"] = ((grp["n_players"] >= 1) & (grp["n_players"] < grp["pos_group"].map(DEPTH_MIN))).astype(int)
    grp["ageing"] = ((grp["avg_age"] > AGE_OLD) & (grp["min_age"] > 24)).astype(int)
    grp["quality_gap"] = (grp["median_mv"] < QUALITY_RATIO_GAP * grp["league_median_mv"]).astype(int)
    grp["injury_gap"] = ((grp["avail_w"] < AVAIL_GAP) & (grp["n_players"] >= 1)).astype(int)
    grp["relative_gap"] = ((grp["rel_rank"] <= 2) & (grp["pos_norm"] < REL_GAP)).astype(int)
    # performance gap: an occupied attacking OR defensive slot whose best minutes-
    # qualified starter ranks below the league percentile cut. Missing perf (no
    # qualified starter / no data coverage, e.g. defenders outside the Big-5) is NOT
    # treated as under-performance — that would punish data gaps.
    is_perf_pos = grp["pos_group"].isin(ATTACK_GROUPS | DEF_GROUPS) & (grp["n_players"] >= 1)
    grp["perf_gap"] = (is_perf_pos & (grp["best_perf_pct"] < PERF_GAP_PCT)).astype(int)
    grp["need_score"] = (grp[["depth_gap", "ageing", "quality_gap", "injury_gap", "relative_gap"]].sum(axis=1)
                         + PERF_WEIGHT * grp["perf_gap"])
    grp["avg_age"] = grp["avg_age"].round(1)
    grp["best_perf_pct"] = grp["best_perf_pct"].round(2)

    # club-level homegrown-quota need
    hg = (p.groupby(["club_id", "name"])["homegrown_eligible"].sum().rename("n_homegrown").reset_index())
    hg["homegrown_need"] = (hg["n_homegrown"] < HOMEGROWN_QUOTA).astype(int)

    out = grp[["club_id", "name", "domestic_competition_id", "pos_group", "n_players", "avg_age",
               "median_mv", "league_median_mv", "avail_w", "best_perf_pct", "depth_gap", "ageing",
               "quality_gap", "injury_gap", "relative_gap", "perf_gap", "need_score"]]
    out.to_csv(OUT_PATH, index=False)

    print(f"clubs analysed: {grp.club_id.nunique():,} | club-position rows: {len(grp):,}")
    print(f"homegrown-quota need: {hg.homegrown_need.mean():.0%} of clubs below {HOMEGROWN_QUOTA}")
    print("\nneed_score distribution:", grp.need_score.value_counts().sort_index().to_dict())

    # sample club readout (pick a well-known Big-5 club present in the data)
    sample = grp[grp.name.str.contains("Tottenham|Manchester United|Milan|Juventus|Barcelona", na=False)]
    if len(sample):
        cid = sample.club_id.iloc[0]; cname = sample.name.iloc[0]
        print(f"\n=== sample squad needs: {cname} ===")
        s = grp[grp.club_id == cid].set_index("pos_group").reindex(GROUPS)
        for g, r in s.iterrows():
            if pd.isna(r["n_players"]):
                print(f"  {g:3} no players (depth gap)"); continue
            flags = [f for f, k in [("depth", "depth_gap"), ("ageing", "ageing"), ("quality", "quality_gap"),
                                    ("injury", "injury_gap"), ("rel-weak", "relative_gap"),
                                    ("under-perf", "perf_gap")] if r[k] == 1]
            perf = "n/a" if pd.isna(r.best_perf_pct) else f"{r.best_perf_pct:.2f}"
            print(f"  {g:3} n={int(r.n_players)} age={r.avg_age:.0f} medMV=€{r.median_mv/1e6:.0f}M "
                  f"avail={r.avail_w:.2f} perf={perf}  need={int(r.need_score)} {flags}")
        hgr = hg[hg.club_id == cid].iloc[0]
        print(f"  homegrown: {int(hgr.n_homegrown)} eligible -> need={'YES' if hgr.homegrown_need else 'no'}")
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
