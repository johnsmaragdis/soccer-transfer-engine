# Football Recruitment AI — System Overview & Run Order

A transfer-recommendation system: given a club, it identifies squad needs and
recommends realistic, affordable signings likely to fit, perform, and hold or
grow their value. Built on Transfermarkt CSVs (dcaribou "Player Scores"), FBref
stats (Big 5, via the pipeline), and StatsBomb open data.

See `Football_AI_Roadmap.md` for the full design rationale. This file is the
practical "what to run, in what order, and why."

---

## Data inputs

Place the dcaribou Transfermarkt CSVs in `transfermarkt_data/`
(`transfers.csv`, `player_valuations.csv`, `appearances.csv`, `players.csv`,
`clubs.csv`, `competitions.csv`, `games.csv`, `club_games.csv`). FBref and
StatsBomb are pulled live by the pipeline. An input-size guard in
`target_construction.py` aborts if a dataset swap looks smaller/older than the
last good run (`.data_manifest.json`).

## Dependencies

```
pip install pandas numpy scikit-learn lightgbm shap statsbombpy rapidfuzz soccerdata
# macOS + LightGBM: brew install libomp   (else the sklearn HGBR fallback is used)
```

---

## Run order

Run from the project directory. Scripts that scrape/fit (FBref, StatsBomb,
LightGBM) must run locally with network/those libraries; the rest are pure pandas.

### Stage 1 — Data & cleaning
1. `python football_pipeline.py`   → `unified_player_features.csv`
   (FBref Big-5 scrape + StatsBomb + Transfermarkt feature engineering). Slow; scrapes the web.
2. `python data_cleaning.py`       → `unified_player_features_clean.csv` + `missing_value_report.csv`
   (Phase 1: pivot, min-minutes filter, log/outlier capping, lookahead guard, drop dead cols, `has_statsbomb_data` flag).

### Stage 2 — Target labels  (Phase 2)
3. `python target_construction.py` → `transfer_targets.csv`, `resale_targets.csv`
   (loan/permanent split, minutes+MV success label, inflation-adjusted resale label, time split; runs the input guard).

### Stage 3 — Features  (Phase 3 + extras)
4. `python player_season_basic.py` → `player_season_basic.csv`   (broad per-90 basics, all top flights — coverage expansion)
5. `python feature_engineering.py` → `phase3_wave1_features.csv`  (homegrown, rival, contract interactions)
6. `python league_normalization.py`→ `league_conversion_factors.csv` (3.5 cross-league factors, shrunk)
7. `python club_strength.py`       → `club_strength.csv`          (PPG, goal diff, cross-league strength)
8. `python team_style.py`          → `team_style.csv`            (3.6 attack/defense/dominance + formation)
9. `python international_strength.py`→ `international_strength.csv` (Elo-weighted caps; needs `national_team_elo.csv`, else MV-proxy)
10. `python agent_strength.py`     → `agent_strength.csv`         (agent clout from roster value)
11. `python market_context_features.py` → `club_spending.csv`, `continental_experience.csv`
12. `python trajectory_features.py`→ `trajectory_features.csv`    (6.3 MV/form trajectory)
13. `python advanced_trajectory.py`→ `advanced_trajectory.csv`    (Big-5 position-specific advanced trajectory)
14. `python performance_label.py`  → `performance_targets.csv`    (position-normalized performance label; uses 3.5 factors)
    - 3.4 tournament premium: first `python extract_tournament_appearances.py` → `tournament_appearances.csv`,
      then `python tournament_premium.py` → `tournament_premium.csv`.

### Stage 4 — Models  (need scikit-learn / LightGBM)
15. `python baseline_fee_model.py` → fee + premium models (Phase 5). Two targets:
    `log(fee)` (accurate budget estimate) and `log(fee) − log(MV)` (the over/under-value premium).
16. `python validate_baseline.py`  → QA pass (leakage, overfit, calibration, seed stability).
17. `python resale_predictor.py`   → 3-year forward MV-growth model + age-curve & injury discounts (Phase 10).
18. `python position_models.py`    → Phase 7 diagnostic (global vs position-specific; per-position fee drivers).

### Stage 5 — Recommendation  (Phase 9 + 12)
19. `python squad_analyzer.py`     → `squad_needs.csv` (gap detection: under-performance (multi-metric position-quality composite from `player_quality.py`, weighted ×2), depth, ageing, quality, injury, relative-weakness + homegrown. Positions are side- and role-split: GK CB LB RB DM CM AM LW RW ST).
20. `python recommendation_engine.py` → ranked transfer recommendations.
    Helpers: `squad_fit.py` (style match + wage-proxy budget), `player_quality.py`
    (shared multi-metric position-quality composite, used here and by the analyzer),
    `premium_model.py` (the fee estimate = MV × exp(predicted premium); trains a focused
    premium model on first run, caches to `premium_model.joblib`, falls back to fee = MV
    without scikit-learn/LightGBM), `resale_model.py` (the `resale` score = the validated
    3-yr forward MV-growth model applied to current players; trains a focused model on first
    run, caches to `resale_model.joblib`, falls back to the age curve without scikit-learn/
    LightGBM), `learned_weights.py` (the opt-in `learned` preset — a guardrailed fit of
    the quality/proven/resale weights on transfer outcomes; caches to
    `learned_weights.json`, falls back to the `balanced` hand weights). **Usage:**
    ```
    python recommendation_engine.py --club "Tottenham"                       # all needs
    python recommendation_engine.py --club "Arsenal" --position LW           # one (side-specific) position
    python recommendation_engine.py --club "Celtic" --preset trader --top 5  # intent + depth
    python recommendation_engine.py --list manchester                        # find exact club names
    python recommendation_engine.py --demo                                   # built-in sample clubs
    ```
    `--position`: GK CB LB RB DM CM AM LW RW ST · `--preset`: balanced | title_challenger | trader | learned · `--top`: N per position.

    **GUI alternative:** `app.py` is a Streamlit front-end over the same engine —
    pick a club, optional position(s), intent preset and count from the sidebar
    and get sortable result tables. No model fit; reads the same CSVs.
    ```
    pip install streamlit
    streamlit run app.py        # opens in your browser
    ```

---

## The models / outputs

- **Fee model** — predicts transfer fee; market-value-dominated, R²≈0.84, calibrated
  (Duan smearing), no leakage, generalizes forward in time. The budget/quality estimate.
- **Fee estimate in the recommender** (`premium_model.py`) — by DEFAULT a transparent
  rule set: `fee = MV × age_factor × contract_factor`. `age_factor` is a youth premium
  of 1.50× for prospects ≤20 (raised from 1.40× to track today's inflated fees — e.g.
  Anthony Gordon's ~€80M move sat well above his MV), a straight line down to 1.0× at the prime age (27), then a
  gentle decline to a 0.70× floor for ageing players; `contract_factor` discounts a
  running-down deal (≤6mo 0.60×, ≤12mo 0.75×, ≤18mo 0.90×). So a 19-year-old prices above
  MV and an ageing/expiring player below, with the curve fully visible (`python
  premium_model.py` prints it). We default to the rules because we don't yet have enough
  clean deal-level data for the learned model to reliably beat them.
- **Premium model (learned, opt-in)** — predicts fee *over/under* market value via
  LightGBM/sklearn; reveals what makes clubs overpay (age/youth-trajectory, buying league,
  club spending mode), `fee = MV × exp(predicted log-premium)` (Duan-smeared). Selectable
  with `pm.get_predictor("model")`; not the default.
- **Resale predictor** — 3-year forward MV growth (R²≈0.43); validated against realized
  resale ROI (low→high predicted = −39%→+109% actual). The appreciation signal.
- **Resale score in the recommender** (`resale_model.py`) — this model wired in live: for
  each candidate, `resale_multiple = exp(predicted 3y log-growth) × age_curve_factor ×
  injury_factor`, mapped to a 0–1 score (≈0.6× → 0, 1.8× → 1). It trains a *focused*
  forward-growth model on the same reconstructable feature subset the premium model uses
  (so any current player can be scored), caches to `resale_model.joblib`, and falls back to
  the previous youth/age curve where the model or a player's features are unavailable. This
  is the signal the `trader` preset leans on most (resale weight 0.40).
- **Age-capped appreciation safeguard** (`_appreciation_ceiling`, `resale_model.py`) — mirrors
  the success-predictor guardrail: the forward-growth model can occasionally project a large
  rise for an already-old player (the 31 y/o Milinković-Savić the trader kept surfacing), which
  is empirically near-impossible. So the projected `resale_multiple` is capped at an
  age-declining ceiling set to the *realized* p90 MV-multiple per age band (from ~648k
  `player_valuations.csv` rows): 28-30→1.40, 30-32→1.00, 32-34→0.75. The cap is a ceiling
  (never a floor), is +∞ below age 28, and — because the score mapping tops out at 1.8× — only
  changes a score once it drops under 1.8× (≈age 28+). Net effect: a 31 y/o the model wanted at
  1.6× is pulled to 1.0× (score 0.83→0.33, the "holds value" tier), while every player 27 and
  under is untouched.
- **Youth appreciation lift** (`_youth_resale_lift`, `resale_model.py`, ALL presets) — the
  mirror of the cap on the young end. The forward-growth model's age prior is flat at 1.0
  below the position peak, so it fails to encode that youth is the single strongest resale
  signal. Realized 3-year MV-multiples by age (~648k `player_valuations.csv` rows) are steeply
  youth-skewed — 15-20→4.0×, 20-22→2.0×, 24-26→1.1×, 26-28→0.8×, and **79% of 17-21yos turn a
  resale profit vs 39% of 25-28yos** — and the edge holds even for *expensive* prospects
  (€1M-tier 17-21yos still appreciate, just less than cheaper ones). So a gentle age-graduated
  multiplicative lift (≥1.0, ~1.0 from the mid-20s rising to ~1.9 for teenagers) re-injects the
  ordering the flat prior erased. It's deliberately compressed vs the raw realized ratio (~5×)
  because the model output and the 1.8× score saturation already capture much of the youth
  multiple. Applies in every preset (it's a property of resale, not of intent), but is scaled
  per preset via `YOUTH_LIFT_SCALE` — `title_challenger` gets a gentler ×0.5 lift since it
  leans on proven prime quality over resale; the rest get the full lift.
- **Trader develop-&-flip tilt** (trader preset only) — restores the wonderkids
  (Mbaye/Satpayev/Hall-type prospects) the trader had drifted away from: a **convex** bonus,
  `YOUTH_FLIP_W` (0.15) × youth × `resale_upside` (how far the multiple reaches PAST 1.0× real
  appreciation, not the flatter 0–1 score), rewarding the asymmetric young-bet payoff (capped
  downside, fat upside: realized 17-21yo mean return +8×, median +1.75×). Deliberately gentle
  so it nudges rather than dominates.
- **Club-size-aware tier routing** (trader preset only) — encodes that *young players need
  minutes to grow into their value*, so a prospect should go to a club where he'll actually
  play. A `club_size` scalar (squad-value percentile, 0–1) routes three tiers of young player
  to three tiers of club:
    - **Breakout boost** (`PROVEN_SIZE_W` 0.18 × club_size × breakout, where
      `breakout = youth × availability × output`): a stacked squad weights the already-broken-out
      young talent up (Diomandé→Liverpool, Kroupi→Arsenal) so he outranks a raw project — big
      clubs buy established youth, not gambles. This deliberately uses `youth × availability ×
      output` rather than `proven` (= availability × **prime**): prime is low for teenagers, so a
      proven-based boost would reward prime-age veterans instead of the broken-out kid it's meant
      to surface.
    - **Youth tier-forgiveness ∝ (1 − club_size)**: only smaller clubs excuse a cheap prospect's
      low value (that's where he plays and develops); a stacked squad gets no such excuse.
    - **Penalty floor deepens with club_size** (`TIER_SIZE_BITE` 0.30): a cheap/unproven
      mismatch is pushed down harder at a big club than a small one.

  Net: raw high-upside prospects (worth a couple million, little game time) → small clubs;
  rotational mid-potential players → mid-tier clubs; broken-out, higher-MV young talents →
  big clubs. Synthetic check: a raw €3M project scores 0.40 at a top club but 0.82 at a small
  one, while big clubs (after the fee-budget filter) land on the broken-out talent and small
  clubs on the project. Trader's `proven` base weight also dropped 0.15→0.07 (reinvested into
  resale 0.40→0.45, quality 0.15→0.18) so thin-minutes teenagers aren't out-scored everywhere.
- **Recommendation engine** — per club: detects needs, filters (predicted-fee budget from
  revealed spend, rival, sanctions, loan), scores (quality / proven-impact / resale / style /
  need / homegrown + a league-aware skill bonus and a continental-experience bonus),
  with intent presets (`balanced`, `title_challenger`, `trader`). Candidates are gated on
  the **estimated fee** (MV × age/contract factors, not raw MV), so a youngster whose fee
  is inflated above MV is dropped once his projected fee clears the ceiling.
  - **Buyer-side style awareness**: play-style data only exists for top-5-league clubs, so for
    a non-Big-5 *buyer* `style_fit` is a flat 0.5 for every candidate — a dead constant. That
    weight is redistributed onto the axes that actually vary (quality / resale / need / …), so a
    non-Big-5 buyer scores on real signals while a Big-5 buyer keeps a live style signal and
    customises by play-style. Players are still sourced globally regardless of buyer league.
  - **League-quality inflator**: the multi-metric skill bonus is scaled by league
    strength (`league_strength_z` → 0.6–1.0 factor), so the same statistical standout
    counts for more in a stronger league. Leagues without a measured strength fall
    back to neutral (no boost, no penalty). **Continental bonus**: trailing UCL/UEL
    minutes add a small proven-against-elite bump. Both are recommender-only — squad
    *need* stays league-relative (is this club weak *for its own league*).
  - **Production-league grading** (`grade_league` / `midseason_move`): a player who
    switched leagues mid-season (a January move) earned this season's per-90s in his
    *previous* league while his current club now sits in a new one. Grading him in the
    new league would launder that output — e.g. a strong half-season in Belgium read as
    Premier-League production, with the new league's peer-comparison *and* strength
    factor handed over before he's played a minute there. So a mover's skill composite,
    per-axis style profile, and league-strength factor are all computed against the
    league he actually **produced** in (latest `player_season_basic` `pre_league`).
    Strictly scoped to current-season cross-league cases (228 players), so settled
    players — production league == current league — are completely untouched. His good
    output still earns a positive bonus; he just loses the unearned stronger-league
    premium until real minutes in the new league enter the data, at which point
    `grade_league` becomes the new league automatically. (Caught a newly-promoted club's
    January signing, e.g. Nilson Angulo, being scored as an elite PL winger off Belgian
    numbers.)
  - **Same-league familiarity** (`SAME_LEAGUE_W` 0.03): a small additive credit when a
    candidate already plays in the *buyer's* league — proven there, less adjustment risk.
    Deliberately tiny (below the skill 0.12 and euro 0.05 bonuses) so it only breaks
    near-ties and never out-weighs a clearly better player from another league; tagged
    `same-league` in the output. Own-club and direct-rival players are already filtered out.
  - **Relegation signal** (`RELEG_*`): a just-relegated club is a soft seller — release
    clauses trigger, wages must be shed, and players want to stay in the top flight — so its
    players are both cheaper and easier to land. Detection is two-tier:
    - **Verified relegation (top-5 leagues)**: for `TOP5_LEAGUES` (GB1/ES1/IT1/L1/FR1) the
      current-season table is ordered by **points** (tie-broken by goal difference, then goals
      for) and the **bottom `RELEG_N`=3** are flagged `relegated` (`releg_pressure`=1.0). Points
      are clean and uniform here (20/20/20/18/18 clubs, full fixture lists), and bottom-3-by-
      points naturally includes the relegation-**playoff** side in the 18-team leagues — the
      case `avg_league_position` missed (it's a season-*average*, compressed near the foot of
      the table, so e.g. a playoff-relegated club shows up mid-table). A top-5 club that stayed
      up gets **zero** signal.
    - **Soft 'lower-table' (all other leagues)**: relegation rules vary (some leagues have
      none), so we don't claim relegation — instead a mild soft-seller gradient from the
      `avg_league_position` percentile, ramped over the bottom quartile, honoured only for a
      recent (last-2-season) finish. Tagged `lower-table`, not `relegated`.
    Two effects, both ∝ `releg_pressure` and **stronger in trader**: a **fee discount**
    (`RELEG_FEE_DISCOUNT` 0.12, trader 0.25) applied to the estimated fee *before* the budget
    gate — so the haircut can pull a borderline target under the ceiling, and it flows into the
    all-in cost — and an additive **signability bonus** (`RELEG_BONUS_W` 0.04, trader 0.07).
    The discount is **scaled by the selling club's size** (`seller_size`, squad-value
    percentile, floored at `RELEG_SIZE_FLOOR` 0.50): a relegated *giant* fire-sales harder
    (big wages to shed, players with top-flight suitors) than a relegated minnow — so at equal
    relegation a top-value seller gives up to the full haircut while the smallest keeps half.
    The flag is only as good as the points data — sanity-check the per-league bottom three
    against the actual season if it matters.
  - **Descriptive skill tags** (display-only, zero scoring effect): a recommended player
    with a real skill bonus (`skill` ≥ 0.5) is labelled by the profile axis he actually
    *dominates* rather than his position bucket — strongest available `prof_*` z-score maps
    to `finisher` (attack/goals+assists), `shot threat` (shots on target), `ball-winner`
    (ball recoveries) or `crosser` (crossing). Non-Big-5 players only carry the attack axis,
    so they fall back to the position-bucket default (`ball-winner` for CB/LB/RB/DM/CM,
    `finisher` otherwise). Alongside `homegrown`, `young`, `durable`, `continental` and
    `same-league`, these tags annotate the shortlist only — they never move the score.
  - **Multi-axis style fit** (`squad_fit.style_fit`): a club's emphasis is a weight
    vector over four player-profile axes — attack (goals+assists), threat (shots on
    target), ball-winning, crossing — built from the full-coverage team_style fields
    (attack/defence emphasis, dominance, openness/tempo from goals for+against, and
    formation: back-3, attacking shape, forward count). A player's profile is the same
    four axes z-scored within his (league, position); fit is the club-weighted
    alignment, renormalised per player over the axes he has data for (missing axis =
    neutral). So a cross/attack-heavy side (e.g. Burnley) ranks wide attacking wingers
    higher while a ball-winning side ranks defensively-active ones higher — two
    similar-budget clubs get *different* shortlists. The `style` term is weighted 0.10
    in `balanced`; raise it in `WEIGHT_PRESETS` for more style-driven separation. Still
    a goal-flow proxy, not measured pressing (no possession/progression data).
  - **Tier proportionality** (`TIER_REF`, `TIER_FLOOR`): recommendations are kept
    proportional to club spending power, so a top club isn't pointed at obscure
    cut-price players (e.g. Real Madrid + an 800k Scottish-league keeper) just because
    the resale model loves their growth upside. A candidate earns full credit once their
    market value reaches `TIER_REF` (8%) of the club's single-deal fee budget, ramping
    down below that; the worst mismatch still retains `TIER_FLOOR` (50%) of its score, so
    it's a **soft down-rank, never an exclusion** — an exceptional cheap gem can still
    out-rank a proportional target if it's clearly better. Each club is scaled to its
    **own** fee budget, so small clubs keep seeing the cheap high-growth players the
    resale model surfaces. The 8% anchor is set low on purpose: rich mid-table clubs
    (e.g. Premier League sides whose TV money inflates the fee budget) still need to reach
    genuinely cheap development prospects, so the floor only bites at extreme mismatches
    (Real Madrid still won't be shown a sub-€10M obscure keeper, but Brighton can reach a
    €5M prospect).
    Applies to all presets but matters most in `trader`, where the 0.40 resale weight is
    what floats those cheap-but-promising players up.
  - **Learned weights (guardrailed, opt-in)** (`learned_weights.py`, preset `learned`):
    the three player-intrinsic axes — quality / proven / resale — are re-weighted by a
    fit on the `is_successful_transfer` outcome label instead of the hand-tuned values.
    Deliberately conservative after the premium model overfit: only those three
    reconstructable axes are learned (style/need/homegrown can't be rebuilt from a
    historical transfer, so they stay fixed and the trio is renormalised into the same
    combined budget, keeping the six weights summing to 1); the fit is a pure-NumPy
    non-negative logistic regression **L2-regularised toward the hand weights**; and it
    uses a **time-based split** (fit on older train+val, evaluate on newer test). The
    learned blend is **adopted only if its out-of-time ranking AUC beats the hand weights
    by ≥0.005**, otherwise it silently falls back to `balanced`. On current data it adopts
    by a hair (AUC 0.664 vs 0.658) and lands very close to the hand blend
    (quality/proven/resale ≈ 0.27/0.23/0.18 vs 0.26/0.24/0.18) — the regularisation and
    guardrail keep it from drifting until there's more signal. Result is cached to
    `learned_weights.json`.

---

## Key design decisions

- **Fee = MV × age_factor × contract_factor** in the recommender, by default
  (`premium_model.py`, `RuleBasedPredictor`). A transparent heuristic encoding the two
  robust regularities — a youth premium that fades to an age discount, and a discount for an
  expiring contract — chosen over the learned premium model because we don't yet have enough
  clean deal-level data for the model to reliably beat it (e.g. it was pricing a prime-age
  Álvarez *below* MV). The learned LightGBM/sklearn premium model is still there, opt-in via
  `pm.get_predictor("model")`: it adjusts MV for fuller context (MV trajectory, buying vs
  selling league, club strength/style), trains on the *reconstructable* feature subset,
  caches to `premium_model.joblib`, and clips fee/MV to 0.40–2.50. If even the rule
  predictor can't load, the recommender **falls back to fee = MV**. MV remains the *quality*
  signal in scoring regardless.
- **Budget = revealed spending**, not squad value — max(record, recent-3yr max fee) ×1.1
  (a modest ~10% record-break, not a routine 30% smash; squad value over-rates frugal
  clubs like Celtic).
- **Time-based splits everywhere** (train <2022 / val 2022-23 / test 2024-25); never random.
- **Lookahead guard** — every feature uses only data strictly before the transfer date.
- **Position-specific fee models lose to the global model** at this data scale (Phase 7),
  so one global model with position as a feature is used.

## Known limitations & future enhancements

- **Multi-metric position quality** (`player_quality.py`). A player's worth in a position
  is a weighted blend of four per-90 skills — goals+assists (broad, all 14 top
  flights), shots-on-target, ball-winning (tackles-won + interceptions) and crosses
  (the last three Big-5-only) — each z-scored within its (league, position) peer group.
  **Weights are GRADUATED**: every outfield role carries a weight on *all four* axes, so
  each stat counts somewhat for everyone, and the size of each weight reflects how central
  that skill is to the role. A striker is judged mostly on goal output (`ST = attack 0.50,
  threat 0.40`) but still gets a small lift for above-average defensive work
  (`ballwin 0.08`); a centre-back leans on ball-winning (`CB = ballwin 0.55`) yet is
  rewarded for chipping in goals/threat/crosses. **Midfield is split DM vs CM**: `DM`
  leans defensive (`ballwin 0.55`), `CM` is the most balanced (`attack 0.30, ballwin 0.30,
  threat 0.25, cross 0.15`) — a true box-to-box weighting that separates destroyers from
  all-rounders, so the two roles get *different* shortlists (e.g. Liverpool's DM list
  returns holding mids, its CM list returns box-to-box engines). The composite feeds both
  the squad-need under-performance flag and the recommender's skill bonus. Weights
  renormalise over whatever metrics a player has, so **missing data is partial credit,
  never a penalty** — a non-Big-5 player keeps his broad goals/assists signal and simply
  isn't judged on the Big-5-only skills. **Minutes-reliability shrinkage**: each axis z is
  multiplied by `n90 / (n90 + 8)`, where `n90` is the matches behind that rate, so a per-90
  standout on a tiny sample is pulled toward neutral (a 3-game cameo keeps ~27% of its
  signal, a full season ~80%). This removes the low-minutes per-90 bias and makes the skill
  bonus implicitly reward proven minutes. **Multi-season recency blend**: per-90 rates are
  blended over the last three seasons rather than read off the single latest one
  (`player_quality.recency_blend`), weighting each season by `0.55^(seasons_back) × its
  90s` — so 2025-26 dominates, older form contributes less, and the effective `n90`
  feeding the shrinkage above is the recency-discounted sum. It uses **available seasons
  only**: a player with one season (a breakout teenager) is judged on that season at full
  weight and is *not* penalised for missing history — important for `trader` mode, which
  hunts exactly those young breakouts. (The ML resale/premium models already capture
  year-on-year trajectory directly via `advanced_trajectory.py`; this blend brings the same
  recency-awareness to the per-90 skill composite, which previously saw only one season.)
  It is separate from `proven` (availability × prime),
  which already rewards playing time directly in scoring (weighted higher in the
  `title_challenger` preset for clubs that want established starters). **`availability` takes
  the better of the trailing-3-season mean and the latest season's minutes** (`max(avg3,
  last_min)/2700`), so a just-broken-out teenager isn't dragged down by earlier bench seasons —
  last year's minutes are what say he now plays (Diomandé 0.56→0.92, Karetsas 0.57→0.72,
  Kroupi 0.34→0.62). The defensive *need* flag still requires the
  player to currently play in a Big-5 league (so ball-winning is measured against a full
  peer pool). The position groups are now GK CB LB RB DM CM AM LW RW ST everywhere
  (`squad_analyzer.py`, the recommender, the GUI). Advanced stats remain a *partial* proxy:
  **no pass-completion / progression / blocks / clearances / aerials / recoveries were
  ever scraped from FBref**, so passing quality (e.g. a ball-playing centre-back) is *not*
  rewarded yet — the next data add (FBref passing or Understat creativity) would unlock it.
- **StatsBomb open data is collected but NOT in the live composite.** The clean file carries
  `sb_passes/sb_carries/sb_dribbles/sb_pressures/sb_interceptions/sb_shots` for ~30% of rows,
  but only ~800 of those fall in the recent (2024-25/2025-26) seasons the recommender ranks
  on — too sparse to weight without biasing toward the handful of covered players. It's
  retained for future use (e.g. once coverage grows, fold pressures/progressive-carries into
  the composite). FBref passing/possession/creation categories were never scraped.
  ScraperFC was attempted (`scrape_playstyle.py`) but its current version returns the grouped
  advanced columns empty. **Next best source: Understat (xA/creativity)** via `understatapi`.
- **Entity resolution is birth-year-disambiguated.** FBref/StatsBomb stats join to a
  Transfermarkt `player_id` via fuzzy name match (`rapidfuzz.WRatio`, cutoff 85). Name-only
  matching mislinks partial/mononym names (e.g. "Alexandre Oukidja"→"Alex") and collapses true
  namesakes (two players named "Aaron Ramsey"). `resolve_player_names` now takes the top-k name
  candidates and selects the `player_id` whose **birth year** (FBref `born` vs TM `date_of_birth`,
  ±1yr) agrees, rejecting a match when none does. A one-off corrective pass (`fix_entity_matches.py`)
  applies the same birth-year guard to the existing `unified_player_features_clean.csv`, nulling
  the TM id on 1,753 rows / 444 players whose years disagreed by >1 (≈10.5% of matched rows); those
  players fall back to *no* Big-5 skill data (a 0 skill bonus, never a penalty) rather than
  inheriting another player's numbers. Only the small additive `skill_comp` bonus was ever exposed —
  goals/assists, minutes, availability, value and age are all `player_id`-keyed and were never
  affected. Original artifact preserved as `unified_player_features_clean.raw.csv`.
- **GK advanced stats too sparse** (save% / clean-sheet% ~8% coverage) to weight; goalkeepers
  rely on the position-normalized value/age/depth signals only.
- **No wage data** — `squad_fit.total_cost` uses a league-scaled MV wage proxy. Real wages
  via Capology (`scrape_wages.py`, scaffold — verify its API first).
- **Loan detection is heuristic** (no loan flag in the data); ongoing-season loans without a
  return leg can slip through. A €0 move that *returns* a player to a club that previously paid
  a fee for him is treated as a permanent recall, not a loan-out, so a bought-then-loaned-back-
  then-recalled player (e.g. Kroupi at Bournemouth) is no longer wrongly excluded.
  **Future-dated moves are ignored**: the transfers feed carries scheduled rows (e.g. a loan's
  pre-booked end-of-season return-to-owner) dated after today. The loan check now cuts to moves
  on/before the current date, so a player's *active* status drives the decision rather than a
  future return — without this, a January loanee (e.g. Endrick at Lyon, due back at Real Madrid
  on 2026-06-30) read as already recalled and was wrongly recommendable to his parent club.
- **Scotland / Greece / Ukraine / Denmark** lack FBref coverage; those clubs keep the basic proxy.
- **Russian Premier League excluded** from recommendations (post-2022 sanctions).

## Diagnostics / scaffolds (optional)
`validate_baseline.py`, `position_models.py`, `extract_tournament_appearances.py`,
`scrape_playstyle.py`, `scrape_wages.py`, `test_scrape_one.py`.
