# Football Recruitment AI — Full Development Roadmap

**Goal:** Given a team as input, recommend transfers for the coming window that are realistic, address the team's squad needs, and are likely to either appreciate in value or hold it — generating a profit or break-even on resale.

**Target variables (multiple labels, used for different sub-models):**
- **Delta transfer fee** — fee received on eventual sale minus fee paid, inflation-adjusted. Primary resale signal.
- **Minutes played in first two seasons at new club** — proxy for manager trust, fitness, and tactical fit. Unambiguous success signal independent of fee size.
- **Market value change relative to fee paid** — (MV at season 2 − fee paid) / fee paid. Captures whether the market agrees the player was worth buying.
- **Club success delta** — change in league points per game, xG differential, or CL qualification probability during the player's tenure. Longer-term but captures squad-level impact.

Use minutes played + MV change as the primary training labels for the transfer quality model. Delta transfer fee is the label for the resale predictor specifically.

---

## Phase 1 — Data Cleaning (Do First)

The pipeline output CSV is raw — it needs cleaning before anything can be trained on it.

### 1.1 Filter low-sample players
- Drop any player-season row with fewer than **450 minutes played** (5 × 90 mins) — this is the standard statistical minimum for meaningful per-90 stats.
- For goalkeepers, use a separate threshold: **10 appearances minimum** since GK stats aren't per-90 normalised the same way.

### 1.2 Deduplicate
- The FBref concat across stat types creates multiple rows per player-season (one per stat_type). **Pivot these wide** so each player-season is a single row with all stat columns.
- After pivoting, deduplicate on `(player, season, league)`.

### 1.3 Outlier handling
- **Transfer fees:** Cap at 99th percentile or log-transform before modelling. The Neymar €222m transfer will otherwise dominate gradients.
- **Market values:** Same — log-transform `market_value_in_eur`, `peak_market_value`, `latest_market_value`.
- **Per-90 stats:** Any value > 99th percentile is almost certainly a data error (e.g., a player with 3 games inflating their per-90 goals). Cap these.

### 1.4 Lookahead bias guard — CRITICAL
- Every feature for a given transfer must come from data **strictly before the transfer date**.
- Filter `player_valuations.csv` rows so only valuations with `date < transfer_date` are used per training example. Transfermarkt retroactively updates valuations — without this filter you leak future information into the training features.
- Add a function `filter_features_before_date(df, transfer_date)` and apply it when constructing training rows.

### 1.5 Standardise missing value coding
- Replace all `None`, `""`, `"N/A"` strings with `np.nan` uniformly.
- Log a missing value report per feature group so you know where the gaps are.

---

## Phase 2 — Target Variable Construction

### 2.1 Permanent vs loan labels
- Loans and permanent transfers need **separate labels**. A loan that went well is not the same event as a permanent sale. Train separate models or add `transfer_type` as a hard conditioning variable.
- Remove loans from the fee prediction training set entirely — their fee is always zero or nominal.

### 2.2 Success label: minutes + MV delta
For each permanent outgoing transfer in `transfers.csv`:
- Look up the player's appearances at the **destination club** in the two seasons after the move — this requires crossing transfers.csv with appearances.csv on `player_id` filtered to `to_club_id`.
- Compute `post_transfer_minutes_s1` and `post_transfer_minutes_s2`.
- Look up the player's market value 18–24 months after the transfer date from `player_valuations.csv`.
- Compute `mv_delta_ratio = (mv_post − transfer_fee) / transfer_fee`. Clip to [-1, +3] to limit outlier impact.
- **Binary success flag:** `is_successful_transfer = 1` if minutes ≥ 1800 across two seasons AND `mv_delta_ratio > 0`. This is the cleanest classification label.

### 2.3 Delta transfer fee (resale label)
- For players who were bought and later sold by the same club, compute `resale_profit = sell_fee − buy_fee`.
- Adjust for inflation: use a transfer fee inflation index (average Big 5 fees per year from the dataset itself) to normalise fees to a common year.
- This becomes the label for the **resale predictor sub-model**.

### 2.4 Time-based train/test split
- Never use random splitting. Split on transfer date: train on transfers before 2022, validate on 2022–2023, test on 2024–2025.
- This is the only valid evaluation strategy for a system that will be used to predict future transfers.

---

## Phase 3 — Remaining Feature Engineering

### 3.1 Homegrown quota flag
- EU/domestic association rules require clubs to carry a minimum number of homegrown players (trained at the club or in the same country's system for ≥3 years before age 21).
- Add `is_homegrown_eligible` as a binary flag using `country_of_citizenship` vs the club's domestic competition country.
- This inflates a player's practical value to clubs that are short on homegrown slots — it's a transfer fee premium, not just a player quality signal.

### 3.2 Rival club flag
- Certain clubs refuse to sell to direct rivals (Man Utd to Man City, Real to Barça, etc.).
- Build a `rival_club_pairs` dictionary and add `from_rival_club` and `to_rival_club` binary flags to each transfer row.
- This is a hard constraint in the recommendation engine — never recommend a rival-blocked transfer regardless of fit score.

### 3.3 Contract length interaction terms
- `contract_expiry_months × market_value` — short contract on a high-value player = extreme transfer urgency for the selling club = buyer discount opportunity.
- `contract_expiry_months × age` — a 19-year-old with 6 months left is a completely different situation from a 33-year-old with 6 months left.
- `is_expiring_12m × n_permanent_transfers` — serial movers who are out of contract are high churn risk, not necessarily bargains.

### 3.4 Tournament timing premium
- Historically, players who excel at major tournaments (World Cup, Euros) command a 15–30% fee premium in the following summer window.
- Add a `tournament_summer` binary flag: was this transfer in the summer immediately following a major international tournament in which the player appeared?
- Cross-reference the StatsBomb World Cup / Euros data you already have — if the player appears in those events in the season before the transfer, flag it.

### 3.5 League difficulty normalisation
This is one of the highest-value improvements in the plan.

**Method:** Use the transfers.csv itself as calibration data.
- Find all players who moved between two leagues in your dataset and appeared in at least 10 games in both the season before and the season after the move.
- For each (source_league, destination_league) pair, compute the average stat change across those players — e.g., goals per 90 in Championship vs goals per 90 after moving to Premier League.
- This gives you a **conversion factor per league per stat** — e.g., "Championship goals/90 × 0.62 ≈ Premier League equivalent."
- Apply these factors to normalise all per-90 stats before training. Store the conversion matrix as a separate file so it can be updated.

### 3.6 Playing style features (team-level)
Required for the squad need analyser. Pull FBref **team-level** stats (not per-player) and compute:
- **PPDA** (passes allowed per defensive action) — press intensity. Lower = higher press.
- **Progressive carry %** — share of attacks built through carries vs passes. Proxy for direct vs possession style.
- **Final third entry method** — % crosses vs % through balls vs % progressive carries into the box.
- **Average defensive line height** — use defensive action locations from StatsBomb if available.

Join these to each player row as `team_ppda`, `team_prog_carry_pct`, etc. — they describe the system the player is currently playing in, which helps match players to similar destination systems.

---

## Phase 4 — Handling Missing StatsBomb Values

StatsBomb free data only covers specific historical competitions, so most player-season rows will have null StatsBomb features.

> **Data-source note — non-Big-5 advanced stats (future enhancement).** Advanced
> stats (xG, progressive actions, defensive actions) currently exist only for the
> Big 5. We tried pulling non-Big-5 FBref data via `worldfootballR`, but it hit a
> 403 Cloudflare block on live scraping, and the cached `load_*` advanced store is
> Big-5 only. FBref likely *does* carry advanced stats for several non-Big-5
> leagues (Eredivisie, Primeira, Championship, MLS), so this is an access problem,
> not a data-absence one. **Future avenue: try ScraperFC** (different request /
> Cloudflare handling) for those leagues, falling back to Understat (adds Russian
> league xG) / Sofascore / FotMob, or a paid feed. Until then we proceed with Big-5
> rich features + Transfermarkt basics, bridged by the 3.5 league-conversion factors.

### 4.1 Imputation strategy
- **Do not use mean/median imputation** for StatsBomb columns — these are action counts, not rates, and the missing-not-at-random pattern (only historically notable players appear in featured games) makes simple imputation misleading.
- Instead, use **FBref-based proxies** where possible: FBref misc stats contain fouls, interceptions, aerial duel %, recoveries — these overlap heavily with StatsBomb features. Use the correlation between FBref and StatsBomb columns (on the rows where both exist) to build a simple regression imputer.
- For players where no imputation is possible, add a binary `has_statsbomb_data` flag and let the tree-based models handle missingness natively.

### 4.2 Flag-based approach for neural models
- Neural networks can't handle NaN natively. For the two-tower network, replace StatsBomb NaNs with zeros and concatenate a `statsbomb_available` binary vector so the model knows which inputs to trust.

---

## Phase 5 — Baseline Fee Predictor

Before building the neural architecture, build a strong baseline to validate your data and labels.

### 5.1 XGBoost/LightGBM fee predictor
- Input features: all engineered features from Phases 1–3.
- Target: `log(transfer_fee + 1)` for permanent transfers.
- Use LightGBM — handles missing values natively, fast, and typically matches deep models on tabular data.
- Evaluate with time-split cross-validation (see 2.4). Report MAE and R² on the holdout set.

### 5.2 SHAP analysis
- Run SHAP on the trained LightGBM model to validate that the top features make football sense.
- Expected top features: age, market value, league, position, minutes played, xG/xA.
- If unexpected features dominate (e.g., agent name, club name) investigate for data leakage before proceeding.

### 5.3 Sanity checks
- The model should predict higher fees for players from stronger leagues.
- It should predict a discount for players in the final year of contract.
- It should predict a premium for homegrown-eligible players at clubs short on quota slots.
- Run these checks manually on 20–30 real historical transfers before treating the model as reliable.

### 5.4 Regularization, imbalance & overfitting control
This dataset is overfitting-prone: only a few thousand labelled transfers with full feature coverage, ~150 engineered features, and a ~6.8% positive rate on the success label. Treat regularization as core, not optional. Note that some of this is already handled upstream — outlier capping and log-transforms (1.3), the lookahead guard (1.4), and the time-based split (2.4) are all preventative.

- **LightGBM regularization knobs:** cap `num_leaves` and `max_depth`; raise `min_child_samples` / `min_data_in_leaf` so leaves can't memorise individual transfers; subsample with `feature_fraction` and `bagging_fraction` (~0.7–0.8); add `lambda_l1` / `lambda_l2`. Tune these with time-series CV (2.4), never random CV.
- **Early stopping:** always fit with `early_stopping_rounds` against the validation fold rather than a fixed iteration count.
- **Class imbalance (success/classification label):** use `scale_pos_weight` or `is_unbalance`; evaluate with PR-AUC and F1 at a chosen threshold, not accuracy; calibrate probabilities (isotonic/Platt) before any downstream use.
- **Fee regressor:** keep the `log(fee+1)` target — it is itself regularising against the fee outliers. Report MAE in EUR after back-transforming.
- **Leakage masquerades as skill:** if SHAP (5.2) ranks agent/club identity or any post-transfer field at the top, fix the leak before tuning — suspiciously high validation scores are usually leakage, not regularization working.
- **Dimensionality:** with ~150 features and few labels, drop near-constant and highly collinear features, and consider SHAP-based feature selection before the neural phases.
- **Shrink small-sample derived quantities:** league conversion factors (3.5) and position age curves (10.1) are estimated from limited players — apply empirical-Bayes shrinkage toward a global prior so a factor built on a handful of players doesn't propagate overconfident estimates downstream.

---

## Phase 6 — Temporal Modelling (Biggest Architectural Gap)

The current pipeline treats each season as independent. Trajectory is more predictive than any single season snapshot.

### 6.1 Build sequential player histories
- For each player, create a time-ordered sequence of seasonal stat vectors: `[stats_2020, stats_2021, stats_2022, stats_2023, ...]`.
- Pad shorter sequences with zeros (or a learned mask token) so all sequences are the same length.
- Include the season year and age at each time step as positional features.

### 6.2 LSTM or Transformer encoder
- Feed the sequence through an LSTM (simpler, works well with short sequences of 3–6 seasons) or a Transformer encoder (better if you have many seasons and want attention over time steps).
- The encoder output is a **trajectory embedding** — a vector representing not just where the player is, but the direction and velocity of their development.
- Concatenate this trajectory embedding with the static player features (height, nationality, position, contract status) for the final prediction head.

### 6.3 Trajectory-derived features (simpler alternative)
If the full LSTM is too complex initially, derive hand-crafted trajectory features instead:
- `goals_per90_slope` — linear regression slope over last 3 seasons.
- `xg_trend` — are they converting above or below xG trend?
- `minutes_trend` — getting more or less playing time at their club?
- `mv_trajectory` — already partially captured by `mv_growth_per_year`.
These can feed directly into the LightGBM baseline as an intermediate step.

---

## Phase 7 — Position-Specific Models

A single embedding space for all players forces compromises that hurt everyone.

### 7.1 Positional groups
Split players into 7 groups (not 11 positions — too granular for data volume):
- **GK** — goalkeepers
- **CB** — centre-backs
- **FB** — fullbacks and wing-backs
- **CM** — defensive and central midfielders (DM, CM)
- **AM** — attacking midfielders and #10s (CAM, #8)
- **W** — wingers and wide forwards
- **ST** — centre-forwards and second strikers

Use `sub_position` from `players.csv` to assign groups. Build a mapping dictionary covering all TM sub-position values.

### 7.2 Train separate encoders
- Train one encoder network per positional group using only players from that group.
- Similarity scores are only computed within groups — the system will never recommend a DM to fill a striker gap.
- Share the architecture (same hyperparameters, same layer structure) but train separate weights.

### 7.3 Cross-position comparison (for squad balance analysis only)
- For the squad need analyser, allow cross-position comparison at the squad level only (e.g., "this squad has too many ageing players across all positions") but keep transfer recommendations strictly within-group.

---

## Phase 8 — Two-Tower Neural Network

### 8.1 Architecture
- **Player tower:** takes the player's feature vector (static + trajectory embedding) and produces a player embedding.
- **Team/context tower:** takes the buying team's squad stats, style profile, positional needs, budget signals, and produces a team embedding.
- Similarity in embedding space = transfer fit score.

### 8.2 Contrastive training
- **Positive pairs:** player X transferred to club Y and was a success (see Phase 2 success label).
- **Negative pairs:** player X was at the same position and skill level but did not transfer to club Y, or transferred and failed.
- Train with contrastive loss (or triplet loss) so successful pairs are close in embedding space and failed pairs are far apart.
- Hard negative mining: the most informative negatives are players who seem similar but failed — find these by looking at transfers with poor minutes/MV outcomes.

### 8.3 Output
- Given a query team, retrieve the top-K players by cosine similarity in embedding space.
- Filter by budget (transfer fee prediction ≤ club's estimated budget), position need, and rival flag.
- Rank by `fit_score × resale_potential_score`.

---

## Phase 9 — Squad Need Analyser

### 9.1 Positional gap detection
- For each squad, compute the age and quality distribution per positional group.
- Flag positions where: average age > 29 (ageing), only 1 player available (depth gap), starter quality < league average (quality gap).
- Assign a `need_score` per position: 0 (no need) to 3 (urgent).

### 9.2 Playing style matching
- Compute the buying club's style profile from their FBref team stats (PPDA, progressive %, etc.).
- For each candidate player, compute how well their personal stats match the team's system:
  - High-press team: prioritise players with high pressure attempts and high defensive action rate.
  - Possession team: prioritise players with high pass completion, progressive passes, and low turnover rate.
  - Direct team: prioritise players with high carry distance, aerial duel success, and shot creation from carries.
- This style match score is multiplied by the similarity score from the two-tower network.

### 9.3 Budget constraint
- Use the Capology wage data to enforce a wage budget constraint, not just a fee constraint.
- `total_cost = transfer_fee + (weekly_wage × 52 × contract_length_years)`. Filter candidates where this exceeds the club's estimated total budget.

---

## Phase 10 — Resale Predictor

### 10.1 Position-specific age curves
Hard-code priors from sports science literature:
- **GK:** peak 27–32, slow decline. High resale value retention into early 30s.
- **CB:** peak 26–30, moderate decline. Still valuable at 31–32.
- **FB:** peak 24–28, moderate decline. Wing-backs decline faster than traditional FBs.
- **CM/DM:** peak 25–29, slow decline. High durability.
- **AM:** peak 24–27, moderate decline.
- **W:** peak 23–26, fastest decline. Value drops sharply after 27.
- **ST:** peak 24–27, moderate decline. Target men can hold value longer.

Apply these as a multiplier on predicted future market value. A 29-year-old winger gets a steeper discount on 3-year resale projection than a 29-year-old goalkeeper.

### 10.2 Resale score formula
`resale_score = predicted_mv_in_3_years × age_curve_discount × injury_risk_discount`

Where `injury_risk_discount` is derived from the player's historical minutes consistency (players who frequently miss games are higher risk).

---

## Phase 11 — VAE Synthetic Data

### 11.1 When to do this
After Phase 5 (baseline model working) and before Phase 8 (two-tower training). The VAE is used to generate synthetic player profiles to pre-train the embeddings before contrastive fine-tuning. This matters because real historical transfer data is sparse — there are only a few thousand permanent transfers with full feature coverage.

### 11.2 Architecture
- Train a Variational Autoencoder on all player-season feature vectors (real data only).
- The VAE latent space represents "player type" — similar players are close in latent space.
- Sample from the latent space to generate synthetic players, then use these to pre-train the player tower before switching to contrastive training on real transfer pairs.

### 11.3 Quality check
- Generated players should have internally consistent stats (a synthetic striker shouldn't have goalkeeper save rates).
- Validate by checking that the VAE reconstruction error is low and that nearest neighbours in latent space are positionally similar real players.

---

## Phase 12 — Recommendation Engine (Final Output)

### 12.1 Input
- Club name (lookup squad from TM clubs.csv + current season FBref team stats)
- Optional: transfer budget, target position, preferred age range

### 12.2 Scoring pipeline
For each candidate player in the database:
1. **Position need filter** — only return players in positions the squad needs (need_score ≥ 1)
2. **Budget filter** — `predicted_fee ≤ budget` AND `wage ≤ wage_budget`
3. **Rival filter** — exclude rival-blocked transfers
4. **Availability / sanctions filter** — exclude or heavily down-weight players whose current league is practically unsignable for a European buyer. Notably the **Russian Premier League**: post-2022 sanctions over the war in Ukraine mean European clubs can rarely complete these transfers, so the engine should surface very few RPL players regardless of fit. Hard constraint, same spirit as the rival filter. (This also lowers the value of gathering advanced data — e.g. Understat xG — for the Russian league.)
5. **Fit score** — cosine similarity from two-tower network (player embedding vs team embedding)
6. **Quality score** — LightGBM fee predictor output (proxy for player quality)
7. **Resale score** — projected MV in 3 years vs predicted purchase fee
8. **Style match score** — how well player stats match team's tactical system

Final score: `0.35 × fit + 0.25 × quality + 0.25 × resale + 0.15 × style_match`

Weights are adjustable based on club preference (selling club focuses on resale weight; title challenger focuses on quality weight).

### 12.3 Output format per recommendation
- Player name, current club, position, age
- Estimated transfer fee (with confidence interval)
- Estimated wages
- Fit score breakdown (why this player fits this club)
- Resale projection (estimated value in 1, 2, 3 years)
- Risk flags: expiring contract at selling club, injury history, rival club issues, high loan rate

---

## Development Order (Recommended Sequence)

| Priority | Phase | Dependency |
|----------|-------|------------|
| 1 | Phase 1 — Data Cleaning | Pipeline output exists |
| 2 | Phase 2 — Target Variables | Clean data |
| 3 | Phase 3 — Remaining Features | Clean data |
| 4 | Phase 4 — StatsBomb Imputation | Clean data |
| 5 | Phase 5 — LightGBM Baseline | Labels + features ready |
| 6 | Phase 6 — Temporal Modelling | Baseline validated |
| 7 | Phase 7 — Position-Specific Models | Temporal features ready |
| 8 | Phase 9 — Squad Need Analyser | Style features ready |
| 9 | Phase 10 — Resale Predictor | Fee predictor working |
| 10 | Phase 11 — VAE Pretraining | All real features ready |
| 11 | Phase 8 — Two-Tower Network | VAE pretraining done |
| 12 | Phase 12 — Recommendation Engine | All sub-models complete |

---

## Key Design Decisions to Revisit

- **Log-transform fees:** Almost certainly necessary. Raw fees are extremely right-skewed.
- **Separate GK model from the start:** GK stats are fundamentally different; trying to share an encoder is not worth the complexity saving.
- **Start with LightGBM, not deep learning.** Deep learning only wins when you have enough data. With a few thousand labelled transfers, LightGBM will likely match or beat a neural net for fee prediction. Save the neural architecture for the embedding/recommendation layer where it adds unique value.
- **One target at a time.** Build and validate the fee predictor before building the success label model. Don't try to optimise multiple targets simultaneously until the baseline is solid.
