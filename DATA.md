# Data

The data files are **not** tracked in git (they're large and have their own
licensing). This note explains how to obtain the raw inputs and regenerate the
derived files the recommendation engine reads at runtime.

## Raw inputs

1. **Transfermarkt CSVs** — transfers, market values, players, clubs, appearances, etc.
   Source: <https://github.com/dcaribou/transfermarkt-datasets> (mirror on
   Kaggle: <https://www.kaggle.com/datasets/davidcariboo/player-scores>).
   Place the CSVs in `transfermarkt_data/` (the folder set by `TM_DATA_DIR`):
   `players.csv`, `transfers.csv`, `player_valuations.csv`, `appearances.csv`,
   `games.csv`, `clubs.csv`, `competitions.csv` (plus the others the pipeline uses).

2. **FBref per-90 stats** — pulled automatically via the `soccerdata` package.

3. **StatsBomb open event data** — via `statsbombpy` (see notes: the current
   `sb_*` columns are unreliable and not used for scoring).

## Regenerating the derived files

Install dependencies and run the pipeline:

```bash
pip install -r requirements.txt
python football_pipeline.py      # builds the unified feature table
```

The engine and its feature scripts then produce the runtime CSVs
(`squad_needs.csv`, `club_strength.csv`, `player_season_basic.csv`,
`continental_experience.csv`, `team_style.csv`, `unified_player_features_clean.csv`,
etc.) and the model artifacts (`premium_model.joblib`, `resale_model.joblib`).

See `README.md` for the full phase-by-phase build order and what each script does.

## Running the app once data is in place

```bash
streamlit run app.py
```
