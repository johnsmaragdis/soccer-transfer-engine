"""Phase 6 — live season odds page (League Predictor).

Second page of the transfer-recommender Streamlit app: pick a league and
season, get Monte Carlo title/top-4/relegation probabilities, a finishing-
position heatmap, and a what-if panel that prices a signing in points and
wins (Phase 5's transfer_impact machinery, sharing the page's baseline sim
as the paired-simulation control).

The simulator lives in the sibling "League Predictor" folder; override the
location with the LEAGUE_PREDICTOR_DIR env var if your layout differs.

Run from the Soccer Data Project directory:
    streamlit run app.py            # this page appears in the sidebar
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent          # .../Soccer Data Project/pages
LP_DIR = Path(os.environ.get("LEAGUE_PREDICTOR_DIR",
                             HERE.parents[1] / "League Predictor"))
sys.path.insert(0, str(HERE.parent))            # recommendation engine
sys.path.insert(0, str(LP_DIR))                 # simulator

from formats import league_rules                          # noqa: E402
from match_model import DixonColes, load_matches          # noqa: E402
from season_state import FIXTURES_DIR, SeasonState        # noqa: E402
from simulate import (blended_ratings, club_names,        # noqa: E402
                      rank_matrix, simulate, summarize)
from squad_prior import SquadPrior, load_valuations       # noqa: E402
from transfer_impact import (estimate_fee, paired_impact,  # noqa: E402
                             signing_delta)

LEAGUES = {"GB1": "Premier League", "ES1": "La Liga", "IT1": "Serie A",
           "L1": "Bundesliga", "FR1": "Ligue 1"}

st.set_page_config(page_title="Season Predictor", page_icon="🎲", layout="wide")


# ------------------------------------------------------------------ caching

@st.cache_resource(show_spinner="Loading match data (first run only)…")
def matches() -> pd.DataFrame:
    return load_matches()


@st.cache_resource(show_spinner="Fitting the match model…")
def fitted_model(as_of_key: str) -> DixonColes:
    return DixonColes().fit(matches(), as_of=pd.Timestamp(as_of_key))


@st.cache_resource(show_spinner="Simulating the season…")
def run_sim(comp: str, season: int, as_of: str, n_sims: int, seed: int):
    m = matches()
    in_data = ((m["competition_id"] == comp) & (m["season"] == season)).any()
    if in_data:
        state = SeasonState.from_data(comp, season, as_of=as_of or None,
                                      rounds="league", matches=m)
    else:
        state = SeasonState.from_fixture_file(comp, season)
    model = fitted_model(str(state.as_of))
    ratings = blended_ratings(model, list(state.clubs), comp)
    res = simulate(state, model, n_sims=n_sims, seed=seed, ratings=ratings)
    names = club_names(comp, season, res.clubs)
    return state, model, ratings, res, names


@st.cache_resource(show_spinner="Loading recommender data…")
def engine_data():
    import recommendation_engine as engine
    return engine, engine.load()


@st.cache_resource(show_spinner="Fitting the squad-value prior…")
def squad_prior(as_of_key: str) -> SquadPrior:
    return SquadPrior.build(fitted_model(as_of_key), load_valuations(),
                            as_of=pd.Timestamp(as_of_key))


def season_options(comp: str) -> list[int]:
    m = matches()
    in_data = set(m.loc[m["competition_id"] == comp, "season"].astype(int))
    from_files = {int(f.stem.split("_")[1]) for f in FIXTURES_DIR.glob(f"{comp}_*.csv")}
    return sorted(in_data | from_files, reverse=True)


def prob_cell(v: float) -> str:
    return f"background-color: rgba(37, 99, 235, {min(float(v) * 1.4, 1):.2f}); " \
           + ("color: white;" if v > 0.35 else "")


# --------------------------------------------------------------------- UI

st.title("🎲 Season predictor")
st.caption("Monte Carlo season odds from the Dixon-Coles match model — "
           "pick a league, simulate, then price a signing.")

with st.sidebar:
    st.header("Season")
    comp = st.selectbox("League", list(LEAGUES), key="comp",
                        format_func=lambda c: f"{LEAGUES[c]} ({c})")
    season = st.selectbox("Season (start year)", season_options(comp), key="season")
    as_of = st.text_input("As of (YYYY-MM-DD, optional)", key="as_of",
                          help="Mid-season checkpoint for past seasons. "
                               "Empty = full season (or preseason for the "
                               "upcoming one).")
    n_sims = st.select_slider("Simulations", [2_000, 5_000, 10_000, 20_000],
                              value=10_000, key="sims")
    go = st.button("Simulate", type="primary", use_container_width=True, key="go")

if not (go or "sim_args" in st.session_state):
    st.info("Pick a league and press **Simulate**.")
    st.stop()
if go:
    st.session_state["sim_args"] = (comp, int(season), as_of.strip(), int(n_sims), 0)
comp, season, as_of, n_sims, seed = st.session_state["sim_args"]

try:
    state, model, ratings, res, names = run_sim(comp, season, as_of, n_sims, seed)
except Exception as e:
    st.error(f"Simulation failed: {e}")
    st.stop()
rules = league_rules(comp)
n = len(res.clubs)
releg_from = n - rules.releg_direct + 1

c1, c2, c3 = st.columns(3)
c1.metric("State", f"{len(state.results)} played · {len(state.remaining)} left")
c2.metric("Model as of", str(model.as_of.date()),
          help="The Dixon-Coles fit uses only matches before this date — no lookahead.")
c3.metric("Simulations", f"{n_sims:,}")

tab = summarize(res, comp, names).drop(columns=["club_id"])
pcols = [c for c in tab.columns if c.startswith("p_")]
st.subheader(f"{LEAGUES[comp]} {season}-{str(season + 1)[-2:]}")
st.dataframe(
    tab.style.format({"exp_pts": "{:.1f}", **{c: "{:.1%}" for c in pcols}})
       .map(prob_cell, subset=pcols),
    hide_index=True, use_container_width=True, height=38 * n + 40,
)

with st.expander("Finishing-position heatmap  P(club × rank)"):
    rm = rank_matrix(res)
    rm.index = [names.get(c, str(c)) for c in rm.index]
    st.dataframe(rm.style.format("{:.0%}").map(prob_cell),
                 use_container_width=True, height=38 * n + 40)

# ------------------------------------------------------------ what-if panel

st.subheader("What-if: price a signing")
st.caption("Adds the player to the squad (netting out the club's median "
           "player in his position), shifts the club's attack/defence along "
           "the squad-value elasticity, and re-simulates with paired random "
           "numbers against the table above.")

try:
    engine, (p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan,
             premium, resale) = engine_data()
except Exception as e:
    st.warning(f"Recommender data unavailable — what-if disabled. ({e})")
    st.stop()

w1, w2 = st.columns(2)
buyer_name = w1.selectbox("Buying club", [names[c] for c in res.clubs], key="buyer")
buyer_id = res.clubs[[names[c] for c in res.clubs].index(buyer_name)]
query = w2.text_input("Player search", key="pq", placeholder="e.g. Isak")

hits = p[p["name"].str.contains(query.strip(), case=False, na=False)] \
    .sort_values("market_value_in_eur", ascending=False).head(10) if query.strip() else p.head(0)
if query.strip() and hits.empty:
    st.warning("No player matches that search.")
    st.stop()
if hits.empty:
    st.stop()

pick = st.selectbox(
    "Player", hits.index, key="pick",
    format_func=lambda i: f"{hits.loc[i, 'name']}  ({hits.loc[i, 'pos_group']}, "
                          f"€{hits.loc[i, 'market_value_in_eur'] / 1e6:.0f}M MV, "
                          f"{hits.loc[i, 'club_name']})")
row = hits.loc[pick]

if int(row["current_club_id"]) == buyer_id:
    st.warning(f"{row['name']} is already at {buyer_name}.")
    st.stop()

if st.button("Simulate signing", type="primary", key="whatif"):
    prior = squad_prior(str(model.as_of))
    squad = p[p["current_club_id"] == buyer_id]
    r1 = signing_delta(ratings, buyer_id, prior, row["market_value_in_eur"],
                       row["pos_group"], squad)
    out = paired_impact(state, model, res, r1, buyer_id, n_sims, seed,
                        rules.ucl_slots, releg_from)
    fee = estimate_fee(premium, int(row["player_id"]), buyer_id,
                       float(row["market_value_in_eur"]))
    st.markdown(f"**{row['name']} → {buyer_name}** · fee est €{fee / 1e6:.1f}M "
                f"(€{row['market_value_in_eur'] / 1e6:.0f}M MV)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected points", f"{out['base_pts'] + out['d_pts']:.1f}",
              delta=f"{out['d_pts']:+.2f}")
    m2.metric("Expected wins", f"{out['d_wins']:+.2f}",
              delta=f"± {out['d_wins_ci']:.2f} (95% CI)", delta_color="off")
    m3.metric(f"P(top {rules.ucl_slots})",
              f"{(out['base_top4'] + out['d_top4']):.1%}",
              delta=f"{out['d_top4'] * 100:+.1f}pp")
    m4.metric("P(relegation)",
              f"{(out['base_releg'] + out['d_releg']):.1%}",
              delta=f"{out['d_releg'] * 100:+.1f}pp", delta_color="inverse")
    if out["d_wins"] > 0 and fee > 0:
        st.caption(f"≈ {out['d_wins'] / (fee / 1e7):.2f} extra wins per €10M of fee.")
