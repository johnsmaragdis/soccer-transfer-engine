"""
Streamlit entrypoint — multipage navigation
===========================================
Run from the project directory:
    streamlit run app.py

Pages:
- Transfer recommender (transfer_recommender.py) — pick a club, get signings.
- Season predictor (pages/1_Season_predictor.py) — Monte Carlo season odds
  from the sibling League Predictor project, plus what-if signing pricing.

This file only wires up navigation so the sidebar shows proper page names
(the default naming would label the main page "app"). On streamlit < 1.36
(no st.navigation) it falls back to running the recommender directly; the
Season predictor page is then auto-discovered from pages/ under its
filename-derived label.
"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

if hasattr(st, "navigation"):
    pg = st.navigation([
        st.Page("transfer_recommender.py", title="Transfer recommender",
                icon="⚽", default=True),
        st.Page("pages/1_Season_predictor.py", title="Season predictor",
                icon="🎲"),
    ])
    pg.run()
else:                       # legacy multipage: just run the recommender here
    exec(compile((HERE / "transfer_recommender.py").read_text(),
                 "transfer_recommender.py", "exec"))
