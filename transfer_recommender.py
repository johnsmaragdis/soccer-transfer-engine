"""
Streamlit GUI for the transfer recommendation engine
=====================================================
A browser front-end for recommendation_engine.py — pick a club, optionally a
position and intent preset, and get ranked signings as sortable tables.

Run from the project directory:
    pip install streamlit                 # one-time
    streamlit run app.py

It then opens in your browser. Everything is read-only over the same CSVs the
CLI uses; no model is fitted here (market value is the fee proxy).
"""

import pandas as pd
import streamlit as st

import recommendation_engine as re

POS_GROUPS = ["GK", "CB", "LB", "RB", "DM", "CM", "AM", "LW", "RW", "ST"]
PRESET_HELP = {
    "balanced": "Even mix of quality, proven impact, resale upside and fit.",
    "title_challenger": "Leans into proven, prime-age quality over resale.",
    "trader": "Prioritises young, high-resale-upside players to sell on.",
    "learned": "Quality/proven/resale re-weighted by a guardrailed fit on past "
               "transfer outcomes (only adopted if it beats the hand weights "
               "out-of-time; otherwise identical to balanced).",
}

st.set_page_config(page_title="Transfer Recommender", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner="Loading data (first run only)…")
def load_data():
    """Heavy load() from the engine, cached so it runs once per session."""
    return re.load()


def club_options(clubs, p):
    """Club names that actually have a current squad, sorted, de-duplicated.
    find_club() resolves any duplicate name to the most-valuable club, mirroring
    the CLI, so we only need the unique display names here."""
    active = set(p["current_club_id"].unique())
    names = clubs[clubs.index.isin(active)]["name"].dropna().unique().tolist()
    return sorted(names, key=str.lower)


def recs_to_frame(recs_df):
    """Turn one position's recommendation DataFrame into a tidy display table."""
    rows = []
    for _, r in recs_df.iterrows():
        tags = []
        if r.hg > 0:
            tags.append("homegrown")
        if r.age <= 22:
            tags.append("young")
        if r.get("availability", 0) >= 0.85 and r.age >= 24:
            tags.append("durable")
        if r.get("skill", 0) >= 0.5:
            tags.append("ball-winner" if r.pos_group in re.DEF_GROUPS else "finisher")
        if r.get("euro_exp", 0) >= re.EURO_MIN_FOR_TAG:
            tags.append("continental")
        rows.append({
            "Player": r["name"],
            "Profile": r.get("url"),
            "Age": round(r.age),
            "Current club": r.club_name,
            "Fee ≈ (€M)": round(r.get("fee_est", r.market_value_in_eur) / 1e6, 1),
            "MV (€M)": round(r.market_value_in_eur / 1e6, 1),
            "All-in (€M)": round(r.est_cost / 1e6, 1),
            "Score": round(r.score, 3),
            "Tags": ", ".join(tags),
        })
    return pd.DataFrame(rows)


st.title("⚽ Transfer recommendations")
st.caption("Pick a club and get realistic, affordable signings for its squad needs.")

try:
    p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan, premium, resale = load_data()
except Exception as e:
    st.error(f"Could not load the data files. Make sure you've run the pipeline first.\n\n{e}")
    st.stop()

with st.sidebar:
    st.header("Options")
    club_name = st.selectbox("Club", club_options(clubs, p), index=None,
                             placeholder="Type to search…")
    positions = st.multiselect("Positions (optional)", POS_GROUPS,
                               help="Leave empty to use the auto-detected squad needs.")
    preset = st.radio("Intent", re.available_presets(), index=0,
                      format_func=lambda k: k.replace("_", " "))
    st.caption(PRESET_HELP.get(preset, ""))
    top_n = st.slider("Recommendations per position", 1, 10, 5)
    go = st.button("Recommend", type="primary", use_container_width=True,
                   disabled=club_name is None)

if club_name is None:
    st.info("Choose a club in the sidebar to begin.")
    st.stop()

if go:
    cid, others = re.find_club(clubs, p, club_name)
    if cid is None:
        st.error(f"No club matching '{club_name}'.")
        st.stop()
    if others:
        st.caption(f"Multiple clubs matched — using **{clubs.loc[cid, 'name']}** "
                   f"(others: {', '.join(others)}).")

    out = re.recommend(cid, p, clubs, needs, ts, cmap, rivalries, fee_budgets, on_loan,
                       premium, resale, preset=preset, top_n=top_n, positions=positions or None)
    if out is None:
        st.error("Club not found in the index.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Squad value", f"€{out['squad_value']/1e6:,.0f}M")
    c2.metric("Max single fee ≈", f"€{out['budget']/1e6:,.0f}M",
              help="Realistic single-deal FEE ceiling from the club's revealed spending. "
                   "Candidates are filtered so their fee (≈ market value) stays under this.")
    c3.metric("Mode", out["preset"].replace("_", " "))
    st.caption("**Fee ≈ (€M)** is the fee estimate — MV adjusted for age (a youth premium that fades to "
               "a discount with age) and contract length (expiring players discounted) — and is the "
               "budget-gated number, so every result is within the max single fee above. **MV (€M)** is the "
               "raw market value for reference. **All-in (€M)** adds ~4 seasons of projected wages on top of "
               "the fee, so it is expected to be larger than the single-fee ceiling — it's the total contract "
               "cost, not the transfer fee.")

    header = f"{out['club']}  ·  {out['league']}"
    if out["hg_need"]:
        header += "  ·  homegrown-short"
    st.subheader(header)

    needs_str = ", ".join(f"{k} ×{int(v)}" for k, v in out["needs"].items()) or "none flagged"
    st.write(f"**Needs:** {needs_str}")

    if not out["recs"]:
        st.warning("No candidates found within budget for the flagged needs. "
                   "Try a position override or a different preset.")
    for grp, recs in out["recs"].items():
        why = ", ".join(out["reasons"].get(grp, [])) or "need"
        st.markdown(f"#### {grp}  — *{why}*")
        df = recs_to_frame(recs)
        st.dataframe(
            df, hide_index=True, use_container_width=True,
            column_config={
                "Profile": st.column_config.LinkColumn(
                    "Profile", display_text="Transfermarkt ↗",
                    help="Open the player's Transfermarkt profile"),
            },
        )
