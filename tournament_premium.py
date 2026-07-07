"""
Phase 3.4 — Tournament-Premium Feature
======================================
Players who feature at a major summer tournament command a 15–30% fee premium in
the window right after. This flags transfers in that window for players who
actually appeared, using tournament_appearances.csv (from
extract_tournament_appearances.py).

Output: tournament_premium.csv  (keyed by transfer_id; joins transfer_targets)
    tournament_summer       : 1 if the move is in the post-tournament window AND
                              the player appeared in that tournament
    post_tournament         : which tournament triggered it
    tournament_matches      : matches the player played there (involvement weight;
                              StatsBomb minutes were unavailable, so matches stands in)
    days_after_tournament   : transfer_date − tournament end

LOOKAHEAD-SAFE: the tournament always ends strictly before the transfer date.

DATE QUIRKS handled explicitly:
  * Euro 2020 was PLAYED in summer 2021 (COVID) -> window is 2021.
  * 2022 World Cup was in Nov–Dec 2022 (Qatar) -> following window is winter 2023.
Player identity bridges StatsBomb -> Transfermarkt by normalised name (accent-
stripped, lowercased); ambiguous names resolve to the highest-value player.
"""

import difflib
import unicodedata
from collections import defaultdict
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

try:
    from rapidfuzz import process, fuzz
    _HAVE_RF = True
except ImportError:
    _HAVE_RF = False

FUZZY_THRESHOLD = 88      # 0–100; strict, to avoid false-positive name matches

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
APP_PATH = HERE / "tournament_appearances.csv"
OUT_PATH = HERE / "tournament_premium.csv"

WINDOW_DAYS = 150          # post-tournament "summer window" (covers Jul–early Dec)

# (tournament, year) -> actual end date of the tournament
TOURNEY_END = {
    ("World Cup", 2018):    pd.Timestamp("2018-07-15"),
    ("World Cup", 2022):    pd.Timestamp("2022-12-18"),
    ("Euro", 2020):         pd.Timestamp("2021-07-11"),   # played 2021
    ("Euro", 2024):         pd.Timestamp("2024-07-14"),
    ("Copa America", 2024): pd.Timestamp("2024-07-14"),
}


def norm(s) -> str | None:
    if pd.isna(s):
        return None
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower().strip()


def build_matcher():
    """Exact name->tmid dict, plus a fuzzy candidate pool of capped internationals
    (the population tournament players come from) blocked by first letter for speed.
    Highest-value player wins on tie."""
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "name", "international_caps", "highest_market_value_in_eur"])
    p["n"] = p["name"].map(norm)
    p = p.dropna(subset=["n"]).sort_values("highest_market_value_in_eur", ascending=False)
    exact = p.drop_duplicates("n").set_index("n")["player_id"].to_dict()

    pool = p[p["international_caps"].fillna(0) > 0].drop_duplicates("n")
    cand_ids = dict(zip(pool["n"], pool["player_id"]))
    blocks = defaultdict(list)
    for nm in pool["n"]:
        blocks[nm[:1]].append(nm)
    return exact, dict(blocks), cand_ids


def match_one(n, exact, blocks, cand_ids):
    """Return (player_id, method) — exact first, then strict fuzzy within first-letter block."""
    if n is None:
        return (np.nan, None)
    if n in exact:
        return (exact[n], "exact")
    cands = blocks.get(n[:1], [])
    if not cands:
        return (np.nan, None)
    if _HAVE_RF:
        res = process.extractOne(n, cands, scorer=fuzz.token_sort_ratio, score_cutoff=FUZZY_THRESHOLD)
        if res:
            return (cand_ids[res[0]], "fuzzy")
    else:
        close = difflib.get_close_matches(n, cands, n=1, cutoff=FUZZY_THRESHOLD / 100)
        if close:
            return (cand_ids[close[0]], "fuzzy")
    return (np.nan, None)


def main() -> None:
    if not APP_PATH.exists():
        raise SystemExit(f"Missing {APP_PATH.name} — run extract_tournament_appearances.py first.")

    app = pd.read_csv(APP_PATH)
    exact, blocks, cand_ids = build_matcher()
    # resolve each distinct normalised name once (exact -> fuzzy)
    app["n"] = app["sb_player_name"].map(norm)
    resolved = {n: match_one(n, exact, blocks, cand_ids) for n in app["n"].dropna().unique()}
    app["player_id"] = app["n"].map(lambda n: resolved.get(n, (np.nan, None))[0])
    app["match_method"] = app["n"].map(lambda n: resolved.get(n, (np.nan, None))[1])
    matched = app["player_id"].notna().mean()
    n_exact = (app["match_method"] == "exact").mean()
    n_fuzzy = (app["match_method"] == "fuzzy").mean()
    app = app.dropna(subset=["player_id"]).copy()
    app["player_id"] = app["player_id"].astype(int)
    app["end_date"] = [TOURNEY_END.get((t, y)) for t, y in zip(app["tournament"], app["year"])]
    app = app.dropna(subset=["end_date"])

    # transfers
    t = pd.read_csv(HERE / "transfer_targets.csv", parse_dates=["transfer_date"])
    t = t[t["transfer_type"] == "permanent"].copy()

    # join player's tournaments, keep those whose window contains the transfer date
    m = t[["transfer_id", "player_id", "transfer_date"]].merge(
        app[["player_id", "tournament", "year", "matches", "end_date"]],
        on="player_id", how="inner")
    m["days_after"] = (m["transfer_date"] - m["end_date"]).dt.days
    m = m[m["days_after"].between(0, WINDOW_DAYS)]

    # one row per transfer: take the tournament with the most matches (biggest role)
    m = m.sort_values("matches", ascending=False).drop_duplicates("transfer_id")

    out = t[["transfer_id", "player_id", "player_name", "transfer_date"]].copy()
    out = out.merge(
        m[["transfer_id", "tournament", "matches", "days_after"]].rename(
            columns={"tournament": "post_tournament", "matches": "tournament_matches",
                     "days_after": "days_after_tournament"}),
        on="transfer_id", how="left")
    out["tournament_summer"] = out["post_tournament"].notna().astype(int)
    out["tournament_matches"] = out["tournament_matches"].fillna(0).astype(int)
    out.to_csv(OUT_PATH, index=False)

    flagged = out[out.tournament_summer == 1]
    print(f"matcher: {'rapidfuzz' if _HAVE_RF else 'difflib (install rapidfuzz for better)'}")
    print(f"name match rate (SB->TM): {matched:.1%}  (exact {n_exact:.1%} + fuzzy {n_fuzzy:.1%})")
    print(f"permanent transfers      : {len(out):,}")
    print(f"tournament_summer flagged: {len(flagged):,} ({out.tournament_summer.mean():.2%})")
    print("\nby triggering tournament:")
    print(flagged.post_tournament.value_counts().to_string())
    print("\nsample flagged moves (high tournament involvement):")
    for _, r in flagged.sort_values("tournament_matches", ascending=False).head(10).iterrows():
        print(f"   {r.player_name:22} {str(r.transfer_date.date())}  after {r.post_tournament} "
              f"({r.tournament_matches} matches, +{int(r.days_after_tournament)}d)")
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
