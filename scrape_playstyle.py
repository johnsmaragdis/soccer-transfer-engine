"""
ScraperFC FBref Scraper — team style + player advanced stats  (run LOCALLY)
==========================================================================
scrape_all_stats(year, league) returns {category: (squad_stats, opponent_stats,
player_stats)}. We use:
  * squad_stats  -> team STYLE axes (domestic leagues only)         -> playstyle.csv
  * player_stats -> per-player ADVANCED profile (xG, progression,
                    creation, defensive actions) for domestic leagues
                    AND the European cups                            -> player_advanced.csv

The player file is the big win: advanced per-player stats for non-Big-5 leagues
and continental competitions, which the current pipeline lacks.

VERIFY before a long run: league names match your ScraperFC (see error list),
year format is "YYYY-YYYY", and the column finders match the real FBref headers
(run one league first and eyeball the output).  FBref rate-limits hard — SLEEP
between calls.  Names map to TM ids by fuzzy match on a per-league club pool.
"""

import sys
import time
import unicodedata
import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

try:
    import ScraperFC as sfc
except ImportError:
    sys.exit("ScraperFC not installed.  pip install ScraperFC")
try:
    from rapidfuzz import process, fuzz
    _RF = True
except ImportError:
    import difflib
    _RF = False

DATA_DIR = tc.DATA_DIR
HERE = Path(__file__).resolve().parent
STYLE_OUT = HERE / "playstyle.csv"
PLAYER_OUT = HERE / "player_advanced.csv"
SLEEP = 5

# domestic leagues (intersection of TM data and ScraperFC) -> TM competition_id
DOMESTIC = {
    "England Premier League": "GB1", "Spain La Liga": "ES1", "Italy Serie A": "IT1",
    "Germany Bundesliga": "L1", "France Ligue 1": "FR1", "Netherlands Eredivisie": "NL1",
    "Portugal Primeira Liga": "PO1", "Belgium Pro League": "BE1", "Turkiye Super Lig": "TR1",
    "Brazil Serie A": "BRA1", "USA MLS": "MLS1", "Saudi Arabia Pro League": "SA1",
    # Scotland (SC1) not in ScraperFC; Russia excluded (sanctions)
}
# continental cups -> TM competition_id (player stats only — "performs in Europe")
CUPS = {
    "UEFA Champions League": "CL", "UEFA Europa League": "EL", "UEFA Conference League": "UCOL",
}
SEASONS = ["2023-2024", "2024-2025", "2025-2026"]


def norm(s):
    if pd.isna(s):
        return None
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def flat(df):
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(x) for x in c if str(x) != "nan").strip("_") for c in df.columns]
    else:
        df.columns = [str(c) for c in df.columns]
    return df


def find(df, *kws):
    for c in df.columns:
        cl = c.lower()
        if all(k in cl for k in kws):
            return c
    return None


def get_cat(d, *kws):
    for k, v in d.items():
        if all(w in k.lower() for w in kws):
            return v
    return pd.DataFrame()


def col(df, *names):
    """Match a column by its trailing stat-name (FBref headers flatten to e.g.
    'Tackles_Mid 3rd', 'Unnamed: 15_level_0_Int'). Exact suffix first, then contains."""
    suff = {c: str(c).split("_")[-1].strip().lower() for c in df.columns}
    for name in names:
        nl = name.lower()
        for c, s in suff.items():
            if s == nl:
                return c
        for c, s in suff.items():
            if nl in s:
                return c
    return None


def _pick(val, *kws):
    """Each category value is a dict {'squad'/'opponent'/'player': df}. Return the
    sub-table whose key matches a keyword. Falls back to tuple/list by position."""
    if isinstance(val, dict):
        for k, df in val.items():
            if any(w in str(k).lower() for w in kws):
                return df
        return None
    if isinstance(val, (tuple, list)):
        idx = {"squad": 0, "player": 2}.get(kws[0])
        return val[idx] if (idx is not None and len(val) > idx) else None
    return None


def scrape_league_season(fb, league, year):
    raw = fb.scrape_all_stats(year=year, league=league)
    squad, player = {}, {}
    for cat, val in raw.items():
        s, p = _pick(val, "squad", "team"), _pick(val, "player")
        if isinstance(s, pd.DataFrame) and not s.empty:
            squad[cat] = flat(s)
        if isinstance(p, pd.DataFrame) and not p.empty:
            player[cat] = flat(p)
    return squad, player


# --------------------------------------------------------------------------- #
# team style (squad tables)
# --------------------------------------------------------------------------- #
def _num(series):
    """FBref numbers can carry thousands commas -> strip before converting."""
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False), errors="coerce")


def team_axes(squad):
    """possession = Poss%; directness = carry progression / total progression
    (progressive DISTANCE, since FBref squad tables give PrgDist not a PrgC count);
    press = tackles in mid+att third + interceptions. Maps by squad name (merge was
    silently mis-aligning)."""
    poss = get_cat(squad, "possession")
    pas = get_cat(squad, "passing")
    dfn = get_cat(squad, "defensiv")
    if poss.empty or pas.empty:
        return pd.DataFrame()
    base = pd.DataFrame({"squad": poss[col(poss, "Squad")].astype(str).str.strip()})
    base["possession"] = _num(poss[col(poss, "Poss")]) if col(poss, "Poss") else np.nan
    base["carry_prg"] = _num(poss[col(poss, "PrgDist")]) if col(poss, "PrgDist") else np.nan

    if col(pas, "PrgDist"):
        m = dict(zip(pas[col(pas, "Squad")].astype(str).str.strip(), _num(pas[col(pas, "PrgDist")])))
        base["pass_prg"] = base["squad"].map(m)
    else:
        base["pass_prg"] = np.nan

    if not dfn.empty:
        parts = [c for c in [col(dfn, "Mid 3rd"), col(dfn, "Att 3rd"), col(dfn, "Int")] if c]
        press = sum((_num(dfn[c]) for c in parts), start=pd.Series(0.0, index=dfn.index)) if parts else None
        m = dict(zip(dfn[col(dfn, "Squad")].astype(str).str.strip(), press)) if press is not None else {}
        base["press"] = base["squad"].map(m)
    else:
        base["press"] = np.nan

    base["directness"] = base["carry_prg"] / (base["carry_prg"] + base["pass_prg"])
    return base[["squad", "possession", "directness", "press"]].dropna(subset=["squad"])


# --------------------------------------------------------------------------- #
# player advanced profile (player tables, per-90)
# --------------------------------------------------------------------------- #
def player_profile(player):
    """Per-90 advanced profile, merged across categories on Player ID.
    NOTE: this ScraperFC version exposes no xG column, so creativity is captured by
    SCA/GCA (shot/goal-creating actions) — arguably a better style signal anyway."""
    std = get_cat(player, "standard")
    if std.empty:
        return pd.DataFrame()
    s = pd.DataFrame({
        "pid": std[col(std, "Player ID")],
        "player": std[col(std, "Player")].astype(str),
        "squad": std[col(std, "Squad")].astype(str),
        "nineties": pd.to_numeric(std[col(std, "90s")], errors="coerce"),
    }).dropna(subset=["pid"])
    nineties = s.groupby("pid")["nineties"].sum()                 # sum across clubs if transferred
    main = s.sort_values("nineties", ascending=False).drop_duplicates("pid").set_index("pid")
    base = pd.DataFrame({"pid": nineties.index})
    base["player"] = base["pid"].map(main["player"])
    base["squad"] = base["pid"].map(main["squad"])
    base["nineties"] = base["pid"].map(nineties)

    def per90(catkw, statname, out):
        t = get_cat(player, catkw)
        tp = col(t, "Player ID") if not t.empty else None
        c = col(t, statname) if not t.empty else None
        if not (tp and c):
            base[out] = np.nan; return
        agg = (pd.DataFrame({"pid": t[tp], "v": pd.to_numeric(t[c], errors="coerce")})
               .groupby("pid")["v"].sum())
        base[out] = (base["pid"].map(agg) / base["nineties"]).round(4)

    per90("shooting", "Sh", "shots_p90")
    per90("passing", "KP", "key_passes_p90")
    per90("passing", "PrgDist", "prog_pass_dist_p90")
    per90("creation", "SCA", "sca_p90")
    per90("creation", "GCA", "gca_p90")
    per90("defensiv", "TklW", "tackles_p90")
    per90("defensiv", "Int", "interceptions_p90")
    per90("possession", "PrgDist", "prog_carry_dist_p90")
    return base.dropna(subset=["player"])


def map_clubs(df):
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "name", "domestic_competition_id"])
    clubs["n"] = clubs["name"].map(norm)
    out = []
    for comp, sub in df.groupby("tm_comp"):
        pool = clubs[clubs.domestic_competition_id == comp] if comp in set(clubs.domestic_competition_id) else clubs
        names, ids = pool["n"].tolist(), dict(zip(pool["n"], pool["club_id"]))
        for _, r in sub.iterrows():
            q = norm(r["squad"]); cid = ids.get(q)
            if cid is None and names:
                if _RF:
                    m = process.extractOne(q, names, scorer=fuzz.token_sort_ratio, score_cutoff=80)
                    cid = ids[m[0]] if m else None
                else:
                    m = difflib.get_close_matches(q, names, n=1, cutoff=0.8)
                    cid = ids[m[0]] if m else None
            rr = r.to_dict(); rr["club_id"] = cid; out.append(rr)
    return pd.DataFrame(out)


def main():
    fb = sfc.FBref()
    style_frames, player_frames = [], []
    targets = [(lg, comp, "domestic") for lg, comp in DOMESTIC.items()] + \
              [(lg, comp, "cup") for lg, comp in CUPS.items()]
    for league, comp, kind in targets:
        for year in SEASONS:
            try:
                squad, player = scrape_league_season(fb, league, year)
            except Exception as e:
                print(f"  ! {league} {year}: {e}"); time.sleep(SLEEP); continue
            if kind == "domestic":
                ax = team_axes(squad)
                if not ax.empty:
                    ax["tm_comp"] = comp; ax["season_start"] = int(year.split("-")[0])
                    style_frames.append(ax)
            pp = player_profile(player)
            if not pp.empty:
                pp["tm_comp"] = comp; pp["season_start"] = int(year.split("-")[0]); pp["competition"] = league
                player_frames.append(pp)
            print(f"  + {league} {year}: {0 if (kind=='cup' or team_axes(squad).empty) else len(team_axes(squad))} teams, "
                  f"{len(pp)} players")
            time.sleep(SLEEP)

    if style_frames:
        s = map_clubs(pd.concat(style_frames, ignore_index=True))
        for axis in ["possession", "directness", "press"]:
            s[f"{axis}_z"] = s.groupby(["tm_comp", "season_start"])[axis].transform(
                lambda x: (x - x.mean()) / x.std() if x.std(skipna=True) else 0.0).round(3)
        s.to_csv(STYLE_OUT, index=False)
        print(f"\nteam style: {len(s):,} club-seasons | mapped {s.club_id.notna().mean():.0%} -> {STYLE_OUT.name}")
    if player_frames:
        pl = pd.concat(player_frames, ignore_index=True)
        pl.to_csv(PLAYER_OUT, index=False)
        print(f"player advanced: {len(pl):,} player-comp-seasons (incl cups) -> {PLAYER_OUT.name}")


if __name__ == "__main__":
    main()
