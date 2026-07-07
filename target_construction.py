"""
Phase 2 — Target Variable Construction
=======================================
Covers roadmap steps:
  2.1  Permanent vs loan labels
  2.2  Success label: minutes + MV delta  (+ binary is_successful_transfer)
  2.3  Delta transfer fee (resale label), inflation-adjusted
  2.4  Time-based train/val/test split

Inputs  (transfermarkt_data/):
  transfers.csv          player_id, transfer_date, transfer_season,
                         from_club_id, to_club_id, from/to_club_name,
                         transfer_fee, market_value_in_eur, player_name
  appearances.csv        player_id, player_club_id, date, minutes_played, ...
  player_valuations.csv  player_id, date, market_value_in_eur, ...

Output (project root):
  transfer_targets.csv   one row per PERMANENT transfer with success labels

IMPORTANT DATA NOTES
--------------------
* transfers.csv contains NO loan flag and NO transfer_type column. Loans are
  therefore detected heuristically as ROUND-TRIPS: an outbound move A->B that
  is reversed (B->A) within LOAN_RETURN_MAX_DAYS. Both legs are flagged.
  This is the only loan signal available in the dataset; it will miss
  loans-to-buy and loans whose return leg is absent, so `is_loan` is a
  best-effort flag, not ground truth.
* Minutes are credited to the DESTINATION club only (appearances.player_club_id
  == to_club_id) within the post-transfer window, per roadmap 2.2.
* The dataset's last appearance/valuation date defines label completeness.
  Transfers too recent to observe a full 2-year window get label_complete=0
  so they can be excluded from training without being silently wrong.
"""

import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
DATA_DIR = Path(__file__).resolve().parent / "transfermarkt_data"
OUT_PATH = Path(__file__).resolve().parent / "transfer_targets.csv"
RESALE_PATH = Path(__file__).resolve().parent / "resale_targets.csv"

# --- input sanity guard -------------------------------------------------- #
# Each input file: (date column, absolute minimum rows expected).
# The guard also compares against the last good run recorded in MANIFEST_PATH
# and aborts if any file shrank by >SHRINK_TOLERANCE or its max date went
# backwards -- this is what catches a partial/stale dataset swap before it
# silently shrinks the labels. Override with env ALLOW_BAD_INPUTS=1.
INPUT_FILES = {
    "transfers.csv":         ("transfer_date", 100_000),
    "player_valuations.csv": ("date",          400_000),
    "appearances.csv":       ("date",        1_500_000),
}
MANIFEST_PATH = Path(__file__).resolve().parent / ".data_manifest.json"
SHRINK_TOLERANCE = 0.05      # tolerate up to 5% fewer rows vs last good run

BIG5_CODES = {"GB1", "ES1", "L1", "IT1", "FR1"}   # PL, La Liga, Bundesliga, Serie A, Ligue 1
INFLATION_REF_YEAR = 2025        # normalise all fees to this year's money
INFLATION_MIN_SALES = 30         # min Big-5 fee-paying transfers/yr to trust the index

# Time-based split (roadmap 2.4): train < 2022, val 2022-23, test 2024-25, rest = holdout
SPLIT_TRAIN_MAX = 2021
SPLIT_VAL_RANGE = (2022, 2023)
SPLIT_TEST_RANGE = (2024, 2025)

LOAN_RETURN_MAX_DAYS = 800      # reverse move within this window => loan round-trip
POST_WINDOW_DAYS     = 730      # two seasons (~24 months) after the move
SEASON_DAYS          = 365
MINUTES_SUCCESS      = 1800     # >= 1800 mins across two seasons (roadmap 2.2)
MV_POST_LO_DAYS      = 540      # 18 months  -- MV lookup window for resale signal
MV_POST_HI_DAYS      = 900      # 30 months  (roadmap says 18-24mo; widened for coverage)
MV_POST_TARGET_DAYS  = 630      # ~21 months -- pick valuation nearest to this
MV_DELTA_CLIP        = (-1.0, 3.0)


# --------------------------------------------------------------------------- #
# Input sanity guard
# --------------------------------------------------------------------------- #
def _file_stats(name: str, datecol: str) -> tuple[int, str | None]:
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(f"Input guard: required file missing -> {path}")
    with open(path) as fh:                       # fast line count
        rows = sum(1 for _ in fh) - 1
    dmax = pd.to_datetime(pd.read_csv(path, usecols=[datecol])[datecol],
                          errors="coerce").max()
    return rows, (dmax.date().isoformat() if pd.notnull(dmax) else None)


def check_inputs(strict: bool = True) -> dict:
    """Validate input files against absolute floors and the last good run."""
    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    stats, problems = {}, []
    for name, (datecol, floor) in INPUT_FILES.items():
        rows, dmax = _file_stats(name, datecol)
        stats[name] = {"rows": rows, "max_date": dmax}
        if rows < floor:
            problems.append(f"{name}: {rows:,} rows < absolute floor {floor:,}")
        prev = manifest.get(name)
        if prev:
            if rows < prev["rows"] * (1 - SHRINK_TOLERANCE):
                problems.append(
                    f"{name}: {rows:,} rows is >{SHRINK_TOLERANCE:.0%} below "
                    f"last good run ({prev['rows']:,})"
                )
            if dmax and prev.get("max_date") and dmax < prev["max_date"]:
                problems.append(
                    f"{name}: max date {dmax} is OLDER than last good run "
                    f"({prev['max_date']})"
                )

    print("input check:")
    for name, s in stats.items():
        base = manifest.get(name, {})
        delta = f"  (prev {base.get('rows'):,}, {base.get('max_date')})" if base else "  (no prior run)"
        print(f"  {name:24} rows={s['rows']:>10,}  max_date={s['max_date']}{delta}")

    if problems:
        print("\n!! INPUT GUARD TRIPPED:")
        for p in problems:
            print("   -", p)
        if strict:
            raise SystemExit(
                "Aborting: inputs look smaller/older than the last good run. "
                "Verify the dataset download, or set ALLOW_BAD_INPUTS=1 to override."
            )
        print("   (continuing anyway: ALLOW_BAD_INPUTS=1)")
    else:
        print("  -> inputs OK (full size, not older than last good run)")
    return stats


def update_manifest(stats: dict) -> None:
    MANIFEST_PATH.write_text(json.dumps(stats, indent=2))


# --------------------------------------------------------------------------- #
# 2.1  Loan vs permanent
# --------------------------------------------------------------------------- #
def load_transfers() -> pd.DataFrame:
    t = pd.read_csv(DATA_DIR / "transfers.csv")
    t["transfer_date"] = pd.to_datetime(t["transfer_date"], errors="coerce")
    t = t.dropna(subset=["transfer_date"])
    # drop exact duplicate transfer events
    t = t.drop_duplicates(["player_id", "transfer_date", "from_club_id", "to_club_id"])
    t = t.sort_values(["player_id", "transfer_date"]).reset_index(drop=True)
    return t


def flag_loans(t: pd.DataFrame) -> pd.DataFrame:
    """Flag outbound loan legs and their return legs via round-trip detection."""
    g = t.groupby("player_id", sort=False)
    nxt_from = g["from_club_id"].shift(-1)
    nxt_to   = g["to_club_id"].shift(-1)
    nxt_date = g["transfer_date"].shift(-1)
    prv_from = g["from_club_id"].shift(1)
    prv_to   = g["to_club_id"].shift(1)
    prv_date = g["transfer_date"].shift(1)

    days_to_next = (nxt_date - t["transfer_date"]).dt.days
    days_fr_prev = (t["transfer_date"] - prv_date).dt.days

    # outbound loan: next move reverses this one within the window
    is_loan_out = (
        (nxt_from == t["to_club_id"]) & (nxt_to == t["from_club_id"])
        & days_to_next.between(1, LOAN_RETURN_MAX_DAYS)
    )
    # return leg: previous move was the reverse of this one within the window
    is_loan_return = (
        (prv_to == t["from_club_id"]) & (prv_from == t["to_club_id"])
        & days_fr_prev.between(1, LOAN_RETURN_MAX_DAYS)
    )

    t = t.copy()
    t["is_loan"] = (is_loan_out | is_loan_return).fillna(False)
    t["transfer_type"] = np.where(t["is_loan"], "loan", "permanent")
    return t


# --------------------------------------------------------------------------- #
# 2.2  Success label: minutes + MV delta
# --------------------------------------------------------------------------- #
def compute_post_minutes(perm: pd.DataFrame) -> pd.DataFrame:
    """Minutes at the destination club in year 1, year 2, and total (2 yrs)."""
    app = pd.read_csv(
        DATA_DIR / "appearances.csv",
        usecols=["player_id", "player_club_id", "date", "minutes_played"],
    )
    app["date"] = pd.to_datetime(app["date"], errors="coerce")
    app = app.dropna(subset=["date"])

    # keep only appearances for players we care about, to shrink the join
    app = app[app["player_id"].isin(perm["player_id"].unique())]

    # merge each transfer to that player's appearances, then filter by club+window
    keys = perm[["transfer_id", "player_id", "to_club_id", "transfer_date"]]
    m = keys.merge(app, on="player_id", how="left")
    same_club = m["player_club_id"] == m["to_club_id"]
    delta = (m["date"] - m["transfer_date"]).dt.days
    in_y1 = same_club & delta.between(0, SEASON_DAYS)
    in_y2 = same_club & delta.between(SEASON_DAYS + 1, POST_WINDOW_DAYS)

    mins = m["minutes_played"].fillna(0)
    s1 = m.assign(v=mins.where(in_y1, 0)).groupby("transfer_id")["v"].sum()
    s2 = m.assign(v=mins.where(in_y2, 0)).groupby("transfer_id")["v"].sum()

    out = perm[["transfer_id"]].copy()
    out["post_transfer_minutes_s1"] = out["transfer_id"].map(s1).fillna(0).astype(int)
    out["post_transfer_minutes_s2"] = out["transfer_id"].map(s2).fillna(0).astype(int)
    out["post_transfer_minutes_2yr"] = (
        out["post_transfer_minutes_s1"] + out["post_transfer_minutes_s2"]
    )
    return out


def compute_mv_post(perm: pd.DataFrame) -> pd.DataFrame:
    """Market value ~21 months after transfer; ratios vs fee and vs MV-at-move."""
    val = pd.read_csv(
        DATA_DIR / "player_valuations.csv",
        usecols=["player_id", "date", "market_value_in_eur"],
    )
    val["date"] = pd.to_datetime(val["date"], errors="coerce")
    val = val.dropna(subset=["date", "market_value_in_eur"])
    val = val[val["player_id"].isin(perm["player_id"].unique())]

    keys = perm[["transfer_id", "player_id", "transfer_date"]]
    m = keys.merge(val, on="player_id", how="left")
    delta = (m["date"] - m["transfer_date"]).dt.days
    in_win = delta.between(MV_POST_LO_DAYS, MV_POST_HI_DAYS)
    m = m[in_win].copy()
    m["dist"] = (delta[in_win] - MV_POST_TARGET_DAYS).abs()
    m = m.sort_values("dist").drop_duplicates("transfer_id", keep="first")

    out = perm[["transfer_id"]].copy()
    out["mv_post"] = out["transfer_id"].map(
        m.set_index("transfer_id")["market_value_in_eur"]
    )
    return out


def build_success_labels(perm: pd.DataFrame, last_obs: pd.Timestamp) -> pd.DataFrame:
    perm = perm.merge(compute_post_minutes(perm), on="transfer_id", how="left")
    perm = perm.merge(compute_mv_post(perm), on="transfer_id", how="left")

    fee = perm["transfer_fee"]
    mv_at = perm["market_value_in_eur"]  # MV at time of transfer (from transfers.csv)

    # resale-relative ratio (only meaningful when a real fee was paid)
    ratio = (perm["mv_post"] - fee) / fee.where(fee > 0)
    perm["mv_delta_ratio"] = ratio.clip(*MV_DELTA_CLIP)

    # appreciation vs MV-at-move (works for free transfers too)
    growth = (perm["mv_post"] - mv_at) / mv_at.where(mv_at > 0)
    perm["mv_growth_ratio"] = growth.clip(*MV_DELTA_CLIP)

    # value signal: fee-relative when fee>0, else MV-appreciation
    value_up = np.where(fee > 0, perm["mv_delta_ratio"] > 0, perm["mv_growth_ratio"] > 0)

    minutes_ok = perm["post_transfer_minutes_2yr"] >= MINUTES_SUCCESS
    have_mv = perm["mv_post"].notna()

    # label completeness: full 2-yr window must be observable
    perm["label_complete"] = (
        (perm["transfer_date"] + pd.Timedelta(days=POST_WINDOW_DAYS) <= last_obs)
        & have_mv
    )

    perm["is_successful_transfer"] = np.where(
        perm["label_complete"], (minutes_ok & value_up).astype("Int64"), pd.NA
    )
    return perm


# --------------------------------------------------------------------------- #
# 2.3  Delta transfer fee (resale label), inflation-adjusted
# --------------------------------------------------------------------------- #
def build_inflation_index(t: pd.DataFrame) -> pd.Series:
    """Average Big-5 fee-paying transfer fee per year, as a multiplier to REF year.

    index[y] = mean_big5_fee[REF] / mean_big5_fee[y]   ->   fee_y * index[y] = REF money.
    Years with too few sales fall back to the nearest trusted year.
    """
    clubs = pd.read_csv(DATA_DIR / "clubs.csv", usecols=["club_id", "domestic_competition_id"])
    big5 = set(clubs.loc[clubs.domestic_competition_id.isin(BIG5_CODES), "club_id"])

    paid = t[(t.transfer_fee > 0) & (t.to_club_id.isin(big5))].copy()
    paid["yr"] = paid.transfer_date.dt.year
    grp = paid.groupby("yr").transfer_fee.agg(["mean", "count"])
    grp = grp[grp["count"] >= INFLATION_MIN_SALES]
    ref_mean = grp.loc[INFLATION_REF_YEAR, "mean"]
    index = (ref_mean / grp["mean"]).rename("infl_mult")
    # reindex to full span, forward/back fill years that lacked volume
    full = range(int(t.transfer_date.dt.year.min()), int(t.transfer_date.dt.year.max()) + 1)
    return index.reindex(full).interpolate().ffill().bfill()


def build_resale_labels(perm: pd.DataFrame, infl: pd.Series) -> pd.DataFrame:
    """Pair each arrival at a club with the player's subsequent departure from it."""
    p = perm.sort_values(["player_id", "transfer_date"]).copy()
    g = p.groupby("player_id", sort=False)
    sell_fee  = g["transfer_fee"].shift(-1)
    sell_from = g["from_club_id"].shift(-1)
    sell_date = g["transfer_date"].shift(-1)
    sell_club = g["to_club_id"].shift(-1)
    sell_name = g["to_club_name"].shift(-1)

    # a true buy->sell pair: the next move departs the club we just joined
    is_pair = (sell_from == p["to_club_id"]) & p["transfer_fee"].notna() & sell_fee.notna()
    r = p[is_pair].copy()
    r["buy_date"] = r["transfer_date"]
    r["buy_club_id"] = r["to_club_id"]
    r["buy_club_name"] = r["to_club_name"]
    r["buy_fee"] = r["transfer_fee"]
    r["sell_date"] = sell_date[is_pair]
    r["sell_club_id"] = sell_club[is_pair]
    r["sell_club_name"] = sell_name[is_pair]
    r["sell_fee"] = sell_fee[is_pair]

    r["holding_years"] = (r.sell_date - r.buy_date).dt.days / 365.25
    r["resale_profit"] = r.sell_fee - r.buy_fee

    buy_yr = r.buy_date.dt.year.map(infl)
    sell_yr = r.sell_date.dt.year.map(infl)
    r["buy_fee_adj"] = r.buy_fee * buy_yr
    r["sell_fee_adj"] = r.sell_fee * sell_yr
    r["resale_profit_adj"] = r.sell_fee_adj - r.buy_fee_adj
    # log-safe ROI on the buy (only where a real fee was paid)
    r["resale_roi_adj"] = (r.resale_profit_adj / r.buy_fee_adj.where(r.buy_fee > 0))

    cols = [
        "player_id", "player_name",
        "buy_date", "buy_club_id", "buy_club_name", "buy_fee", "buy_fee_adj",
        "sell_date", "sell_club_id", "sell_club_name", "sell_fee", "sell_fee_adj",
        "holding_years", "resale_profit", "resale_profit_adj", "resale_roi_adj",
    ]
    return r[cols].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2.4  Time-based split
# --------------------------------------------------------------------------- #
def assign_split(dates: pd.Series) -> pd.Series:
    yr = dates.dt.year
    out = pd.Series("holdout", index=dates.index)   # 2026+ / unscheduled
    out[yr <= SPLIT_TRAIN_MAX] = "train"
    out[yr.between(*SPLIT_VAL_RANGE)] = "val"
    out[yr.between(*SPLIT_TEST_RANGE)] = "test"
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    # input guard first -- abort on a partial/stale dataset swap
    input_stats = check_inputs(strict=os.environ.get("ALLOW_BAD_INPUTS") != "1")
    print()

    t = load_transfers()
    t = flag_loans(t)
    t["transfer_id"] = t.index.astype(int)

    # last observable date drives completeness (min of the two source horizons)
    app_max = pd.read_csv(DATA_DIR / "appearances.csv", usecols=["date"])["date"].max()
    val_max = pd.read_csv(DATA_DIR / "player_valuations.csv", usecols=["date"])["date"].max()
    last_obs = min(pd.to_datetime(app_max), pd.to_datetime(val_max))

    perm = t[t["transfer_type"] == "permanent"].copy()
    perm = build_success_labels(perm, last_obs)
    perm["split"] = assign_split(perm["transfer_date"])      # 2.4

    cols = [
        "transfer_id", "player_id", "player_name", "transfer_date", "transfer_season",
        "from_club_id", "from_club_name", "to_club_id", "to_club_name",
        "transfer_fee", "market_value_in_eur", "transfer_type",
        "post_transfer_minutes_s1", "post_transfer_minutes_s2", "post_transfer_minutes_2yr",
        "mv_post", "mv_delta_ratio", "mv_growth_ratio",
        "label_complete", "is_successful_transfer", "split",
    ]
    perm[cols].to_csv(OUT_PATH, index=False)

    # ---- 2.3 resale labels (own file; one row per buy->sell round) ----
    infl = build_inflation_index(t)
    resale = build_resale_labels(perm, infl)
    resale["split"] = assign_split(resale["sell_date"])      # split on the SELL event
    resale.to_csv(RESALE_PATH, index=False)

    # ---------------- summary ----------------
    n_all = len(t)
    n_loan = int(t["is_loan"].sum())
    n_perm = len(perm)
    n_complete = int(perm["label_complete"].sum())
    lab = perm.loc[perm["label_complete"] == True, "is_successful_transfer"]
    print(f"last observable date : {last_obs.date()}")
    print(f"transfers (deduped)  : {n_all:,}")
    print(f"  loans (round-trip) : {n_loan:,}")
    print(f"  permanent          : {n_perm:,}")
    print(f"permanent w/ complete labels : {n_complete:,}")
    if len(lab):
        print(f"  successful  : {int((lab==1).sum()):,} ({(lab==1).mean():.1%})")
        print(f"  unsuccessful: {int((lab==0).sum()):,} ({(lab==0).mean():.1%})")

    print("\nsplit (permanent transfers):")
    print(perm["split"].value_counts().reindex(["train","val","test","holdout"]).to_string())

    print(f"\nresale pairs (buy->sell) : {len(resale):,}")
    rp = resale[resale.buy_fee > 0]
    print(f"  with a real buy fee    : {len(rp):,}")
    print(f"  median holding (yrs)   : {resale.holding_years.median():.1f}")
    print(f"  median adj. profit     : EUR {rp.resale_profit_adj.median()/1e6:,.2f}M")
    print(f"  profitable share       : {(rp.resale_profit_adj>0).mean():.1%}")
    print("  split:", resale['split'].value_counts().to_dict())

    # record this good run so a later partial swap can be detected
    update_manifest(input_stats)
    print(f"\nsaved -> {OUT_PATH.name}, {RESALE_PATH.name}  (manifest updated)")


if __name__ == "__main__":
    main()
