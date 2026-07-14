"""Gated Transfermarkt data updater.
=====================================
Downloads the latest dcaribou snapshot (Kaggle mirror: davidcariboo/player-scores)
and swaps it in ONLY if it contains more data than the current one. Newer
releases sometimes silently drop rows/columns present in older versions, so an
update is accepted only when it passes every gate below; otherwise the current
data is kept untouched.

Both the transfer recommender and the League Predictor simulator read the same
transfermarkt_data/ folder, so one accepted update serves both.

Gates (new snapshot vs current):
  1. Every current CSV file must exist in the new snapshot.
  2. No CSV may have fewer columns, and no current column may disappear.
  3. No CSV may have fewer rows.
  4. games.csv: for every (competition_id, season) pair in the current data,
     the new snapshot must have at least as many games.
  5. Progress: at least one table strictly grew, or games.csv's max date is newer.

On acceptance: current folder -> transfermarkt_data_backup/ (previous backup
replaced), staging -> transfermarkt_data/, then optionally rebuild the
simulator's matches_clean.csv (--rebuild).

Usage (on your machine — needs network + Kaggle credentials):
    pip install kaggle                      # once
    # put your API token at ~/.kaggle/kaggle.json (kaggle.com -> Settings -> Create New Token)
    python update_data.py                   # download, gate, swap if better
    python update_data.py --rebuild         # ... and rebuild matches_clean.csv
    python update_data.py --from-zip f.zip  # use an already-downloaded archive
    python update_data.py --check DIR       # gate-check a folder, no swap
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CURRENT = HERE / "transfermarkt_data"
BACKUP = HERE / "transfermarkt_data_backup"
KAGGLE_DATASET = "davidcariboo/player-scores"


# ------------------------------------------------------------------ helpers

def csv_meta(path: Path) -> tuple[int, list[str]]:
    """(row count, column names) without loading the file into memory."""
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    with open(path, "rb") as f:
        rows = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
    return max(rows - 1, 0), cols  # minus header; tolerate no trailing newline


def games_by_comp_season(path: Path) -> pd.Series:
    g = pd.read_csv(path, usecols=["competition_id", "season"])
    return g.groupby(["competition_id", "season"]).size()


def max_game_date(path: Path) -> str:
    return str(pd.read_csv(path, usecols=["date"])["date"].max())


# --------------------------------------------------------------------- gate

def gate(new_dir: Path, cur_dir: Path = CURRENT) -> tuple[bool, list[str]]:
    """Return (accept, report lines). Accept only if new ⊇ current."""
    lines, ok, grew = [], True, False

    for cur_file in sorted(cur_dir.glob("*.csv")):
        new_file = new_dir / cur_file.name
        if not new_file.exists():
            lines.append(f"FAIL  {cur_file.name}: missing from new snapshot")
            ok = False
            continue
        cr, cc = csv_meta(cur_file)
        nr, nc = csv_meta(new_file)
        lost_cols = set(cc) - set(nc)
        if lost_cols:
            lines.append(f"FAIL  {cur_file.name}: columns dropped: {sorted(lost_cols)}")
            ok = False
        if nr < cr:
            lines.append(f"FAIL  {cur_file.name}: rows {cr:,} -> {nr:,} (regression)")
            ok = False
        else:
            tag = "grew" if nr > cr else "same"
            lines.append(f"ok    {cur_file.name}: rows {cr:,} -> {nr:,} ({tag})")
            grew |= nr > cr

    # per (competition, season) game counts — the regression the manifest guard
    # in League Predictor exists for
    if (cur_dir / "games.csv").exists() and (new_dir / "games.csv").exists():
        cur_cs = games_by_comp_season(cur_dir / "games.csv")
        new_cs = games_by_comp_season(new_dir / "games.csv")
        shrunk = cur_cs[cur_cs.gt(new_cs.reindex(cur_cs.index, fill_value=0))]
        if len(shrunk):
            ok = False
            lines.append(f"FAIL  games.csv: {len(shrunk)} (competition, season) pairs lost games:")
            for (comp, season), n in shrunk.head(10).items():
                have = int(new_cs.get((comp, season), 0))
                lines.append(f"        {comp} {season}: {n} -> {have}")
        else:
            lines.append(f"ok    games.csv: all {len(cur_cs)} (competition, season) pairs intact")
        cur_d, new_d = max_game_date(cur_dir / "games.csv"), max_game_date(new_dir / "games.csv")
        lines.append(f"      max game date {cur_d} -> {new_d}")
        grew |= new_d > cur_d

    if ok and not grew:
        ok = False
        lines.append("VERDICT: no new data — keeping current snapshot")
    elif ok:
        lines.append("VERDICT: accepted — new snapshot is a superset with new data")
    else:
        lines.append("VERDICT: REJECTED — current snapshot kept")
    return ok, lines


# ----------------------------------------------------------------- download

def download(staging: Path) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("kaggle package not installed: pip install kaggle "
                 "(and put your API token at ~/.kaggle/kaggle.json)")
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {KAGGLE_DATASET} …")
    api.dataset_download_files(KAGGLE_DATASET, path=str(staging), unzip=True)


def unzip(archive: Path, staging: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        z.extractall(staging)


def flatten(staging: Path) -> Path:
    """Return the directory inside staging that actually holds the CSVs."""
    if list(staging.glob("*.csv")):
        return staging
    for sub in staging.rglob("games.csv"):
        return sub.parent
    sys.exit(f"No CSVs found under {staging}")


# --------------------------------------------------------------------- swap

def swap(new_dir: Path) -> None:
    if BACKUP.exists():
        shutil.rmtree(BACKUP)
    CURRENT.rename(BACKUP)
    shutil.move(str(new_dir), str(CURRENT))
    print(f"Swapped in. Previous data kept at {BACKUP.name}/")


def rebuild() -> None:
    lp = HERE.parent / "League Predictor"
    script = lp / "match_dataset.py"
    if not script.exists():
        print(f"note: {script} not found — skipping matches_clean rebuild")
        return
    print("Rebuilding matches_clean.csv …")
    subprocess.run([sys.executable, str(script)], cwd=str(lp), check=True)
    print("Done. Restart streamlit to pick up the new data. To refresh the "
          "recommender's derived tables (club_strength etc.), rerun "
          "football_pipeline.py.")


# --------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-zip", type=Path, help="use a local archive instead of Kaggle")
    ap.add_argument("--check", type=Path, help="gate-check a folder only; no download/swap")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild matches_clean.csv after an accepted swap")
    args = ap.parse_args()

    if args.check:
        ok, lines = gate(flatten(args.check.resolve()))
        print("\n".join(lines))
        sys.exit(0 if ok else 1)

    tmp = Path(tempfile.mkdtemp(prefix="tm_staging_", dir=HERE))
    try:
        if args.from_zip:
            unzip(args.from_zip, tmp)
        else:
            download(tmp)
        new_dir = flatten(tmp)
        ok, lines = gate(new_dir)
        print("\n".join(lines))
        if not ok:
            sys.exit(1)
        swap(new_dir)
        if args.rebuild:
            rebuild()
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
