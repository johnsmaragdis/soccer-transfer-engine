"""Dump the RAW (un-flattened) table structure to locate the grouped-stat data."""
import pandas as pd
import ScraperFC as sfc

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)

fb = sfc.FBref()
raw = fb.scrape_all_stats("2024-2025", "England Premier League")   # fully completed season

ps = raw["possession"]["squad"]
print("=== RAW possession squad columns (note the level structure) ===")
print(list(ps.columns))
print("\n=== possession squad first 2 rows ===")
print(ps.head(2).to_string())

cre = raw["goal and shot creation"]["player"]
print("\n\n=== RAW creation player columns ===")
print(list(cre.columns))
print("\n=== creation player first 2 rows ===")
print(cre.head(2).to_string())
