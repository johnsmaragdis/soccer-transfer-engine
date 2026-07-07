"""
Agent-Strength Feature  (agent dynamics for the premium model)
==============================================================
Super-agents (Gestifute/Mendes, etc.) systematically extract fee premiums over
market value. This encodes agent CLOUT in a leakage-safe way.

LEAKAGE NOTE (roadmap 5.2 warns about agent name): we deliberately do NOT use raw
agent identity or target-encode agents by their clients' fees/premiums — that
would let the model memorise specific deals. Instead we score clout from the
agent's roster MARKET VALUE, which is independent of any transfer fee. It's a
current snapshot (players.csv has only current MV), so treat it as the agent's
standing today, applied to all of their players — an approximation, not as-of-date.

Output: agent_strength.csv  keyed by player_id
    agent_roster_value_log : log total market value of the agent's roster (clout)
    agent_n_clients        : roster size
    agent_is_super         : top-N agents by roster value
    agent_known            : 1 if the player has a listed agent (0 = unknown)
"""

import numpy as np
import pandas as pd
from pathlib import Path

import target_construction as tc

DATA_DIR = tc.DATA_DIR
OUT_PATH = Path(__file__).resolve().parent / "agent_strength.csv"
TOP_SUPER = 25


def main() -> None:
    p = pd.read_csv(DATA_DIR / "players.csv",
                    usecols=["player_id", "agent_name", "market_value_in_eur"])
    has_agent = p.dropna(subset=["agent_name"])
    ag = has_agent.groupby("agent_name").agg(
        roster_value=("market_value_in_eur", "sum"),
        n_clients=("player_id", "size"))
    ag["roster_value_log"] = np.log1p(ag["roster_value"])
    super_set = set(ag.sort_values("roster_value", ascending=False).head(TOP_SUPER).index)

    p["agent_roster_value_log"] = p["agent_name"].map(ag["roster_value_log"]).fillna(0).round(3)
    p["agent_n_clients"] = p["agent_name"].map(ag["n_clients"]).fillna(0).astype(int)
    p["agent_is_super"] = p["agent_name"].isin(super_set).astype(int)
    p["agent_known"] = p["agent_name"].notna().astype(int)

    cols = ["player_id", "agent_roster_value_log", "agent_n_clients", "agent_is_super", "agent_known"]
    p[cols].to_csv(OUT_PATH, index=False)

    print(f"players: {len(p):,} | with agent: {p.agent_known.mean():.0%} | super-agent clients: {int(p.agent_is_super.sum()):,}")
    print("\ntop-10 super-agents by roster value (sanity — should include Gestifute/CAA):")
    print((ag.sort_values("roster_value", ascending=False).head(10)
             .assign(roster_value_M=lambda d: (d.roster_value / 1e6).round(0))[["n_clients", "roster_value_M"]])
          .to_string())
    print(f"\nsaved -> {OUT_PATH.name}")


if __name__ == "__main__":
    main()
