"""Step 1: simulate the market, save it, and print a short summary.

Run from the project folder:
    python scripts/run_step1.py
"""

from __future__ import annotations

from pathlib import Path

from home_pricing_lab.config import load_config
from home_pricing_lab.simulate import save_market, simulate_market

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = load_config(PROJECT / "config" / "simulation.yaml")
    market = simulate_market(config)
    folder = PROJECT / "data" / "simulated"
    save_market(market, config, folder)

    listings = market.listings
    first_week = market.weekly[market.weekly["week_on_market"] == 1]
    print("SIMULATED DATA (not real homes)")
    print(f"Homes listed:                 {len(listings):,}")
    print(f"Home-week rows:               {len(market.weekly):,}")
    print(f"Sold within {config.max_weeks} weeks:         {listings['sold'].mean():.1%}")
    print(f"Sold in the first week:       {first_week['sold'].mean():.1%}")
    print(f"Median weeks on market:       {listings['weeks_on_market'].median():.0f}")
    print(f"Median first list price:      ${listings['first_list_price'].median():,.0f}")
    print(f"Average holding cost:         ${listings['total_holding_cost'].mean():,.0f}")
    print(f"TRUE price elasticity:        {config.demand.price_elasticity}")
    print(f"Saved to: {folder}")


if __name__ == "__main__":
    main()
