"""Step 3: estimate the price elasticity on the simulated market.

python scripts/run_step3.py             estimates on the main market
python scripts/run_step3.py --repeats   also repeats on hundreds of markets (slow)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from home_pricing_lab.config import load_config
from home_pricing_lab.demand import all_estimates, demand_table, simple_demand_model
from home_pricing_lab.plots import plot_step3
from home_pricing_lab.reports import (
    SIMULATED,
    read_yaml,
    save_demand_model,
    save_json,
    save_tables,
    setup_logging,
)
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step3 import (
    average_sale_probability,
    repeat_on_new_markets,
    summarize_repeats,
    true_demand_model,
)

PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "results" / "step3"


def repeat_everything(config, settings) -> pd.DataFrame:
    """The main case, more hidden quality, and a broken instrument."""
    r = settings["repeats"]
    cases = {"Main case": (config, r["markets"])}
    for sd in r["hidden_quality"]:
        value = replace(config.home_value, hidden_quality_sd=sd)
        cases[f"Hidden quality {sd:.0%}"] = (replace(config, home_value=value), r["stress_markets"])
    price = replace(config.list_price, sorting_on_quality=r["sorting_on_quality"])
    name = f"{r['sorting_on_quality']:.0%} of homes not assigned at random"
    cases[name] = (replace(config, list_price=price), r["stress_markets"])
    tables = []
    for case, (case_config, markets) in cases.items():
        print(f"Repeating: {case} ({markets} markets)", flush=True)
        repeats = repeat_on_new_markets(
            case_config, range(1, markets + 1), settings["n_folds"], r["workers"]
        )
        summary = summarize_repeats(repeats, config.demand.price_elasticity)
        tables.append(summary.assign(case=case))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", action="store_true", help="also run the slow repeats")
    arguments = parser.parse_args()
    setup_logging()

    config = load_config(PROJECT / "config" / "simulation.yaml")
    settings = read_yaml(PROJECT / "config" / "demand.yaml")
    market = simulate_market(config)
    data = demand_table(market)
    estimates, model, first_stage_f = all_estimates(data, settings["n_folds"], settings["seed"])

    truth = true_demand_model(config, market.truth_analysts["analyst_style"].to_numpy())
    simple = simple_demand_model(data)
    ratios = np.linspace(0.90, 1.20, 31)
    homes = market.listings.sample(2000, random_state=settings["seed"])
    curves = pd.DataFrame({"price_to_predicted": ratios})
    for name, demand in {"truth": truth, "naive": simple, "structural": model}.items():
        curves[name] = average_sale_probability(demand, homes, np.log(ratios), weeks=4)

    save_tables(FOLDER, estimates=estimates, demand_curves=curves)
    save_demand_model(PROJECT / "models" / "demand_model.json", model)
    save_json(
        FOLDER / "summary.json",
        {
            "label": SIMULATED,
            "true_elasticity": config.demand.price_elasticity,
            "first_stage_f": round(first_stage_f, 1),
            "simple_model_elasticity": simple.elasticity,
            "quality_signal": {"estimated": model.quality_signal, "true": truth.quality_signal},
            "quality_sd": {"estimated": model.quality_sd, "true": truth.quality_sd},
        },
    )
    plot_step3(estimates, curves, config.demand.price_elasticity, FOLDER / "elasticity.png")

    print("SIMULATED DATA (not real homes)")
    print(f"TRUE price elasticity: {config.demand.price_elasticity}\n")
    print(estimates.round(2).to_string(index=False))
    print(f"\nFirst stage F of the analyst instrument: {first_stage_f:.0f}")

    if arguments.repeats:
        table = repeat_everything(config, settings)
        save_tables(FOLDER, repeats=table)
        print(table.round(3).to_string(index=False))
    print(f"\nSaved to: {FOLDER}")


if __name__ == "__main__":
    main()
