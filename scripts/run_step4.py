"""Step 4: choose list prices and price cuts, and compare pricing policies.

Run scripts/run_step3.py first. It saves the demand model that this step uses.
    python scripts/run_step4.py
"""

from __future__ import annotations

from pathlib import Path

from home_pricing_lab.config import load_config
from home_pricing_lab.demand import demand_table, simple_demand_model
from home_pricing_lab.optimizer import Home, load_optimizer_settings
from home_pricing_lab.plots import plot_step4
from home_pricing_lab.reports import load_demand_model, save_tables, setup_logging
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step3 import true_demand_model
from home_pricing_lab.step4 import compare_policies, draw_new_homes, example_plans, sensitivity

PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "results" / "step4"
N_HOMES, REPEATS, SEED = 20_000, 10, 777


def main() -> None:
    setup_logging()
    config = load_config(PROJECT / "config" / "simulation.yaml")
    settings = load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", config.holding_cost)
    model = load_demand_model(PROJECT / "models" / "demand_model.json")
    market = simulate_market(config)
    styles = market.truth_analysts["analyst_style"].to_numpy()
    models = {
        "naive": simple_demand_model(demand_table(market)),
        "structural": model,
        "truth": true_demand_model(config, styles),
    }

    homes = draw_new_homes(config, styles, N_HOMES, SEED)
    policies = compare_policies(homes, models, config, settings, REPEATS, SEED)
    typical = Home(predicted_value=400_000, zone="East", sqft=1800, list_week=16)
    cases = sensitivity(typical, model, settings)
    plans = example_plans(
        {
            "Center zone (many buyers)": Home(400_000, "Center", 1800, 16),
            "Outer zone (few buyers)": Home(400_000, "Outer", 1800, 16),
        },
        model,
        settings,
    )
    save_tables(FOLDER, policies=policies, sensitivity=cases, example_plans=plans)
    plot_step4(plans, policies, FOLDER / "optimizer.png")

    print("SIMULATED DATA (not real homes)")
    print(f"\nProfit per home on {N_HOMES:,} new homes, each sold {REPEATS} times")
    print(policies.round(3).to_string(index=False))
    print("\nSensitivity for a typical $400,000 home in the East zone")
    print(cases.round(1).to_string(index=False))
    print(f"\nSaved to: {FOLDER}")


if __name__ == "__main__":
    main()
