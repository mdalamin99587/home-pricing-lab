"""Step 5: plan and simulate the pricing A/B test.

Run scripts/run_step3.py first. It saves the demand model that this step uses.
    python scripts/run_step5.py
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from home_pricing_lab.config import load_config
from home_pricing_lab.optimizer import load_optimizer_settings
from home_pricing_lab.plots import plot_step5
from home_pricing_lab.reports import (
    SIMULATED,
    load_demand_model,
    read_yaml,
    save_json,
    save_tables,
    setup_logging,
)
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step5 import run_step5

PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "results" / "step5"


def main() -> None:
    setup_logging()
    config = load_config(PROJECT / "config" / "simulation.yaml")
    settings = load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", config.holding_cost)
    experiment = read_yaml(PROJECT / "config" / "experiment.yaml")
    model = load_demand_model(PROJECT / "models" / "demand_model.json")
    results = run_step5(simulate_market(config), model, config, settings, experiment)

    save_tables(FOLDER, estimates=results.estimates, groups=results.groups)
    save_json(
        FOLDER / "summary.json",
        {
            "label": SIMULATED,
            "plan": asdict(results.plan),
            "homes_in_test": results.homes_in_test,
            "sample_ratio_p_value": results.sample_ratio_p,
            "true_effect": results.true_effect,
            "equal_effects_p_values_holm": results.equal_effects,
            "repeated_tests": results.repeated,
        },
    )
    plot_step5(results.estimates, results.groups, results.true_effect, FOLDER / "experiment.png")

    plan = results.plan
    print("SIMULATED DATA (not real homes)")
    print(f"\nPast profit per home varies with a standard deviation of ${plan.past_sd:,.0f}")
    print(f"Homes needed: {plan.homes_without_cuped:,}. With CUPED: {plan.homes_with_cuped:,}")
    print(f"\nAverage effect with {results.homes_in_test:,} homes")
    print(results.estimates.round(3).to_string(index=False))
    print(f"True effect: ${results.true_effect:,.0f}")
    print("\nEffect by group (with CUPED)")
    print(results.groups.round(0).to_string(index=False))
    print(f"\nTest that all groups have the same effect (Holm p-values): {results.equal_effects}")
    print(f"Repeated tests with the CUPED sample size: {results.repeated}")
    print(f"\nSaved to: {FOLDER}")


if __name__ == "__main__":
    main()
