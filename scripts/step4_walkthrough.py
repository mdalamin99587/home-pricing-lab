"""Step 4 walkthrough. Run it one cell at a time in VS Code (Shift+Enter).

Question: at what price do we list a home, and when do we cut the price?
Run scripts/run_step3.py once before this. The demand model comes from SIMULATED data.
"""

# %% 1. Load the demand model and the cost assumptions
from dataclasses import replace
from pathlib import Path

import numpy as np

from home_pricing_lab.config import load_config
from home_pricing_lab.optimizer import (
    Home,
    evaluate_plan,
    load_optimizer_settings,
    make_problem,
    optimize_plan,
    recommend,
)
from home_pricing_lab.reports import load_demand_model

PROJECT = Path(__file__).resolve().parents[1]
config = load_config(PROJECT / "config" / "simulation.yaml")
settings = load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", config.holding_cost)
model = load_demand_model(PROJECT / "models" / "demand_model.json")
home = Home(predicted_value=400_000, zone="East", sqft=1800, list_week=16)
print(f"Holding cost per week: ${settings.economics.weekly_holding_cost(400_000):,.0f}")

# %% 2. The trade-off: try one constant price at a time
# A high price earns more if the home sells, but it sells later or not at all.
problem, value = make_problem(home, model, settings)
purchase = settings.economics.purchase_price_share * home.predicted_value
for premium in (-0.05, 0.0, 0.05, 0.10, 0.15):
    plan = evaluate_plan(np.full(26, np.log(1 + premium)), problem)
    print(
        f"List at {premium:+.0%}: sold within 26 weeks {plan.sold_by_week[-1]:.0%}, "
        f"average {plan.expected_weeks:4.1f} weeks, "
        f"expected profit ${value * plan.expected_proceeds - purchase:,.0f}"
    )

# %% 3. The best plan: a first price and weekly cuts
best = optimize_plan(problem, settings.limits)
prices = value * np.exp(best.log_prices)
print("Price in weeks 1, 5, 9, 13, 17:", [f"${p:,.0f}" for p in prices[[0, 4, 8, 12, 16]]])
print(f"Expected profit ${value * best.expected_proceeds - purchase:,.0f}")

# %% 4. Why cut the price? Because an unsold home is probably worth less than we thought.
# If we knew the quality exactly, the plan would be much flatter.
known = optimize_plan(replace(problem, quality_sd=1e-6), settings.limits)
print(f"Price falls by week 9: {1 - np.exp(best.log_prices[8] - best.log_prices[0]):.1%}")
print(f"If quality were known: {1 - np.exp(known.log_prices[8] - known.log_prices[0]):.1%}")

# %% 5. Use the analyst's price as information
with_analyst = replace(home, analyst_price=430_000, analyst_id=3)
for name, one in {"No analyst price": home, "Analyst says $430,000": with_analyst}.items():
    answer = recommend(one, model, settings)
    print(
        f"{name:22s} best guess of value ${answer.best_guess_of_value:,.0f}, "
        f"list at ${answer.list_prices[0]:,.0f}"
    )
