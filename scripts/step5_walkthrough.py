"""Step 5 walkthrough. Run it one cell at a time in VS Code (Shift+Enter).

Question: how do we prove that the optimizer earns more than the analysts?
Run scripts/run_step3.py once before this. All data are SIMULATED.
"""

# %% 1. How many homes do we need?
from pathlib import Path

import numpy as np

from home_pricing_lab.config import load_config
from home_pricing_lab.experiment import assign, cuped, difference_in_means, homes_needed
from home_pricing_lab.optimizer import PricePolicy, load_optimizer_settings, realized_profit
from home_pricing_lab.reports import load_demand_model, read_yaml
from home_pricing_lab.simulate import simulate_market
from home_pricing_lab.step4 import draw_new_homes
from home_pricing_lab.step5 import ProfitForecast, run_test

PROJECT = Path(__file__).resolve().parents[1]
config = load_config(PROJECT / "config" / "simulation.yaml")
settings = load_optimizer_settings(PROJECT / "config" / "optimizer.yaml", config.holding_cost)
design = read_yaml(PROJECT / "config" / "experiment.yaml")["design"]
market = simulate_market(config)
true_value = market.truth_homes["true_value"].to_numpy()
past_profit = realized_profit(market.listings, true_value, settings.economics)
sd = past_profit.std()
# Stata: power twomeans 0 2500, sd(38000)
n = homes_needed(sd, design["smallest_effect"], design["significance"], design["power"])
print(f"Profit varies a lot (sd ${sd:,.0f}), so we need {n:,} homes.")

# %% 2. Predict profit from what we know before the test
model = load_demand_model(PROJECT / "models" / "demand_model.json")
forecast = ProfitForecast(model, seed=1).fit(market.listings, past_profit)
fewer = homes_needed(
    sd,
    design["smallest_effect"],
    design["significance"],
    design["power"],
    r_squared=forecast.r_squared_,
)
print(f"The forecast explains {forecast.r_squared_:.0%} of the variance. We need {fewer:,} homes.")

# %% 3. Run the test: a coin decides who sets the price
homes = draw_new_homes(config, market.truth_analysts["analyst_style"].to_numpy(), n, seed=99)
rng = np.random.default_rng(99)
treated = assign(n, 0.5, rng)
plan = PricePolicy(model, settings).plan(homes.listings)
profit = run_test(homes, treated, plan, config, settings, rng)

# %% 4. The answer, without and with CUPED
# Stata: regress profit treated, vce(robust)
#        regress profit treated forecast, vce(robust)
raw = difference_in_means(profit, treated)
better = difference_in_means(cuped(profit, forecast.predict(homes.listings), treated), treated)
print(f"Without CUPED: ${raw.effect:,.0f}  (95% interval ${raw.low:,.0f} to ${raw.high:,.0f})")
print(
    f"With CUPED: ${better.effect:,.0f}  (95% interval ${better.low:,.0f} to ${better.high:,.0f})"
)
